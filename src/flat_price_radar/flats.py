"""One record per flat and the history of its price, built from the normalised rows."""

import hashlib
import re

import duckdb
import pandas as pd

from flat_price_radar import config
from flat_price_radar.locations import plain

# In November 2026 some generators started appending a UUID to every unit number.
UUID_SUFFIX = re.compile(
    r"[_\s-]*[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)
# A flat in a file older than this, with no newer file from its developer, may be out of date.
STALE_AFTER_DAYS = 14

OBSERVED_SQL = """
-- Every day a flat was published on: the dates of the files read from its datasets that fall
-- between the first and last day of one of its rows. A file can list a flat more than once,
-- alone and with parts sold with it, so we keep the lowest price: the flat's own.
CREATE TABLE observed AS
SELECT r.flat_id, f.day, min(r.price) AS price, min(r.price_per_m2) AS price_per_m2
FROM homes r
JOIN files f ON f.dataset_id = r.dataset_id AND f.day BETWEEN r.first_seen AND r.last_seen
GROUP BY ALL
"""

PRICES_SQL = """
-- "Gaps and islands": number the runs of days with the same price, then collapse every run
-- into one period with the first and last day it was seen.
WITH marked AS (
    SELECT *, price IS DISTINCT FROM lag(price) OVER (PARTITION BY flat_id ORDER BY day) AS changed
    FROM observed
), numbered AS (
    SELECT *, sum(changed::INTEGER) OVER (PARTITION BY flat_id ORDER BY day) AS period
    FROM marked
)
SELECT flat_id, min(day) AS valid_from, max(day) AS valid_to,
       min(price) AS price, min(price_per_m2) AS price_per_m2
FROM numbered
GROUP BY flat_id, period
ORDER BY flat_id, valid_from
"""

FLATS_SQL = """
WITH seen AS (
    SELECT flat_id, min(day) AS first_seen, max(day) AS last_seen FROM observed GROUP BY flat_id
), after_last AS (
    -- The first file of the flat's datasets that no longer lists it: when it left the offer.
    SELECT s.flat_id, min(f.day) FILTER (WHERE f.day > s.last_seen) AS gone_on
    FROM seen s
    JOIN (SELECT DISTINCT flat_id, dataset_id FROM homes) d USING (flat_id)
    JOIN files f USING (dataset_id)
    GROUP BY s.flat_id
), price_summary AS (
    SELECT flat_id, count(*) - 1 AS price_changes,
           arg_min(price, valid_from) AS first_price,
           arg_max(price, valid_from) AS price,
           arg_max(price_per_m2, valid_from) AS price_per_m2
    FROM prices GROUP BY flat_id
), attributes AS (
    -- The newest value of every attribute that some row states.
    SELECT flat_id,
           any_value(institution) AS developer,
           arg_max(unit_id, last_seen) AS unit_id,
           arg_max(property_type, last_seen) AS property_type,
           arg_max(investment, last_seen) FILTER (WHERE investment IS NOT NULL) AS investment,
           arg_max(street, last_seen) FILTER (WHERE street IS NOT NULL) AS street,
           arg_max(building_number, last_seen)
               FILTER (WHERE building_number IS NOT NULL) AS building_number,
           arg_max(postal_code, last_seen) FILTER (WHERE postal_code IS NOT NULL) AS postal_code,
           arg_max(latitude, last_seen) FILTER (WHERE latitude IS NOT NULL) AS latitude,
           arg_max(longitude, last_seen) FILTER (WHERE longitude IS NOT NULL) AS longitude,
           arg_max(area, last_seen) FILTER (WHERE area IS NOT NULL) AS area,
           CAST(arg_max(rooms, last_seen) FILTER (WHERE rooms IS NOT NULL) AS INTEGER) AS rooms,
           CAST(arg_max(floor, last_seen) FILTER (WHERE floor IS NOT NULL) AS INTEGER) AS floor
    FROM homes GROUP BY flat_id
)
SELECT a.*, p.price, p.price_per_m2, p.first_price, p.price_changes,
       s.first_seen, s.last_seen, g.gone_on,
       CASE
           WHEN g.gone_on IS NOT NULL THEN 'gone'
           WHEN s.last_seen >= (SELECT max(day) FROM files) - INTERVAL ($stale_days) DAY
               THEN 'on offer'
           ELSE 'not updated'
       END AS status
FROM attributes a
JOIN price_summary p USING (flat_id)
JOIN seen s USING (flat_id)
JOIN after_last g USING (flat_id)
ORDER BY a.developer, a.unit_id
"""


def unit_key(unit_id: str) -> str:
    """The developer's unit number without case, spaces or the UUID some generators append."""
    return re.sub(r"\s+", "", UUID_SUFFIX.sub("", plain(unit_id)))


def flat_id(developer_id: int, unit_id: str) -> str:
    # The same flat can appear in several datasets of a developer, so the key is per developer.
    return hashlib.sha1(f"{developer_id}/{unit_key(unit_id)}".encode()).hexdigest()[:12]


def build(offers: pd.DataFrame, files: pd.DataFrame, catalog: pd.DataFrame):
    """Return the flats and their price periods, as two tables."""
    homes = offers[
        offers["property_type"].isin(["flat", "house"])
        & offers["price"].notna()
        & offers["unit_id"].notna()
    ].merge(catalog[["dataset_id", "institution_id", "institution"]], on="dataset_id")
    homes["unit_id"] = [UUID_SUFFIX.sub("", unit.strip()) for unit in homes["unit_id"]]
    keys = zip(homes["institution_id"], homes["unit_id"], strict=True)
    homes["flat_id"] = [flat_id(developer, unit) for developer, unit in keys]
    homes["first_seen"] = pd.to_datetime(homes["first_seen"]).dt.date
    homes["last_seen"] = pd.to_datetime(homes["last_seen"]).dt.date
    # Unreadable files say nothing about which flats were on offer.
    readable = files[files["problem"].isna()]
    days = pd.DataFrame(
        {"dataset_id": readable["dataset_id"], "day": pd.to_datetime(readable["data_date"]).dt.date}
    )

    db = duckdb.connect()
    db.register("homes", homes)
    db.register("files", days.drop_duplicates())
    db.execute(OBSERVED_SQL)
    prices = db.sql(PRICES_SQL).df()
    db.register("prices", prices)
    flats = db.execute(FLATS_SQL, {"stale_days": STALE_AFTER_DAYS}).df()
    return flats, prices


def main() -> None:
    config.setup_logging()
    offers = pd.read_parquet(config.OFFERS_PATH)
    files = pd.read_parquet(config.HISTORY_DIR / "files.parquet")
    catalog = pd.read_parquet(config.CATALOG_PATH)
    flats, prices = build(offers, files, catalog)

    config.FLATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    flats.to_parquet(config.FLATS_PATH, index=False)
    prices.to_parquet(config.PRICES_PATH, index=False)
    status = flats["status"].value_counts().to_dict()
    print(f"{len(flats):,} flats and houses, {len(prices):,} price periods: {status}")
