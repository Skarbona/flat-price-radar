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
# A developer that renumbers its offer drops at least this many numbers from one file and adds
# at least as many new ones to it. Below that, it's ordinary sales and new listings.
MIN_RENUMBERED = 5
# Prices outside these ranges are mistakes in the files: 0.00, or the price per m² put in the
# price column.
PLAUSIBLE_PRICE = (50_000, 20_000_000)
PLAUSIBLE_PRICE_PER_M2 = (1_000, 100_000)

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
           any_value(institution_id) AS developer_id,
           any_value(institution) AS developer,
           arg_max(unit_id, last_seen) AS unit_id,
           arg_min(unit_id, first_seen) AS first_unit_id,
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
        & offers["price"].between(*PLAUSIBLE_PRICE)
        & offers["unit_id"].notna()
    ].merge(catalog[["dataset_id", "institution_id", "institution"]], on="dataset_id")
    homes["price_per_m2"] = homes["price_per_m2"].where(
        homes["price_per_m2"].between(*PLAUSIBLE_PRICE_PER_M2)
    )
    homes["unit_id"] = [UUID_SUFFIX.sub("", unit.strip()) for unit in homes["unit_id"]]
    keys = zip(homes["institution_id"], homes["unit_id"], strict=True)
    homes["flat_id"] = [flat_id(developer, unit) for developer, unit in keys]
    homes["first_seen"] = pd.to_datetime(homes["first_seen"]).dt.date
    homes["last_seen"] = pd.to_datetime(homes["last_seen"]).dt.date
    # Unreadable files say nothing about which flats were on offer.
    readable = files[files["problem"].isna()]
    days = pd.DataFrame(
        {"dataset_id": readable["dataset_id"], "day": pd.to_datetime(readable["data_date"]).dt.date}
    ).drop_duplicates()

    flats, prices = _tables(homes, days)
    links = renumbered(flats)
    if links:
        homes["flat_id"] = [_oldest(links, flat) for flat in homes["flat_id"]]
        flats, prices = _tables(homes, days)
    return flats, prices


def renumbered(flats: pd.DataFrame) -> dict[str, str]:
    """New flat id -> old flat id, for flats that only got a new number from their developer.

    The old numbers vanish from a file and as many new ones appear in it. We pair them by area
    and price, and twins with the same area and price in the order of their numbers.
    """
    links = {}
    gone = flats[flats["status"] == "gone"]
    for (developer_id, day), old in gone.groupby(["developer_id", "gone_on"]):
        new = flats[(flats["developer_id"] == developer_id) & (flats["first_seen"] == day)]
        if min(len(old), len(new)) < MIN_RENUMBERED:
            continue
        old = old.assign(area_key=old["area"].round(2), price_key=old["price"].round())
        new = new.assign(area_key=new["area"].round(2), price_key=new["first_price"].round())
        for (area, price), old_twins in old.groupby(["area_key", "price_key"]):
            new_twins = new[(new["area_key"] == area) & (new["price_key"] == price)]
            pairs = zip(_by_number(old_twins), _by_number(new_twins), strict=False)
            links.update({new_id: old_id for old_id, new_id in pairs})
    return links


def _by_number(flats: pd.DataFrame) -> list[str]:
    """Flat ids in the order of their unit numbers, shorter numbers first: '9' before '10'."""
    order = sorted(
        zip(flats["unit_id"], flats["flat_id"], strict=True), key=lambda u: (len(u[0]), u)
    )
    return [flat_id for _, flat_id in order]


def _oldest(links: dict[str, str], flat: str) -> str:
    # A flat renumbered twice links to an id that was itself renumbered.
    while flat in links:
        flat = links[flat]
    return flat


def _tables(homes: pd.DataFrame, days: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    db = duckdb.connect()
    db.register("homes", homes)
    db.register("files", days)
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
