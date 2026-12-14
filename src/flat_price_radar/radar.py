"""The radar: what each flat on offer should cost, and how far its asking price is from that.

Each flat is valued in the month it's listed, the way the models were judged: XGBoost and the
LLM learn from the flats listed before that month, and their guesses are mixed.
"""

import numpy as np
import pandas as pd

from flat_price_radar import boosting, config
from flat_price_radar.llm_valuation import LlmValuer
from flat_price_radar.names import short_name
from flat_price_radar.valuation import NOTABLE_GAP, VALIDATION_FROM, Guess, listings, walk_forward

# The LLM's share of the valuation, chosen on the months before the test (notebook 08).
LLM_WEIGHT = 0.8
# The radar's columns as the dataset publishes them, by their names in radar().
PUBLISHED_COLUMNS = {
    "flat_id": "flat_id",
    "developer": "developer",
    "investment": "investment",
    "street": "street",
    "postal_code": "postal_code",
    "unit_id": "unit_id",
    "area": "area",
    "rooms": "rooms",
    "floor": "floor",
    "latitude": "latitude",
    "longitude": "longitude",
    "listed_on": "listed_on",
    "price_per_m2": "listed_per_m2",
    "price": "price",
    "asking_per_m2": "asking_per_m2",
    "xgboost": "xgboost_per_m2",
    "llm": "llm_per_m2",
    "valuation": "valuation",
    "gap": "gap",
    "gap_in_site": "gap_in_site",
    "reason": "reason",
}


def mix(xgboost, llm, llm_weight: float = LLM_WEIGHT):
    """The weighted geometric mean of the two guesses.

    It mixes ratios rather than differences in zł, the same way the errors are scored.
    """
    return np.exp(llm_weight * np.log(llm) + (1 - llm_weight) * np.log(xgboost))


def valuations(
    data: pd.DataFrame,
    llm: Guess,
    xgboost: Guess = boosting.guess,
    start: pd.Timestamp = VALIDATION_FROM,
) -> pd.DataFrame:
    """Every flat listed since start, valued in its month by XGBoost, the LLM and their mix."""
    valued = walk_forward(data, xgboost, start).rename(columns={"guess": "xgboost"})
    by_llm = walk_forward(data, llm, start)[["flat_id", "guess"]].rename(columns={"guess": "llm"})
    valued = valued.merge(by_llm, on="flat_id")
    valued["valuation"] = mix(valued["xgboost"], valued["llm"])
    return valued


def radar(flats: pd.DataFrame, valued: pd.DataFrame) -> pd.DataFrame:
    """The valued flats still on offer, from the cheapest against its valuation to the dearest.

    gap: the asking price per m² now against the valuation; -0.2 means 20% below it.
    gap_in_site: the gap against the median gap of the flat's site. It tells a flat priced
    unlike the rest of its building from a building priced unlike its neighbourhood.
    """
    on_offer = flats.loc[
        flats["status"] == "on offer",
        ["flat_id", "unit_id", "price", "first_price", "price_changes"],
    ]
    table = valued.merge(on_offer, on="flat_id")
    table["asking_per_m2"] = table["price"] / table["area"]
    table["gap"] = table["asking_per_m2"] / table["valuation"] - 1
    table["gap_in_site"] = table["gap"] - table.groupby("site")["gap"].transform("median")
    return table.sort_values("gap", ignore_index=True)


def published(table: pd.DataFrame) -> pd.DataFrame:
    """The radar as the dataset publishes it, and the app and the agent read it."""
    return table.rename(columns=PUBLISHED_COLUMNS)[list(PUBLISHED_COLUMNS.values())]


def main() -> None:
    config.setup_logging()
    flats = pd.read_parquet(config.FLATS_PATH)
    valuer = LlmValuer(kept_path=config.LLM_KEPT_PATH)
    valued = valuations(listings(flats), valuer)
    valuer.save_kept()
    valued["reason"] = [
        (valuer.answers.get(flat_id) or {}).get("reason") for flat_id in valued["flat_id"]
    ]
    table = radar(flats, valued)
    table.to_parquet(config.RADAR_PATH)
    published(table).to_parquet(config.PUBLIC_RADAR_PATH)

    below = (table["gap"] <= -NOTABLE_GAP).sum()
    above = (table["gap"] >= NOTABLE_GAP).sum()
    print(
        f"{len(table):,} flats on offer have a valuation: {below:,} ask over "
        f"{NOTABLE_GAP:.0%} below it, {above:,} over {NOTABLE_GAP:.0%} above"
    )
    # One flat per site: one investment priced low would otherwise fill the whole list.
    cheapest = table.drop_duplicates("site").head(10)
    cheapest = cheapest.assign(
        developer=cheapest["developer"].map(short_name), street=cheapest["street"].fillna("?")
    )
    print("\nThe cheapest flat of each of the 10 sites cheapest against their valuation:")
    print(
        cheapest[["developer", "street", "unit_id", "area", "asking_per_m2", "valuation", "gap"]]
        .round({"asking_per_m2": 0, "valuation": 0, "gap": 2})
        .to_string(index=False)
    )
    if valuer.spent["calls"]:
        print(f"\n{valuer.spent['calls']:,} new LLM calls: about ${valuer.cost:.2f}")
