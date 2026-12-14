"""The hunter: price cuts and flats far below their valuation, pushed to a phone once each.

It remembers what it has pushed, like the memory of the course's deal agents, so each run
only tells what's new.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from flat_price_radar import config, notify
from flat_price_radar.llm_valuation import short_name
from flat_price_radar.radar import NOTABLE_GAP

# Smaller cuts are too common to be news.
MIN_CUT = 0.05
# The first run looks this far back; later runs look back to the previous one.
LOOK_BACK_DAYS = 7
SHOWN = 5


def price_cuts(flats: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Every price cut of the flats still on offer, as the period that began with the new price."""
    periods = prices.sort_values(["flat_id", "valid_from"])
    periods["previous_price"] = periods.groupby("flat_id")["price"].shift()
    cuts = periods[periods["price"] < periods["previous_price"]]
    on_offer = flats.loc[
        flats["status"] == "on offer", ["flat_id", "developer", "street", "unit_id", "area"]
    ]
    return cuts.assign(cut=1 - cuts["price"] / cuts["previous_price"]).merge(on_offer, on="flat_id")


def alerts(
    flats: pd.DataFrame,
    prices: pd.DataFrame,
    radar: pd.DataFrame,
    pushed: set[str],
    since: pd.Timestamp,
) -> pd.DataFrame:
    """The cuts and the flats below their valuation from since on, not pushed before.

    Each has a key, to remember it by, and a size, the cut or the gap, to put the biggest
    first.
    """
    cuts = price_cuts(flats, prices)
    cuts = cuts[(cuts["cut"] >= MIN_CUT) & (cuts["valid_from"] >= since)]
    cuts = cuts.assign(
        kind="cut",
        key=cuts["flat_id"] + "@" + cuts["valid_from"].dt.strftime("%Y-%m-%d"),
        size=cuts["cut"],
    )
    below = radar[(radar["gap"] <= -NOTABLE_GAP) & (radar["listed_on"] >= since)]
    below = below.assign(kind="below valuation", key=below["flat_id"], size=-below["gap"])
    found = pd.concat([cuts, below], ignore_index=True)
    found = found[~found["key"].isin(pushed)]
    return found.sort_values("size", ascending=False, ignore_index=True)


def describe(alert: pd.Series) -> str:
    place = f"{alert['street']} ({short_name(alert['developer'])}), flat {alert['unit_id']}"
    if alert["kind"] == "cut":
        return (
            f"Price cut {alert['size']:.0%}: {place}, {alert['area']:g} m², now "
            f"{alert['price']:,.0f} zł, {alert['price'] / alert['area']:,.0f} zł per m²"
        )
    return (
        f"{alert['size']:.0%} below its valuation: {place}, {alert['area']:g} m², "
        f"{alert['asking_per_m2']:,.0f} zł per m², valued at {alert['valuation']:,.0f}"
    )


def message(found: pd.DataFrame) -> tuple[str, str]:
    """The notification's title, and its text: one line for each of the biggest few places.

    Developers often cut the prices of a whole building at once, so the alerts of one
    investment share a line, with its biggest alert and how many more there are.
    """
    cuts = int((found["kind"] == "cut").sum())
    below = len(found) - cuts
    parts = []
    if cuts:
        parts.append(f"{cuts} price cut{'s' if cuts > 1 else ''}")
    if below:
        parts.append(f"{below} flat{'s' if below > 1 else ''} far below the valuation")
    lines = []
    # Found is sorted biggest first, and groups keep that order.
    for _, place in found.groupby(["kind", "developer", "street"], sort=False, dropna=False):
        more = f" (and {len(place) - 1} more there)" if len(place) > 1 else ""
        lines.append(describe(place.iloc[0]) + more)
    if len(lines) > SHOWN:
        lines = [*lines[:SHOWN], f"... and {len(lines) - SHOWN} more places"]
    return ", ".join(parts), "\n".join(lines)


def load_memory(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"last_run": None, "pushed": []}


def save_memory(memory: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(memory, indent=1))


def main() -> None:
    config.setup_logging()
    dry_run = "--dry-run" in sys.argv
    flats = pd.read_parquet(config.FLATS_PATH)
    prices = pd.read_parquet(config.PRICES_PATH)
    radar = pd.read_parquet(config.RADAR_PATH)
    memory = load_memory(config.HUNTER_MEMORY_PATH)
    latest = flats["last_seen"].max()
    first_run = memory["last_run"] is None
    since = latest - pd.Timedelta(days=LOOK_BACK_DAYS) if first_run else memory["last_run"]
    found = alerts(flats, prices, radar, set(memory["pushed"]), pd.Timestamp(since))
    if found.empty:
        print(f"Nothing new since {pd.Timestamp(since):%d %B %Y}")
    else:
        title, text = message(found)
        print(f"{title}\n{text}")
        if dry_run:
            return
        pushed = notify.send(title, text, tags=["house"])
        print("\nPushed to your phone" if pushed else "\nNTFY_TOPIC isn't set, so only printed")
    if not dry_run:
        memory = {
            "last_run": f"{latest:%Y-%m-%d}",
            "pushed": sorted({*memory["pushed"], *found["key"]}),
        }
        save_memory(memory, config.HUNTER_MEMORY_PATH)
