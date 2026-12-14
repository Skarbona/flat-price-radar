"""A weekly report on the market, written by an LLM from numbers computed here.

The LLM writes the prose, but every number comes from our data, so it can't make one up.
"""

import json

import pandas as pd
from openai import OpenAI

from flat_price_radar import config, notify
from flat_price_radar.flats import STALE_AFTER_DAYS
from flat_price_radar.llm_valuation import MAX_RETRIES, short_name
from flat_price_radar.mapping import MODEL
from flat_price_radar.radar import NOTABLE_GAP

WEEK = pd.Timedelta(days=7)
INVESTMENTS_SHOWN = 3

SYSTEM_PROMPT = """\
You write a short weekly report on the market of new flats in Wrocław, for people who follow \
it, from the numbers you're given in JSON. Use these numbers and no others. Write in English, \
under 250 words, in Markdown: a title, then a few short paragraphs or bullets on what changed \
this week. Say once that these are the asking prices developers publish, not the prices flats \
sell for."""


def median_on_offer(flats: pd.DataFrame, prices: pd.DataFrame, day: pd.Timestamp) -> float:
    """The median asking price per m² of the flats on offer on a day, each at its latest price.

    Developers publish at their own pace, some every day and some every week, so a flat
    counts as on offer when it had a price in the two weeks to the day, as in build-flats,
    and hadn't left the offer by then.
    """
    homes = flats[flats["property_type"] == "flat"]
    still = homes.loc[homes["gone_on"].isna() | (homes["gone_on"] > day), "flat_id"]
    recent = day - pd.Timedelta(days=STALE_AFTER_DAYS)
    current = prices[
        (prices["valid_from"] <= day)
        & (prices["valid_to"] >= recent)
        & prices["flat_id"].isin(still)
    ]
    latest = current.sort_values("valid_from").drop_duplicates("flat_id", keep="last")
    return float(latest["price_per_m2"].median())


def week_numbers(
    flats: pd.DataFrame, prices: pd.DataFrame, radar: pd.DataFrame, end: pd.Timestamp
) -> dict:
    """What happened in the seven days to end, the latest day of data."""
    start = end - WEEK + pd.Timedelta(days=1)
    new = flats[flats["first_seen"].between(start, end)]
    gone = flats[(flats["status"] == "gone") & flats["gone_on"].between(start, end)]

    periods = prices.sort_values(["flat_id", "valid_from"])
    periods["previous_price"] = periods.groupby("flat_id")["price"].shift()
    changed = periods[
        periods["valid_from"].between(start, end)
        & periods["previous_price"].notna()
        & (periods["price"] != periods["previous_price"])
    ]
    cuts = 1 - changed["price"] / changed["previous_price"]
    cuts = cuts[cuts > 0]

    now = median_on_offer(flats, prices, end)
    before = median_on_offer(flats, prices, end - 4 * WEEK)

    by_investment = (
        new.assign(
            developer=new["developer"].map(short_name), listed=new["first_price"] / new["area"]
        )
        .groupby(["developer", "street"])
        .agg(flats=("flat_id", "size"), median_price_per_m2=("listed", "median"))
        .nlargest(INVESTMENTS_SHOWN, "flats")
        .reset_index()
    )
    return {
        "week": f"{start:%d %B} to {end:%d %B %Y}",
        "flats and houses on offer at the end of the week": int(
            (flats["status"] == "on offer").sum()
        ),
        "new flats and houses listed": len(new),
        "investments with the most new listings": [
            {**row, "median_price_per_m2": round(row["median_price_per_m2"])}
            for row in by_investment.to_dict("records")
        ],
        "flats and houses that left the offer, sold or withdrawn": len(gone),
        "price changes": len(changed),
        "price cuts": len(cuts),
        "median price cut": f"{cuts.median():.1%}" if len(cuts) else None,
        "median asking price per m² of the flats on offer": {
            "now": round(now),
            "four weeks before": round(before),
            "change": f"{now / before - 1:+.1%}",
        },
        f"flats on offer over {NOTABLE_GAP:.0%} below the radar's valuation": int(
            (radar["gap"] <= -NOTABLE_GAP).sum()
        ),
    }


def write(numbers: dict, client: OpenAI | None = None) -> str:
    """The report, in Markdown."""
    client = client or OpenAI(max_retries=MAX_RETRIES)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(numbers, ensure_ascii=False, indent=1)},
        ],
        reasoning_effort="low",
    )
    return response.choices[0].message.content


def main() -> None:
    config.setup_logging()
    flats = pd.read_parquet(config.FLATS_PATH)
    prices = pd.read_parquet(config.PRICES_PATH)
    radar = pd.read_parquet(config.RADAR_PATH)
    end = flats["last_seen"].max()
    report = write(week_numbers(flats, prices, radar, end))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS_DIR / f"{end:%Y-%m-%d}.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    title = f"New flats in Wrocław, the week to {end:%d %B}"
    pushed = notify.send(title, report, tags=["newspaper"], markdown=True)
    print(f"\nSaved to {path}" + (", and pushed to your phone" if pushed else ""))
