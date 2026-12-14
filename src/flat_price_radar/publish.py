"""Publish the flats, their price history, the radar and the latest report on Hugging Face."""

import shutil

import pandas as pd
from huggingface_hub import HfApi

from flat_price_radar import config
from flat_price_radar.mapping import load_mappings

# The YAML header tells Hugging Face the license and the two tables to show in its viewer.
CARD = """\
---
license: cc-by-4.0
language:
- pl
- en
pretty_name: Flat Price Radar – asking prices of new flats in Wrocław
tags:
- real-estate
- housing
- prices
- poland
- wroclaw
- time-series
size_categories:
- 10K<n<100K
configs:
- config_name: flats
  data_files: flats.parquet
  default: true
- config_name: prices
  data_files: prices.parquet
- config_name: radar
  data_files: radar.parquet
---

# Flat Price Radar: asking prices of new flats in Wrocław

Every flat and house that developers offered for sale in Wrocław since {first_seen}, with the \
history of its asking price: {flats:,} properties from {developers} developers, {on_offer:,} of \
them on offer on {latest}.

Since 2025, Polish law (art. 19b of the act on the protection of buyers of residential units) \
requires developers to publish the asking price of every flat they sell, every day, on \
[dane.gov.pl](https://dane.gov.pl). Each developer does it in a format of its own. This dataset \
reads all of them, maps {layouts} different column layouts to one schema with an LLM, and follows \
every flat from file to file.

## Tables

**flats**: one row per flat or house.

| column | meaning |
| --- | --- |
| flat_id | Stable id of the flat in this dataset |
| developer_id, developer | The developer's id on dane.gov.pl and its name |
| unit_id | The developer's number of the flat |
| first_unit_id | The number the flat had when first seen |
| property_type | flat or house |
| investment, street, building_number, postal_code | The investment, where the file names it |
| latitude, longitude | Location of the investment, where the file gives it |
| area | Usable floor area in m², as stated or as price ÷ price per m² |
| rooms, floor | Where the developer's file gives them |
| price, price_per_m2 | Latest asking price in PLN, and per m² |
| first_price | Asking price when first seen |
| price_changes | How many times the price changed |
| first_seen, last_seen | First and last day the flat was in a published file |
| gone_on | Day of the first file without the flat: it was sold or withdrawn |
| status | on offer, gone, or not updated (the developer stopped publishing) |

**prices**: one row per period of an unchanged price.

| column | meaning |
| --- | --- |
| flat_id | The flat, as in *flats* |
| valid_from, valid_to | First and last day the price was seen |
| price, price_per_m2 | Asking price in PLN, and per m² |

**radar**: the flats on offer that were listed since October 2025, with what they should cost.

| column | meaning |
| --- | --- |
| flat_id, developer, street, ... | As in *flats*, with coordinates borrowed from nearby flats \
where the file gives none |
| listed_on, listed_per_m2 | Day the flat was listed, and its asking price per m² then |
| price, asking_per_m2 | Asking price now in PLN, and per m² |
| xgboost_per_m2, llm_per_m2 | The valuations of the two models, made when the flat was listed |
| valuation | Their mix, 80% the LLM and 20% XGBoost: what the flat should cost per m² |
| gap | asking_per_m2 ÷ valuation − 1: −0.2 is 20% below the valuation |
| gap_in_site | The gap against the median gap of the flat's investment |
| reason | The LLM's one-sentence reason for its valuation |

**report.md** is the latest weekly report on the market.

## Good to know

- These are asking prices, not transaction prices.
- Until 11 December 2026 the history has one snapshot per week, from then on one per day.
- When a file lists a flat more than once (alone and with a parking space or storage room), \
the lowest price counts: the flat's own.
- Several developers renumbered their whole offer when the official template changed on \
11 November 2026. Old and new numbers with the same area and price are linked, so the history \
of those flats continues.
- Flats listed without a price are left out. Most are sold units that some developers keep in \
their files.

## Source and license

The data comes from [dane.gov.pl](https://dane.gov.pl), where developers publish it under CC0 1.0. \
This dataset is shared under CC BY 4.0: use it freely and credit "Flat Price Radar".

Code and methodology: {github}
"""


def dataset_card(flats: pd.DataFrame, layouts: int) -> str:
    return CARD.format(
        first_seen=flats["first_seen"].min().date().isoformat(),
        latest=flats["last_seen"].max().date().isoformat(),
        flats=len(flats),
        developers=flats["developer_id"].nunique(),
        on_offer=(flats["status"] == "on offer").sum(),
        layouts=layouts,
        github=config.GITHUB_URL,
    )


def main() -> None:
    config.setup_logging()
    flats = pd.read_parquet(config.FLATS_PATH)
    folder = config.FLATS_PATH.parent
    card = dataset_card(flats, layouts=len(load_mappings(config.MAPPINGS_PATH)))
    (folder / "README.md").write_text(card, encoding="utf-8")
    reports = sorted(config.REPORTS_DIR.glob("*.md"))
    if reports:
        shutil.copyfile(reports[-1], config.PUBLIC_REPORT_PATH)

    api = HfApi()
    api.create_repo(config.HF_DATASET_REPO, repo_type="dataset", private=False, exist_ok=True)
    latest = flats["last_seen"].max().date()
    api.upload_folder(
        folder_path=folder,
        repo_id=config.HF_DATASET_REPO,
        repo_type="dataset",
        commit_message=f"Prices up to {latest}",
    )
    print(f"Published https://huggingface.co/datasets/{config.HF_DATASET_REPO}")
