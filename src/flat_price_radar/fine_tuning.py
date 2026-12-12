"""Prompts and prices to teach a small open model to value flats (step 6).

The model gets the same prompt as the LLM, after a question, and learns to answer with the
price per m². It learns from the flats listed before April 2026; the months from April to the
test check it, and the test months score it, like every other model.
"""

import numpy as np
import pandas as pd
from huggingface_hub import HfApi

from flat_price_radar import config
from flat_price_radar.llm_valuation import prompts
from flat_price_radar.valuation import TEST_FROM, VALIDATION_FROM, listings, walk_forward

QUESTION = "What is the asking price per m² of this new flat in Wrocław, in zł?"
ANSWER = "Price per m² in zł: "
# The model learns from the flats listed before this day.
LEARN_UNTIL = pd.Timestamp("2026-04-01")
FOLDS = 10
# The share of the first months' flats described as if their investment were new.
NEW_SITE_SHARE = 0.5
COLUMNS = ["flat_id", "listed_on", "known_site", "price_per_m2", "prompt", "completion"]

CARD = """\
---
license: cc-by-4.0
language:
- en
- pl
pretty_name: Flat Price Radar – valuation prompts
tags:
- real-estate
- wroclaw
- fine-tuning
configs:
- config_name: default
  data_files:
  - split: train
    path: train.parquet
  - split: validation
    path: validation.parquet
  - split: test
    path: test.parquet
---

# Flat Price Radar: valuation prompts

Prompts and prices to fine-tune a small model to value new flats in Wrocław, built from \
[{dataset}](https://huggingface.co/datasets/{dataset}). Each prompt describes a flat, the most \
similar flats of its investment and the nearest other investments, with the asking prices of \
flats listed before it. The completion is the flat's asking price per m² when it was listed, \
rounded to 100 zł.

| split | flats | listed |
| --- | --- | --- |
| train | {train:,} | before {learn_until:%d %B %Y} |
| validation | {validation:,} | from {learn_until:%d %B %Y} to {test_from:%d %B %Y} |
| test | {test:,} | from {test_from:%d %B %Y} |

The first months of the data, to the end of September 2025, start with every flat then on offer, \
so they have few earlier flats to be described by. Their prompts are built in ten folds instead: \
the flats of each fold are described by the flats of the other nine, so no flat sees its own \
price. Half of them, picked at random, are described as if their investment were new, with folds \
of whole investments, since most test flats are on new investments.

Code and evaluation: {github}
"""


def as_prompt(prompt: str) -> str:
    return f"{QUESTION}\n\n{prompt}\n\n{ANSWER}"


def as_completion(price_per_m2: float) -> str:
    """The price rounded to 100 zł: '15300', which Llama's tokenizer splits into '153' and '00'."""
    return f"{round(price_per_m2, -2):.0f}"


def first_months(
    flats: pd.DataFrame, folds: int = FOLDS, new_share: float = NEW_SITE_SHARE, seed: int = 0
) -> pd.DataFrame:
    """The flats, each described by the others, in folds, so that none sees its own price.

    Our data starts in July 2025 with every flat then on offer, so the first months have few
    earlier flats to describe them with. The flats of each fold are described by the flats of
    all the other folds instead. A share of the flats, picked at random, is described with
    folds of whole sites, as if their investment were new: most test flats are on new sites,
    and the model has to learn those too.
    """
    rng = np.random.default_rng(seed)
    by_flat = rng.permutation(len(flats)) % folds
    sites = flats["site"].unique()
    site_fold = pd.Series(rng.permutation(len(sites)) % folds, index=sites)
    by_site = flats["site"].map(site_fold).to_numpy()
    with_site, as_new = _described(flats, by_flat, folds), _described(flats, by_site, folds)
    new = rng.random(len(flats)) < new_share
    return flats.assign(
        prompt=np.where(new, as_new["prompt"], with_site["prompt"]),
        known_site=np.where(new, as_new["known_site"], with_site["known_site"]),
    )


def _described(flats: pd.DataFrame, fold: np.ndarray, folds: int) -> pd.DataFrame:
    """Each flat's prompt, from the flats outside its fold, and whether its site is among them."""
    described = pd.DataFrame({"prompt": "", "known_site": False}, index=flats.index)
    for number in range(folds):
        held_out = fold == number
        if held_out.any():
            known = flats[~held_out]
            described.loc[held_out, "prompt"] = prompts(known, flats[held_out])
            described.loc[held_out, "known_site"] = flats.loc[held_out, "site"].isin(known["site"])
    return described


def month_by_month(
    data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp | None = None
) -> pd.DataFrame:
    """The flats listed from start to end, each described by the flats listed before its
    month, as walk_forward has the models guess them."""
    described = []

    def describe(train: pd.DataFrame, flats: pd.DataFrame) -> np.ndarray:
        described.extend(prompts(train, flats))
        return np.zeros(len(flats))

    return walk_forward(data, describe, start, end).assign(prompt=described)


def examples(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The train, validation and test examples: prompt, completion, and what scoring needs."""
    splits = {
        "train": pd.concat(
            [
                first_months(data[data["listed_on"] < VALIDATION_FROM]),
                month_by_month(data, VALIDATION_FROM, LEARN_UNTIL),
            ]
        ),
        "validation": month_by_month(data, LEARN_UNTIL, TEST_FROM),
        "test": month_by_month(data, TEST_FROM),
    }
    for name, flats in splits.items():
        flats = flats.assign(
            prompt=flats["prompt"].map(as_prompt),
            completion=flats["price_per_m2"].map(as_completion),
        )
        splits[name] = flats[COLUMNS].reset_index(drop=True)
    return splits


def main() -> None:
    config.setup_logging()
    splits = examples(listings(pd.read_parquet(config.FLATS_PATH)))
    config.FINE_TUNING_DIR.mkdir(parents=True, exist_ok=True)
    for name, flats in splits.items():
        flats.to_parquet(config.FINE_TUNING_DIR / f"{name}.parquet")
        longest = flats["prompt"].str.len().max()
        print(f"{name}: {len(flats):,} flats, the longest prompt {longest:,} characters")
    card = CARD.format(
        dataset=config.HF_DATASET_REPO,
        learn_until=LEARN_UNTIL,
        test_from=TEST_FROM,
        github=config.GITHUB_URL,
        **{name: len(flats) for name, flats in splits.items()},
    )
    (config.FINE_TUNING_DIR / "README.md").write_text(card, encoding="utf-8")

    latest = splits["test"]["listed_on"].max()
    api = HfApi()
    api.create_repo(config.HF_PROMPTS_REPO, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=config.FINE_TUNING_DIR,
        repo_id=config.HF_PROMPTS_REPO,
        repo_type="dataset",
        commit_message=f"Prompts of flats listed up to {latest:%d %B %Y}",
    )
    print(f"Published https://huggingface.co/datasets/{config.HF_PROMPTS_REPO}")
