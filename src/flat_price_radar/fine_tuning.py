"""Prompts and prices to teach a small open model to value flats (step 6).

The model gets the same prompt as the LLM, after a question, and learns to answer with the
price per m². It learns from the flats listed before April 2026; the months from April to the
test check it, and the test months score it, like every other model.
"""

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from flat_price_radar import boosting, config
from flat_price_radar.llm_valuation import prompts
from flat_price_radar.radar import mix
from flat_price_radar.valuation import (
    TEST_FROM,
    VALIDATION_FROM,
    evaluate,
    listings,
    walk_forward,
)

QUESTION = "What is the asking price per m² of this new flat in Wrocław, in zł?"
ANSWER = "Price per m² in zł: "
# The model learns from the flats listed before this day.
LEARN_UNTIL = pd.Timestamp("2026-04-01")
FOLDS = 10
# The share of the first months' flats described as if their investment were new.
NEW_SITE_SHARE = 0.5
COLUMNS = ["flat_id", "listed_on", "known_site", "price_per_m2", "prompt", "completion"]
# The valuations compared with the fine-tuned model, by their column in compared().
MODELS = {
    "xgboost": "XGBoost",
    "llm": "LLM with retrieval (gpt-6-luna)",
    "mix": "Mix of the two, the radar's valuation",
    "fine_tuned": "This adapter",
}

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

MODEL_CARD = """\
---
base_model: meta-llama/Llama-3.2-3B
library_name: peft
license: llama3.2
datasets:
- {prompts}
language:
- en
- pl
tags:
- real-estate
- wroclaw
- lora
- qlora
pipeline_tag: text-generation
---

# Flat Price Radar valuer

A LoRA adapter for [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B) that values new \
flats in Wrocław. It reads a description of a flat, the most similar flats of its investment and \
the nearest other investments, with the asking prices of flats listed before it, and answers with \
the flat's asking price per m² in zł. It's part of [Flat Price Radar]({github}), which follows the \
asking prices that developers publish on dane.gov.pl.

## Results

The median error of the asking price per m², on flats listed after the ones the adapter learned \
from, next to the project's other valuations of the same flats:

| valuation | {validation} | {test} | test, new investments | test, bias |
| --- | --- | --- | --- | --- |
{rows}

XGBoost learns from the same flats, again every month. The LLM gets the same prompts, and the mix \
is the radar's valuation: a weighted geometric mean, 80% the LLM and 20% XGBoost. The adapter \
comes close to the LLM at no cost per valuation, but it needs a GPU to run. It learned the prices \
up to {last_month:%B %Y}, and on the test months its guesses run {bias}: new flats have been \
listed dearer since.

## Training

QLoRA on Google Colab, with a T4 GPU, in 2 hours 16 minutes: the base model in 4 bits, and \
adapters of rank 32 (alpha 64, dropout 0.1) on the attention layers, trained for one epoch on the \
{train:,} flats listed before {learn_until:%B %Y} in \
[{prompts}](https://huggingface.co/datasets/{prompts}). The learning rate is 1e-4 with a cosine \
schedule, and the loss counts only the price. The notebook: \
[09_fine_tune_on_colab.ipynb]({github}/blob/main/notebooks/09_fine_tune_on_colab.ipynb).

## Use

The base model is gated: accept its license on Hugging Face first.

```python
import torch
from datasets import load_dataset
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained(
    "{valuer}", dtype=torch.bfloat16, device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("{valuer}")
flat = load_dataset("{prompts}", split="test")[0]
inputs = tokenizer(flat["prompt"], return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=4, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

## Limits

- It values the asking prices of new flats in Wrocław, from developers' price lists, not the \
prices flats sell for.
- The prompt has to be built the way the project builds it: by `prompts` in \
`flat_price_radar.llm_valuation`, and `as_prompt` in `flat_price_radar.fine_tuning`.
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


def compared(data: pd.DataFrame) -> pd.DataFrame:
    """The flats of the fine-tuned model's validation and test months, valued by every model.

    XGBoost learns again every month. The LLM's guesses come from `uv run llm-valuations`, and
    the fine-tuned model's from the Colab notebook, which left them next to the adapter.
    """
    predictions = pd.read_parquet(hf_hub_download(config.HF_VALUER_REPO, "predictions.parquet"))
    fine_tuned = predictions[["flat_id", "guess"]].rename(columns={"guess": "fine_tuned"})
    llm = pd.read_parquet(config.LLM_VALUATIONS_PATH)[["flat_id", "guess"]]
    guessed = (
        walk_forward(data, boosting.guess, LEARN_UNTIL)
        .rename(columns={"guess": "xgboost"})
        .merge(llm.rename(columns={"guess": "llm"}), on="flat_id")
        .merge(fine_tuned, on="flat_id")
    )
    guessed["mix"] = mix(guessed["xgboost"], guessed["llm"])
    guessed["split"] = np.where(guessed["listed_on"] < TEST_FROM, "validation", "test")
    return guessed


def card(guessed: pd.DataFrame, train_size: int) -> str:
    """The adapter's model card, with its scores next to the other valuations'."""
    scores = {
        split: {model: evaluate(flats, flats[model]) for model in MODELS}
        for split, flats in guessed.groupby("split")
    }
    rows = []
    for model, name in MODELS.items():
        validation, test = scores["validation"][model], scores["test"][model]
        rows.append(
            f"| {name} | {validation.loc['all', 'median error']:.1%} "
            f"| {test.loc['all', 'median error']:.1%} "
            f"| {test.loc['new site', 'median error']:.1%} | {test.loc['all', 'bias']:+.1%} |"
        )
    bias = scores["test"]["fine_tuned"].loc["all", "bias"]
    last_day = TEST_FROM - pd.Timedelta(days=1)
    return MODEL_CARD.format(
        prompts=config.HF_PROMPTS_REPO,
        valuer=config.HF_VALUER_REPO,
        github=config.GITHUB_URL,
        validation=f"{LEARN_UNTIL:%B} to {last_day:%B %Y}",
        test=f"from {TEST_FROM:%B %Y} (test)",
        rows="\n".join(rows),
        last_month=LEARN_UNTIL - pd.Timedelta(days=1),
        bias=f"{abs(bias):.0%} too low" if bias < 0 else f"{bias:.0%} too high",
        train=train_size,
        learn_until=LEARN_UNTIL,
    )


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


def publish_card() -> None:
    config.setup_logging()
    data = listings(pd.read_parquet(config.FLATS_PATH))
    text = card(compared(data), train_size=int((data["listed_on"] < LEARN_UNTIL).sum()))
    HfApi().upload_file(
        path_or_fileobj=text.encode(),
        path_in_repo="README.md",
        repo_id=config.HF_VALUER_REPO,
        commit_message="Describe the adapter and its scores",
    )
    results = text.split("## Results")[1].split("## Training")[0]
    print(f"Results{results}Published https://huggingface.co/{config.HF_VALUER_REPO}")
