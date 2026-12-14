# Flat Price Radar

[![CI](https://github.com/Skarbona/flat-price-radar/actions/workflows/ci.yml/badge.svg)](https://github.com/Skarbona/flat-price-radar/actions/workflows/ci.yml)
[![Daily](https://github.com/Skarbona/flat-price-radar/actions/workflows/daily.yml/badge.svg)](https://github.com/Skarbona/flat-price-radar/actions/workflows/daily.yml)

Asking prices of new flats in Wrocław, followed every day from the files developers must
publish on [dane.gov.pl](https://dane.gov.pl), valued by an LLM and XGBoost, and searched for
flats priced far below their valuation.

**[Open the app](https://huggingface.co/spaces/skarbona/flat-price-radar)** ·
[Dataset](https://huggingface.co/datasets/skarbona/flat-price-radar) ·
[Fine-tuned valuer](https://huggingface.co/skarbona/flat-price-radar-valuer) ·
[Its training prompts](https://huggingface.co/datasets/skarbona/flat-price-radar-prompts)

![The radar: flats on offer, the cheapest against their valuation first](docs/radar.png)

## What it does

Since 2025, developers in Poland must publish the asking price of every flat they sell, every
day, on dane.gov.pl, each in a format of its own. Flat Price Radar reads these files for Wrocław
every morning, and:

- **values every new flat** when it's listed: an LLM given the prices of similar flats nearby,
  mixed with XGBoost;
- **ranks the flats on offer** by how far their asking price is from that valuation, and from
  the rest of their building;
- **follows every flat** from file to file, so each has a history of its price;
- **answers questions** about the market, in English or Polish, with an agent that writes
  read-only SQL on the data and shows it;
- **pushes to a phone**, through [ntfy](https://ntfy.sh), the price cuts of 5% or more and the
  new flats listed 20% or more below their valuation, and every Monday a report on the week
  written by an LLM from numbers computed in code.

In December 2026 it follows 13,415 flats and houses of 132 developers, 7,959 flats on offer.
4,598 of them have a valuation, and 363 ask at least 20% less. One valuation in ten misses by
20% or more, though, so a flat far below its valuation is worth a look, not a sure bargain.

![The map: investments with flats on offer, coloured by their median asking price per m²](docs/map.jpg)

## How it works

```mermaid
flowchart LR
    portal["dane.gov.pl<br>thousands of files a day"] -->|collect| history["Rows in Wrocław"]
    history -->|normalize| offers["One schema:<br>an LLM maps each layout"]
    offers -->|build-flats| flats["Flats and<br>their prices"]
    flats -->|radar| radar["Valuations:<br>LLM + XGBoost"]
    radar -->|hunt, report| phone["Alerts and<br>weekly report"]
    radar -->|publish-dataset| dataset["Hugging Face<br>dataset"]
    dataset --> app["App on Modal,<br>in a Hugging Face Space"]
```

1. **Collect.** Every file published on the portal since the last run, and the rows in Wrocław
   among them: about a hundred files a day, and 200,000 distinct rows since July 2025, from 245
   datasets.
2. **Normalize.** Each developer's files have columns of their own. An LLM with structured
   outputs maps each layout of columns to one schema, once per layout (about 70 so far, for
   165,000 tokens), and plain code parses the values.
3. **Build the flats.** The rows of a flat are linked from file to file into one record, with the
   periods of its price. Flats renumbered when the official template changed keep their history.
4. **Value and rank.** Every flat listed since October 2025 is valued once, as of the month it
   was listed, from the flats listed before that month only. The radar compares that valuation
   with the asking price now.
5. **Hunt, report, publish.** The alerts and the report go to a phone, and the tables to the
   Hugging Face dataset, which the app and the agent read.

Each step is a command, `uv run <step>`, and GitHub Actions runs them every morning.

## Valuation

The test is every flat listed from July to December 2026, 2,954 of them, valued month by month
from the months before, the way the radar values a new flat. Every choice, from the features to
the mix, was made on the nine months before the test; the test only scored the result.

| Model | Median error | Within 10% | Bias |
| --- | ---: | ---: | ---: |
| Price per m² of the investment, or of the 5 nearest | 11.3% | 46% | −4.0% |
| XGBoost on six features | 10.4% | 49% | −5.0% |
| Llama 3.2 3B fine-tuned with QLoRA | 7.6% | 59% | −4.0% |
| LLM (gpt-6-luna) given similar flats nearby | 7.1% | 62% | +0.0% |
| **Mix of 80% LLM and 20% XGBoost: the radar's valuation** | **6.8%** | **62%** | −1.0% |

The error is how far a valuation is from the asking price per m², in percent either way, and the
bias the median difference with its sign: −4% means guesses 4% too low.

- **The LLM knows the city.** On flats in new investments, with no price from their own building
  yet, it misses by 9.4% against XGBoost's 13.0%: it knows which districts and streets cost more.
  In investments already known, it misses by 4.4% against 7.3%.
- **A date can mislead a model.** Given the day each flat was listed, XGBoost missed by 18.3% on
  the test and guessed 12.8% too high: its trees carried the last weeks' prices into the months
  after them. So XGBoost goes without it.
- **A small model gets close.** Llama 3.2 3B, fine-tuned with QLoRA on the 9,338 flats listed
  before April 2026, in 2 hours 16 minutes on a free Colab T4, misses by 7.6%.
- **It costs little.** All 3,764 LLM valuations so far cost $0.79, about $0.0002 each; a day's
  new flats cost about half a cent.

## The agent

Ask it in the app, or with `uv run ask "..."`. Its one tool is a SQL query, which it calls as
often as it needs (OpenAI function calling), on DuckDB tables of the flats, their prices and the
radar. Only single SELECT statements run, with access to files and the network turned off and
the settings locked. On 10 questions with known answers, `uv run evaluate-agent`, it scores 10 of
10, for $0.002. In the public app, a visit can ask 10 questions and everyone together 300 a day,
on an OpenAI key of its own with a spending limit.

## Automation

[`daily.yml`](.github/workflows/daily.yml) runs every morning at 06:00 UTC:

```text
pull-state → collect → normalize → build-flats → radar → hunt → report, on Mondays
→ publish-dataset → push-state → modal deploy
```

- **State.** What the pipeline can't rebuild, or only by paying for LLM calls again, lives in a
  private Hugging Face dataset: the rows read, the mappings of layouts, every LLM valuation, the
  alerts pushed and the reports, 24 MB. A fresh runner pulls it, and pushes it back even after a
  failed step, so no file read and no valuation paid for is lost.
- **The app** runs on [Modal](https://modal.com) only while someone uses it, and loads the
  dataset when it starts. Redeploying it every morning makes it start on the new data. The
  Hugging Face Space shows it in a frame.
- **CI**, [`ci.yml`](.github/workflows/ci.yml), runs ruff and the tests on every push.

GitHub Actions and Hugging Face cost nothing here, Modal's free credits cover the app, and the
OpenAI calls of the pipeline cost well under a dollar a month.

## Notebooks

The analysis behind every choice, in order:

| Notebook | What it answers |
| --- | --- |
| [01 · Exploring the catalog](notebooks/01_explore_catalog.ipynb) | Which datasets on the portal are developers' price lists? |
| [02 · Reading the price files](notebooks/02_explore_files.ipynb) | What's in the files: formats, encodings, columns? |
| [03 · Checking the normalised offers](notebooks/03_check_normalized_offers.ipynb) | How well did the LLM map each layout? |
| [04 · Flats and their price history](notebooks/04_flats_and_prices.ipynb) | What do one record per flat, and its prices, say? |
| [05 · Valuation baselines](notebooks/05_valuation_baselines.ipynb) | How to judge a valuation, and the simple guesses to beat |
| [06 · Gradient boosting](notebooks/06_gradient_boosting.ipynb) | XGBoost, its features, and the one that misleads it |
| [07 · Valuation with an LLM](notebooks/07_llm_valuation.ipynb) | An LLM given similar flats nearby, with structured outputs |
| [08 · The mix and the radar](notebooks/08_mix_and_radar.ipynb) | How to mix the two, and what the radar finds |
| [09 · Fine-tuning on Colab](notebooks/09_fine_tune_on_colab.ipynb) | QLoRA on Llama 3.2 3B, on a free GPU |
| [10 · The fine-tuned model](notebooks/10_fine_tuned_model.ipynb) | How close a 3B model comes |

## Run it yourself

Requires [uv](https://docs.astral.sh/uv/) and an OpenAI API key; a Hugging Face token to publish,
and an ntfy topic for the alerts, are optional.

```bash
uv sync
cp .env.example .env    # then fill in your keys
uv run check-env
uv run pytest
```

The data, from scratch:

```bash
uv run build-catalog      # the portal's datasets, and which are price lists
uv run download-latest    # the newest file of every price list, to find who sells in Wrocław
uv run backfill-history   # every price file of those developers since July 2025, about 17 minutes
uv run normalize          # map each layout of columns with the LLM, and parse the rows
uv run build-flats        # one record per flat, and the periods of its price
uv run radar              # value the flats, and rank them against their valuations
uv run app                # the app, on http://127.0.0.1:7860
```

After that, `uv run collect` adds the files published since, and `hunt`, `report` and `ask` work
on the data.

```text
src/flat_price_radar/   one module per step, each with its command
notebooks/              the analysis, 01 to 10
tests/                  pytest
deploy/modal_app.py     the app on Modal
space/                  the Hugging Face Space that shows it
.github/workflows/      the daily pipeline and CI
```

## Limits

- These are asking prices, not the prices flats sell for.
- Only flats listed since October 2025 have a valuation, made when they were listed.
- New investments are harder to value: the radar misses by 9.0% on them, against 4.6% in
  investments already known.
- Investments whose files give no coordinates are missing from the map.

## License

The code is under the [MIT license](LICENSE). The dataset is shared under CC BY 4.0, from data
published on dane.gov.pl under CC0 1.0. The fine-tuned model follows the Llama 3.2 license.
