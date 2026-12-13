import pandas as pd

from flat_price_radar.fine_tuning import (
    ANSWER,
    QUESTION,
    as_completion,
    as_prompt,
    card,
    examples,
    first_months,
    month_by_month,
)


def flat(flat_id, listed_on, price_per_m2, site="1/a") -> dict:
    return {
        "flat_id": flat_id,
        "developer": "Developer Sp. z o.o.",
        "investment": None,
        "site": site,
        "street": "Street 1",
        "postal_code": "50-001",
        "latitude": 51.1,
        "longitude": 17.0,
        "area": 50.0,
        "rooms": pd.NA,
        "floor": pd.NA,
        "listed_on": pd.Timestamp(listed_on),
        "price_per_m2": price_per_m2,
    }


def test_prompt_asks_and_completion_answers_to_100_zl():
    assert as_prompt("The flat") == f"{QUESTION}\n\nThe flat\n\n{ANSWER}"
    assert as_completion(15_276.4) == "15300"
    assert as_completion(15_249.0) == "15200"


def first_flats() -> pd.DataFrame:
    """Four flats on site a, and one on site b nearby."""
    on_a = [flat(f"a{n}", "2025-09-14", 10_000.0 + 1_111 * n) for n in range(4)]
    return pd.DataFrame([*on_a, flat("b0", "2025-09-14", 20_000.0, site="2/b")])


def test_no_flat_of_the_first_months_sees_its_own_price():
    flats = first_flats()
    # Five folds for five flats: each flat is described by the four others.
    described = first_months(flats, folds=5, new_share=0).set_index("flat_id")
    for flat_id in ["a0", "a1", "a2", "a3"]:
        prompt = described.loc[flat_id, "prompt"]
        others = flats.loc[flats["flat_id"] != flat_id, "price_per_m2"]
        assert f"{flats.set_index('flat_id').loc[flat_id, 'price_per_m2']:,.0f} zł" not in prompt
        assert all(f"{price:,.0f} zł" in prompt for price in others)
    assert described.loc[["a0", "a1", "a2", "a3"], "known_site"].all()


def test_flats_of_the_first_months_can_be_described_as_if_their_site_were_new():
    flats = first_flats()
    described = first_months(flats, folds=5, new_share=1).set_index("flat_id")
    prompt = described.loc["a0", "prompt"]
    assert "The same investment" not in prompt and "20,000 zł" in prompt
    assert not described["known_site"].any()


def test_month_by_month_describes_flats_by_the_ones_listed_before_their_month():
    flats = pd.DataFrame([flat("oct", "2025-10-05", 11_111.0), flat("nov", "2025-11-05", 12_222.0)])
    described = month_by_month(flats, pd.Timestamp("2025-11-01")).set_index("flat_id")
    assert list(described.index) == ["nov"]
    assert "11,111 zł" in described.loc["nov", "prompt"]


def test_examples_split_by_the_listing_day():
    days = ["2025-08-10", "2025-09-14", "2025-12-01", "2026-04-10", "2026-08-01"]
    flats = pd.DataFrame([flat(f"f{n}", day, 10_000.0 + 1_000 * n) for n, day in enumerate(days)])
    splits = examples(flats)
    assert splits["train"]["flat_id"].tolist() == ["f0", "f1", "f2"]
    assert splits["validation"]["flat_id"].tolist() == ["f3"]
    assert splits["test"]["flat_id"].tolist() == ["f4"]
    assert splits["test"].loc[0, "prompt"].endswith(ANSWER)
    assert splits["test"].loc[0, "completion"] == "14000"


def test_card_puts_the_scores_of_every_valuation_in_one_table():
    guessed = pd.DataFrame(
        {
            "split": ["validation", "validation", "test", "test"],
            "known_site": [True, False, True, False],
            "price_per_m2": 10_000.0,
            "xgboost": [11_000.0, 9_000.0, 10_500.0, 8_000.0],
            "llm": 10_000.0,
            "mix": 10_000.0,
            "fine_tuned": [10_000.0, 10_000.0, 9_600.0, 9_600.0],
        }
    )
    text = card(guessed, train_size=9_338)
    assert text.startswith("---\nbase_model: meta-llama/Llama-3.2-3B\n")
    assert "| valuation | April to June 2026 | from July 2026 (test) |" in text
    assert "| XGBoost | 10.0% | 12.5% | 20.0% | -7.5% |" in text
    assert "| This adapter | 0.0% | 4.0% | 4.0% | -4.0% |" in text
    assert "its guesses run 4% too low" in text
    assert "9,338 flats listed before April 2026" in text
