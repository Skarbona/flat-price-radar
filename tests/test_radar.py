import numpy as np
import pandas as pd
import pytest

from flat_price_radar.radar import PUBLISHED_COLUMNS, mix, published, radar, valuations


def test_mix_is_a_weighted_geometric_mean():
    assert mix(100.0, 400.0, llm_weight=0.5) == pytest.approx(200)
    assert mix(100.0, 400.0, llm_weight=0) == pytest.approx(100)
    assert mix(100.0, 400.0, llm_weight=1) == pytest.approx(400)


def test_valuations_mix_the_guesses_made_in_each_month():
    data = pd.DataFrame(
        {
            "flat_id": ["sep", "oct", "nov"],
            "site": "1/a",
            "listed_on": pd.to_datetime(["2025-09-10", "2025-10-10", "2025-11-10"]),
            "price_per_m2": 10_000.0,
        }
    )
    seen = []

    def xgboost(train, test):
        seen.append(len(train))
        return np.full(len(test), 10_000.0)

    def llm(train, test):
        return np.full(len(test), 20_000.0)

    valued = valuations(data, llm, xgboost, start=pd.Timestamp("2025-10-01"))
    # October's flat learns from September's, November's from both before it.
    assert valued["flat_id"].tolist() == ["oct", "nov"] and seen == [1, 2]
    assert valued["valuation"].tolist() == pytest.approx([10_000 * 2**0.8] * 2)


def test_radar_compares_the_asking_price_now_with_the_valuation():
    valued = pd.DataFrame(
        {
            "flat_id": ["a1", "a2", "a3", "b1"],
            "site": ["1/a", "1/a", "1/a", "2/b"],
            "area": 50.0,
            "valuation": 10_000.0,
        }
    )
    flats = pd.DataFrame(
        {
            "flat_id": ["a1", "a2", "a3", "b1"],
            "status": ["on offer", "on offer", "on offer", "gone"],
            "unit_id": ["1", "2", "3", "1"],
            # a2 was cut from 500,000 to 400,000 after it was listed.
            "price": [500_000.0, 400_000.0, 550_000.0, 500_000.0],
            "first_price": [500_000.0, 500_000.0, 550_000.0, 500_000.0],
            "price_changes": [0, 1, 0, 0],
        }
    )
    table = radar(flats, valued)
    assert table["flat_id"].tolist() == ["a2", "a1", "a3"]
    assert table["gap"].tolist() == pytest.approx([-0.2, 0.0, 0.1])
    # Site a asks the valuation at the median, so each flat's gap is also its gap in the site.
    assert table["gap_in_site"].tolist() == pytest.approx([-0.2, 0.0, 0.1])


def test_the_published_radar_keeps_its_public_columns_under_clear_names():
    table = pd.DataFrame({column: [1.0] for column in [*PUBLISHED_COLUMNS, "site", "known_site"]})
    public = published(table)
    assert list(public.columns) == list(PUBLISHED_COLUMNS.values())
    assert {"listed_per_m2", "xgboost_per_m2", "llm_per_m2"} <= set(public.columns)
