from datetime import date

import pandas as pd

from flat_price_radar.app import (
    Limits,
    find_flats,
    flat_summary,
    investments,
    past_turns,
    price_history,
    radar_rows,
)

FLATS = pd.DataFrame(
    {
        "flat_id": ["a1", "a2", "b1"],
        "developer": ["Olczyk Sp. z o.o.", "Olczyk Sp. z o.o.", "ATAL Spółka Akcyjna"],
        "investment": [None, None, "Sycowska Residence"],
        "street": ["Góralska", "Góralska", "Sycowska"],
        "unit_id": ["A/1", "A/2", "B1"],
        "property_type": "flat",
        "area": [40.0, 60.0, 50.0],
        "rooms": pd.array([2, None, 3], dtype="Int32"),
        "floor": pd.array([1, None, 0], dtype="Int32"),
        "status": ["gone", "on offer", "on offer"],
        "latitude": [51.10, 51.10, 51.20],
        "longitude": [17.00, 17.00, 17.10],
        "price": [600_000.0, 900_000.0, 600_000.0],
        "price_per_m2": [15_000.0, 15_000.0, 12_000.0],
        "first_price": [600_000.0, 950_000.0, 600_000.0],
        "price_changes": [0, 1, 0],
        "first_seen": pd.Timestamp("2026-10-04"),
        "last_seen": pd.Timestamp("2026-12-11"),
    }
)
RADAR = pd.DataFrame(
    {
        "flat_id": ["a2", "b1"],
        "developer": ["Olczyk Sp. z o.o.", "ATAL Spółka Akcyjna"],
        "investment": [None, "Sycowska Residence"],
        "street": ["Góralska", "Sycowska"],
        "unit_id": ["A/2", "B1"],
        "area": [60.0, 50.0],
        "asking_per_m2": [15_000.0, 12_000.0],
        "valuation": [20_000.0, 12_500.0],
        "gap": [-0.25, -0.04],
        "gap_in_site": [0.0, 0.0],
        "price": [900_000.0, 600_000.0],
        "reason": ["Dearer neighbours.", "Like its neighbours."],
    }
)


def test_the_radar_shows_flats_far_enough_below_their_valuation_the_cheapest_first():
    rows = radar_rows(RADAR, below=20, size="any size", text="")
    assert rows["flat"].tolist() == ["A/2"]
    assert (rows.iloc[0]["vs valuation %"], rows.iloc[0]["valuation zł/m²"]) == (-25, 20_000)
    assert radar_rows(RADAR, below=0, size="any size", text="")["flat"].tolist() == ["A/2", "B1"]
    assert radar_rows(RADAR, below=0, size="40 to 60 m²", text="")["flat"].tolist() == ["B1"]
    assert radar_rows(RADAR, below=0, size="any size", text="residence")["flat"].tolist() == ["B1"]


def test_investments_on_the_map_count_their_flats_on_offer():
    places = investments(FLATS, RADAR).set_index("name")
    assert places.loc["Olczyk, Góralska", "flats"] == 1
    assert places.loc["ATAL, Sycowska", "gap"] == -0.04


def test_the_map_leaves_out_houses():
    houses = FLATS.assign(property_type=["flat", "house", "flat"])
    assert investments(houses, RADAR)["name"].tolist() == ["ATAL, Sycowska"]


def test_found_flats_put_the_ones_on_offer_first():
    assert find_flats(FLATS, "góralska")["flat"].tolist() == ["A/2", "A/1"]
    assert find_flats(FLATS, "").empty


def test_the_price_history_steps_from_period_to_period():
    prices = pd.DataFrame(
        {
            "flat_id": "a2",
            "valid_from": pd.to_datetime(["2026-10-04", "2026-11-15"]),
            "valid_to": pd.to_datetime(["2026-11-08", "2026-12-11"]),
            "price": [950_000.0, 900_000.0],
        }
    )
    line = price_history(prices, "a2").data[0]
    assert list(line.y) == [950_000, 900_000, 900_000]
    assert line.line.shape == "hv"


def test_a_flat_summary_tells_its_valuation_when_the_radar_has_one():
    summary = flat_summary(FLATS, RADAR, "a2")
    assert summary.startswith("**Olczyk, Góralska, flat A/2**: 60 m²\n\n")
    assert "after 1 price changes; first seen at 950,000 zł" in summary
    assert "so it asks -25% against its valuation. The LLM: *Dearer neighbours.*" in summary
    assert "Valued" not in flat_summary(FLATS, RADAR, "a1")


def test_limits_cap_the_questions_of_a_visit_and_of_a_day():
    limits = Limits(per_visit=2, per_day=3)
    today = date(2026, 12, 14)
    assert limits.refusal("visit 1", today) is None
    assert limits.refusal("visit 1", today) is None
    assert "one visit" in limits.refusal("visit 1", today)
    assert limits.refusal("visit 2", today) is None
    assert "today" in limits.refusal("visit 3", today)
    assert limits.refusal("visit 3", date(2026, 12, 15)) is None


def test_past_turns_leave_out_the_queries_shown_in_the_chat():
    history = [
        {"role": "user", "content": "How many?"},
        {"role": "assistant", "content": "```sql\nSELECT 1\n```", "metadata": {"title": "Query"}},
        {"role": "assistant", "content": "One."},
    ]
    assert past_turns(history) == [
        {"role": "user", "content": "How many?"},
        {"role": "assistant", "content": "One."},
    ]
