import pandas as pd
import pytest

from flat_price_radar.hunter import (
    SHOWN,
    alerts,
    load_memory,
    message,
    price_cuts,
    save_memory,
)

DAY = pd.Timestamp("2026-12-11")


def flat(flat_id, status="on offer", **values) -> dict:
    return {
        "flat_id": flat_id,
        "status": status,
        "developer": "Developer Sp. z o.o.",
        "street": "Góralska",
        "unit_id": flat_id.upper(),
        "area": 50.0,
    } | values


def period(flat_id, start, price) -> dict:
    return {"flat_id": flat_id, "valid_from": pd.Timestamp(start), "price": price}


FLATS = pd.DataFrame([flat("a"), flat("b"), flat("c"), flat("d", status="gone")])
PRICES = pd.DataFrame(
    [
        # a: cut by 10% on 10 December, then raised again
        period("a", "2026-11-01", 500_000.0),
        period("a", "2026-12-10", 450_000.0),
        period("a", "2026-12-11", 460_000.0),
        # b: cut by 3%, too little to be news
        period("b", "2026-11-01", 500_000.0),
        period("b", "2026-12-10", 485_000.0),
        # c: cut by 20% in October, before the hunter looks
        period("c", "2025-10-01", 500_000.0),
        period("c", "2025-10-08", 400_000.0),
        # d: cut by 30%, but gone
        period("d", "2026-11-01", 500_000.0),
        period("d", "2026-12-10", 350_000.0),
    ]
)
RADAR = pd.DataFrame(
    {
        "flat_id": ["e", "f"],
        "developer": "Jagodno Estates Sp. z o.o.",
        "street": "Trzemeska",
        "unit_id": ["140096", "140097"],
        "area": 45.0,
        "asking_per_m2": [14_600.0, 20_000.0],
        "valuation": [22_600.0, 21_000.0],
        "gap": [14_600 / 22_600 - 1, 20_000 / 21_000 - 1],
        "listed_on": pd.Timestamp("2026-12-06"),
    }
)


def test_price_cuts_are_the_periods_that_start_lower_for_flats_on_offer():
    cuts = price_cuts(FLATS, PRICES)
    assert sorted(cuts["flat_id"]) == ["a", "b", "c"]
    assert cuts.set_index("flat_id").loc["a", "cut"] == pytest.approx(0.1)


def test_alerts_are_the_big_new_cuts_and_flats_far_below_their_valuation():
    found = alerts(FLATS, PRICES, RADAR, pushed=set(), since=DAY - pd.Timedelta(days=7))
    assert found["key"].tolist() == ["e", "a@2026-12-10"]
    assert found["kind"].tolist() == ["below valuation", "cut"]
    # Nothing is pushed twice.
    again = alerts(FLATS, PRICES, RADAR, pushed=set(found["key"]), since=DAY)
    assert again.empty


def test_message_shows_the_biggest_few_and_counts_the_rest():
    found = alerts(FLATS, PRICES, RADAR, pushed=set(), since=DAY - pd.Timedelta(days=7))
    title, text = message(found)
    assert title == "1 price cut, 1 flat far below the valuation"
    assert text.splitlines() == [
        "35% below its valuation: Trzemeska (Jagodno Estates), flat 140096, 45 m², "
        "14,600 zł per m², valued at 22,600",
        "Price cut 10%: Góralska (Developer), flat A, 50 m², now 450,000 zł, 9,000 zł per m²",
    ]


def test_alerts_of_one_investment_share_a_line_and_only_the_biggest_places_are_shown():
    found = alerts(FLATS, PRICES, RADAR, pushed=set(), since=DAY - pd.Timedelta(days=7))
    same_places = message(pd.concat([found] * 3, ignore_index=True))[1].splitlines()
    assert [line.endswith(" (and 2 more there)") for line in same_places] == [True, True]
    places = pd.concat([found.iloc[[1]].assign(street=f"Street {n}") for n in range(7)])
    lines = message(places)[1].splitlines()
    assert len(lines) == SHOWN + 1 and lines[-1] == "... and 2 more places"


def test_memory_starts_empty_and_survives_a_save(tmp_path):
    path = tmp_path / "memory.json"
    assert load_memory(path) == {"last_run": None, "pushed": []}
    save_memory({"last_run": "2026-12-11", "pushed": ["a@2026-12-10"]}, path)
    assert load_memory(path) == {"last_run": "2026-12-11", "pushed": ["a@2026-12-10"]}
