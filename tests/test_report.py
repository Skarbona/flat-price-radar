import json
from types import SimpleNamespace

import pandas as pd

from flat_price_radar.report import week_numbers, write

END = pd.Timestamp("2026-12-11")


def flat(flat_id, first_seen, status="on offer", gone_on=None) -> dict:
    return {
        "flat_id": flat_id,
        "property_type": "flat",
        "status": status,
        "developer": "Developer Sp. z o.o.",
        "street": "Góralska",
        "first_seen": pd.Timestamp(first_seen),
        "gone_on": pd.Timestamp(gone_on) if gone_on else pd.NaT,
        "first_price": 500_000.0,
        "area": 50.0,
    }


def period(flat_id, start, end, price) -> dict:
    return {
        "flat_id": flat_id,
        "valid_from": pd.Timestamp(start),
        "valid_to": pd.Timestamp(end),
        "price": price,
        "price_per_m2": price / 50,
    }


def test_week_numbers_count_what_happened_in_the_seven_days_to_the_end():
    flats = pd.DataFrame(
        [
            flat("old", "2026-10-01"),
            flat("new", "2026-12-08"),
            flat("sold", "2026-10-01", status="gone", gone_on="2026-12-07"),
        ]
    )
    prices = pd.DataFrame(
        [
            # old: 600,000 zł until 9 December, then cut by 10%
            period("old", "2026-10-01", "2026-12-08", 600_000.0),
            period("old", "2026-12-09", "2026-12-11", 540_000.0),
            period("new", "2026-12-08", "2026-12-11", 500_000.0),
            period("sold", "2026-10-01", "2026-12-06", 400_000.0),
        ]
    )
    radar = pd.DataFrame({"gap": [-0.3, -0.1]})
    numbers = week_numbers(flats, prices, radar, END)
    assert numbers["week"] == "05 December to 11 December 2026"
    assert numbers["new flats and houses listed"] == 1
    assert numbers["investments with the most new listings"] == [
        {"developer": "Developer", "street": "Góralska", "flats": 1, "median_price_per_m2": 10_000}
    ]
    assert numbers["flats and houses that left the offer, sold or withdrawn"] == 1
    assert (numbers["price changes"], numbers["price cuts"]) == (1, 1)
    assert numbers["median price cut"] == "10.0%"
    # Four weeks before, old and sold were on offer at 12,000 and 8,000 zł per m²; now old and
    # new, at 10,800 and 10,000.
    assert numbers["median asking price per m² of the flats on offer"] == {
        "now": 10_400,
        "four weeks before": 10_000,
        "change": "+4.0%",
    }
    assert numbers["flats on offer over 20% below the radar's valuation"] == 1


def test_the_llm_writes_the_report_from_the_numbers_alone():
    requests = []

    def create(**request):
        requests.append(request)
        message = SimpleNamespace(content="# The week")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert write({"price cuts": 3}, client) == "# The week"
    assert json.loads(requests[0]["messages"][1]["content"]) == {"price cuts": 3}
