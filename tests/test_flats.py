import pandas as pd

from flat_price_radar.flats import build, unit_key

UUID = "7edacd80-50a7-44d5-b490-0c85a97711d0"


def row(dataset_id, unit_id, price, first_seen, last_seen, property_type="flat") -> dict:
    return {
        "dataset_id": dataset_id,
        "unit_id": unit_id,
        "price": price,
        "price_per_m2": price / 50,
        "first_seen": first_seen,
        "last_seen": last_seen,
        "property_type": property_type,
        **dict.fromkeys(["investment", "street", "building_number", "postal_code"]),
        **dict.fromkeys(["latitude", "longitude", "area", "rooms", "floor"], float("nan")),
    }


def test_unit_key_ignores_case_spaces_and_an_appended_uuid():
    assert unit_key(f"A.1.10_{UUID}") == "a.1.10"
    assert unit_key(" B 7 ") == "b7"


def test_build_follows_each_flat_across_files_and_datasets():
    offers = pd.DataFrame(
        [
            row(10, "A1", 500_000, "2026-12-01", "2026-12-08"),
            row(10, "A1", 480_000, "2026-12-15", "2026-12-15"),
            # The same flat in another dataset of the developer, with a UUID appended.
            row(11, f"A1_{UUID}", 500_000, "2026-12-01", "2026-12-01"),
            row(10, "A2", 300_000, "2026-12-01", "2026-12-01"),
            # One file lists A3 twice: alone and with a parking space.
            row(10, "A3", 600_000, "2026-12-15", "2026-12-15"),
            row(10, "A3", 650_000, "2026-12-15", "2026-12-15"),
            row(10, "P1", 50_000, "2026-12-01", "2026-12-15", property_type="parking"),
            row(20, "B1", 400_000, "2026-11-01", "2026-11-01"),
        ]
    )
    files = pd.DataFrame(
        {
            "dataset_id": [10, 10, 10, 11, 11, 20],
            "data_date": [
                "2026-12-01",
                "2026-12-08",
                "2026-12-15",
                "2026-12-01",
                "2026-12-15",
                "2026-11-01",
            ],
            "problem": [None] * 6,
        }
    )
    catalog = pd.DataFrame(
        {"dataset_id": [10, 11, 20], "institution_id": [1, 1, 2], "institution": ["A", "A", "B"]}
    )

    flats, prices = build(offers, files, catalog)

    by_unit = flats.set_index("unit_id")
    assert sorted(by_unit.index) == ["A1", "A2", "A3", "B1"]
    assert by_unit.loc["A1", ["first_price", "price", "price_changes"]].tolist() == [
        500_000,
        480_000,
        1,
    ]
    assert by_unit.loc["A3", "price"] == 600_000
    assert by_unit["status"].to_dict() == {
        "A1": "on offer",
        "A2": "gone",
        "A3": "on offer",
        "B1": "not updated",
    }
    assert by_unit.loc["A2", "gone_on"] == pd.Timestamp("2026-12-08")
    history = prices[prices["flat_id"] == by_unit.loc["A1", "flat_id"]]
    assert history[["valid_from", "valid_to", "price"]].values.tolist() == [
        [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-08"), 500_000],
        [pd.Timestamp("2026-12-15"), pd.Timestamp("2026-12-15"), 480_000],
    ]
