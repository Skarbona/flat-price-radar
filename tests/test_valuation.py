import pandas as pd
import pytest

from flat_price_radar.valuation import evaluate, listings, postal_code, split, street_key


def flat(flat_id, street, postal="50-001", area=50.0, developer_id=1, **values) -> dict:
    return {
        "flat_id": flat_id,
        "developer_id": developer_id,
        "developer": f"Developer {developer_id}",
        "property_type": "flat",
        "street": street,
        "postal_code": postal,
        "latitude": float("nan"),
        "longitude": float("nan"),
        "area": area,
        "rooms": None,
        "floor": None,
        "first_price": 500_000.0,
        "first_seen": pd.Timestamp("2026-01-01"),
    } | values


@pytest.mark.parametrize(
    ("street", "key"),
    [
        ("ul. Władysława Reymonta 18 ,20, 22, 24", "wladyslawa reymonta"),
        ("Al. Kasztanowa 5", "kasztanowa"),
        ("gen. Władysława Sikorskiego 12/3", "gen. wladyslawa sikorskiego"),
        ("Góralska", "goralska"),
        (None, None),
    ],
)
def test_street_key_keeps_only_the_name_of_the_street(street, key):
    assert street_key(street) == key


def test_postal_code_takes_the_first_code_of_the_field():
    assert postal_code("54-127 / 54-115") == "54-127"
    assert postal_code("50304") == "50-304"
    assert postal_code("brak") is None


def test_listings_price_flats_when_listed_and_borrow_missing_coordinates():
    flats = pd.DataFrame(
        [
            flat("a", "ul. Długa 1", latitude=51.1, longitude=17.0),
            flat("b", "Długa 3"),  # the same site as a
            flat("c", "Długa 5", developer_id=2),  # the same street as a
            flat("d", "Krótka 2"),  # the same postal code as a
            flat("e", "Inna 1", postal="53-000"),  # nothing to borrow from
            flat("f", "Długa 1", area=43_150.0),  # a mistake in the file
            flat("g", "Długa 1", property_type="house"),
        ]
    )
    data = listings(flats).set_index("flat_id")
    assert list(data.index) == ["a", "b", "c", "d", "e"]
    assert data.loc["a", "price_per_m2"] == 10_000
    assert data.loc["a", "site"] == data.loc["b", "site"] == "1/dluga"
    assert data.loc[["b", "c", "d"], "latitude"].tolist() == [51.1] * 3
    assert pd.isna(data.loc["e", "latitude"])


def test_split_tells_test_flats_on_known_sites_from_new_ones():
    data = pd.DataFrame(
        {
            "site": ["1/a", "1/a", "1/b"],
            "listed_on": pd.to_datetime(["2026-01-01", "2026-08-01", "2026-08-01"]),
        }
    )
    train, test = split(data, test_from=pd.Timestamp("2026-07-01"))
    assert len(train) == 1
    assert test["known_site"].tolist() == [True, False]


def test_evaluate_scores_known_and_new_sites_apart():
    test = pd.DataFrame(
        {"price_per_m2": [10_000.0, 10_000.0, 20_000.0], "known_site": [True, True, False]}
    )
    scores = evaluate(test, [10_400, 11_000, 16_000])
    assert scores.loc["all", "count"] == 3
    assert scores.loc["known site", "median error"] == pytest.approx(0.07)
    assert scores.loc["known site", "within 5%"] == 0.5
    assert scores.loc["new site", "within 10%"] == 0
    assert scores.loc["new site", "bias"] == pytest.approx(-0.2)
