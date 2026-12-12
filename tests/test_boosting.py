import numpy as np
import pandas as pd
import pytest

from flat_price_radar.boosting import FEATURES, contributions, features, fit, guess


def flats(count: int, seed: int) -> pd.DataFrame:
    """Flats on 20 sites, where every extra m² takes 60 zł off the price per m²."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(30, 100, count)
    sites = rng.integers(0, 20, count)
    return pd.DataFrame(
        {
            "site": [f"{site % 4}/street {site}" for site in sites],
            "developer_id": sites % 4,
            "postal_code": "50-001",
            "latitude": 51.05 + sites * 0.005,
            "longitude": 17.0 + sites * 0.003,
            "area": area,
            "rooms": pd.array([None] * count, dtype="Int32"),
            "floor": pd.array(rng.integers(0, 10, count), dtype="Int32"),
            "listed_on": pd.Timestamp("2026-01-01"),
            "price_per_m2": 20_000 - 60 * area + rng.normal(0, 100, count),
        }
    )


def test_features_describe_the_flat_and_what_its_neighbourhood_costs():
    known = pd.DataFrame(
        {
            "site": ["1/a", "2/b", "3/c"],
            "developer_id": [1, 2, 3],
            "postal_code": "50-001",
            "latitude": [51.10, 51.11, 51.30],
            "longitude": [17.00, 17.01, 17.30],
            "price_per_m2": [10_000.0, 20_000.0, 30_000.0],
        }
    )
    flat = pd.DataFrame(
        {
            "site": ["1/a"],
            "developer_id": [9],
            "postal_code": ["50-001"],
            "latitude": [51.10],
            "longitude": [17.00],
            "area": [50.0],
            "rooms": pd.array([None], dtype="Int32"),
            "floor": pd.array([3], dtype="Int32"),
            "listed_on": [pd.Timestamp("2025-01-11")],
        }
    )
    row = features(flat, known).iloc[0]
    assert row["listed"] == 10
    assert np.isnan(row["rooms"]) and row["floor"] == 3
    # A developer the model hasn't seen is unknown, not a new category.
    assert pd.isna(row["developer"])
    # The neighbourhood leaves out the flat's own site a: the median of b and c.
    assert row["nearby_price"] == 25_000
    unlocated = flat.assign(latitude=np.nan, longitude=np.nan)
    assert np.isnan(features(unlocated, known).iloc[0]["nearby_price"])
    # 1.1 km south and 2.2 km west of the main square.
    assert row["centre_km"] == pytest.approx(2.5, abs=0.1)


def test_guess_learns_how_the_area_moves_the_price():
    train, test = flats(500, seed=0), flats(100, seed=1)
    errors = np.abs(guess(train, test) / test["price_per_m2"] - 1)
    assert np.median(errors) < 0.02


def test_contributions_multiply_to_the_guess():
    train, test = flats(500, seed=0), flats(20, seed=1)
    model = fit(train)
    x = features(test, train)[FEATURES]
    factors = contributions(model, x)
    assert list(factors.columns) == [*FEATURES, "typical"]
    np.testing.assert_allclose(factors.prod(axis=1), np.exp(model.predict(x)), rtol=1e-3)
