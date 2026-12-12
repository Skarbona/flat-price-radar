import numpy as np
import pandas as pd

from flat_price_radar.baselines import global_median, group_median, nearest_flats, nearest_sites


def test_group_median_falls_back_to_broader_groups():
    train = pd.DataFrame(
        {
            "postal_code": ["50-001", "50-001", "53-000"],
            "site": ["1/a", "1/b", "2/c"],
            "price_per_m2": [10_000.0, 12_000.0, 20_000.0],
        }
    )
    test = pd.DataFrame(
        {"postal_code": ["50-001", "50-001", "54-000"], "site": ["1/a", "1/x", "3/d"]}
    )
    assert global_median(train, test).tolist() == [12_000] * 3
    assert group_median(train, test, "postal_code", "site").tolist() == [10_000, 11_000, 12_000]
    fallback = np.array([1.0, 2.0, 3.0])
    assert group_median(train, test, "site", fallback=fallback).tolist() == [10_000, 2, 3]


def test_nearest_flats_and_nearest_sites():
    train = pd.DataFrame(
        {
            "site": ["1/a", "1/a", "2/b", "3/c"],
            "latitude": [51.10, 51.10, 51.11, 51.30],
            "longitude": [17.00, 17.00, 17.01, 17.30],
            "postal_code": ["50-001"] * 4,
            "price_per_m2": [10_000.0, 12_000.0, 20_000.0, 30_000.0],
        }
    )
    test = pd.DataFrame(
        {
            "site": ["9/new", "1/a", "9/new"],
            "latitude": [51.10, 51.10, np.nan],
            "longitude": [17.00, 17.00, np.nan],
            "postal_code": ["50-001"] * 3,
        }
    )
    # The two nearest flats are both on site a, and the two nearest sites are a and b. The last
    # flat has no coordinates, so it gets the median of its postal code.
    assert nearest_flats(train, test, neighbours=2).tolist() == [11_000, 11_000, 16_000]
    assert nearest_sites(train, test, sites=2).tolist() == [15_500, 15_500, 16_000]
