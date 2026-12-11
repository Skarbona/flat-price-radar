"""The simplest guesses of a flat's price per m², which every valuation model has to beat."""

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from flat_price_radar.valuation import COORDINATES


def global_median(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The median price per m² of all flats: the same guess for every flat."""
    return np.full(len(test), train["price_per_m2"].median())


def group_median(
    train: pd.DataFrame, test: pd.DataFrame, *keys: str, fallback: np.ndarray | None = None
) -> np.ndarray:
    """The median price per m² of the flats that share the most specific of the keys.

    Keys go from the broadest to the most specific: with 'postal_code', 'site' a flat gets the
    median of its site, else of its postal code, else the fallback guess, which is the median
    of all flats unless given.
    """
    if fallback is None:
        fallback = global_median(train, test)
    predicted = pd.Series(fallback, index=test.index)
    for key in keys:
        medians = train.groupby(key)["price_per_m2"].median()
        predicted = test[key].map(medians).fillna(predicted)
    return predicted.to_numpy(copy=True)


def nearest_flats(train: pd.DataFrame, test: pd.DataFrame, neighbours: int = 20) -> np.ndarray:
    """The median price per m² of the flats nearest to each flat on the map."""
    return _nearest(train.dropna(subset=COORDINATES), train, test, neighbours)


def nearest_sites(train: pd.DataFrame, test: pd.DataFrame, sites: int = 5) -> np.ndarray:
    """The median price per m² of the sites nearest to each flat on the map.

    A big investment puts hundreds of flats in one spot, so the nearest flats often all come
    from one site. Here each site counts once, with the median price and place of its flats.
    """
    places = train.groupby("site")[[*COORDINATES, "price_per_m2"]].median().dropna()
    return _nearest(places, train, test, sites)


def _nearest(
    places: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, count: int
) -> np.ndarray:
    """The median price per m² of the places nearest to each flat, or for a flat without
    coordinates, of its postal code."""
    # The haversine metric measures distances on a sphere, between points given in radians.
    tree = BallTree(np.radians(places[COORDINATES].to_numpy()), metric="haversine")
    predicted = group_median(train, test, "postal_code")
    has_location = test["latitude"].notna().to_numpy()
    if has_location.any():
        points = np.radians(test.loc[has_location, COORDINATES].to_numpy())
        _, nearest = tree.query(points, k=count)
        predicted[has_location] = np.median(places["price_per_m2"].to_numpy()[nearest], axis=1)
    return predicted
