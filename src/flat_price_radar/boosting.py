"""A valuation model by gradient boosting: XGBoost on what a flat is and what its
neighbourhood costs.

Gradient boosting adds up hundreds of small decision trees, each one correcting the errors the
trees before it still make.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from flat_price_radar.baselines import nearest_places, site_prices
from flat_price_radar.valuation import EARTH_RADIUS_KM

EPOCH = pd.Timestamp("2025-01-01")
# Rynek, the main square of Wrocław.
CENTRE = (51.1100, 17.0320)
# Features and settings chosen on the months before the test (notebook 06). The developer,
# the distance to the centre and the listing day are left out: they made the guesses worse.
FEATURES = ["latitude", "longitude", "area", "rooms", "floor", "nearby_price"]
PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 8,
    # A leaf needs at least 10 flats, so the trees can't learn single flats by heart.
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "enable_categorical": True,
    "random_state": 0,
}


def features(flats: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """Everything a model may learn from about each flat.

    The known flats, listed before, tell what the flat's neighbourhood costs and which
    developers the model has seen.
    """
    developers = sorted(known["developer_id"].unique())
    seen = flats["developer_id"].where(flats["developer_id"].isin(developers))
    return pd.DataFrame(
        {
            "latitude": flats["latitude"],
            "longitude": flats["longitude"],
            "area": flats["area"],
            "rooms": flats["rooms"].astype("float"),
            "floor": flats["floor"].astype("float"),
            "listed": (flats["listed_on"] - EPOCH).dt.days,
            "nearby_price": nearby_price(flats, known),
            "developer": pd.Categorical(seen, categories=developers),
            "centre_km": centre_km(flats),
        },
        index=flats.index,
    )


def nearby_price(flats: pd.DataFrame, known: pd.DataFrame, sites: int = 5) -> np.ndarray:
    """The median price per m² of the known sites nearest to each flat, other than its own.

    For a flat the model learns from, its own site's price contains the answer, and a flat on
    a new site has no site of its own to look at. Leaving the own site out makes the feature
    mean the same in both cases: what the neighbourhood costs. Flats without coordinates get
    no value, which XGBoost handles.
    """
    places = site_prices(known)
    nearby = np.full(len(flats), np.nan)
    has_location = flats["latitude"].notna().to_numpy()
    if has_location.any() and len(places):
        located = flats[has_location]
        _, nearest = nearest_places(places, located, min(sites + 1, len(places)))
        prices = places["price_per_m2"].to_numpy()[nearest]
        own = places.index.to_numpy()[nearest] == located["site"].to_numpy()[:, None]
        prices[own] = np.nan
        # When the flat's own site isn't among them, the farthest site is one too many.
        prices[~own.any(axis=1), -1] = np.nan
        nearby[has_location] = np.nanmedian(prices, axis=1)
    return nearby


def centre_km(flats: pd.DataFrame) -> pd.Series:
    """The distance to the main square, on a flat map, which is near enough within a city."""
    north = np.radians(flats["latitude"] - CENTRE[0])
    east = np.radians(flats["longitude"] - CENTRE[1]) * np.cos(np.radians(CENTRE[0]))
    return EARTH_RADIUS_KM * np.hypot(north, east)


def fit(train: pd.DataFrame, columns: list[str] = FEATURES, **params) -> xgb.XGBRegressor:
    """Learn the log of the price per m², so that a miss counts in percent, not in zł.

    On prices in zł, missing a 30,000 zł/m² flat by 10% would weigh twice as much as missing a
    15,000 zł/m² one by 10%, and the model would care most about the dearest flats.
    """
    model = xgb.XGBRegressor(**(PARAMS | params))
    return model.fit(features(train, train)[columns], np.log(train["price_per_m2"]))


def guess(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str] = FEATURES, **params
) -> np.ndarray:
    """Learn from the train flats and guess the price per m² of the test flats."""
    model = fit(train, columns, **params)
    return np.exp(model.predict(features(test, train)[columns]))


def contributions(model: xgb.XGBRegressor, x: pd.DataFrame) -> pd.DataFrame:
    """How much each feature moves each guess, as a factor: 1.05 raises it by 5%.

    XGBoost splits each guess into a typical value plus what every feature adds to it (SHAP
    values). On the log of the price these add up, so on the price itself they multiply: the
    guess is the 'typical' factor times all the others.
    """
    matrix = xgb.DMatrix(x, enable_categorical=True)
    values = model.get_booster().predict(matrix, pred_contribs=True)
    return pd.DataFrame(np.exp(values), index=x.index, columns=[*x.columns, "typical"])
