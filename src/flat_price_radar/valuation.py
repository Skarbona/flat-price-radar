"""The data, the split and the scores that every valuation model is judged by.

Each model gets the same task: guess the price per m² at which a flat was first listed, knowing
only the flats listed before it. A model that guesses well knows what a flat should cost, so it
can tell whether an asking price is high or low.
"""

import re

import numpy as np
import pandas as pd

from flat_price_radar.locations import plain

# Flats listed from this day on are the test set; the models learn from the earlier ones.
TEST_FROM = pd.Timestamp("2026-07-01")
# Outside these ranges the area or the price is a mistake in the file.
PLAUSIBLE_AREA = (12, 300)
PLAUSIBLE_PRICE_PER_M2 = (4_000, 80_000)
COORDINATES = ["latitude", "longitude"]
STREET_PREFIX = re.compile(r"^(ul|al|pl|os)\.?\s+")
POSTAL_CODE = re.compile(r"(\d{2})-?(\d{3})")


def street_key(street: str | None) -> str | None:
    """The street's name without its prefix and numbers: 'ul. Reymonta 18, 20' -> 'reymonta'."""
    if not isinstance(street, str):
        return None
    name = re.split(r"[\d,(/;]", STREET_PREFIX.sub("", plain(street).strip()))[0]
    return " ".join(name.split()).strip(" .-") or None


def postal_code(code: str | None) -> str | None:
    """The first postal code in the field: '54-127 / 54-115' -> '54-127'."""
    match = POSTAL_CODE.search(code) if isinstance(code, str) else None
    return f"{match[1]}-{match[2]}" if match else None


def listings(flats: pd.DataFrame) -> pd.DataFrame:
    """One row per flat: where and what it is, when it was listed and at what price per m²."""
    data = flats[flats["property_type"] == "flat"].copy()
    data["price_per_m2"] = data["first_price"] / data["area"]
    data = data[
        data["area"].between(*PLAUSIBLE_AREA)
        & data["price_per_m2"].between(*PLAUSIBLE_PRICE_PER_M2)
    ].copy()
    data["listed_on"] = data["first_seen"]
    data["street_key"] = data["street"].map(street_key)
    data["postal_code"] = data["postal_code"].map(postal_code)
    # Most files don't name the investment, but a developer builds one per street.
    data["site"] = data["developer_id"].astype(str) + "/" + data["street_key"].fillna("?")
    data[COORDINATES] = fill_location(data)
    columns = [
        "flat_id",
        "developer_id",
        "developer",
        "site",
        "street_key",
        "postal_code",
        "latitude",
        "longitude",
        "area",
        "rooms",
        "floor",
        "listed_on",
        "price_per_m2",
    ]
    return data[columns].reset_index(drop=True)


def fill_location(data: pd.DataFrame) -> pd.DataFrame:
    """Each flat's coordinates, or else those of the flats on its site, street or postal code.

    Only files in the 2026 template give coordinates, so most sold flats have none. Flats of
    one site, street or postal code lie close together, so their median stands in.
    """
    located = data.dropna(subset=COORDINATES)
    filled = data[COORDINATES].copy()
    for key in ["site", "street_key", "postal_code"]:
        medians = located.groupby(key)[COORDINATES].median()
        missing = filled["latitude"].isna()
        filled.loc[missing, COORDINATES] = medians.reindex(data.loc[missing, key]).to_numpy()
    return filled


def split(
    data: pd.DataFrame, test_from: pd.Timestamp = TEST_FROM
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flats listed before test_from to learn from, and the later ones to test on.

    A test flat is on a known site when flats of its site were listed before: they make its
    price easy to guess. The other test flats are in investments no model has seen.
    """
    train = data[data["listed_on"] < test_from].reset_index(drop=True)
    test = data[data["listed_on"] >= test_from].reset_index(drop=True)
    test["known_site"] = test["site"].isin(train["site"])
    return train, test


def evaluate(test: pd.DataFrame, predicted) -> pd.DataFrame:
    """How far the predicted prices per m² are from the listed ones, overall and by site.

    The error is the difference in percent either way. The bias is the median difference with
    its sign: below zero, a model guesses too low and makes asking prices look high.
    """
    differences = np.asarray(predicted) / test["price_per_m2"] - 1
    groups = {
        "all": differences,
        "known site": differences[test["known_site"]],
        "new site": differences[~test["known_site"]],
    }
    return pd.DataFrame(
        [
            {
                "test flats": name,
                "count": len(group),
                "median error": group.abs().median(),
                "within 5%": (group.abs() <= 0.05).mean(),
                "within 10%": (group.abs() <= 0.10).mean(),
                "bias": group.median(),
            }
            for name, group in groups.items()
        ]
    ).set_index("test flats")
