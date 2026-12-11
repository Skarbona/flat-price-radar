import pandas as pd
import pytest

from flat_price_radar.mapping import ColumnMapping
from flat_price_radar.normalize import (
    normalize,
    parse_date,
    parse_fields,
    parse_number,
    parse_property_type,
)

NO_COLUMNS = dict.fromkeys(ColumnMapping.model_fields)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("961815.00", 961815.0),
        ("18900,00", 18900.0),
        ("999 999,99 zł", 999999.99),
        ("650\xa0000", 650000.0),
        ("1.234.567,89", 1234567.89),
        ("X", None),
        ("", None),
    ],
)
def test_parse_number_reads_the_formats_found_in_the_files(text, number):
    assert parse_number(text) == number


@pytest.mark.parametrize(
    ("text", "day"),
    [
        ("2026-12-03 16:47:07", "2026-12-03"),
        ("24.06.2026 07:26:25", "2026-06-24"),
        ("2026-12-03 16:47:07+01:00", "2026-12-03"),
        ("2025-09-11 00:00:00; 2026-01-15 10:00:00", "2026-01-15"),
        ("46000", "2025-12-09"),
        ("X", None),
    ],
)
def test_parse_date_reads_the_formats_found_in_the_files(text, day):
    assert parse_date(text) == day


@pytest.mark.parametrize(
    ("text", "property_type"),
    [
        ("lokal mieszkalny", "flat"),
        ("Mieszkanie", "flat"),
        ("dom jednorodzinny", "house"),
        ("miejsce postojowe w garażu", "parking"),
        ("komórka lokatorska", "storage"),
        ("X", "other"),
        ("", None),
    ],
)
def test_parse_property_type(text, property_type):
    assert parse_property_type(text) == property_type


def test_parse_fields_derives_the_area_and_fixes_swapped_coordinates():
    raw = dict.fromkeys(NO_COLUMNS, "") | {
        "price": "650 000,00 zł",
        "price_per_m2": "13 000,00",
        "latitude": "17.03",
        "longitude": "51.11",
        "floor": "parter",
    }

    fields = parse_fields(raw)

    assert fields["area"] == 50.0
    assert (fields["latitude"], fields["longitude"]) == (51.11, 17.03)
    assert fields["floor"] == 0


def test_normalize_puts_two_layouts_into_the_same_columns():
    layouts = {"a": ["Nr", "Cena"], "b": ["Cena brutto", "Numer lokalu"]}
    mappings = {
        "a": {"columns": NO_COLUMNS | {"unit_id": "Nr", "price": "Cena"}},
        "b": {"columns": NO_COLUMNS | {"unit_id": "Numer lokalu", "price": "Cena brutto"}},
    }
    rows = pd.DataFrame(
        {
            "dataset_id": [1, 2],
            "row_id": ["r1", "r2"],
            "layout_id": ["a", "b"],
            "cells": ['["A1", "500000"]', '["620 000 zł", "B7"]'],
            "first_seen": ["2026-12-01", "2026-12-01"],
            "last_seen": ["2026-12-08", "2026-12-08"],
        }
    )

    offers = normalize(rows, layouts, mappings)

    assert offers[["unit_id", "price"]].values.tolist() == [["A1", 500000.0], ["B7", 620000.0]]
