"""Turn the history's raw rows into one table with the same columns for every layout."""

import json
import re
from datetime import date, timedelta

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from flat_price_radar import config
from flat_price_radar.locations import plain
from flat_price_radar.mapping import load_mappings, map_layout, save_mappings

SAMPLE_ROWS = 50
MISSING = {"", "x", "-", "brak"}
# Checked in order: "miejsce postojowe w garażu" is parking, "lokal mieszkalny" is a flat.
PROPERTY_TYPES = {
    "flat": ("mieszk", "apartament"),
    "house": ("dom", "segment", "blizniak"),
    "parking": ("post", "park", "garaz", "pojazd"),
    "storage": ("komork", "storage", "schow", "piwnic", "boks", "box"),
}


def parse_text(value: str) -> str | None:
    return None if value.strip().lower() in MISSING else value.strip()


def parse_number(value: str) -> float | None:
    """'1 234 567,89 zł', '961815.00' or '18900,00' as a number; 'X' or an empty cell as None."""
    digits = re.sub(r"[^\d,.\-]", "", value)
    if not re.search(r"\d", digits):
        return None
    if "," in digits and "." in digits:
        # Whichever separator comes last is the decimal one; the other separates thousands.
        decimal, thousands = (",", ".") if digits.rfind(",") > digits.rfind(".") else (".", ",")
        digits = digits.replace(thousands, "").replace(decimal, ".")
    elif digits.count(",") == 1:
        digits = digits.replace(",", ".")
    elif digits.count(",") > 1 or digits.count(".") > 1:
        digits = digits.replace(",", "").replace(".", "")
    try:
        return float(digits)
    except ValueError:
        return None


def parse_date(value: str) -> str | None:
    """The latest date in a cell, as YYYY-MM-DD: '24.06.2026 07:26', '2026-12-03 16:47:07'..."""
    found = []
    for year, month, day in re.findall(r"(\d{4})-(\d{1,2})-(\d{1,2})", value):
        found.append((year, month, day))
    for day, month, year in re.findall(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", value):
        found.append((year, month, day))
    dates = []
    for year, month, day in found:
        try:
            dates.append(date(int(year), int(month), int(day)))
        except ValueError:
            continue
    if not dates and re.fullmatch(r"4\d{4}(\.\d+)?", value.strip()):
        # Excel stores a date as the number of days since 30 December 1899.
        dates.append(date(1899, 12, 30) + timedelta(days=int(float(value))))
    return max(dates).isoformat() if dates else None


def parse_property_type(value: str) -> str | None:
    text = plain(value)
    if not text:
        return None
    for property_type, words in PROPERTY_TYPES.items():
        if any(word in text for word in words):
            return property_type
    return "other"


def parse_whole(value: str, low: int, high: int) -> int | None:
    """A whole number within a plausible range, like a number of rooms or a floor."""
    number = parse_number(value)
    if number is None or not number.is_integer() or not low <= number <= high:
        return None
    return int(number)


def parse_fields(raw: dict[str, str]) -> dict:
    """Parse the mapped cells of one row. Missing columns arrive as empty strings."""
    price = parse_number(raw["price"])
    price_per_m2 = parse_number(raw["price_per_m2"])
    area = parse_number(raw["area"])
    if area is None and price and price_per_m2:
        area = round(price / price_per_m2, 2)
    latitude, longitude = parse_number(raw["latitude"]), parse_number(raw["longitude"])
    if latitude and longitude and latitude < longitude:
        # In Poland latitude (49-55) is always above longitude (14-24): these were swapped.
        latitude, longitude = longitude, latitude
    return {
        "property_type": parse_property_type(raw["property_type"]),
        "unit_id": parse_text(raw["unit_id"]),
        "price": price,
        "price_per_m2": price_per_m2,
        "price_date": parse_date(raw["price_date"]),
        "area": area,
        "rooms": parse_whole(raw["rooms"], 1, 20),
        "floor": 0 if "parter" in plain(raw["floor"]) else parse_whole(raw["floor"], -3, 60),
        "investment": parse_text(raw["investment"]),
        "street": parse_text(raw["street"]),
        "building_number": parse_text(raw["building_number"]),
        "postal_code": parse_text(raw["postal_code"]),
        "latitude": latitude,
        "longitude": longitude,
    }


def normalize(rows: pd.DataFrame, layouts: dict[str, list[str]], mappings: dict) -> pd.DataFrame:
    records = []
    for row in tqdm(rows.itertuples(index=False), "rows", total=len(rows)):
        cells = dict(zip(layouts[row.layout_id], json.loads(row.cells), strict=True))
        columns = mappings[row.layout_id]["columns"]
        raw = {field: cells[column] if column else "" for field, column in columns.items()}
        records.append(
            {
                "dataset_id": row.dataset_id,
                "row_id": row.row_id,
                "layout_id": row.layout_id,
                "first_seen": row.first_seen,
                "last_seen": row.last_seen,
                **parse_fields(raw),
            }
        )
    return pd.DataFrame(records)


def map_new_layouts(rows: pd.DataFrame, layouts: dict[str, list[str]], mappings: dict) -> int:
    """Ask the LLM about layouts it hasn't mapped yet. Returns the tokens spent."""
    new = [layout_id for layout_id in rows["layout_id"].unique() if layout_id not in mappings]
    tokens = 0
    client = OpenAI() if new else None
    for layout_id in tqdm(new, "layouts"):
        layout_rows = rows[rows["layout_id"] == layout_id]
        sample = layout_rows.sample(min(SAMPLE_ROWS, len(layout_rows)), random_state=0)
        cells = [json.loads(row_cells) for row_cells in sample["cells"]]
        mappings[layout_id] = map_layout(client, layouts[layout_id], cells)
        tokens += mappings[layout_id]["tokens"]
        save_mappings(mappings, config.MAPPINGS_PATH)
    return tokens


def main() -> None:
    config.setup_logging()
    rows = pd.read_parquet(config.HISTORY_DIR / "rows.parquet")
    layouts = {
        layout.layout_id: list(layout.column_names)
        for layout in pd.read_parquet(config.HISTORY_DIR / "layouts.parquet").itertuples()
    }
    mappings = load_mappings(config.MAPPINGS_PATH)

    tokens = map_new_layouts(rows, layouts, mappings)
    offers = normalize(rows, layouts, mappings)
    config.OFFERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    offers.to_parquet(config.OFFERS_PATH, index=False)

    homes = offers[offers["property_type"].isin(["flat", "house"])]
    priced = homes[homes["price"].notna()]
    plausible = priced["price"].between(50_000, 20_000_000) & priced["area"].between(10, 500)
    print(f"Mapped {len(mappings)} layouts, {tokens:,} tokens spent in this run")
    print(f"{len(offers):,} rows: {len(homes):,} flats and houses, {len(priced):,} with a price")
    print(f"{plausible.mean():.1%} of the priced ones have a plausible price and area")
