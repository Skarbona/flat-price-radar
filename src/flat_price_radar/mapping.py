"""Ask an LLM which column of a price file holds each field of our schema."""

import json
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, Field

from flat_price_radar.llm import MODEL

EXAMPLES_PER_COLUMN = 3

SYSTEM_PROMPT = """\
You map the columns of a Polish property developer's price list to a fixed schema.
The file lists flats and houses for sale, sometimes with parking spaces and storage rooms.
For every field, answer with the number of the column that holds it, or null if no column does.
A file can give three addresses: the developer's seat (siedziba), the sales office (lokal,
w którym prowadzona jest sprzedaż) and the investment (lokalizacja przedsięwzięcia
deweloperskiego). Address fields always mean the address of the investment."""


# Every field holds a column number. The descriptions are sent to the model as part of the
# JSON schema, so they are the instructions for each field.
class ColumnMapping(BaseModel):
    property_type: int | None = Field(
        description="Kind of property: flat, house, parking space, storage room"
    )
    unit_id: int | None = Field(description="The developer's number or code of the flat or house")
    price: int | None = Field(
        description="Total price of the flat or house in PLN: the price per m2 times the area. "
        "Not a price that adds other items on top, not the price of a parking space"
    )
    price_per_m2: int | None = Field(description="Price of one square metre in PLN")
    price_date: int | None = Field(
        description="Date from which the total price applies, else the date of the price per m2"
    )
    area: int | None = Field(description="Usable floor area in m2, only if a column states it")
    rooms: int | None = Field(description="Number of rooms")
    floor: int | None = Field(description="Floor the flat is on")
    investment: int | None = Field(description="Name of the investment (housing project)")
    street: int | None = Field(description="Street of the investment")
    building_number: int | None = Field(description="Building number of the investment")
    postal_code: int | None = Field(description="Postal code of the investment")
    latitude: int | None = Field(description="Latitude of the investment")
    longitude: int | None = Field(description="Longitude of the investment")


def layout_prompt(column_names: list[str], rows: list[list[str]]) -> str:
    """Number every column and show a few of its distinct values, so the model sees its content."""
    lines = []
    for number, name in enumerate(column_names):
        examples = []
        for row in rows:
            value = row[number] if number < len(row) else ""
            if value and value not in examples:
                examples.append(value)
            if len(examples) == EXAMPLES_PER_COLUMN:
                break
        shown = " | ".join(example[:40] for example in examples) or "(empty)"
        lines.append(f"{number}. {name}: {shown}")
    return "Columns, each with example values:\n" + "\n".join(lines)


def resolve(mapping: ColumnMapping, column_names: list[str]) -> dict[str, str | None]:
    """Column numbers to names. A number outside the layout counts as no column."""
    return {
        field: column_names[number]
        if number is not None and 0 <= number < len(column_names)
        else None
        for field, number in mapping.model_dump().items()
    }


def map_layout(client: OpenAI, column_names: list[str], rows: list[list[str]]) -> dict:
    response = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": layout_prompt(column_names, rows)},
        ],
        response_format=ColumnMapping,
        reasoning_effort="low",
    )
    return {
        "model": MODEL,
        "tokens": response.usage.total_tokens,
        "columns": resolve(response.choices[0].message.parsed, column_names),
    }


def load_mappings(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_mappings(mappings: dict[str, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mappings, ensure_ascii=False, indent=1), encoding="utf-8")
