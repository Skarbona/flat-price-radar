"""Read a developer price file into a table of strings, whatever its real format."""

import csv
import io
import json
import math
import zipfile

import pandas as pd
from python_calamine import CalamineError, CalamineWorkbook

DELIMITERS = (";", ",", "\t")
SPREADSHEETS = ("xlsx", "xls", "ods")
# The header is looked for among the first rows, below any title or blank lines.
HEADER_SEARCH_ROWS = 20


class UnreadableFile(Exception):
    """The file holds no table we can read: a PDF, an image, a custom XML, a broken file."""


def sniff_format(content: bytes) -> str:
    """Tell the real format from the first bytes, because the declared one is often wrong."""
    start = content[:1024].removeprefix(b"\xef\xbb\xbf").lstrip()
    if not start:
        return "empty"
    if content.startswith(b"PK\x03\x04"):
        return _zip_format(content)
    if content.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls"
    if content.startswith(b"%PDF"):
        return "pdf"
    if start.startswith((b"{", b"[")):
        return "json"
    if start.startswith(b"<"):
        return "html" if b"<html" in start.lower() else "xml"
    if b"\x00" in start:
        return "binary"
    return "csv"


def read_price_file(content: bytes) -> pd.DataFrame:
    """Return the table in a price file: one column per header, every value as a string."""
    file_format = sniff_format(content)
    if file_format == "csv":
        read_rows = _csv_rows
    elif file_format == "json":
        read_rows = _json_rows
    elif file_format in SPREADSHEETS:
        read_rows = _sheet_rows
    else:
        raise UnreadableFile(f"no reader for {file_format} files")
    try:
        rows = read_rows(content)
    except (csv.Error, json.JSONDecodeError, CalamineError) as error:
        raise UnreadableFile(f"broken {file_format} file: {error}") from error
    return table_from_rows(rows)


def table_from_rows(rows: list) -> pd.DataFrame:
    """Find the header row, then drop blank rows and columns that have neither a name nor data."""
    cells = [[_text(value) for value in row] for row in rows]
    cells = [row for row in cells if any(row)]
    if not cells:
        raise UnreadableFile("no rows")
    filled = [sum(map(bool, row)) for row in cells[:HEADER_SEARCH_ROWS]]
    # A title above the header fills far fewer cells than the header itself.
    start = next(i for i, count in enumerate(filled) if 2 * count > max(filled))
    width = max(len(row) for row in cells[start:])
    header, *data = [row + [""] * (width - len(row)) for row in cells[start:]]
    # A delimiter at the end of every line adds an empty column without a name.
    keep = [i for i in range(width) if header[i] or any(row[i] for row in data)]
    names = _unique([" ".join(header[i].split()) or f"column {i + 1}" for i in keep])
    return pd.DataFrame([[row[i] for i in keep] for row in data], columns=names)


def _csv_rows(content: bytes) -> list[list[str]]:
    text = _decode(content)
    sample = text.splitlines()[:HEADER_SEARCH_ROWS]

    def widest_split(delimiter: str) -> int:
        return max((len(row) for row in csv.reader(sample, delimiter=delimiter)), default=0)

    delimiter = max(DELIMITERS, key=widest_split)
    return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))


def _sheet_rows(content: bytes) -> list[list]:
    # calamine reads only cells that hold data, so it skips the million formatted but empty
    # rows some sheets carry, and it opens files that openpyxl chokes on.
    workbook = CalamineWorkbook.from_filelike(io.BytesIO(content))
    return workbook.get_sheet_by_index(0).to_python()


def _json_rows(content: bytes) -> list[list]:
    table = pd.json_normalize(_records(json.loads(_decode(content))))
    return [list(table.columns), *table.itertuples(index=False, name=None)]


def _records(data: object) -> list[dict]:
    """Find the records: a list at the top level, or the longest list inside a wrapper object."""
    if isinstance(data, dict):
        values = list(data.values())
        if values and all(isinstance(value, dict) for value in values):
            data = values
        else:
            data = max((value for value in values if isinstance(value, list)), key=len, default=[])
    if not (isinstance(data, list) and data and all(isinstance(item, dict) for item in data)):
        raise UnreadableFile("JSON without a list of records")
    return data


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Files saved by Excel on a Polish Windows use the cp1250 code page.
        return content.decode("cp1250", errors="replace")


def _zip_format(content: bytes) -> str:
    """xlsx and ods files are zip archives, and so are Word documents."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if "xl/workbook.xml" in archive.namelist():
                return "xlsx"
            if b"spreadsheet" in archive.read("mimetype"):
                return "ods"
    except (zipfile.BadZipFile, KeyError):
        pass
    return "zip"


def _text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        # Spreadsheets store every number as a float, so flat number 12 arrives as 12.0.
        return str(int(value))
    return str(value).strip()


def _unique(names: list[str]) -> list[str]:
    """Number repeated names: with duplicates, table[name] returns a table instead of a column."""
    seen: dict[str, int] = {}
    unique = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return unique
