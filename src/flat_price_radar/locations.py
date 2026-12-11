"""Find where the properties in a price file are: the investment's address, not the developer's."""

import unicodedata

import pandas as pd

# The 2026 template gives three addresses: the developer's seat (siedziba), the sales office
# (lokal, w którym jest prowadzona sprzedaż) and the investment. We want the investment.
OTHER_ADDRESSES = ("siedzib", "sprzedaz")


def plain(text: str) -> str:
    """Lowercase ASCII, so that 'Miejscowość' and 'miejscowosc' compare equal."""
    text = text.lower().replace("ł", "l")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def investment_column(columns, *words: str) -> str | None:
    """The first column that names one of the words and belongs to the investment's address."""
    matching = [
        column
        for column in columns
        if any(word in plain(column) for word in words)
        and not any(address in plain(column) for address in OTHER_ADDRESSES)
    ]
    investment = [c for c in matching if "przedsiewziec" in plain(c) or "inwestyc" in plain(c)]
    return (investment or matching or [None])[0]


def rows_in_city(table: pd.DataFrame, city: str) -> pd.DataFrame:
    """Rows of properties located in the city; no rows if the file doesn't say where it builds."""
    column = investment_column(table.columns, "miejscowosc", "miasto")
    if column is None:
        return table.iloc[0:0]
    return table[table[column].map(plain) == plain(city)]
