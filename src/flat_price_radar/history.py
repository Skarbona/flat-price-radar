"""Every distinct row of the city's price files, stored once with the dates it was published."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

FILE_COLUMNS = ["resource_id", "dataset_id", "data_date", "city_rows", "new_rows", "problem"]


@dataclass(slots=True)
class Row:
    layout_id: str
    cells: str  # JSON list of the row's values, in the order of its layout's columns
    first_seen: str
    last_seen: str


class History:
    """Price files repeat yesterday's rows almost entirely. So instead of every snapshot we keep
    each distinct row of a dataset once, with the first and last date it was published on."""

    def __init__(self) -> None:
        self.rows: dict[tuple[int, str], Row] = {}
        self.layouts: dict[str, list[str]] = {}
        self.files: list[dict] = []
        self.datasets: set[int] = set()

    @property
    def processed(self) -> set[int]:
        return {int(file["resource_id"]) for file in self.files}

    def add(
        self,
        resource_id: int,
        dataset_id: int,
        data_date: str,
        rows: pd.DataFrame | None,
        problem: str | None = None,
    ) -> None:
        """Record one file: its rows in the city, or the reason it couldn't be read."""
        has_rows = rows is not None and not rows.empty
        # Files of datasets that never listed a property in the city aren't worth a record. An
        # empty file of a known dataset is: it says that everything there has been sold.
        if not has_rows and dataset_id not in self.datasets:
            return
        new = self._add_rows(dataset_id, data_date, rows) if has_rows else 0
        self.files.append(
            {
                "resource_id": resource_id,
                "dataset_id": dataset_id,
                "data_date": data_date,
                "city_rows": len(rows) if has_rows else 0,
                "new_rows": new,
                "problem": problem,
            }
        )

    def _add_rows(self, dataset_id: int, data_date: str, rows: pd.DataFrame) -> int:
        self.datasets.add(dataset_id)
        names = [str(name) for name in rows.columns]
        layout_id = _digest(json.dumps(names, ensure_ascii=False))
        self.layouts.setdefault(layout_id, names)
        new = 0
        for values in rows.itertuples(index=False, name=None):
            cells = json.dumps(values, ensure_ascii=False)
            key = (dataset_id, _digest(layout_id + cells))
            row = self.rows.get(key)
            if row is None:
                self.rows[key] = Row(layout_id, cells, first_seen=data_date, last_seen=data_date)
                new += 1
            else:
                row.first_seen = min(row.first_seen, data_date)
                row.last_seen = max(row.last_seen, data_date)
        return new

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        rows = [
            {"dataset_id": dataset_id, "row_id": row_id, **asdict(row)}
            for (dataset_id, row_id), row in self.rows.items()
        ]
        row_columns = ["dataset_id", "row_id", "layout_id", "cells", "first_seen", "last_seen"]
        pd.DataFrame(rows, columns=row_columns).to_parquet(directory / "rows.parquet", index=False)
        layouts = {"layout_id": list(self.layouts), "column_names": list(self.layouts.values())}
        pd.DataFrame(layouts).to_parquet(directory / "layouts.parquet", index=False)
        files = pd.DataFrame(self.files, columns=FILE_COLUMNS)
        files.to_parquet(directory / "files.parquet", index=False)

    @classmethod
    def load(cls, directory: Path) -> "History":
        history = cls()
        if not (directory / "files.parquet").exists():
            return history
        for record in pd.read_parquet(directory / "rows.parquet").to_dict("records"):
            key = (int(record.pop("dataset_id")), record.pop("row_id"))
            history.rows[key] = Row(**record)
            history.datasets.add(key[0])
        for layout in pd.read_parquet(directory / "layouts.parquet").itertuples(index=False):
            history.layouts[layout.layout_id] = list(layout.column_names)
        history.files = pd.read_parquet(directory / "files.parquet").to_dict("records")
        return history


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]
