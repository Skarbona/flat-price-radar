import pandas as pd

from flat_price_radar.history import History


def snapshot(*rows: list[str]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=["Nr lokalu", "Cena"])


def test_an_unchanged_row_is_kept_once_and_a_new_price_starts_a_new_row():
    history = History()
    history.add(1, 7, "2026-12-01", snapshot(["A1", "500000"], ["A2", "600000"]))
    history.add(2, 7, "2026-12-08", snapshot(["A1", "500000"], ["A2", "590000"]))

    rows = sorted((row.cells, row.first_seen, row.last_seen) for row in history.rows.values())

    assert rows == [
        ('["A1", "500000"]', "2026-12-01", "2026-12-08"),
        ('["A2", "590000"]', "2026-12-08", "2026-12-08"),
        ('["A2", "600000"]', "2026-12-01", "2026-12-01"),
    ]
    assert [file["new_rows"] for file in history.files] == [2, 1]


def test_the_same_row_in_two_datasets_is_kept_for_each():
    history = History()
    history.add(1, 7, "2026-12-01", snapshot(["A1", "500000"]))
    history.add(2, 8, "2026-12-01", snapshot(["A1", "500000"]))

    assert sorted(dataset_id for dataset_id, _ in history.rows) == [7, 8]


def test_files_are_recorded_only_for_datasets_that_have_had_rows_in_the_city():
    history = History()
    history.add(1, 8, "2026-12-01", snapshot())
    history.add(2, 7, "2026-12-01", snapshot(["A1", "500000"]))
    history.add(3, 7, "2026-12-08", snapshot())

    assert history.processed == {2, 3}


def test_history_survives_a_save_and_a_load(tmp_path):
    history = History()
    history.add(1, 7, "2026-12-01", snapshot(["A1", "500000"]))
    history.add(2, 7, "2026-12-08", None, problem="no reader for pdf files")
    history.save(tmp_path)

    loaded = History.load(tmp_path)

    assert loaded.rows == history.rows
    assert loaded.layouts == history.layouts
    assert loaded.datasets == {7}
    assert loaded.processed == {1, 2}
    assert loaded.files[1]["problem"] == "no reader for pdf files"
