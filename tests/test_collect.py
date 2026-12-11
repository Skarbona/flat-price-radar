import httpx
import pandas as pd

from flat_price_radar.collect import add_files
from flat_price_radar.dane_gov import DaneGovClient
from flat_price_radar.history import History

CITY_COLUMN = "Miejscowość lokalizacji przedsięwzięcia deweloperskiego lub zadania inwestycyjnego"
SERVED_FILES = {
    "/mixed.csv": f"{CITY_COLUMN};Cena\nWrocław;650000\nKraków;700000\n",
    "/elsewhere.csv": f"{CITY_COLUMN};Cena\nGdańsk;800000\n",
}


def test_add_files_keeps_rows_in_the_city_and_counts_failed_downloads(tmp_path):
    def file_server(request: httpx.Request) -> httpx.Response:
        if request.url.path in SERVED_FILES:
            return httpx.Response(200, content=SERVED_FILES[request.url.path].encode())
        return httpx.Response(404)

    client = DaneGovClient(cache_dir=tmp_path, transport=httpx.MockTransport(file_server))
    files = pd.DataFrame(
        {
            "resource_id": [1, 2, 3],
            "dataset_id": [7, 8, 9],
            "data_date": ["2026-12-10"] * 3,
            "url": [f"https://files.test{path}" for path in [*SERVED_FILES, "/gone.csv"]],
        }
    )
    history = History()

    failed = add_files(client, history, files, save_to=tmp_path / "history")

    assert failed == 1
    assert history.processed == {1}
    assert [row.cells for row in history.rows.values()] == ['["Wrocław", "650000"]']
    assert History.load(tmp_path / "history").rows == history.rows
