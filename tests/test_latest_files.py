import httpx
import pandas as pd

from flat_price_radar.dane_gov import DaneGovClient
from flat_price_radar.latest_files import download_missing, latest_per_dataset, resource_row


def test_resource_row_prefers_the_copy_archived_by_the_portal():
    resource = {
        "id": "3175004",
        "attributes": {
            "format": "csv",
            "data_date": "2026-12-09",
            "file_url": "https://api.dane.gov.pl/media/resources/20261209/ceny.csv",
            "download_url": "https://api.dane.gov.pl/resources/3175004/file",
        },
        "relationships": {"dataset": {"data": {"id": "18657", "type": "dataset"}}},
    }

    row = resource_row(resource)

    assert row["resource_id"] == 3175004
    assert row["dataset_id"] == 18657
    assert row["url"] == "https://api.dane.gov.pl/media/resources/20261209/ceny.csv"


def test_latest_file_has_the_newest_data_date_that_is_not_in_the_future():
    resources = pd.DataFrame(
        {
            "dataset_id": [1, 1, 1, 1, 2],
            "resource_id": [10, 11, 12, 13, 20],
            # 11 has no data date, 12 is an old file re-published today, 13 is dated weeks ahead.
            "data_date": ["2026-12-09", None, "2025-09-05", "2027-01-31", "2026-12-08"],
        }
    )

    latest = latest_per_dataset(resources, today="2026-12-10")

    assert latest["resource_id"].tolist() == [10, 20]


def test_download_missing_skips_files_on_disk_and_reports_errors(tmp_path):
    requested = []

    def file_server(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if request.headers["Accept"] != "*/*":
            return httpx.Response(406)
        if request.url.path == "/new.csv":
            return httpx.Response(200, content=b"Cena\n1\n")
        return httpx.Response(404)

    client = DaneGovClient(cache_dir=tmp_path, transport=httpx.MockTransport(file_server))
    (tmp_path / "1.csv").write_bytes(b"downloaded yesterday")
    files = pd.DataFrame(
        {
            "file_name": ["1.csv", "2.csv", "3.csv", "4.html"],
            "url": [
                "https://files.test/old.csv",
                "https://files.test/new.csv",
                "https://files.test/gone.csv",
                "",
            ],
        }
    )

    errors = download_missing(client, files, tmp_path)

    assert errors[:2] == [None, None]
    assert "404" in errors[2]
    assert errors[3] == "no file to download"
    assert sorted(requested) == ["/gone.csv", "/new.csv"]
    assert (tmp_path / "2.csv").read_bytes() == b"Cena\n1\n"
