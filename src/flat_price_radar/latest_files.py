"""Download the newest file of every developer price list published in the last week."""

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd
from tqdm import tqdm

from flat_price_radar import config
from flat_price_radar.catalog import is_price_list
from flat_price_radar.dane_gov import DaneGovClient

log = logging.getLogger(__name__)

ACTIVE_DAYS = 7
# Files come from a static file server rather than the slow API, so parallel downloads are fine.
DOWNLOAD_WORKERS = 8


def resource_row(resource: dict) -> dict:
    attributes = resource["attributes"]
    return {
        "resource_id": int(resource["id"]),
        "dataset_id": int(resource["relationships"]["dataset"]["data"]["id"]),
        "title": attributes.get("title"),
        "format": attributes.get("format"),
        "data_date": attributes.get("data_date"),
        "created": attributes.get("created"),
        # The copy archived by dane.gov.pl. download_url sometimes answers 404 for the same file.
        # Links to a developer's website or API have neither, so they get an empty URL.
        "url": attributes.get("file_url") or attributes.get("download_url") or "",
    }


def latest_per_dataset(resources: pd.DataFrame, today: str) -> pd.DataFrame:
    """Keep the file of each dataset with the newest data date that is not in the future."""
    # Some feeds re-publish their whole history every day, so the newest file is not always the
    # most recently created one. Others publish files dated weeks ahead; those rank last.
    rank = resources["data_date"].where(resources["data_date"] <= today)
    ordered = resources.assign(rank=rank).sort_values(
        ["dataset_id", "rank", "resource_id"], na_position="first"
    )
    return ordered.groupby("dataset_id").tail(1).drop(columns="rank").reset_index(drop=True)


def file_name(resource_id: int, file_format: str | None) -> str:
    return f"{resource_id}.{file_format or 'bin'}"


def fetch(client: DaneGovClient, url: str) -> tuple[bytes | None, str | None]:
    """Download a file. Returns its content, or None and the reason it failed."""
    if not url:
        return None, "no file to download"
    try:
        return client.download(url), None
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        return None, str(error).splitlines()[0]


def download_missing(client: DaneGovClient, files: pd.DataFrame, files_dir: Path) -> list:
    """Download the files that are not on disk yet. Returns an error message or None per file."""
    files_dir.mkdir(parents=True, exist_ok=True)

    def download(file) -> str | None:
        path = files_dir / file.file_name
        if path.exists():
            return None
        content, error = fetch(client, file.url)
        if content is not None:
            path.write_bytes(content)
        return error

    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        return list(tqdm(pool.map(download, files.itertuples()), "files", total=len(files)))


def main() -> None:
    config.setup_logging()
    catalog = pd.read_parquet(config.CATALOG_PATH)
    client = DaneGovClient()
    today = date.today()
    since = (today - timedelta(days=ACTIVE_DAYS)).isoformat()
    try:
        rows = [resource_row(item) for item in tqdm(client.iter_resources(since), "resources")]
    except RuntimeError as error:
        log.error("%s. Run download-latest again in a while.", error)
        sys.exit(1)
    resources = pd.DataFrame(rows)

    unknown = ~resources["dataset_id"].isin(catalog["dataset_id"])
    if unknown.any():
        log.warning("Skipping %d files of datasets newer than the catalog.", unknown.sum())
        log.warning("Run build-catalog first to include them.")
    price_lists = catalog.loc[is_price_list(catalog), "dataset_id"]
    price_list_files = resources[resources["dataset_id"].isin(price_lists)]
    latest = latest_per_dataset(price_list_files, today.isoformat())
    latest["file_name"] = [file_name(row.resource_id, row.format) for row in latest.itertuples()]
    latest["error"] = download_missing(client, latest, config.FILES_DIR)
    latest.to_parquet(config.LATEST_FILES_PATH, index=False)

    failed = latest["error"].notna().sum()
    saved_to = config.FILES_DIR.relative_to(config.PROJECT_ROOT)
    print(f"Latest files of {len(latest):,} price lists are in {saved_to}, {failed} failed")
