"""Rebuild the city's price history from the dane.gov.pl archive, one snapshot per week."""

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
from tqdm import tqdm

from flat_price_radar import config
from flat_price_radar.catalog import is_price_list
from flat_price_radar.dane_gov import DaneGovClient
from flat_price_radar.history import History
from flat_price_radar.latest_files import DOWNLOAD_WORKERS, fetch, resource_row
from flat_price_radar.locations import rows_in_city
from flat_price_radar.readers import UnreadableFile, read_price_file

log = logging.getLogger(__name__)

# Progress is saved after every batch, so an interrupted run loses at most one batch of work.
BATCH_SIZE = 500


def developers_in_city(latest: pd.DataFrame, catalog: pd.DataFrame) -> set[int]:
    """Developers whose newest files, saved by download-latest, list properties in the city."""
    datasets = set()
    downloaded = latest[latest["error"].isna()]
    for file in tqdm(downloaded.itertuples(), "latest files", total=len(downloaded)):
        try:
            table = read_price_file((config.FILES_DIR / file.file_name).read_bytes())
        except UnreadableFile:
            continue
        if not rows_in_city(table, config.CITY).empty:
            datasets.add(file.dataset_id)
    return set(catalog.loc[catalog["dataset_id"].isin(datasets), "institution_id"].dropna())


def weekly_snapshots(resources: pd.DataFrame, today: str) -> pd.DataFrame:
    """The last file of every week of every dataset: a seventh of the files, enough for trends."""
    dated = resources[resources["data_date"] <= today]
    week = pd.to_datetime(dated["data_date"]).dt.to_period("W")
    ordered = dated.assign(week=week).sort_values(["dataset_id", "data_date", "resource_id"])
    return ordered.groupby(["dataset_id", "week"]).tail(1).drop(columns="week")


def main() -> None:
    config.setup_logging()
    catalog = pd.read_parquet(config.CATALOG_PATH)
    developers = developers_in_city(pd.read_parquet(config.LATEST_FILES_PATH), catalog)
    # All their datasets, also finished investments and datasets opened for a single update.
    price_lists = catalog[is_price_list(catalog)]
    datasets = price_lists.loc[price_lists["institution_id"].isin(developers), "dataset_id"]
    log.info(
        "%d developers sell in %s, they have %d datasets",
        len(developers),
        config.CITY,
        len(datasets),
    )

    client = DaneGovClient()
    try:
        resources = pd.DataFrame(
            resource_row(resource)
            for dataset_id in tqdm(datasets.tolist(), "datasets")
            for resource in client.iter_dataset_resources(dataset_id)
        )
    except RuntimeError as error:
        log.error("%s. Listed pages are cached, run backfill-history again to resume.", error)
        sys.exit(1)
    snapshots = weekly_snapshots(resources, date.today().isoformat())

    history = History.load(config.HISTORY_DIR)
    todo = snapshots[~snapshots["resource_id"].isin(history.processed)]
    log.info("%d files, %d weekly snapshots, %d to read", len(resources), len(snapshots), len(todo))
    failed = 0
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool, tqdm(total=len(todo), desc="files") as bar:
        for start in range(0, len(todo), BATCH_SIZE):
            batch = list(todo.iloc[start : start + BATCH_SIZE].itertuples())
            downloads = pool.map(lambda file: fetch(client, file.url), batch)
            for file, (content, error) in zip(batch, downloads, strict=True):
                bar.update()
                if error:
                    failed += 1
                    continue
                try:
                    table = read_price_file(content)
                except UnreadableFile as problem:
                    history.add(
                        file.resource_id, file.dataset_id, file.data_date, None, str(problem)
                    )
                    continue
                rows = rows_in_city(table, config.CITY)
                history.add(file.resource_id, file.dataset_id, file.data_date, rows)
            history.save(config.HISTORY_DIR)

    saved_to = config.HISTORY_DIR.relative_to(config.PROJECT_ROOT)
    print(f"{len(history.files):,} files and {len(history.rows):,} distinct rows in {saved_to}")
    print(f"{failed} downloads failed, run backfill-history again to retry them")
