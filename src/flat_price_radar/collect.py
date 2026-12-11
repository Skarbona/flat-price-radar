"""Add every price file published since the last run to the city's price history."""

import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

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
# Remembers the newest file listed by the last run.
STATE_PATH = config.HISTORY_DIR / "collect.json"


def add_files(client: DaneGovClient, history: History, files: pd.DataFrame, save_to: Path) -> int:
    """Read the files into the history, keeping their rows in the city. Returns failed downloads."""
    failed = 0
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool, tqdm(total=len(files), desc="files") as bar:
        for start in range(0, len(files), BATCH_SIZE):
            batch = list(files.iloc[start : start + BATCH_SIZE].itertuples())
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
            history.save(save_to)
    return failed


def main() -> None:
    config.setup_logging()
    history = History.load(config.HISTORY_DIR)
    if not history.files:
        log.error("The history is empty, run backfill-history first.")
        sys.exit(1)
    if STATE_PATH.exists():
        after_id = json.loads(STATE_PATH.read_text())["after_id"]
    else:
        after_id = max(history.processed)  # the newest file backfill-history read

    client = DaneGovClient()
    try:
        listed = [resource_row(item) for item in tqdm(client.iter_resources_after(after_id), "new")]
    except RuntimeError as error:
        log.error("%s. Run collect again in a while.", error)
        sys.exit(1)
    if not listed:
        print("No new files since the last run")
        return
    resources = pd.DataFrame(listed)

    catalog = pd.read_parquet(config.CATALOG_PATH)
    # Public bodies publish on the same portal. Datasets missing from the catalog are read
    # anyway, because a developer may have opened them today.
    other_datasets = catalog.loc[~is_price_list(catalog), "dataset_id"]
    todo = resources[
        (resources["data_date"] <= date.today().isoformat())
        & ~resources["dataset_id"].isin(other_datasets)
        & ~resources["resource_id"].isin(history.processed)
    ]
    files_before, rows_before = len(history.files), len(history.rows)
    failed = add_files(client, history, todo, config.HISTORY_DIR)
    STATE_PATH.write_text(json.dumps({"after_id": int(resources["resource_id"].max())}))

    print(f"{len(resources):,} new files on the portal, {len(todo):,} to read, {failed} failed")
    recorded, new_rows = len(history.files) - files_before, len(history.rows) - rows_before
    print(f"{recorded:,} from datasets in {config.CITY}, {new_rows:,} new rows in the history")
