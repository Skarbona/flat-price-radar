"""Build a catalog of the developer price datasets published on dane.gov.pl."""

import logging

import pandas as pd
from tqdm import tqdm

from flat_price_radar import config
from flat_price_radar.dane_gov import DaneGovClient


def catalog_row(dataset: dict, institution: dict | None) -> dict:
    attributes = dataset["attributes"]
    source = attributes.get("source") or {}
    developer = (institution or {}).get("attributes", {})
    return {
        "dataset_id": int(dataset["id"]),
        "title": attributes["title"],
        "created": attributes.get("created"),
        "modified": attributes.get("modified"),
        "verified": attributes.get("verified"),
        "formats": ",".join(attributes.get("formats") or []),
        "source_type": source.get("type") or "manual",
        "update_frequency": attributes.get("update_frequency"),
        "license": attributes.get("license_name"),
        "developer_id": int(institution["id"]) if institution else None,
        "developer": developer.get("title"),
        "developer_city": developer.get("city"),
        "developer_postal_code": developer.get("postal_code"),
        "developer_website": developer.get("website"),
    }


def build_catalog(client: DaneGovClient) -> pd.DataFrame:
    datasets = client.iter_datasets(config.PRICE_DATASET_TITLE_PHRASE)
    rows = [catalog_row(dataset, institution) for dataset, institution in tqdm(datasets)]
    catalog = pd.DataFrame(rows)
    catalog["developer_id"] = catalog["developer_id"].astype("Int64")
    for column in ("created", "modified", "verified"):
        catalog[column] = pd.to_datetime(catalog[column], utc=True, format="ISO8601")
    return catalog


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    catalog = build_catalog(DaneGovClient())
    config.CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(config.CATALOG_PATH, index=False)
    saved_to = config.CATALOG_PATH.relative_to(config.PROJECT_ROOT)
    print(f"Saved {len(catalog):,} datasets to {saved_to}")
