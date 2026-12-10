"""Build a catalog of every dataset on dane.gov.pl, joined with its publisher."""

import html
import logging
import re
import sys

import pandas as pd
from tqdm import tqdm

from flat_price_radar import config
from flat_price_radar.dane_gov import DaneGovClient

log = logging.getLogger(__name__)


def plain_text(value: str | None) -> str:
    without_tags = re.sub(r"<[^>]+>", " ", value or "")
    return " ".join(html.unescape(without_tags).split())


def institution_id_of(dataset: dict) -> str | None:
    relationship = dataset.get("relationships", {}).get("institution", {})
    return (relationship.get("data") or {}).get("id")


def catalog_row(dataset: dict, institution: dict | None) -> dict:
    attributes = dataset["attributes"]
    source = attributes.get("source") or {}
    publisher = (institution or {}).get("attributes", {})
    return {
        "dataset_id": int(dataset["id"]),
        "title": attributes["title"],
        "notes": plain_text(attributes.get("notes")),
        "keywords": ", ".join(attributes.get("keywords") or []),
        "created": attributes.get("created"),
        "modified": attributes.get("modified"),
        "verified": attributes.get("verified"),
        "resource_modified": attributes.get("resource_modified"),
        "formats": ",".join(attributes.get("formats") or []),
        "source_type": source.get("type") or "manual",
        "update_frequency": attributes.get("update_frequency"),
        "license": attributes.get("license_name"),
        "institution_id": int(institution["id"]) if institution else None,
        "institution": publisher.get("title"),
        "institution_type": publisher.get("institution_type"),
        "institution_city": publisher.get("city"),
        "institution_postal_code": publisher.get("postal_code"),
        "institution_website": publisher.get("website"),
    }


def build_catalog(client: DaneGovClient) -> pd.DataFrame:
    institutions = {item["id"]: item for item in tqdm(client.iter_institutions(), "institutions")}
    rows = [
        catalog_row(dataset, institutions.get(institution_id_of(dataset)))
        for dataset in tqdm(client.iter_datasets(), "datasets")
    ]
    catalog = pd.DataFrame(rows)
    catalog["institution_id"] = catalog["institution_id"].astype("Int64")
    for column in ("created", "modified", "verified", "resource_modified"):
        catalog[column] = pd.to_datetime(catalog[column], utc=True, format="ISO8601")
    return catalog


def is_price_list(catalog: pd.DataFrame) -> pd.Series:
    """Developer accounts, plus the few developers registered as ordinary companies."""
    from_developer = catalog["institution_type"] == "developer"
    titled_as_price_list = catalog["title"].str.contains("ceny ofertowe", case=False)
    cites_art_19b = catalog["notes"].str.contains("19b", regex=False)
    return from_developer | titled_as_price_list | cites_art_19b


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        catalog = build_catalog(DaneGovClient())
    except RuntimeError as error:
        log.error("%s. Finished pages are cached, run build-catalog again to resume.", error)
        sys.exit(1)
    config.CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(config.CATALOG_PATH, index=False)
    saved_to = config.CATALOG_PATH.relative_to(config.PROJECT_ROOT)
    print(f"Saved {len(catalog):,} datasets to {saved_to}")
