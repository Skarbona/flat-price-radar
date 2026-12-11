"""Project-wide paths and settings. Importing this module loads secrets from .env."""

import logging
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CATALOG_PATH = DATA_DIR / "catalog" / "datasets.parquet"
LATEST_FILES_PATH = DATA_DIR / "catalog" / "latest_files.parquet"
FILES_DIR = DATA_DIR / "files"
HISTORY_DIR = DATA_DIR / "history"
MAPPINGS_PATH = DATA_DIR / "normalized" / "mappings.json"
OFFERS_PATH = DATA_DIR / "normalized" / "offers.parquet"

# The project follows one city's market; every other location is filtered out.
CITY = "Wrocław"

load_dotenv(PROJECT_ROOT / ".env", override=True)

DANE_GOV_API_URL = "https://api.dane.gov.pl/1.4"
USER_AGENT = "flat-price-radar/0.1 (+https://github.com/Skarbona/flat-price-radar)"


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # httpx logs every request at INFO: thousands of lines per run that bury the progress bars.
    logging.getLogger("httpx").setLevel(logging.WARNING)
