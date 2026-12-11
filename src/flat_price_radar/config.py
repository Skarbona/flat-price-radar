"""Project-wide paths and settings. Importing this module loads secrets from .env."""

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CATALOG_PATH = DATA_DIR / "catalog" / "datasets.parquet"
LATEST_FILES_PATH = DATA_DIR / "catalog" / "latest_files.parquet"
FILES_DIR = DATA_DIR / "files"

load_dotenv(PROJECT_ROOT / ".env", override=True)

DANE_GOV_API_URL = "https://api.dane.gov.pl/1.4"
USER_AGENT = "flat-price-radar/0.1 (+https://github.com/Skarbona/flat-price-radar)"
