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
FLATS_PATH = DATA_DIR / "dataset" / "flats.parquet"
PRICES_PATH = DATA_DIR / "dataset" / "prices.parquet"
PUBLIC_RADAR_PATH = DATA_DIR / "dataset" / "radar.parquet"
PUBLIC_REPORT_PATH = DATA_DIR / "dataset" / "report.md"
LLM_CACHE_PATH = DATA_DIR / "valuations" / "llm_cache.jsonl"
LLM_KEPT_PATH = DATA_DIR / "valuations" / "llm_kept.json"
LLM_VALUATIONS_PATH = DATA_DIR / "valuations" / "llm.parquet"
RADAR_PATH = DATA_DIR / "valuations" / "radar.parquet"
FINE_TUNING_DIR = DATA_DIR / "fine_tuning"
HUNTER_MEMORY_PATH = DATA_DIR / "agent" / "memory.json"
REPORTS_DIR = DATA_DIR / "reports"

# The project follows one city's market; every other location is filtered out.
CITY = "Wrocław"

load_dotenv(PROJECT_ROOT / ".env", override=True)

DANE_GOV_API_URL = "https://api.dane.gov.pl/1.4"
GITHUB_URL = "https://github.com/Skarbona/flat-price-radar"
USER_AGENT = f"flat-price-radar/0.1 (+{GITHUB_URL})"
HF_DATASET_REPO = "skarbona/flat-price-radar"
HF_PROMPTS_REPO = "skarbona/flat-price-radar-prompts"
HF_VALUER_REPO = "skarbona/flat-price-radar-valuer"
HF_SPACE_REPO = "skarbona/flat-price-radar"
HF_STATE_REPO = "skarbona/flat-price-radar-state"
MODAL_APP = "flat-price-radar"
NTFY_URL = "https://ntfy.sh"


def setup_logging() -> None:
    # HTTP libraries log every request at INFO, thousands of lines per run that bury the
    # progress bars. So libraries only show warnings, and our own modules log at INFO.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("flat_price_radar").setLevel(logging.INFO)
