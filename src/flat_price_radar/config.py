"""Project-wide paths and settings. Importing this module loads secrets from .env."""

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

load_dotenv(PROJECT_ROOT / ".env", override=True)

DANE_GOV_API_URL = "https://api.dane.gov.pl/1.4"
# Title recommended by the ministry's template. Datasets named differently are not matched.
PRICE_DATASET_TITLE = "Ceny ofertowe mieszkań dewelopera"
USER_AGENT = "flat-price-radar/0.1 (+https://github.com/Skarbona/flat-price-radar)"
