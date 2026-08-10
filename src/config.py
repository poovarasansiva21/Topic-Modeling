from pathlib import Path

PROJECT_NAME = "Topic Modeling of Online Education using LDA"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42

MIN_TOPIC_COUNT = 2
MAX_TOPIC_COUNT = 20

TEXT_COLUMN = "text"
SOURCE_COLUMN = "source"
DATE_COLUMN = "date"