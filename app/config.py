"""Central configuration for paths, ML thresholds, and service defaults."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATASET_PATH = DATA_DIR / "news_dataset.csv"
HISTORY_DB_PATH = DATA_DIR / "history.db"
MODEL_PATH = MODELS_DIR / "fake_news_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_API_URL = f"http://{DEFAULT_API_HOST}:{DEFAULT_API_PORT}"
DEFAULT_STREAMLIT_PORT = 8501

FAKE_LABEL = 1
REAL_LABEL = 0

UNCERTAIN_LOW = 0.40
UNCERTAIN_HIGH = 0.60
MIN_RECOMMENDED_WORDS = 10
