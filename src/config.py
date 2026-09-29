from pathlib import Path

# Paths
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_SAMPLE_DIR: Path = DATA_DIR / "sample"
RAW_STORIES_PATH: Path = DATA_RAW_DIR / "stories.csv"
SAMPLE_STORIES_PATH: Path = DATA_SAMPLE_DIR / "stories_sample.csv"

MODELS_DIR: Path = ROOT_DIR / "models"
MODEL_PATH: Path = MODELS_DIR / "model.joblib"
PREVIOUS_MODEL_PATH: Path = MODELS_DIR / "previous_model.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
METRICS_HISTORY_PATH: Path = MODELS_DIR / "metrics_history.json"

STATIC_DIR: Path = ROOT_DIR / "static"
INDEX_HTML_PATH: Path = STATIC_DIR / "index.html"

# HN Algolia API Configuration
HN_API_BASE_URL: str = "https://hn.algolia.com/api/v1"
HN_SEARCH_STORIES_URL: str = f"{HN_API_BASE_URL}/search_by_date"
MAX_HITS_PER_PAGE: int = 1000
SETTLED_AGE_SECONDS: int = 172800  # 48 hours (48 * 3600)
REQUEST_DELAY_SECONDS: float = 1.0
TARGET_RAW_ROWS: int = 40000
SAMPLE_ROWS: int = 2000
MAX_RETRIES: int = 5
BACKOFF_FACTOR: float = 1.5

RAW_KEEP_FIELDS: list[str] = [
    "objectID",
    "title",
    "url",
    "author",
    "points",
    "num_comments",
    "created_at_i",
]

# Modeling & Feature Configuration
LABEL_THRESHOLD_POINTS: int = 50
TRAIN_SPLIT_RATIO: float = 0.8
RANDOM_SEED: int = 42

TFIDF_MAX_FEATURES: int = 20000
TFIDF_MIN_DF: int = 2
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
ASK_HN_DOMAIN: str = "ask_hn"

LOGREG_MAX_ITER: int = 1000
LOGREG_CLASS_WEIGHT: str = "balanced"
TOP_K_PRECISION: int = 100
PROMOTION_MIN_MARGIN: float = 0.01  # Require at least 1% relative AP gain to prevent churn

FEATURE_COLS: list[str] = [
    "title",
    "domain",
    "hour_utc",
    "dayofweek",
    "title_len_chars",
    "title_word_count",
    "is_ask",
    "is_show_hn",
]

# API Contract & Service Configuration
MODEL_VERSION: str = "0.1.0"
VERDICT_UNLIKELY_MAX: float = 0.15
VERDICT_BORDERLINE_MAX: float = 0.40
TITLE_MIN_LENGTH: int = 1
TITLE_MAX_LENGTH: int = 300
