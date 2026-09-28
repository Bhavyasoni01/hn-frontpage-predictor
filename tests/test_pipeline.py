
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

from src.api import app
from src.config import (
    FEATURE_COLS,
    LABEL_THRESHOLD_POINTS,
    RANDOM_SEED,
    SAMPLE_STORIES_PATH,
    TRAIN_SPLIT_RATIO,
)
from src.features import build_features, build_pipeline
from src.train import split_data


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Load offline committed sample data."""
    assert SAMPLE_STORIES_PATH.exists(), f"Sample dataset not found at {SAMPLE_STORIES_PATH}"
    df = pd.read_csv(SAMPLE_STORIES_PATH)
    assert not df.empty, "Sample dataset is empty"
    return df


def test_feature_frame_columns_and_no_nulls(sample_data: pd.DataFrame) -> None:
    """Requirement 1: feature frame has expected columns and no nulls."""
    features = build_features(sample_data)
    assert list(features.columns) == FEATURE_COLS
    assert features.isnull().sum().sum() == 0
    assert len(features) == len(sample_data)


def test_split_strictly_chronological(sample_data: pd.DataFrame) -> None:
    """Requirement 2: split is strictly chronological with no train timestamp after any test."""
    train_df, test_df = split_data(sample_data, split_ratio=TRAIN_SPLIT_RATIO)
    assert not train_df.empty
    assert not test_df.empty

    max_train_ts = train_df["created_at_i"].max()
    min_test_ts = test_df["created_at_i"].min()

    assert max_train_ts <= min_test_ts, (
        f"Temporal leakage detected: max train timestamp {max_train_ts} > "
        f"min test timestamp {min_test_ts}"
    )


def test_pipeline_beats_baseline_on_average_precision(sample_data: pd.DataFrame) -> None:
    """Requirement 3: trained pipeline beats the stratified baseline on average precision."""
    train_df, test_df = split_data(sample_data, split_ratio=TRAIN_SPLIT_RATIO)

    X_train = build_features(train_df)
    y_train = (train_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int)

    X_test = build_features(test_df)
    y_test = (test_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int)

    # Train model pipeline
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_proba_model = pipeline.predict_proba(X_test)[:, 1]
    model_ap = average_precision_score(y_test, y_proba_model)

    # Train stratified dummy baseline
    baseline = DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)
    baseline.fit(X_train, y_train)
    y_proba_baseline = baseline.predict_proba(X_test)[:, 1]
    baseline_ap = average_precision_score(y_test, y_proba_baseline)

    assert model_ap > baseline_ap, (
        f"Model AP ({model_ap:.4f}) failed to beat baseline AP ({baseline_ap:.4f})"
    )


def test_predict_endpoint_returns_valid_probability() -> None:
    """Requirement 4: POST /predict returns a probability in [0, 1] for a known title."""
    payload = {
        "title": "Show HN: High performance web framework in Rust",
        "url": "https://github.com/example/framework",
        "hour_utc": 15,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "probability" in data
    assert "verdict" in data
    assert "model_version" in data

    prob = data["probability"]
    assert isinstance(prob, (int, float))
    assert 0.0 <= prob <= 1.0
    assert data["verdict"] in {"unlikely", "borderline", "likely"}


def test_predict_validation_errors() -> None:
    """Verify title length validation constraints."""
    with TestClient(app) as client:
        # Empty title
        res_empty = client.post("/predict", json={"title": ""})
        # Exceedingly long title (> 300 chars)
        res_long = client.post("/predict", json={"title": "A" * 301})

    assert res_empty.status_code == 422
    assert res_long.status_code == 422


def test_health_check() -> None:
    """Verify /health endpoint reports status and model load state.

    Uses TestClient as a context manager so the startup lifespan actually runs;
    without it the model is never preloaded and this test would depend on
    another test having populated the module-level cache first.
    """
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
