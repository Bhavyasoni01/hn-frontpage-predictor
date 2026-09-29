
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

from src.api import app
from src.config import (
    FEATURE_COLS,
    LABEL_THRESHOLD_POINTS,
    MODEL_VERSION,
    RANDOM_SEED,
    SAMPLE_STORIES_PATH,
    TRAIN_SPLIT_RATIO,
)
from src.features import build_features, build_pipeline
from src.train import append_metrics_history, split_data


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


def test_metrics_history_appends_without_losing_earlier_runs(tmp_path: Path) -> None:
    """Verify each evaluation is appended to the history rather than overwriting it."""
    history_path = tmp_path / "metrics_history.json"

    first = {
        "trained_on": "data/sample/stories_sample.csv",
        "total_rows": 2000,
        "train_rows": 1600,
        "test_rows": 400,
        "model": {"average_precision": 0.18},
        "baseline_dummy": {"average_precision": 0.07},
    }
    second = {**first, "trained_on": "data/raw/stories.csv", "total_rows": 40000}

    append_metrics_history(first, history_path)
    history = append_metrics_history(second, history_path)

    assert len(history) == 2
    assert json.loads(history_path.read_text()) == history
    assert history[0]["trained_on"] == "data/sample/stories_sample.csv"
    assert history[1]["total_rows"] == 40000
    assert history[0]["model"]["average_precision"] == 0.18
    for entry in history:
        assert entry["run_at"]
        assert entry["model_version"] == MODEL_VERSION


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


def test_retrain_gate_and_history_schema(tmp_path: Path) -> None:
    """Verify promotion gate runs offline on sample data and produces expected history schema."""
    from src.retrain import retrain_and_gate

    model_file = tmp_path / "model.joblib"
    prev_model_file = tmp_path / "previous_model.joblib"
    metrics_file = tmp_path / "metrics.json"
    history_file = tmp_path / "metrics_history.json"

    # Run 1: No champion exists -> challenger promoted as initial champion
    entry1 = retrain_and_gate(
        data_path=SAMPLE_STORIES_PATH,
        model_path=model_file,
        previous_model_path=prev_model_file,
        metrics_path=metrics_file,
        history_path=history_file,
        dry_run=False,
    )
    assert entry1["decision"] == "promoted"
    assert model_file.exists()
    assert history_file.exists()

    expected_keys = {
        "timestamp_utc",
        "git_sha",
        "model_version",
        "n_rows_total",
        "n_rows_train",
        "n_rows_test",
        "test_window_start_utc",
        "test_window_end_utc",
        "challenger",
        "champion",
        "baseline",
        "base_rate",
        "decision",
        "reason",
    }
    assert expected_keys.issubset(entry1.keys())

    # Run 2: Champion exists with same data/model -> challenger rejected (< 1% relative gain)
    entry2 = retrain_and_gate(
        data_path=SAMPLE_STORIES_PATH,
        model_path=model_file,
        previous_model_path=prev_model_file,
        metrics_path=metrics_file,
        history_path=history_file,
        dry_run=False,
    )
    assert entry2["decision"] == "rejected"
    assert "did not beat champion" in entry2["reason"]

    # History should now have 2 entries
    history_data = json.loads(history_file.read_text(encoding="utf-8"))
    assert len(history_data) == 2


def test_metrics_history_endpoint() -> None:
    """Verify GET /metrics/history returns valid list with schema fields."""
    with TestClient(app) as client:
        res = client.get("/metrics/history")
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
    if data:
        assert "timestamp_utc" in data[0]
        assert "challenger" in data[0]
        assert "decision" in data[0]


