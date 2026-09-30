
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src.api import app
from src.config import (
    FEATURE_COLS,
    LABEL_THRESHOLD_POINTS,
    MODEL_VERSION,
    RANDOM_SEED,
    ROOT_DIR,
    SAMPLE_STORIES_PATH,
    TRAIN_SPLIT_RATIO,
)
from src.evaluate import append_history_entry, split_data
from src.features import build_features, build_pipeline
from src.retrain import decide, retrain_and_gate


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Load offline committed sample data."""
    assert SAMPLE_STORIES_PATH.exists(), f"Sample dataset not found at {SAMPLE_STORIES_PATH}"
    df = pd.read_csv(SAMPLE_STORIES_PATH)
    assert not df.empty, "Sample dataset is empty"
    return df


def run_training(input_path: Path, tmp_path: Path, history_path: Path) -> None:
    """Run src/train.py as a subprocess.

    It is a plain top-to-bottom script with nothing importable in it, so this is
    the only way to exercise it.
    """
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "--input",
            str(input_path),
            "--model-output",
            str(tmp_path / "model.joblib"),
            "--metrics-output",
            str(tmp_path / "metrics.json"),
            "--history-output",
            str(history_path),
        ],
        cwd=ROOT_DIR,
        check=True,
        capture_output=True,
    )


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

    first = {"timestamp_utc": "2026-01-01T00:00:00Z", "decision": "trained"}
    second = {"timestamp_utc": "2026-01-02T00:00:00Z", "decision": "promoted"}

    append_history_entry(first, history_path)
    history = append_history_entry(second, history_path)

    assert history == [first, second]
    assert json.loads(history_path.read_text()) == [first, second]


def test_train_and_retrain_write_the_same_history_schema(tmp_path: Path) -> None:
    """Both writers append to models/metrics_history.json, so their entries must match.

    A mismatch corrupts the history and breaks the chart that reads it.
    """
    train_history = tmp_path / "train_history.json"
    run_training(SAMPLE_STORIES_PATH, tmp_path, train_history)

    gate_entry = retrain_and_gate(
        data_path=SAMPLE_STORIES_PATH,
        model_path=tmp_path / "champion.joblib",
        previous_model_path=tmp_path / "previous.joblib",
        metrics_path=tmp_path / "gate_metrics.json",
        history_path=tmp_path / "gate_history.json",
    )

    train_entry = json.loads(train_history.read_text())[-1]
    assert set(train_entry) == set(gate_entry)
    assert train_entry["model_version"] == MODEL_VERSION
    assert train_entry["decision"] == "trained"
    assert train_entry["champion"] is None


def test_gate_promotes_a_clearly_better_challenger() -> None:
    """A challenger well past the 1% margin wins."""
    decision, reason = decide(
        challenger_ap=0.20, champion_ap=0.10, baseline_ap=0.07, champion_note=""
    )
    assert decision == "promoted"
    assert "beat champion" in reason


def test_gate_keeps_the_champion_when_the_challenger_is_worse() -> None:
    """A challenger below the champion loses even though it clears the baseline."""
    decision, reason = decide(
        challenger_ap=0.08, champion_ap=0.15, baseline_ap=0.07, champion_note=""
    )
    assert decision == "rejected"
    assert "did not beat champion" in reason


def test_gate_rejects_a_challenger_at_the_baseline_floor() -> None:
    """The baseline floor is checked first: beating a bad champion is not enough.

    Here the challenger would easily clear the champion's 0.01, but it only matches
    a stratified coin flip, so it must not be promoted.
    """
    decision, reason = decide(
        challenger_ap=0.07, champion_ap=0.01, baseline_ap=0.07, champion_note=""
    )
    assert decision == "rejected"
    assert "failed to beat baseline" in reason


def test_gate_replaces_a_weak_champion_on_disk(tmp_path: Path) -> None:
    """End-to-end promotion: the files actually move, not just the decision string."""
    model_file = tmp_path / "model.joblib"
    previous_file = tmp_path / "previous_model.joblib"

    train_df, _ = split_data(pd.read_csv(SAMPLE_STORIES_PATH))
    weak_champion = DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)
    weak_champion.fit(
        build_features(train_df),
        (train_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int),
    )
    joblib.dump(weak_champion, model_file)

    entry = retrain_and_gate(
        data_path=SAMPLE_STORIES_PATH,
        model_path=model_file,
        previous_model_path=previous_file,
        metrics_path=tmp_path / "metrics.json",
        history_path=tmp_path / "history.json",
    )

    assert entry["decision"] == "promoted"
    assert entry["champion"]["average_precision"] < entry["challenger"]["average_precision"]
    assert previous_file.exists(), "the displaced champion should be kept for rollback"
    assert isinstance(joblib.load(model_file), Pipeline)


def test_retrain_gate_and_history_schema(tmp_path: Path) -> None:
    """Verify promotion gate runs offline on sample data and produces expected history schema."""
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

    # A promotion must leave metrics.json complete: the UI reads these keys.
    promoted_metrics = json.loads(metrics_file.read_text())
    assert {"mean_predicted_score", "verdict_buckets", "test_score_quantiles"}.issubset(
        promoted_metrics
    )

    # Run 2: Champion exists with same data/model -> challenger rejected (< 1% relative gain)
    champion_bytes = model_file.read_bytes()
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
    assert model_file.read_bytes() == champion_bytes, "a rejection must not touch the champion"

    # History should now have 2 entries
    history_data = json.loads(history_file.read_text(encoding="utf-8"))
    assert len(history_data) == 2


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


def test_metrics_history_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GET /metrics/history serves the recorded history file."""
    history_path = tmp_path / "metrics_history.json"
    recorded = [
        {
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "challenger": {"average_precision": 0.13},
            "champion": None,
            "decision": "trained",
        }
    ]
    history_path.write_text(json.dumps(recorded))
    monkeypatch.setattr("src.api.METRICS_HISTORY_PATH", history_path)

    with TestClient(app) as client:
        res = client.get("/metrics/history")

    assert res.status_code == 200
    assert isinstance(res.json(), list)
    assert res.json() == recorded


def test_metrics_history_endpoint_returns_a_list_when_there_is_no_usable_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chart maps over this response, so it must stay a list on a fresh clone."""
    missing = tmp_path / "missing.json"
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json")

    for path in (missing, corrupt):
        monkeypatch.setattr("src.api.METRICS_HISTORY_PATH", path)
        with TestClient(app) as client:
            res = client.get("/metrics/history")
        assert res.status_code == 200
        assert res.json() == []
