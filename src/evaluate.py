"""Scoring and record-keeping shared by src/train.py and src/retrain.py.

Both entry points write to models/metrics.json and models/metrics_history.json,
so the code that builds those records lives here once. Two copies drift apart,
and a history file with two different entry shapes in it breaks the chart.
"""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import (
    METRICS_HISTORY_PATH,
    MODEL_VERSION,
    ROOT_DIR,
    TOP_K_PRECISION,
    TRAIN_SPLIT_RATIO,
    VERDICT_BORDERLINE_MAX,
    VERDICT_UNLIKELY_MAX,
)

UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def get_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def epoch_to_utc(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime(UTC_FORMAT)


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    k = min(TOP_K_PRECISION, len(y_proba))
    top_k = np.argsort(y_proba)[::-1][:k]
    return {
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision_at_top_100": float(y_true[top_k].mean()),
        "base_positive_rate": float(y_true.mean()),
    }


def summarize_scores(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, object]:
    bands = [
        ("unlikely", 0.0, VERDICT_UNLIKELY_MAX),
        ("borderline", VERDICT_UNLIKELY_MAX, VERDICT_BORDERLINE_MAX),
        ("likely", VERDICT_BORDERLINE_MAX, 1.1),
    ]
    buckets = []
    for name, low, high in bands:
        in_band = (y_proba >= low) & (y_proba < high)
        buckets.append(
            {
                "verdict": name,
                "share_of_submissions": float(in_band.mean()),
                "actual_frontpage_rate": float(y_true[in_band].mean()) if in_band.any() else 0.0,
            }
        )

    percentiles = list(range(0, 101, 5))
    return {
        "mean_predicted_score": float(y_proba.mean()),
        "verdict_buckets": buckets,
        "test_score_quantiles": {
            "percentile": percentiles,
            "score": [float(np.percentile(y_proba, p)) for p in percentiles],
        },
    }


def split_data(
    df: pd.DataFrame, split_ratio: float = TRAIN_SPLIT_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("created_at_i").reset_index(drop=True)
    cut = int(len(df) * split_ratio)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def build_metrics_payload(
    trained_on: Path,
    model_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    y_test: np.ndarray,
    y_proba: np.ndarray,
    train_rows: int,
    test_rows: int,
) -> dict[str, object]:
    return {
        "trained_on": str(trained_on),
        "model": model_metrics,
        "baseline_dummy": baseline_metrics,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "total_rows": train_rows + test_rows,
        **summarize_scores(y_test, y_proba),
    }


def build_history_entry(
    trained_on: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    challenger: dict[str, float],
    champion: dict[str, float] | None,
    baseline: dict[str, float],
    decision: str,
    reason: str,
) -> dict[str, object]:
    """One history record. src/train.py and src/retrain.py both append this shape."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime(UTC_FORMAT),
        "git_sha": get_git_sha(),
        "model_version": MODEL_VERSION,
        "trained_on": str(trained_on),
        "n_rows_total": len(train_df) + len(test_df),
        "n_rows_train": len(train_df),
        "n_rows_test": len(test_df),
        "test_window_start_utc": epoch_to_utc(test_df["created_at_i"].min()),
        "test_window_end_utc": epoch_to_utc(test_df["created_at_i"].max()),
        "challenger": challenger,
        "champion": champion,
        "baseline": baseline,
        "base_rate": challenger["base_positive_rate"],
        "decision": decision,
        "reason": reason,
    }


def append_history_entry(
    entry: dict[str, object], history_path: Path = METRICS_HISTORY_PATH
) -> list[dict[str, object]]:
    history: list[dict[str, object]] = []
    if history_path.exists():
        loaded = json.loads(history_path.read_text())
        if isinstance(loaded, list):
            history = loaded

    history.append(entry)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2))
    return history
