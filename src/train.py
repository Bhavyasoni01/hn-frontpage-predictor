import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import (
    LABEL_THRESHOLD_POINTS,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    RAW_STORIES_PATH,
    SAMPLE_STORIES_PATH,
    TOP_K_PRECISION,
    TRAIN_SPLIT_RATIO,
    VERDICT_BORDERLINE_MAX,
    VERDICT_UNLIKELY_MAX,
)
from src.features import build_features, build_pipeline


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    k = min(TOP_K_PRECISION, len(y_proba))
    top_k = np.argsort(y_proba)[::-1][:k]
    return {
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision_at_top_100": float(y_true[top_k].mean()),
        "base_positive_rate": float(y_true.mean()),
    }


def split_data(
    df: pd.DataFrame, split_ratio: float = TRAIN_SPLIT_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("created_at_i").reset_index(drop=True)
    cut = int(len(df) * split_ratio)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def train_and_evaluate(
    input_path: Path,
    model_output_path: Path = MODEL_PATH,
    metrics_output_path: Path = METRICS_PATH,
) -> dict[str, object]:
    df = pd.read_csv(input_path).dropna(subset=["points"]).reset_index(drop=True)
    train_df, test_df = split_data(df)

    X_train = build_features(train_df)
    X_test = build_features(test_df)
    y_train = (train_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int).to_numpy()
    y_test = (test_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int).to_numpy()

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    baseline = DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)
    baseline.fit(X_train, y_train)
    y_proba_baseline = baseline.predict_proba(X_test)[:, 1]

    model_metrics = compute_metrics(y_test, y_proba)
    baseline_metrics = compute_metrics(y_test, y_proba_baseline)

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
                "actual_frontpage_rate": float(y_test[in_band].mean()) if in_band.any() else 0.0,
            }
        )

    percentiles = list(range(0, 101, 5))
    results: dict[str, object] = {
        "trained_on": str(input_path),
        "model": model_metrics,
        "baseline_dummy": baseline_metrics,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "total_rows": len(df),
        "mean_predicted_score": float(y_proba.mean()),
        "verdict_buckets": buckets,
        "test_score_quantiles": {
            "percentile": percentiles,
            "score": [float(np.percentile(y_proba, p)) for p in percentiles],
        },
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_output_path)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(results, indent=2))

    base = model_metrics["base_positive_rate"]
    print(f"\n{input_path}: {len(train_df)} train / {len(test_df)} test rows\n")
    print(f"{'metric':<24}{'model':>10}{'baseline':>10}")
    for key in ["average_precision", "roc_auc", "precision_at_top_100", "base_positive_rate"]:
        print(f"{key:<24}{model_metrics[key]:>10.4f}{baseline_metrics[key]:>10.4f}")

    print(f"\n{'verdict':<14}{'share':>10}{'actual':>10}{'lift':>8}")
    for b in buckets:
        rate, share = b["actual_frontpage_rate"], b["share_of_submissions"]
        print(f"{b['verdict']:<14}{share:>10.1%}{rate:>10.1%}{rate / base:>7.1f}x")

    print(f"\nmean score {y_proba.mean():.3f} vs base rate {base:.3f} (scores rank, not calibrated)")
    print(f"saved {model_output_path} and {metrics_output_path}\n")
    return results


def main() -> None:
    default_input = RAW_STORIES_PATH if RAW_STORIES_PATH.exists() else SAMPLE_STORIES_PATH
    parser = argparse.ArgumentParser(description="Train and evaluate the front page model.")
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--model-output", type=Path, default=MODEL_PATH)
    parser.add_argument("--metrics-output", type=Path, default=METRICS_PATH)
    args = parser.parse_args()

    train_and_evaluate(args.input, args.model_output, args.metrics_output)


if __name__ == "__main__":
    main()
