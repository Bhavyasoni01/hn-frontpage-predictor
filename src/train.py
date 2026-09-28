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


def compute_metrics(y_true: pd.Series | np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute required metrics: average precision, ROC-AUC, precision@100, base rate."""
    y_true_arr = np.asarray(y_true)
    ap = float(average_precision_score(y_true_arr, y_proba))
    roc = float(roc_auc_score(y_true_arr, y_proba))

    k = min(TOP_K_PRECISION, len(y_proba))
    if k > 0:
        top_k_indices = np.argsort(y_proba)[::-1][:k]
        p_at_k = float(np.mean(y_true_arr[top_k_indices]))
    else:
        p_at_k = 0.0

    base_rate = float(np.mean(y_true_arr))

    return {
        "average_precision": ap,
        "roc_auc": roc,
        "precision_at_top_100": p_at_k,
        "base_positive_rate": base_rate,
    }


def verdict_buckets(
    y_true: pd.Series | np.ndarray, y_proba: np.ndarray
) -> list[dict[str, float | str]]:
    """Share of test rows and the *actual* front-page rate inside each verdict band.

    The model is fit with class_weight="balanced", so its output is a ranking score,
    not a calibrated P(front page). This records what each band really means so the
    UI and README can report it honestly instead of implying calibration.
    """
    y_true_arr = np.asarray(y_true)
    bands: list[tuple[str, float, float]] = [
        ("unlikely", -np.inf, VERDICT_UNLIKELY_MAX),
        ("borderline", VERDICT_UNLIKELY_MAX, VERDICT_BORDERLINE_MAX),
        ("likely", VERDICT_BORDERLINE_MAX, np.inf),
    ]
    out: list[dict[str, float | str]] = []
    for name, low, high in bands:
        mask = (y_proba >= low) & (y_proba < high)
        out.append(
            {
                "verdict": name,
                "share_of_submissions": float(np.mean(mask)),
                "actual_frontpage_rate": float(np.mean(y_true_arr[mask])) if mask.any() else 0.0,
            }
        )
    return out


def score_quantiles(y_proba: np.ndarray) -> dict[str, list[float]]:
    """Score cut points at every 5th percentile, so a score can be ranked against reality."""
    pcts = list(range(0, 101, 5))
    return {
        "percentile": [float(p) for p in pcts],
        "score": [float(np.percentile(y_proba, p)) for p in pcts],
    }


def split_data(
    df: pd.DataFrame, split_ratio: float = TRAIN_SPLIT_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort chronologically by created_at_i; oldest split_ratio is train, newest is test."""
    sorted_df = df.sort_values("created_at_i", ascending=True).reset_index(drop=True)
    split_idx = int(len(sorted_df) * split_ratio)
    train_df = sorted_df.iloc[:split_idx].reset_index(drop=True)
    test_df = sorted_df.iloc[split_idx:].reset_index(drop=True)
    return train_df, test_df


def train_and_evaluate(
    input_path: Path,
    model_output_path: Path = MODEL_PATH,
    metrics_output_path: Path = METRICS_PATH,
) -> dict[str, object]:
    """Fit model and baseline, evaluate on chronological split, and save artifacts."""
    df = pd.read_csv(input_path)
    if "points" not in df.columns or "created_at_i" not in df.columns:
        msg = f"Input file {input_path} missing required columns 'points' or 'created_at_i'"
        raise ValueError(msg)

    # Drop null points if any
    df = df.dropna(subset=["points"]).reset_index(drop=True)

    train_df, test_df = split_data(df, split_ratio=TRAIN_SPLIT_RATIO)

    X_train = build_features(train_df)
    y_train = (train_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int)

    X_test = build_features(test_df)
    y_test = (test_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int)

    # Fit real model pipeline
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_proba_model = pipeline.predict_proba(X_test)[:, 1]
    model_metrics = compute_metrics(y_test, y_proba_model)

    # Fit baseline DummyClassifier (stratified)
    baseline = DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)
    baseline.fit(X_train, y_train)

    y_proba_baseline = baseline.predict_proba(X_test)[:, 1]
    baseline_metrics = compute_metrics(y_test, y_proba_baseline)

    results: dict[str, object] = {
        "trained_on": str(input_path),
        "model": model_metrics,
        "baseline_dummy": baseline_metrics,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "total_rows": len(df),
        "mean_predicted_score": float(np.mean(y_proba_model)),
        "verdict_buckets": verdict_buckets(y_test, y_proba_model),
        "test_score_quantiles": score_quantiles(y_proba_model),
    }

    # Save artifacts
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_output_path)

    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print comparison table
    print("\n" + "=" * 60)
    print(f"{'Metric':<25} | {'Model (Logistic)':<15} | {'Baseline (Dummy)':<15}")
    print("-" * 60)
    print(
        f"{'Average Precision (PR)':<25} | "
        f"{model_metrics['average_precision']:<15.4f} | "
        f"{baseline_metrics['average_precision']:<15.4f}"
    )
    print(
        f"{'ROC-AUC':<25} | "
        f"{model_metrics['roc_auc']:<15.4f} | "
        f"{baseline_metrics['roc_auc']:<15.4f}"
    )
    print(
        f"{'Precision@top-100':<25} | "
        f"{model_metrics['precision_at_top_100']:<15.4f} | "
        f"{baseline_metrics['precision_at_top_100']:<15.4f}"
    )
    print(
        f"{'Base Positive Rate':<25} | "
        f"{model_metrics['base_positive_rate']:<15.4f} | "
        f"{baseline_metrics['base_positive_rate']:<15.4f}"
    )
    print("=" * 60)
    print(f"Trained on {input_path} ({len(df)} rows)")

    # What the verdict bands actually mean. The scores are ranking scores, not
    # calibrated probabilities, so report the real front-page rate inside each band.
    base = model_metrics["base_positive_rate"]
    print(f"\n{'Verdict band':<14} | {'% of posts':<11} | {'actual FP rate':<14} | lift")
    print("-" * 60)
    for b in results["verdict_buckets"]:
        rate = b["actual_frontpage_rate"]
        lift = rate / base if base else 0.0
        print(f"{b['verdict']:<14} | {b['share_of_submissions']:<11.1%} | {rate:<14.1%} | {lift:.1f}x")
    print(
        f"\nMean predicted score {results['mean_predicted_score']:.3f} vs true base rate "
        f"{base:.3f} — scores rank well but are NOT calibrated probabilities."
    )
    print("=" * 60)
    print(f"Artifacts saved: {model_output_path} and {metrics_output_path}\n")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train model on HN stories and evaluate.")
    parser.add_argument(
        "--input",
        type=Path,
        default=SAMPLE_STORIES_PATH if not RAW_STORIES_PATH.exists() else RAW_STORIES_PATH,
        help="Input CSV path (raw or sample).",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=MODEL_PATH,
        help="Output path for fitted model joblib.",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=METRICS_PATH,
        help="Output path for evaluation metrics JSON.",
    )
    args = parser.parse_args()

    train_and_evaluate(
        input_path=args.input,
        model_output_path=args.model_output,
        metrics_output_path=args.metrics_output,
    )


if __name__ == "__main__":
    main()
