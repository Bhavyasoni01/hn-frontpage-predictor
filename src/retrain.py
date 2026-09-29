import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import (
    LABEL_THRESHOLD_POINTS,
    METRICS_HISTORY_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PREVIOUS_MODEL_PATH,
    PROMOTION_MIN_MARGIN,
    RANDOM_SEED,
    RAW_STORIES_PATH,
    ROOT_DIR,
    SAMPLE_STORIES_PATH,
    TOP_K_PRECISION,
)
from src.features import build_features, build_pipeline
from src.train import split_data


def get_git_sha() -> str:
    """Return short commit SHA or 'unknown' if git is not available."""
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


def evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Calculate key ranking metrics on evaluation set."""
    ap = float(average_precision_score(y_true, y_proba))
    roc = float(roc_auc_score(y_true, y_proba))

    k = min(TOP_K_PRECISION, len(y_proba))
    if k > 0:
        top_k_indices = np.argsort(y_proba)[::-1][:k]
        p_at_k = float(np.mean(y_true[top_k_indices]))
    else:
        p_at_k = 0.0

    return {
        "average_precision": round(ap, 4),
        "roc_auc": round(roc, 4),
        "precision_at_100": round(p_at_k, 4),
    }


def load_metrics_history(history_path: Path = METRICS_HISTORY_PATH) -> list[dict[str, object]]:
    """Load existing metrics history JSON array."""
    if not history_path.exists():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return []


def append_history_entry(
    entry: dict[str, object], history_path: Path = METRICS_HISTORY_PATH
) -> None:
    """Append a single run record to the metrics history file."""
    history = load_metrics_history(history_path)
    history.append(entry)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def retrain_and_gate(
    data_path: Path = RAW_STORIES_PATH,
    model_path: Path = MODEL_PATH,
    previous_model_path: Path = PREVIOUS_MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    history_path: Path = METRICS_HISTORY_PATH,
    dry_run: bool = False,
) -> dict[str, object]:
    """Evaluate current champion, train challenger, apply promotion gate, and update artifacts."""
    if not data_path.exists():
        if SAMPLE_STORIES_PATH.exists():
            data_path = SAMPLE_STORIES_PATH
        else:
            raise FileNotFoundError(f"Dataset not found at {data_path}")

    # 1. Load data chronologically (oldest 80% train, newest 20% test)
    df = pd.read_csv(data_path).dropna(subset=["points"]).reset_index(drop=True)
    train_df, test_df = split_data(df)

    t_start = datetime.fromtimestamp(test_df["created_at_i"].min(), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    t_end = datetime.fromtimestamp(test_df["created_at_i"].max(), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )

    X_train = build_features(train_df)
    y_train = (train_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int).to_numpy()
    X_test = build_features(test_df)
    y_test = (test_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int).to_numpy()

    base_rate = float(np.mean(y_test))

    # 2. Evaluate existing champion on the exact same test window
    champion = None
    champion_metrics: dict[str, float] | None = None
    if model_path.exists():
        try:
            champion = joblib.load(model_path)
            champion_proba = champion.predict_proba(X_test)[:, 1]
            champion_metrics = evaluate_predictions(y_test, champion_proba)
        except (OSError, ValueError, TypeError, KeyError) as e:
            print(f"Warning: Failed to evaluate existing champion: {e}")
            champion = None

    # 3. Train challenger on the training split using existing build_pipeline()
    challenger = build_pipeline()
    challenger.fit(X_train, y_train)
    challenger_proba = challenger.predict_proba(X_test)[:, 1]
    challenger_metrics = evaluate_predictions(y_test, challenger_proba)

    # 4. Fit stratified DummyClassifier baseline as sanity floor
    dummy = DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)
    dummy.fit(X_train, y_train)
    dummy_proba = dummy.predict_proba(X_test)[:, 1]
    dummy_metrics = evaluate_predictions(y_test, dummy_proba)
    dummy_ap = dummy_metrics["average_precision"]

    # 5. Promotion decision
    # A 1% margin exists so ordinary run-to-run noise doesn't cause pointless model churn.
    chall_ap = challenger_metrics["average_precision"]

    if champion is None or champion_metrics is None:
        decision = "promoted"
        reason = "no existing champion found; promoted initial model"
        relative_gain = 0.0
    elif chall_ap <= dummy_ap:
        decision = "rejected"
        reason = f"challenger AP {chall_ap:.4f} failed to beat baseline AP {dummy_ap:.4f}"
        champ_ap = champion_metrics["average_precision"]
        relative_gain = (chall_ap - champ_ap) / champ_ap if champ_ap > 0 else 0.0
    else:
        champ_ap = champion_metrics["average_precision"]
        relative_gain = (chall_ap - champ_ap) / champ_ap if champ_ap > 0 else 0.0
        if relative_gain >= PROMOTION_MIN_MARGIN:
            decision = "promoted"
            reason = (
                f"challenger AP {chall_ap:.4f} beat champion AP {champ_ap:.4f} "
                f"by >1% margin (relative gain: {relative_gain:+.2%})"
            )
        else:
            decision = "rejected"
            reason = (
                f"challenger AP {chall_ap:.4f} did not beat champion AP {champ_ap:.4f} "
                f"by >1% margin (relative gain: {relative_gain:+.2%})"
            )

    # Prepare history record
    git_sha = get_git_sha()
    now_utc = datetime.now(timezone.utc)
    entry = {
        "timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "model_version": f"{now_utc.strftime('%Y-%m-%d')}-{git_sha}",
        "n_rows_total": len(df),
        "n_rows_train": len(train_df),
        "n_rows_test": len(test_df),
        "test_window_start_utc": t_start,
        "test_window_end_utc": t_end,
        "challenger": challenger_metrics,
        "champion": champion_metrics if champion_metrics is not None else challenger_metrics,
        "baseline": {"average_precision": dummy_ap},
        "base_rate": round(base_rate, 4),
        "decision": decision,
        "reason": reason,
    }

    # 6. Apply promotions or keep champion
    if not dry_run:
        if decision == "promoted":
            # Backup current champion to previous_model.joblib
            if model_path.exists():
                previous_model_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(model_path, previous_model_path)

            # Overwrite active model
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(challenger, model_path)

            # Refresh models/metrics.json with challenger results
            metrics_payload = {
                "trained_on": str(data_path),
                "model": {
                    "average_precision": challenger_metrics["average_precision"],
                    "roc_auc": challenger_metrics["roc_auc"],
                    "precision_at_top_100": challenger_metrics["precision_at_100"],
                    "base_positive_rate": round(base_rate, 6),
                },
                "baseline_dummy": {
                    "average_precision": dummy_metrics["average_precision"],
                    "roc_auc": dummy_metrics["roc_auc"],
                    "precision_at_top_100": dummy_metrics["precision_at_100"],
                    "base_positive_rate": round(base_rate, 6),
                },
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "total_rows": len(df),
            }
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        # 7. Append history record
        append_history_entry(entry, history_path)

    # Print comparison table and verdict
    print("\n" + "=" * 70)
    print(f"{'HACKER NEWS MODEL PROMOTION GATE':^70}")
    print("=" * 70)
    print(f"Data: {len(df)} rows ({len(train_df)} train / {len(test_df)} eval)")
    print(f"Eval Window: {t_start} to {t_end}")
    print(f"Base Positive Rate: {base_rate:.2%}")
    print("-" * 70)
    print(f"{'Metric':<25} | {'Champion':<12} | {'Challenger':<12} | {'Baseline':<12}")
    print("-" * 70)

    champ_ap_str = f"{champion_metrics['average_precision']:.4f}" if champion_metrics else "N/A"
    champ_roc_str = f"{champion_metrics['roc_auc']:.4f}" if champion_metrics else "N/A"
    champ_p100_str = f"{champion_metrics['precision_at_100']:.4f}" if champion_metrics else "N/A"

    print(
        f"{'Average Precision (PR)':<25} | {champ_ap_str:<12} | "
        f"{challenger_metrics['average_precision']:<12.4f} | {dummy_ap:<12.4f}"
    )
    print(
        f"{'ROC-AUC':<25} | {champ_roc_str:<12} | "
        f"{challenger_metrics['roc_auc']:<12.4f} | {dummy_metrics['roc_auc']:<12.4f}"
    )
    print(
        f"{'Precision@100':<25} | {champ_p100_str:<12} | "
        f"{challenger_metrics['precision_at_100']:<12.4f} | {dummy_metrics['precision_at_100']:<12.4f}"
    )
    print("-" * 70)
    print(f"Relative AP Gain: {relative_gain:+.2%} (threshold: >= +1.00%)")
    print(f"Decision: {decision.upper()}")
    print(f"Reason:   {reason}")
    if dry_run:
        print("[DRY RUN] No files were modified.")
    else:
        if decision == "promoted":
            print(f"Artifacts updated: {model_path}, {previous_model_path}, {metrics_path}")
        print(f"History logged: {history_path}")
    print("=" * 70 + "\n")

    return entry


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrain model and evaluate challenger against champion."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=RAW_STORIES_PATH,
        help="Path to stories CSV dataset.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="Path to active champion model.",
    )
    parser.add_argument(
        "--previous-model",
        type=Path,
        default=PREVIOUS_MODEL_PATH,
        help="Path to archive previous champion.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=METRICS_PATH,
        help="Path to metrics JSON.",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=METRICS_HISTORY_PATH,
        help="Path to metrics history JSON array.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute evaluation and print decision without modifying files.",
    )
    args = parser.parse_args()

    retrain_and_gate(
        data_path=args.data,
        model_path=args.model,
        previous_model_path=args.previous_model,
        metrics_path=args.metrics,
        history_path=args.history,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
