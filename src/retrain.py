import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.config import (
    LABEL_THRESHOLD_POINTS,
    METRICS_HISTORY_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PREVIOUS_MODEL_PATH,
    PROMOTION_MIN_MARGIN,
    RANDOM_SEED,
    RAW_STORIES_PATH,
)
from src.evaluate import (
    append_history_entry,
    build_history_entry,
    build_metrics_payload,
    compute_metrics,
    split_data,
)
from src.features import build_features, build_pipeline


def evaluate_champion(
    model_path: Path, X_test: pd.DataFrame, y_test: np.ndarray
) -> tuple[dict[str, float] | None, str]:
    """Score the committed champion on the same rows the challenger will be scored on.

    Returns its metrics, or None plus a note saying why there are none. The old
    average precision in metrics.json is not usable here: it was measured on a
    different, older test set.
    """
    if not model_path.exists():
        return None, f"no champion at {model_path}"
    try:
        champion = joblib.load(model_path)
        return compute_metrics(y_test, champion.predict_proba(X_test)[:, 1]), ""
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return None, f"champion at {model_path} could not be scored ({exc})"


def decide(
    challenger_ap: float,
    champion_ap: float | None,
    baseline_ap: float,
    champion_note: str,
) -> tuple[str, str]:
    """Promote only on a clear win.

    The margin exists so ordinary run-to-run noise doesn't cause pointless model churn.
    """
    if champion_ap is None:
        return "promoted", f"{champion_note}; promoted challenger unopposed"

    if challenger_ap <= baseline_ap:
        return "rejected", (
            f"challenger AP {challenger_ap:.4f} failed to beat baseline AP {baseline_ap:.4f}"
        )

    gain = (challenger_ap - champion_ap) / champion_ap if champion_ap > 0 else 0.0
    if gain >= PROMOTION_MIN_MARGIN:
        return "promoted", (
            f"challenger AP {challenger_ap:.4f} beat champion AP {champion_ap:.4f} "
            f"by {gain:+.2%} (threshold {PROMOTION_MIN_MARGIN:+.2%})"
        )
    return "rejected", (
        f"challenger AP {challenger_ap:.4f} did not beat champion AP {champion_ap:.4f} "
        f"by the required margin (gain {gain:+.2%}, threshold {PROMOTION_MIN_MARGIN:+.2%})"
    )


def print_gate_report(entry: dict[str, object], dry_run: bool) -> None:
    challenger = entry["challenger"]
    champion = entry["champion"]
    baseline = entry["baseline"]

    print(f"\n{entry['trained_on']}: {entry['n_rows_train']} train / {entry['n_rows_test']} eval")
    print(f"eval window {entry['test_window_start_utc']} to {entry['test_window_end_utc']}\n")

    print(f"{'metric':<24}{'champion':>12}{'challenger':>12}{'baseline':>12}")
    for key in ["average_precision", "roc_auc", "precision_at_top_100"]:
        champion_value = f"{champion[key]:.4f}" if champion else "n/a"
        print(f"{key:<24}{champion_value:>12}{challenger[key]:>12.4f}{baseline[key]:>12.4f}")
    print(f"{'base_positive_rate':<24}{'':>12}{entry['base_rate']:>12.4f}\n")

    print(f"decision: {entry['decision']}")
    print(f"reason:   {entry['reason']}")
    if dry_run:
        print("dry run: nothing written")
    print()


def retrain_and_gate(
    data_path: Path = RAW_STORIES_PATH,
    model_path: Path = MODEL_PATH,
    previous_model_path: Path = PREVIOUS_MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    history_path: Path = METRICS_HISTORY_PATH,
    dry_run: bool = False,
) -> dict[str, object]:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path).dropna(subset=["points"]).reset_index(drop=True)
    train_df, test_df = split_data(df)

    X_train = build_features(train_df)
    X_test = build_features(test_df)
    y_train = (train_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int).to_numpy()
    y_test = (test_df["points"] >= LABEL_THRESHOLD_POINTS).astype(int).to_numpy()

    champion_metrics, champion_note = evaluate_champion(model_path, X_test, y_test)

    challenger = build_pipeline()
    challenger.fit(X_train, y_train)
    challenger_proba = challenger.predict_proba(X_test)[:, 1]
    challenger_metrics = compute_metrics(y_test, challenger_proba)

    dummy = DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)
    dummy.fit(X_train, y_train)
    baseline_metrics = compute_metrics(y_test, dummy.predict_proba(X_test)[:, 1])

    decision, reason = decide(
        challenger_metrics["average_precision"],
        champion_metrics["average_precision"] if champion_metrics else None,
        baseline_metrics["average_precision"],
        champion_note,
    )

    entry = build_history_entry(
        data_path,
        train_df,
        test_df,
        challenger=challenger_metrics,
        champion=champion_metrics,
        baseline=baseline_metrics,
        decision=decision,
        reason=reason,
    )

    if not dry_run:
        if decision == "promoted":
            if model_path.exists():
                previous_model_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(model_path, previous_model_path)

            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(challenger, model_path)

            results = build_metrics_payload(
                data_path,
                challenger_metrics,
                baseline_metrics,
                y_test,
                challenger_proba,
                len(train_df),
                len(test_df),
            )
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(results, indent=2))

        append_history_entry(entry, history_path)

    print_gate_report(entry, dry_run)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrain on the newest data and promote only if the challenger wins."
    )
    parser.add_argument("--data", type=Path, default=RAW_STORIES_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--previous-model", type=Path, default=PREVIOUS_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument("--history", type=Path, default=METRICS_HISTORY_PATH)
    parser.add_argument("--dry-run", action="store_true", help="print the decision, write nothing")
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
