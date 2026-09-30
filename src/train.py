"""Train the front page model and record how it scored.

Run it: python -m src.train --input data/raw/stories.csv

This is a script, not a library. The helpers it calls live in src/evaluate.py,
which src/retrain.py also uses.
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.config import (
    LABEL_THRESHOLD_POINTS,
    METRICS_HISTORY_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    RAW_STORIES_PATH,
    SAMPLE_STORIES_PATH,
)
from src.evaluate import (
    append_history_entry,
    build_history_entry,
    build_metrics_payload,
    compute_metrics,
    split_data,
)
from src.features import build_features, build_pipeline

default_input = RAW_STORIES_PATH if RAW_STORIES_PATH.exists() else SAMPLE_STORIES_PATH

parser = argparse.ArgumentParser(description="Train and evaluate the front page model.")
parser.add_argument("--input", type=Path, default=default_input)
parser.add_argument("--model-output", type=Path, default=MODEL_PATH)
parser.add_argument("--metrics-output", type=Path, default=METRICS_PATH)
parser.add_argument("--history-output", type=Path, default=METRICS_HISTORY_PATH)
args = parser.parse_args()

df = pd.read_csv(args.input).dropna(subset=["points"]).reset_index(drop=True)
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

results = build_metrics_payload(
    args.input, model_metrics, baseline_metrics, y_test, y_proba, len(train_df), len(test_df)
)

args.model_output.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, args.model_output)
args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
args.metrics_output.write_text(json.dumps(results, indent=2))

entry = build_history_entry(
    args.input,
    train_df,
    test_df,
    challenger=model_metrics,
    champion=None,
    baseline=baseline_metrics,
    decision="trained",
    reason="plain training run; no promotion gate applied",
)
history = append_history_entry(entry, args.history_output)

base = model_metrics["base_positive_rate"]
print(f"\n{args.input}: {len(train_df)} train / {len(test_df)} test rows\n")
print(f"{'metric':<24}{'model':>10}{'baseline':>10}")
for key in ["average_precision", "roc_auc", "precision_at_top_100", "base_positive_rate"]:
    print(f"{key:<24}{model_metrics[key]:>10.4f}{baseline_metrics[key]:>10.4f}")

print(f"\n{'verdict':<14}{'share':>10}{'actual':>10}{'lift':>8}")
for bucket in results["verdict_buckets"]:
    rate = bucket["actual_frontpage_rate"]
    share = bucket["share_of_submissions"]
    print(f"{bucket['verdict']:<14}{share:>10.1%}{rate:>10.1%}{rate / base:>7.1f}x")

print(f"\nmean score {y_proba.mean():.3f} vs base rate {base:.3f} (scores rank, not calibrated)")

ap = model_metrics["average_precision"]
if len(history) > 1:
    previous_ap = history[-2]["challenger"]["average_precision"]
    print(f"history: {len(history)} runs, average_precision {previous_ap:.4f} -> {ap:.4f}")
else:
    print(f"history: 1 run, average_precision {ap:.4f}")

print(f"saved {args.model_output}, {args.metrics_output}, {args.history_output}\n")
