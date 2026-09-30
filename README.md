# hn-frontpage-predictor

Given a Hacker News submission's title, link, and posting hour, predict the probability that it reaches the front page (defined as **&ge; 50 points**). Served via a lightweight FastAPI service with an interactive single-page UI for live demonstrations.

This project is built for a university MLOps course, emphasizing an end-to-end reproducible machine learning pipeline.

---

## Quickstart

Run these commands to set up the environment, train the model, start the service, and verify the pipeline:

```bash
pip install -r requirements.txt
python -m src.fetch --target-rows 40000     # optional; sample data is committed
python -m src.train --input data/sample/stories_sample.csv
uvicorn src.api:app --reload
pytest -q
ruff check .
```

The web demo will be accessible at [http://127.0.0.1:8000/](http://127.0.0.1:8000/).

To retrain on the newest data and promote the result only if it actually wins:

```bash
python -m src.retrain --dry-run     # print the comparison, write nothing
python -m src.retrain               # apply the decision
```

---

## How It Works

The system queries the public Hacker News Algolia API using backward cursor pagination to collect submissions older than 48 hours whose scores have permanently settled. Features are extracted using scikit-learn's `ColumnTransformer`: word 1–2 gram TF-IDF on submission titles, one-hot encoded URL domains (defaulting to `"ask_hn"` for text posts), standard-scaled submission hour and day of week, title character/word counts, and binary flags indicating Ask HN and Show HN submissions. A balanced `LogisticRegression` produces a score that is mapped into human verdicts: `unlikely` (< 0.15), `borderline` (0.15–0.40), and `likely` (&ge; 0.40).

### Interpreting the score

The classifier is fit with `class_weight="balanced"`, which deliberately reweights the minority positive class. **Its output is therefore a ranking score, not a calibrated probability** — the mean score on the test set is 0.255 against a true base rate of 0.067, roughly 3.8&times; inflated. Treat it as "how strong is this submission relative to others", not "this post has a 26% chance".

What the bands actually mean, measured on the 8,000-row held-out test set:

| Verdict | Share of submissions | Actual front-page rate | Lift vs base rate |
|---|---|---|---|
| `unlikely` (< 0.15) | 32.4% | 3.1% | 0.46&times; |
| `borderline` (0.15–0.40) | 49.8% | 6.8% | 1.01&times; |
| `likely` (&ge; 0.40) | 17.8% | 13.0% | 1.93&times; |

The ranking carries real signal — a 4.2&times; spread from the bottom band to the top, and precision@top-100 of 0.22 against a 0.067 base rate. The demo UI reports this percentile and lift alongside the raw score rather than presenting the score as a probability. These figures are regenerated into `models/metrics.json` on every training run (`verdict_buckets`, `test_score_quantiles`).

---

## Evaluation Metrics

The committed `models/model.joblib` and `models/metrics.json` were trained on the full **40,000-row** `data/raw/stories.csv` (32,000 train / 8,000 test). Metrics below are on the chronological holdout, against a stratified dummy baseline:

| Metric | Model (Logistic Regression) | Baseline (`DummyClassifier` stratified) |
|---|---|---|
| **Average Precision (PR-AUC)** | **0.1271** | 0.0665 |
| **ROC-AUC** | **0.6615** | 0.4901 |
| **Precision@top-100** | **0.2200** | 0.0400 |
| **Base Positive Rate** | 0.0674 | 0.0674 |

> **Reproducing these numbers.** `data/raw/stories.csv` is gitignored, so a fresh clone
> has only the committed 2,000-row sample. The quickstart's
> `python -m src.train --input data/sample/stories_sample.csv` retrains on that sample
> and **overwrites** `models/model.joblib` and `models/metrics.json` with a smaller model
> scored on a different holdout (AP ≈ 0.125, precision@top-100 ≈ 0.08 — the 400-row test set
> makes top-100 a quarter of all rows, so that figure is not comparable). To reproduce the
> table above, run `python -m src.fetch --target-rows 40000` first, then
> `python -m src.train --input data/raw/stories.csv`. Every run records its source in the
> `trained_on` field of `models/metrics.json`.

> **Why Average Precision instead of Accuracy?**  
> Because only ~6.7% of HN submissions reach 50 points, a trivial classifier predicting "no" on every submission scores ~93.3% accuracy while offering zero practical value. Average precision (PR-AUC) evaluates the true positive-negative tradeoff across classification thresholds and directly measures ranking quality under heavy class imbalance.

> **Note on Data Splitting:**  
> The train/test split is strictly chronological (oldest 80% train, newest 20% test) to prevent future topic trends, seasonal memes, and tech hype cycles from leaking backwards into training.

---

## Continuous training

[src/retrain.py](src/retrain.py) retrains on the newest data and decides for itself whether
the result is worth shipping. It trains a challenger on the oldest 80% and then scores the
challenger, the currently committed champion, and a stratified dummy **on the exact same
newest-20% rows**. That shared window is the whole point of the gate: the average precision
stored in `models/metrics.json` was measured on an older, different test set, so comparing
a fresh challenger against it would only tell you which week was easier, not which model is
better. Scoring both on identical rows makes the difference attributable to the model.

The challenger is promoted only if it clears two bars: it must beat the dummy baseline, and
it must beat the champion by a relative margin of at least 1% (`PROMOTION_MIN_MARGIN` in
[src/config.py](src/config.py)). The margin exists so ordinary run-to-run noise doesn't
cause pointless model churn. On promotion the displaced champion is copied to
`models/previous_model.joblib` (gitignored, so git history stays small) and
`models/metrics.json` is refreshed. On rejection no model file is touched.

```bash
python -m src.retrain --dry-run     # print the comparison table, write nothing
python -m src.retrain               # apply the decision
```

Every evaluation — from `src.train` or `src.retrain` — appends one record to
`models/metrics_history.json`: timestamps, git sha, row counts, the eval window, all three
score sets, and the decision with its reason. Both writers share the entry shape built by
`build_history_entry()` in [src/evaluate.py](src/evaluate.py), and a test enforces that
they stay identical, because a history file containing two different shapes breaks the
chart that reads it. `GET /metrics/history` serves the file and the demo page draws average
precision over time as a hand-rolled SVG line chart.

[.github/workflows/weekly-retrain.yml](.github/workflows/weekly-retrain.yml) runs the gate
every Sunday at 04:00 UTC (and on `workflow_dispatch`). It fetches fresh stories, refuses to
proceed on fewer than 30,000 rows, runs `python -m src.retrain`, and commits whatever
changed under `models/` with the decision in the commit message.

Caveat worth stating out loud in a demo: each run is scored on *its own* newest-20% window,
so champion and challenger are directly comparable only within a run. Movement between runs
also reflects how hard that particular week's window happened to be.

---

## Phase 2 — done

- **Evaluation history**: every run appends to `models/metrics_history.json`, served by
  `GET /metrics/history` and plotted on the demo page as average precision over time.
- **Promotion gate**: `src/retrain.py` scores champion and challenger on the same holdout
  and only swaps the model on a win of at least 1% relative average precision.
- **Scheduled retraining**: a weekly GitHub Actions job runs the gate and commits the
  outcome, with no manual step.

---

## Roadmap

The following components are deferred to future production phases:
- **Experiment Tracking**: Integration with MLflow or Weights & Biases for experiment tracking and lineage.
- **Drift Monitoring**: Evidently AI or Great Expectations pipelines to detect covariate and prediction drift.
- **Containerization & Deployment**: Docker containerization and Kubernetes / Cloud Run deployment.
- **Storage Layer**: Persistent database (PostgreSQL) for submission caching and prediction history.
- **Authentication**: Role-based access control and API key rate limiting.
- **Advanced Modeling**: Transformer-based text embeddings (e.g., Sentence-BERT / modern LLMs) and gradient-boosted trees.
- **Model Registry & Governance**: A real registry with staged environments and shadow deployment, going beyond the single-file champion swap Phase 2 ships.
- **Personalization**: Author-level submission history and topic preference conditioning.
- **Feedback Collection**: In-app feedback loops capturing real post-publication outcomes.
- **Retraining Triggers**: Event-driven retraining on data-drift signals, going beyond the fixed weekly cron Phase 2 ships.
