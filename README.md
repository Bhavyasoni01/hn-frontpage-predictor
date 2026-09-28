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

---

## How It Works

The system queries the public Hacker News Algolia API using backward cursor pagination to collect submissions older than 48 hours whose scores have permanently settled. Features are extracted using scikit-learn's `ColumnTransformer`: word 1–2 gram TF-IDF on submission titles, one-hot encoded URL domains (defaulting to `"ask_hn"` for text posts), standard-scaled submission hour and day of week, title character/word counts, and binary flags indicating Ask HN and Show HN submissions. A balanced `LogisticRegression` produces a score that is mapped into human verdicts: `unlikely` (< 0.15), `borderline` (0.15–0.40), and `likely` (&ge; 0.40).

### Interpreting the score

The classifier is fit with `class_weight="balanced"`, which deliberately reweights the minority positive class. **Its output is therefore a ranking score, not a calibrated probability** — the mean score on the test set is 0.258 against a true base rate of 0.068, roughly 3.8&times; inflated. Treat it as "how strong is this submission relative to others", not "this post has a 26% chance".

What the bands actually mean, measured on the 8,000-row held-out test set:

| Verdict | Share of submissions | Actual front-page rate | Lift vs base rate |
|---|---|---|---|
| `unlikely` (< 0.15) | 31.5% | 3.1% | 0.5&times; |
| `borderline` (0.15–0.40) | 50.2% | 6.7% | 1.0&times; |
| `likely` (&ge; 0.40) | 18.3% | 13.2% | 2.0&times; |

The ranking carries real signal — a 4.3&times; spread from the bottom band to the top, and precision@top-100 of 0.24 against a 0.068 base rate. The demo UI reports this percentile and lift alongside the raw score rather than presenting the score as a probability. These figures are regenerated into `models/metrics.json` on every training run (`verdict_buckets`, `test_score_quantiles`).

---

## Evaluation Metrics

The committed `models/model.joblib` and `models/metrics.json` were trained on the full **40,000-row** `data/raw/stories.csv` (32,000 train / 8,000 test). Metrics below are on the chronological holdout, against a stratified dummy baseline:

| Metric | Model (Logistic Regression) | Baseline (`DummyClassifier` stratified) |
|---|---|---|
| **Average Precision (PR-AUC)** | **0.1286** | 0.0676 |
| **ROC-AUC** | **0.6616** | 0.4998 |
| **Precision@top-100** | **0.2400** | 0.0500 |
| **Base Positive Rate** | 0.0676 | 0.0676 |

> **Reproducing these numbers.** `data/raw/stories.csv` is gitignored, so a fresh clone
> has only the committed 2,000-row sample. The quickstart's
> `python -m src.train --input data/sample/stories_sample.csv` retrains on that sample
> and **overwrites** `models/model.joblib` and `models/metrics.json` with a smaller model
> scored on a different holdout (AP ≈ 0.18, precision@top-100 ≈ 0.16 — the 400-row test set
> makes top-100 a quarter of all rows, so that figure is not comparable). To reproduce the
> table above, run `python -m src.fetch --target-rows 40000` first, then
> `python -m src.train --input data/raw/stories.csv`. Every run records its source in the
> `trained_on` field of `models/metrics.json`.

> **Why Average Precision instead of Accuracy?**  
> Because only ~6.8% of HN submissions reach 50 points, a trivial classifier predicting "no" on every submission scores ~93.2% accuracy while offering zero practical value. Average precision (PR-AUC) evaluates the true positive-negative tradeoff across classification thresholds and directly measures ranking quality under heavy class imbalance.

> **Note on Data Splitting:**  
> The train/test split is strictly chronological (oldest 80% train, newest 20% test) to prevent future topic trends, seasonal memes, and tech hype cycles from leaking backwards into training.

---

## Roadmap

The following components are deferred to future production phases:
- **Experiment Tracking**: Integration with MLflow or Weights & Biases for experiment tracking and lineage.
- **Drift Monitoring**: Evidently AI or Great Expectations pipelines to detect covariate and prediction drift.
- **Containerization & Deployment**: Docker containerization and Kubernetes / Cloud Run deployment.
- **Storage Layer**: Persistent database (PostgreSQL) for submission caching and prediction history.
- **Authentication**: Role-based access control and API key rate limiting.
- **Advanced Modeling**: Transformer-based text embeddings (e.g., Sentence-BERT / modern LLMs) and gradient-boosted trees.
- **Model Registry & Governance**: Automated champion/challenger staging and shadow deployment validation.
- **Personalization**: Author-level submission history and topic preference conditioning.
- **Feedback Collection**: In-app feedback loops capturing real post-publication outcomes.
- **Retraining Automation**: Event-driven or scheduled retraining pipelines triggered by data accumulation.
