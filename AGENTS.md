# AGENTS.md

## Project

`hn-frontpage-predictor` — given a Hacker News submission's title, link, and posting
time, predict the probability it reaches the front page (defined as **≥ 50 points**).
Served as a small FastAPI service with a single-page UI for live demos.

This is a university MLOps course project. The value is in the end-to-end pipeline,
not in model accuracy. Build a thin working slice before anything else.

---

## Current phase: DEMO ONLY

The goal of this phase is a runnable demo, not a finished system. Optimise for
"works end to end in one afternoon", not for extensibility.

**Rules of engagement**

- Do not add any dependency not listed under Stack. Ask first.
- Do not introduce abstractions, plugin systems, base classes, or config frameworks.
  Plain functions and one `config.py` only.
- Do not refactor working code for elegance.
- When the acceptance criteria are met, **stop and report**. Do not continue into
  roadmap items.
- If a requirement here conflicts with something you'd normally do by default,
  this file wins.

---

## Stack

Python 3.11+. Exactly these libraries:

`requests`, `pandas`, `scikit-learn`, `joblib`, `fastapi`, `uvicorn[standard]`,
`pytest`, `ruff`

No pyarrow (use CSV, it's human-inspectable and dependency-free). No Streamlit,
no Jinja2 — serve one static HTML file. No notebooks.

---

## Data source

Hacker News Algolia API. **No API key, no auth, no secrets.**

- Base URL: `https://hn.algolia.com/api/v1`
- Use `GET /search_by_date?tags=story`
- `hitsPerPage` maxes out at 1000.

**Critical gotcha — read this before writing the fetcher.** Deep pagination via the
`page` parameter is capped by the API. Do *not* try to bulk-collect by incrementing
`page`. Instead, walk backwards in time with a cursor: on each request pass
`numericFilters=created_at_i<CURSOR`, where `CURSOR` is the smallest `created_at_i`
seen in the previous batch. Loop until you have enough rows.

Fetcher requirements:

- Keep these fields: `objectID`, `title`, `url`, `author`, `points`, `num_comments`,
  `created_at_i`.
- Drop rows where `points` is null (dead or deleted submissions).
- Only collect stories older than 48 hours (`created_at_i < now - 172800`) so their
  scores have settled. A story fetched an hour after posting has a meaningless label.
- Target roughly 30,000–50,000 rows for the demo. That is plenty.
- Be polite: ~1 request/second, retry on HTTP 429 and 5xx with exponential backoff.
- Deduplicate on `objectID` before writing.
- Write to `data/raw/stories.csv`.
- Then write a 2,000-row random subset to `data/sample/stories_sample.csv` and commit
  it, so training and tests can run with no network access.

---

## Label and features

Label: `1` if `points >= 50`, else `0`.

Features:

| feature | source |
|---|---|
| title text | TF-IDF, word 1–2 grams, `max_features=20000`, `min_df=2`, lowercase |
| `domain` | registered domain from `url`; if `url` is null use the literal `"ask_hn"` |
| `hour_utc` | from `created_at_i` |
| `dayofweek` | from `created_at_i` |
| `title_len_chars` | len of title |
| `title_word_count` | whitespace split |
| `is_ask` | `url` is null |
| `is_show_hn` | title starts with `Show HN` |

Assemble with `ColumnTransformer` + `Pipeline`. Classifier:
`LogisticRegression(class_weight="balanced", max_iter=1000)`.

Do not use embeddings, transformers, or gradient boosting in this phase. TF-IDF on
short titles is competitive and trains in seconds.

---

## Modelling rules — non-negotiable

These are the parts a grader actually looks at. Getting them wrong is the difference
between a real project and a toy.

1. **Time-based split.** Sort by `created_at_i`; oldest 80% is train, newest 20% is
   test. Never use a random split — HN topic trends leak future information backwards.
2. **Class imbalance is real** (roughly 5–10% positive). Hence `class_weight="balanced"`.
3. **Never report accuracy as the headline metric.** A model that predicts "no" for
   everything scores ~92%. Report, in this order: average precision (PR-AUC), ROC-AUC,
   precision@top-100, and the base positive rate for reference.
4. **Include a baseline.** Fit `DummyClassifier(strategy="stratified")` on the same
   split and record its metrics in `models/metrics.json` alongside the real model, so
   the comparison is explicit.
5. Write all metrics to `models/metrics.json` and also print them as a readable table.
6. Save the fitted pipeline to `models/model.joblib`. Commit it — the demo should run
   for anyone who clones the repo.

---

## Repo layout

```
.
├── AGENTS.md
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── config.py          # PATHS constant, thresholds, all magic numbers
│   ├── fetch.py           # HN Algolia -> data/raw/stories.csv
│   ├── features.py        # raw dataframe -> feature dataframe; build_pipeline()
│   ├── train.py           # split, fit, evaluate, write model + metrics
│   └── api.py             # FastAPI app
├── static/
│   └── index.html         # single-page demo UI, vanilla JS, no build step
├── data/
│   ├── sample/stories_sample.csv   # committed
│   └── raw/.gitkeep                # data/raw/stories.csv is gitignored
├── models/
│   ├── model.joblib       # committed
│   └── metrics.json       # committed
├── tests/
│   └── test_pipeline.py
└── .github/workflows/
    ├── ci.yml
    └── daily-fetch.yml
```

---

## API contract

- `GET /health` → `{"status": "ok", "model_loaded": true}`
- `GET /` → serves `static/index.html`
- `POST /predict`
  - request: `{"title": str, "url": str | null, "hour_utc": int | null}`
  - response: `{"probability": float, "verdict": str, "model_version": str}`
  - `hour_utc` defaults to the current UTC hour when omitted.
  - `verdict` is a human string: `"unlikely"` < 0.15, `"borderline"` < 0.40,
    `"likely"` otherwise.
  - Validate with Pydantic. Title must be 1–300 characters.
- Load the model once at startup, not per request.

`static/index.html`: a text box for the title, an optional URL box, a Predict button,
and a large probability readout with a coloured bar. Vanilla JS `fetch()`, inline CSS,
no framework, no CDN. It needs to look presentable on a projector — large type, high
contrast, light background.

---

## Commands

Put these in the README verbatim and make sure each one works:

```bash
pip install -r requirements.txt
python -m src.fetch --target-rows 40000     # optional; sample data is committed
python -m src.train --input data/sample/stories_sample.csv
uvicorn src.api:app --reload
pytest -q
ruff check .
```

---

## CI

`ci.yml` — on push and PR: install deps, `ruff check .`, `pytest -q`. Nothing else.

`daily-fetch.yml` — cron `17 6 * * *` plus `workflow_dispatch`. Fetches the last
few days of settled stories, appends to `data/raw/stories.csv`, deduplicates on
`objectID`, and commits the result back with `permissions: contents: write`. Use plain
`git` commands, no third-party actions. Skip the commit cleanly when there is no diff.

This workflow exists so the repository accumulates a real automated commit history
before the presentation. Keep it enabled.

---

## Conventions

- Every script gets a `main()` guarded by `if __name__ == "__main__":`, with `argparse`
  for input and output paths. No hardcoded paths outside `src/config.py`.
- Type hints on public functions. No `Any` unless unavoidable.
- `ruff` defaults, line length 100.
- Tests must run offline and finish in under 30 seconds. They read
  `data/sample/stories_sample.csv`. Never make a network call in a test.
- Minimum four tests: feature frame has expected columns and no nulls; the split is
  strictly chronological with no train timestamp after any test timestamp; a trained
  pipeline beats the stratified baseline on average precision; `POST /predict` returns
  a probability in [0, 1] for a known title.

---

## Explicitly out of scope for this phase

Do not build any of these, and do not leave stubs for them: MLflow or any experiment
tracker, Evidently or drift detection, Docker, Kubernetes, cloud deployment, a
database, authentication, embeddings or transformer models, a model registry,
champion/challenger promotion logic, per-user personalisation, feedback collection,
or scheduled retraining.

Instead, add a short "Roadmap" section at the end of the README that names them as
future phases. That section is the deliverable; the code is not.
