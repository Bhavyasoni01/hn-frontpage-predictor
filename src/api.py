import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from src.config import (
    INDEX_HTML_PATH,
    METRICS_HISTORY_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    TITLE_MAX_LENGTH,
    TITLE_MIN_LENGTH,
    VERDICT_BORDERLINE_MAX,
    VERDICT_UNLIKELY_MAX,
)
from src.features import build_features

# Global model instance loaded once
_model_pipeline: Pipeline | None = None


def get_model() -> Pipeline:
    """Retrieve the loaded model pipeline, loading it if not already cached."""
    global _model_pipeline
    if _model_pipeline is None:
        if not MODEL_PATH.exists():
            msg = f"Model artifact not found at {MODEL_PATH}. Train a model first."
            raise RuntimeError(msg)
        _model_pipeline = joblib.load(MODEL_PATH)
    return _model_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load model once at application startup."""
    try:
        get_model()
    except (RuntimeError, FileNotFoundError, OSError) as e:
        print(f"Warning: Model could not be preloaded at startup: {e}")
    yield


app = FastAPI(
    title="Hacker News Front Page Predictor",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    title: str = Field(..., min_length=TITLE_MIN_LENGTH, max_length=TITLE_MAX_LENGTH)
    url: str | None = None
    hour_utc: int | None = Field(default=None, ge=0, le=23)


class PredictResponse(BaseModel):
    probability: float
    verdict: str
    model_version: str


def compute_verdict(probability: float) -> str:
    """Return verdict category based on predicted probability."""
    if probability < VERDICT_UNLIKELY_MAX:
        return "unlikely"
    if probability < VERDICT_BORDERLINE_MAX:
        return "borderline"
    return "likely"


@app.get("/health")
def health() -> dict[str, object]:
    """Health check endpoint confirming service status and model availability."""
    loaded = _model_pipeline is not None
    return {"status": "ok", "model_loaded": loaded}


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page demonstration interface."""
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@app.get("/metrics/history")
def get_metrics_history() -> list[dict[str, object]]:
    """Return historical model evaluation records."""
    if not METRICS_HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(METRICS_HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return []


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Predict front-page probability for an HN submission."""
    pipeline = get_model()

    hour = request.hour_utc
    if hour is None:
        hour = datetime.now(timezone.utc).hour

    input_df = pd.DataFrame(
        [
            {
                "title": request.title,
                "url": request.url,
                "hour_utc": hour,
            }
        ]
    )

    feature_df = build_features(input_df)
    try:
        proba = float(pipeline.predict_proba(feature_df)[0, 1])
    except (ValueError, TypeError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc

    verdict = compute_verdict(proba)

    return PredictResponse(
        probability=round(proba, 4),
        verdict=verdict,
        model_version=MODEL_VERSION,
    )
