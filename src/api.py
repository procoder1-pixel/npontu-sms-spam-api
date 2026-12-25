"""REST API for the SMS spam classifier.

Run from the project root:
    python -m uvicorn src.api:app --reload
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.monitor import assess
from src.train import message_stats

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "spam_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
LOG_PATH = ROOT / "logs" / "predictions.jsonl"

app = FastAPI(
    title="Npontu SMS Spam Classifier",
    summary="ISS intern assignment: preprocessing, training, evaluation, and a small production check.",
    version="1.0.0",
)

_pipeline = None
_metrics: dict | None = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model file missing. Run `python -m src.train` first.",
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def get_metrics() -> dict:
    global _metrics
    if _metrics is None:
        if not METRICS_PATH.exists():
            return {}
        _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return _metrics


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, examples=["Win a free prize now, text WIN to 80000"])


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=500)


class Prediction(BaseModel):
    label: str
    spam_probability: float
    model_version: str


def _score_many(texts: list[str]) -> tuple[list[Prediction], list[float]]:
    pipeline = get_pipeline()
    started = time.perf_counter()
    probabilities = pipeline.predict_proba(texts)[:, 1]
    elapsed_ms = (time.perf_counter() - started) * 1000
    version = app.version
    predictions = [
        Prediction(
            label="spam" if float(score) >= 0.5 else "ham",
            spam_probability=round(float(score), 4),
            model_version=version,
        )
        for score in probabilities
    ]
    _log(texts, predictions, elapsed_ms)
    return predictions, [float(score) for score in probabilities]


def _log(texts: list[str], predictions: list[Prediction], elapsed_ms: float) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": app.version,
        "count": len(texts),
        "latency_ms": round(elapsed_ms, 2),
        "spam_rate": round(
            sum(item.label == "spam" for item in predictions) / max(len(predictions), 1),
            4,
        ),
    }
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if MODEL_PATH.exists() else "model_missing",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.get("/model")
def model_info() -> dict:
    metrics = get_metrics()
    return {
        "version": app.version,
        "task": "sms_spam_detection",
        "positive_class": "spam",
        "threshold": 0.5,
        "held_out_metrics": {
            key: metrics.get(key)
            for key in (
                "accuracy",
                "precision_spam",
                "recall_spam",
                "f1_spam",
                "roc_auc",
                "rows",
            )
        },
    }


@app.post("/predict", response_model=Prediction)
def predict(body: PredictRequest) -> Prediction:
    predictions, _ = _score_many([body.text])
    return predictions[0]


@app.post("/predict/batch")
def predict_batch(body: BatchRequest) -> dict:
    predictions, _ = _score_many(body.texts)
    return {"predictions": [item.model_dump() for item in predictions]}


@app.post("/monitor")
def monitor(body: BatchRequest) -> dict:
    """Score a recent batch and compare it with the training profile.

    Send the last hour of message text. Alerts mean 'look at this', not
    'retrain now'. Labels are still required before a model is replaced.
    """
    if len(body.texts) < 20:
        raise HTTPException(
            status_code=400,
            detail="Send at least 20 messages so the comparison is not noise.",
        )
    predictions, scores = _score_many(body.texts)
    spam_rate = sum(item.label == "spam" for item in predictions) / len(predictions)
    current = message_stats(body.texts, spam_rate=spam_rate, mean_score=sum(scores) / len(scores))
    report = assess(current)
    report["sample_size"] = len(body.texts)
    return report
