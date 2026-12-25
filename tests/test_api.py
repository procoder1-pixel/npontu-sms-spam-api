"""Smoke tests for scoring and the drift check. No server required."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)

SPAM = (
    "URGENT! You have won a £1000 prize. Call 09061701461 from a landline. "
    "Claim code KL341. Valid 12 hours only."
)
HAM = "Can we meet at the library after class tomorrow? I'll bring the notes."


def test_health_and_model_card() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    card = client.get("/model")
    assert card.status_code == 200
    body = card.json()
    assert body["positive_class"] == "spam"
    assert body["held_out_metrics"]["recall_spam"] >= 0.9


def test_predict_spam_and_ham() -> None:
    spam = client.post("/predict", json={"text": SPAM})
    ham = client.post("/predict", json={"text": HAM})
    assert spam.status_code == 200
    assert ham.status_code == 200
    assert spam.json()["label"] == "spam"
    assert ham.json()["label"] == "ham"
    assert spam.json()["spam_probability"] > ham.json()["spam_probability"]


def test_empty_text_is_rejected() -> None:
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_monitor_flags_a_shifted_batch() -> None:
    shifted = [SPAM] * 30
    response = client.post("/monitor", json={"texts": shifted})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "alert"
    assert "spam_prediction_rate" in body["alerts"]


def test_monitor_accepts_a_mixed_batch() -> None:
    mixed = [HAM] * 25 + [SPAM] * 5
    response = client.post("/monitor", json={"texts": mixed})
    assert response.status_code == 200
    assert response.json()["sample_size"] == 30
