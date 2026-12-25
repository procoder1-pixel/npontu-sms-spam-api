"""Compare a fresh batch of messages with the training reference profile.

This is a stand-in for the production checks described in the write-up.
It does not need new labels. It only asks whether today's inputs and
scores still look like the data the model was trained on.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "models" / "reference_profile.json"

# Absolute gaps that are large enough to investigate, small enough to ignore noise.
LENGTH_RATIO_LIMIT = 0.35
URL_RATE_LIMIT = 0.08
PHONE_RATE_LIMIT = 0.08
SPAM_RATE_LIMIT = 0.10
SCORE_LIMIT = 0.10


def load_profile() -> dict:
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))


def assess(current: dict, reference: dict | None = None) -> dict:
    reference = reference or load_profile()
    checks: list[dict] = []

    def add(name: str, ref_value: float, cur_value: float, limit: float, kind: str) -> None:
        if kind == "ratio":
            baseline = max(abs(ref_value), 1.0)
            gap = abs(cur_value - ref_value) / baseline
        else:
            gap = abs(cur_value - ref_value)
        checks.append(
            {
                "name": name,
                "reference": round(float(ref_value), 4),
                "current": round(float(cur_value), 4),
                "gap": round(float(gap), 4),
                "limit": limit,
                "status": "alert" if gap > limit else "ok",
            }
        )

    add("mean_length", reference["mean_length"], current["mean_length"], LENGTH_RATIO_LIMIT, "ratio")
    add("url_rate", reference["url_rate"], current["url_rate"], URL_RATE_LIMIT, "absolute")
    add("phone_rate", reference["phone_rate"], current["phone_rate"], PHONE_RATE_LIMIT, "absolute")
    add(
        "spam_prediction_rate",
        reference["spam_prediction_rate"],
        current["spam_prediction_rate"],
        SPAM_RATE_LIMIT,
        "absolute",
    )
    add(
        "mean_spam_probability",
        reference["mean_spam_probability"],
        current["mean_spam_probability"],
        SCORE_LIMIT,
        "absolute",
    )

    alerts = [item["name"] for item in checks if item["status"] == "alert"]
    return {
        "status": "alert" if alerts else "ok",
        "alerts": alerts,
        "checks": checks,
        "note": (
            "Input or score shift against the training profile. "
            "Confirm with labeled samples before retraining."
            if alerts
            else "Batch is close to the training profile."
        ),
    }
