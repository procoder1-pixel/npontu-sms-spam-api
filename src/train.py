"""Train, evaluate, and save the SMS spam pipeline.

Usage (from the project root):
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import TextNormalizer, normalize_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sms.tsv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "spam_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
PROFILE_PATH = MODEL_DIR / "reference_profile.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_messages(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            frame = pd.read_csv(
                path,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding=encoding,
                quoting=3,
            )
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    else:
        raise RuntimeError(f"Could not read {path}") from last_error

    frame = frame.dropna(subset=["label", "message"])
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame["message"] = frame["message"].astype(str)
    frame = frame[frame["label"].isin(["ham", "spam"])]
    return frame.reset_index(drop=True)


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("normalize", TextNormalizer()),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def message_stats(messages: list[str], spam_rate: float, mean_score: float) -> dict:
    normalized = [normalize_text(text) for text in messages]
    lengths = [len(text) for text in messages]
    count = max(len(messages), 1)
    return {
        "count": len(messages),
        "mean_length": round(sum(lengths) / count, 2),
        "url_rate": round(sum(" url " in f" {text} " for text in normalized) / count, 4),
        "phone_rate": round(sum(" phone " in f" {text} " for text in normalized) / count, 4),
        "spam_prediction_rate": round(float(spam_rate), 4),
        "mean_spam_probability": round(float(mean_score), 4),
    }


def main() -> None:
    frame = load_messages(DATA_PATH)
    labels = (frame["label"] == "spam").astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        frame["message"],
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    matrix = confusion_matrix(y_test, predictions).tolist()
    report = classification_report(
        y_test,
        predictions,
        target_names=["ham", "spam"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "dataset": "UCI SMS Spam Collection",
        "source": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "rows": int(len(frame)),
        "spam_rows": int(labels.sum()),
        "ham_rows": int((labels == 0).sum()),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "positive_class": "spam",
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision_spam": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall_spam": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_spam": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix": {
            "labels": ["ham", "spam"],
            "matrix": matrix,
        },
        "classification_report": report,
    }

    train_probabilities = pipeline.predict_proba(x_train)[:, 1]
    profile = message_stats(
        list(x_train),
        spam_rate=float((train_probabilities >= 0.5).mean()),
        mean_score=float(train_probabilities.mean()),
    )
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    profile["vocabulary_size"] = int(len(vectorizer.vocabulary_))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    print(f"Rows: {metrics['rows']}  (spam {metrics['spam_rows']}, ham {metrics['ham_rows']})")
    print(
        "Held-out  "
        f"accuracy {metrics['accuracy']:.3f}  "
        f"precision {metrics['precision_spam']:.3f}  "
        f"recall {metrics['recall_spam']:.3f}  "
        f"f1 {metrics['f1_spam']:.3f}  "
        f"roc-auc {metrics['roc_auc']:.3f}"
    )
    print("Confusion matrix [ham, spam] rows:", matrix)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
