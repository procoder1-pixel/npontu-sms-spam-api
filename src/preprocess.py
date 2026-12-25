"""Text cleanup shared by training and the API."""

from __future__ import annotations

import re

from sklearn.base import BaseEstimator, TransformerMixin

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PHONE = re.compile(r"(?:\+?\d[\d\-\s()]{6,}\d)")
_CURRENCY = re.compile(r"[£$€]")
_DIGITS = re.compile(r"\d+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase a message and collapse URLs, phones, and amounts to tokens.

    Those tokens matter more than the exact link or short code, which changes
    every campaign and would otherwise look like a brand-new word.
    """
    cleaned = str(text).lower()
    cleaned = _URL.sub(" url ", cleaned)
    cleaned = _CURRENCY.sub(" currency ", cleaned)
    cleaned = _PHONE.sub(" phone ", cleaned)
    cleaned = _DIGITS.sub(" num ", cleaned)
    cleaned = _NON_ALPHA.sub(" ", cleaned)
    cleaned = _SPACES.sub(" ", cleaned).strip()
    return cleaned


class TextNormalizer(BaseEstimator, TransformerMixin):
    """Sklearn step so the saved pipeline cleans text the same way at serve time."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize_text(value) for value in X]
