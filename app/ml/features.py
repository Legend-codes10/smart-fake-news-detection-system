"""Text normalization and linguistic/stylistic feature extraction."""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SENSATIONAL_PATTERNS = [
    r"\bshocking\b",
    r"\bbreaking\b",
    r"\bmiracle\b",
    r"\bsecret\b",
    r"\bexposed\b",
    r"\bcover[- ]?up\b",
    r"\bhoax\b",
    r"\bconspiracy\b",
    r"\bmainstream media\b",
    r"\bthey don'?t want you to know\b",
    r"\bwake up\b",
    r"\bshare before (?:it'?s|they) delete\b",
    r"\bbanned\b",
    r"\b100%\s*(?:proven|guaranteed|cure|effective)\b",
    r"\bunbelievable\b",
    r"\bjaw[- ]?dropping\b",
    r"\bdeep state\b",
    r"\bbig pharma\b",
    r"\bmind[- ]?blowing\b",
    r"\binstant(?:ly)?\b",
    r"\burgent\b",
    r"\bviral\b",
    r"\bdestroy(?:ed|s)?\b",
    r"\btraitor\b",
    r"\bscam\b",
]

CREDIBILITY_PATTERNS = [
    r"\baccording to\b",
    r"\bpublished in\b",
    r"\bresearchers at\b",
    r"\bstudy (?:published|found|conducted)\b",
    r"\bspokesperson\b",
    r"\bofficials said\b",
    r"\bdata (?:from|showed|released)\b",
    r"\bpeer[- ]?reviewed\b",
    r"\bpercent\b",
    r"\breported (?:on|that)\b",
    r"\bstatement\b",
    r"\bdepartment of\b",
    r"\buniversity of\b",
    r"\binstitute\b",
    r"\bfederal\b",
    r"\bministry\b",
    r"\banalysts\b",
    r"\bquarterly\b",
]

_SENSATIONAL_RE = [re.compile(p, re.IGNORECASE) for p in SENSATIONAL_PATTERNS]
_CREDIBILITY_RE = [re.compile(p, re.IGNORECASE) for p in CREDIBILITY_PATTERNS]
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\b[A-Za-z0-9']+\b")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")


def clean_text(text: str) -> str:
    """Normalize URLs and excessive whitespace while preserving casing signals separately."""
    if not isinstance(text, str):
        return ""
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def combine_title_text(title: str | None, text: str) -> str:
    """Combine optional headline and article body into a single unified string."""
    title_clean = (title or "").strip()
    body_clean = (text or "").strip()
    if title_clean and body_clean:
        return f"{title_clean}. {body_clean}"
    return title_clean or body_clean


def extract_stylistic_metrics(raw_text: str) -> dict[str, float]:
    """Compute human-readable stylistic and linguistic indicators for a single article."""
    text = raw_text or ""
    char_count = max(len(text), 1)
    words = _WORD_RE.findall(text)
    word_count = max(len(words), 1)

    alpha_words = [w for w in words if any(c.isalpha() for c in w)]
    upper_words = [w for w in alpha_words if len(w) >= 2 and w.isupper()]
    caps_word_ratio = len(upper_words) / max(len(alpha_words), 1)

    upper_chars = sum(1 for c in text if c.isupper())
    alpha_chars = sum(1 for c in text if c.isalpha())
    caps_char_ratio = upper_chars / max(alpha_chars, 1)

    exclamation_count = text.count("!")
    question_count = text.count("?")
    exclamation_density = (exclamation_count / char_count) * 100.0
    question_density = (question_count / char_count) * 100.0

    sensational_hits = sum(len(rx.findall(text)) for rx in _SENSATIONAL_RE)
    credibility_hits = sum(len(rx.findall(text)) for rx in _CREDIBILITY_RE)

    sensational_rate = (sensational_hits / word_count) * 100.0
    credibility_rate = (credibility_hits / word_count) * 100.0

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    avg_sentence_len = word_count / max(len(sentences), 1)
    avg_word_len = sum(len(w) for w in words) / word_count
    lexical_diversity = len({w.lower() for w in words}) / word_count

    digit_tokens = sum(1 for w in words if any(c.isdigit() for c in w))
    numeric_density = (digit_tokens / word_count) * 100.0
    quote_count = text.count('"') + text.count("“") + text.count("”")
    has_quotes_rate = (quote_count / word_count) * 100.0

    return {
        "word_count": float(len(words)),
        "caps_word_ratio": round(caps_word_ratio, 4),
        "caps_char_ratio": round(caps_char_ratio, 4),
        "exclamation_density": round(exclamation_density, 4),
        "question_density": round(question_density, 4),
        "sensational_hits": float(sensational_hits),
        "credibility_hits": float(credibility_hits),
        "sensational_rate": round(sensational_rate, 4),
        "credibility_rate": round(credibility_rate, 4),
        "avg_sentence_len": round(avg_sentence_len, 2),
        "avg_word_len": round(avg_word_len, 2),
        "lexical_diversity": round(lexical_diversity, 4),
        "numeric_density": round(numeric_density, 4),
        "quote_rate": round(has_quotes_rate, 4),
    }


LINGUISTIC_FEATURE_NAMES = [
    "caps_word_ratio",
    "caps_char_ratio",
    "exclamation_density",
    "question_density",
    "sensational_rate",
    "credibility_rate",
    "avg_sentence_len",
    "avg_word_len",
    "lexical_diversity",
    "numeric_density",
    "quote_rate",
]


class LinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer converting raw texts into stylistic feature vectors."""

    def fit(self, X: Iterable[str], y: Any = None) -> "LinguisticFeatureExtractor":
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows = []
        for text in X:
            metrics = extract_stylistic_metrics(text or "")
            rows.append([metrics[name] for name in LINGUISTIC_FEATURE_NAMES])
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(LINGUISTIC_FEATURE_NAMES, dtype=object)


def find_matched_cues(raw_text: str) -> dict[str, list[str]]:
    """Return exact matched sensational and credibility phrases found in the text."""
    text = raw_text or ""
    sensational = []
    for rx in _SENSATIONAL_RE:
        for match in rx.findall(text):
            token = match.strip()
            if token and token.lower() not in {s.lower() for s in sensational}:
                sensational.append(token)

    credibility = []
    for rx in _CREDIBILITY_RE:
        for match in rx.findall(text):
            token = match.strip()
            if token and token.lower() not in {c.lower() for c in credibility}:
                credibility.append(token)

    return {
        "sensational_cues": sensational[:12],
        "credibility_cues": credibility[:12],
    }
