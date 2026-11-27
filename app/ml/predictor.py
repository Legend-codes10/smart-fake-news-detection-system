"""Inference engine with per-article explainability and stylistic signal analysis."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import FeatureUnion, Pipeline

from app.config import (
    METRICS_PATH,
    MIN_RECOMMENDED_WORDS,
    MODEL_PATH,
    UNCERTAIN_HIGH,
    UNCERTAIN_LOW,
)
from app.ml.features import (
    LINGUISTIC_FEATURE_NAMES,
    combine_title_text,
    extract_stylistic_metrics,
    find_matched_cues,
)
from app.ml.trainer import train_and_save_model


class FakeNewsPredictor:
    """Thread-safe prediction and explainability service."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metrics_path: Path = METRICS_PATH,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self._lock = threading.Lock()
        self._pipeline: Pipeline | None = None
        self._metrics: dict[str, Any] | None = None

    def ensure_loaded(self) -> None:
        """Load trained artifacts from disk, training a baseline model if missing."""
        with self._lock:
            if self._pipeline is not None:
                return
            if not self.model_path.exists() or not self.metrics_path.exists():
                train_and_save_model(
                    model_path=self.model_path,
                    metrics_path=self.metrics_path,
                )
            self._pipeline = joblib.load(self.model_path)
            self._metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def reload(self) -> dict[str, Any]:
        """Force reload model and metrics from disk after retraining."""
        with self._lock:
            self._pipeline = joblib.load(self.model_path)
            self._metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            return self._metrics

    def get_metrics(self) -> dict[str, Any]:
        """Return model metadata and evaluation metrics."""
        self.ensure_loaded()
        assert self._metrics is not None
        return self._metrics

    def _explain_instance(self, combined_text: str, top_k: int = 8) -> dict[str, Any]:
        """Compute per-article n-gram and stylistic contributions from linear weights."""
        assert self._pipeline is not None
        features: FeatureUnion = self._pipeline.named_steps["features"]
        clf = self._pipeline.named_steps["clf"]

        tfidf = features.named_transformers["tfidf"]
        ling_pipe = features.named_transformers["linguistic"]

        tfidf_vec = tfidf.transform([combined_text])
        ling_vec = ling_pipe.transform([combined_text])

        coefs = clf.coef_[0]
        n_tfidf = len(tfidf.get_feature_names_out())
        tfidf_names = tfidf.get_feature_names_out()

        # TF-IDF contributions for tokens actually present in the input
        nonzero_indices = tfidf_vec.nonzero()[1]
        token_contributions: list[dict[str, Any]] = []
        for idx in nonzero_indices:
            contrib = float(tfidf_vec[0, idx] * coefs[idx])
            if abs(contrib) < 1e-4:
                continue
            token_contributions.append(
                {
                    "feature": str(tfidf_names[idx]),
                    "contribution": round(contrib, 4),
                    "direction": "FAKE" if contrib > 0 else "REAL",
                }
            )

        # Stylistic contributions
        style_contributions: list[dict[str, Any]] = []
        for i, feat_name in enumerate(LINGUISTIC_FEATURE_NAMES):
            contrib = float(ling_vec[0, i] * coefs[n_tfidf + i])
            if abs(contrib) < 1e-4:
                continue
            style_contributions.append(
                {
                    "feature": f"style:{feat_name}",
                    "contribution": round(contrib, 4),
                    "direction": "FAKE" if contrib > 0 else "REAL",
                }
            )

        fake_drivers = sorted(
            [c for c in token_contributions if c["contribution"] > 0],
            key=lambda x: x["contribution"],
            reverse=True,
        )[:top_k]

        real_drivers = sorted(
            [c for c in token_contributions if c["contribution"] < 0],
            key=lambda x: x["contribution"],
        )[:top_k]

        combined_top = sorted(
            token_contributions + style_contributions,
            key=lambda x: abs(x["contribution"]),
            reverse=True,
        )[: top_k + 4]

        return {
            "fake_drivers": fake_drivers,
            "real_drivers": real_drivers,
            "top_contributions": combined_top,
        }

    def predict(self, text: str, title: str | None = None) -> dict[str, Any]:
        """Classify a single news article and generate a full explainability report."""
        self.ensure_loaded()
        assert self._pipeline is not None

        combined = combine_title_text(title, text)
        if not combined.strip():
            raise ValueError("Article title or body text must not be empty.")

        probs = self._pipeline.predict_proba([combined])[0]
        real_prob = float(probs[0])
        fake_prob = float(probs[1])

        prediction = "FAKE" if fake_prob >= 0.5 else "REAL"
        confidence = max(fake_prob, real_prob)

        if fake_prob >= UNCERTAIN_HIGH:
            verdict = "LIKELY FAKE"
            risk_level = "HIGH" if fake_prob >= 0.80 else "ELEVATED"
        elif fake_prob <= UNCERTAIN_LOW:
            verdict = "LIKELY REAL"
            risk_level = "LOW"
        else:
            verdict = "UNCERTAIN"
            risk_level = "MEDIUM"

        stylistic = extract_stylistic_metrics(combined)
        cues = find_matched_cues(combined)
        explanation = self._explain_instance(combined)

        warnings: list[str] = []
        if stylistic["word_count"] < MIN_RECOMMENDED_WORDS:
            warnings.append(
                f"Input is very short ({int(stylistic['word_count'])} words). "
                "Predictions are more reliable on full headlines + article bodies."
            )
        if verdict == "UNCERTAIN":
            warnings.append(
                "Model probability falls in the uncertain band (40%–60%). "
                "Cross-check primary sources before drawing conclusions."
            )

        return {
            "prediction": prediction,
            "verdict": verdict,
            "risk_level": risk_level,
            "confidence": round(confidence, 4),
            "fake_probability": round(fake_prob, 4),
            "real_probability": round(real_prob, 4),
            "stylistic_signals": stylistic,
            "matched_cues": cues,
            "explanation": explanation,
            "warnings": warnings,
        }

    def predict_batch(self, items: list[dict[str, str | None]]) -> list[dict[str, Any]]:
        """Run predictions over a batch of articles."""
        return [
            self.predict(text=item.get("text") or "", title=item.get("title"))
            for item in items
        ]


predictor_service = FakeNewsPredictor()
