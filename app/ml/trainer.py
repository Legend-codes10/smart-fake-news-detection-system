"""Model training, multi-classifier benchmarking, and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from app.config import DATASET_PATH, METRICS_PATH, MODEL_PATH
from app.ml.dataset import append_feedback_samples, load_dataset
from app.ml.features import (
    LINGUISTIC_FEATURE_NAMES,
    LinguisticFeatureExtractor,
    clean_text,
    combine_title_text,
)


def build_feature_union() -> FeatureUnion:
    """Build combined TF-IDF n-gram + scaled linguistic feature extractor."""
    tfidf = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        max_features=8000,
        min_df=2,
        max_df=0.92,
        sublinear_tf=True,
        stop_words="english",
    )
    linguistic = Pipeline(
        steps=[
            ("extract", LinguisticFeatureExtractor()),
            ("scale", StandardScaler()),
        ]
    )
    return FeatureUnion(
        transformer_list=[
            ("tfidf", tfidf),
            ("linguistic", linguistic),
        ]
    )


def build_primary_pipeline() -> Pipeline:
    """Build the explainable primary classification pipeline."""
    return Pipeline(
        steps=[
            ("features", build_feature_union()),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1500,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    return metrics


def _extract_top_global_features(pipeline: Pipeline, top_k: int = 15) -> dict[str, list[dict[str, float | str]]]:
    """Extract top global positive (FAKE) and negative (REAL) weighted features."""
    features: FeatureUnion = pipeline.named_steps["features"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    tfidf: TfidfVectorizer = features.named_transformers["tfidf"]

    tfidf_names = list(tfidf.get_feature_names_out())
    ling_names = [f"style:{name}" for name in LINGUISTIC_FEATURE_NAMES]
    all_names = tfidf_names + ling_names
    coefs = clf.coef_[0]

    top_fake_idx = np.argsort(coefs)[-top_k:][::-1]
    top_real_idx = np.argsort(coefs)[:top_k]

    return {
        "top_fake_indicators": [
            {"feature": str(all_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_fake_idx
        ],
        "top_real_indicators": [
            {"feature": str(all_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_real_idx
        ],
    }


def train_and_save_model(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    feedback_samples: list[tuple[str, str, int]] | None = None,
) -> dict[str, Any]:
    """Train the primary model, benchmark candidate models, and persist artifacts."""
    df = load_dataset(dataset_path)
    if feedback_samples:
        df = append_feedback_samples(feedback_samples, df)

    X = pd.Series(
        [combine_title_text(row["title"], row["text"]) for _, row in df.iterrows()],
        dtype="object",
    )
    y = df["label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # 1. Primary explainable model (LogisticRegression on TF-IDF + Linguistic Features)
    primary_eval = build_primary_pipeline()
    primary_eval.fit(X_train, y_train)
    y_pred = primary_eval.predict(X_test)
    y_prob = primary_eval.predict_proba(X_test)[:, 1]
    primary_metrics = _evaluate_predictions(y_test, y_pred, y_prob)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(build_primary_pipeline(), X, y, cv=cv, scoring="f1")
    primary_metrics["cv_f1_mean"] = round(float(np.mean(cv_scores)), 4)
    primary_metrics["cv_f1_std"] = round(float(np.std(cv_scores)), 4)

    # 2. Benchmark candidate models on the exact same split
    benchmarks: list[dict[str, Any]] = [
        {"model": "Logistic Regression (TF-IDF + Linguistic)", **primary_metrics}
    ]

    candidate_specs = [
        (
            "Calibrated Linear SVC (TF-IDF + Linguistic)",
            Pipeline(
                steps=[
                    ("features", build_feature_union()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(C=1.0, class_weight="balanced", random_state=42),
                            cv=3,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Passive Aggressive / SGD Hinge (TF-IDF + Linguistic)",
            Pipeline(
                steps=[
                    ("features", build_feature_union()),
                    (
                        "clf",
                        SGDClassifier(
                            loss="hinge",
                            penalty=None,
                            learning_rate="pa1",
                            eta0=1.0,
                            max_iter=1000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Multinomial Naive Bayes (TF-IDF Only)",
            Pipeline(
                steps=[
                    (
                        "tfidf",
                        TfidfVectorizer(
                            preprocessor=clean_text,
                            ngram_range=(1, 2),
                            max_features=8000,
                            min_df=2,
                            sublinear_tf=True,
                            stop_words="english",
                        ),
                    ),
                    ("clf", MultinomialNB(alpha=0.5)),
                ]
            ),
        ),
    ]

    for name, candidate in candidate_specs:
        candidate.fit(X_train, y_train)
        c_pred = candidate.predict(X_test)
        c_prob = (
            candidate.predict_proba(X_test)[:, 1]
            if hasattr(candidate, "predict_proba")
            else None
        )
        c_metrics = _evaluate_predictions(y_test, c_pred, c_prob)
        benchmarks.append({"model": name, **c_metrics})

    # Fit production pipeline on full dataset
    final_pipeline = build_primary_pipeline()
    final_pipeline.fit(X, y)

    global_indicators = _extract_top_global_features(final_pipeline)
    total_features = len(
        final_pipeline.named_steps["features"].named_transformers["tfidf"].get_feature_names_out()
    ) + len(LINGUISTIC_FEATURE_NAMES)

    metrics_payload: dict[str, Any] = {
        "model_name": "Logistic Regression (TF-IDF + Linguistic Features)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_distribution": {
            "REAL": int((y == 0).sum()),
            "FAKE": int((y == 1).sum()),
        },
        "total_features": int(total_features),
        "primary_metrics": primary_metrics,
        "benchmarks": benchmarks,
        **global_indicators,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return metrics_payload


if __name__ == "__main__":
    summary = train_and_save_model()
    print(json.dumps(summary["primary_metrics"], indent=2))
