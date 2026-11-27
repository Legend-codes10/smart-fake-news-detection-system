"""Unit tests for dataset loading, feature extraction, training, and prediction."""

from __future__ import annotations

from pathlib import Path

from app.ml.dataset import build_default_dataframe, normalize_label_value
from app.ml.features import extract_stylistic_metrics, find_matched_cues
from app.ml.predictor import FakeNewsPredictor
from app.ml.trainer import train_and_save_model
from app.utils.scraper import ArticleFetchError, extract_article_from_html, fetch_article_from_url
import pytest


def test_default_dataset_is_balanced() -> None:
    df = build_default_dataframe()
    assert len(df) >= 120
    counts = df["label"].value_counts().to_dict()
    assert counts[0] >= 50
    assert counts[1] >= 50


def test_label_normalization() -> None:
    assert normalize_label_value("FAKE") == 1
    assert normalize_label_value("real") == 0
    assert normalize_label_value(1) == 1
    assert normalize_label_value(0) == 0


def test_stylistic_metrics_and_cues() -> None:
    sample = (
        "SHOCKING!! Big Pharma doesn't want you to know this 100% proven secret! "
        "Wake up NOW!!"
    )
    metrics = extract_stylistic_metrics(sample)
    assert metrics["caps_word_ratio"] > 0.1
    assert metrics["exclamation_density"] > 2.0
    assert metrics["sensational_hits"] >= 3

    cues = find_matched_cues(sample)
    assert len(cues["sensational_cues"]) >= 3


def test_train_and_predict_roundtrip(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.csv"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    summary = train_and_save_model(
        dataset_path=dataset_path,
        model_path=model_path,
        metrics_path=metrics_path,
    )
    assert model_path.exists()
    assert metrics_path.exists()
    assert summary["primary_metrics"]["accuracy"] >= 0.85

    predictor = FakeNewsPredictor(model_path=model_path, metrics_path=metrics_path)

    fake_res = predictor.predict(
        title="SHOCKING: Miracle Cure Melts Cancer Overnight!!",
        text=(
            "BREAKING!! Big Pharma doesn't want you to know this banned kitchen secret! "
            "Share before they delete it and wake up!!"
        ),
    )
    assert fake_res["prediction"] == "FAKE"
    assert fake_res["fake_probability"] > 0.6

    real_res = predictor.predict(
        title="Central Bank Leaves Overnight Interest Rate Unchanged",
        text=(
            "According to a quarterly statement published Wednesday, monetary policymakers "
            "held the benchmark rate at 4.25 percent following moderating services inflation."
        ),
    )
    assert real_res["prediction"] == "REAL"
    assert real_res["real_probability"] > 0.6
    assert "top_contributions" in real_res["explanation"]


def test_html_article_extractor_and_ssrf_guard() -> None:
    html = """
    <html>
      <head><title>Ignored Title</title><meta property="og:title" content="City Approves Budget"/></head>
      <body>
        <article>
          <p>The city council voted unanimously on Tuesday to approve the annual maintenance budget.</p>
          <p>Officials said funding prioritizes transit repairs and drinking water infrastructure.</p>
        </article>
      </body>
    </html>
    """
    parsed = extract_article_from_html(html, url="https://example.org/news/budget")
    assert parsed["title"] == "City Approves Budget"
    assert parsed["domain"] == "example.org"
    assert "city council voted" in parsed["text"]

    with pytest.raises(ArticleFetchError):
        fetch_article_from_url("http://127.0.0.1:8000/secret")
