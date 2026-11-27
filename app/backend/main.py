"""FastAPI application exposing fake news detection, URL scraping, batch CSV, and history APIs."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.backend.schemas import (
    BatchItemResult,
    BatchPredictRequest,
    BatchPredictResponse,
    FeedbackRequest,
    HistoryResponse,
    PredictRequest,
    PredictResponse,
    RetrainRequest,
    UrlPredictRequest,
    UrlPredictResponse,
)
from app.backend.storage import history_storage
from app.ml.predictor import predictor_service
from app.ml.trainer import train_and_save_model
from app.utils.scraper import ArticleFetchError, fetch_article_from_url


@asynccontextmanager
async def lifespan(_: FastAPI):
    predictor_service.ensure_loaded()
    yield


app = FastAPI(
    title="Smart Fake News Detection API",
    description=(
        "Explainable machine learning API for detecting fake news, clickbait, and "
        "misinformation using TF-IDF n-grams and linguistic/stylistic signals."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and active model readiness."""
    metrics = predictor_service.get_metrics()
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": metrics.get("model_name"),
        "dataset_size": metrics.get("dataset_size"),
        "trained_at": metrics.get("trained_at"),
    }


@app.post("/api/v1/predict", response_model=PredictResponse)
def predict_article(payload: PredictRequest) -> PredictResponse:
    """Analyze a headline and article text and return verdict + explainability signals."""
    try:
        result = predictor_service.predict(text=payload.text, title=payload.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    record_id: int | None = None
    if payload.save_history:
        record_id = history_storage.add_record(
            source_type="text",
            title=payload.title or "",
            full_text=payload.text,
            result=result,
        )

    return PredictResponse(record_id=record_id, **result)


@app.post("/api/v1/predict-url", response_model=UrlPredictResponse)
def predict_from_url(payload: UrlPredictRequest) -> UrlPredictResponse:
    """Fetch a public news article URL, extract headline/body, and analyze credibility."""
    try:
        article = fetch_article_from_url(payload.url)
    except ArticleFetchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = predictor_service.predict(text=article["text"], title=article["title"])

    record_id: int | None = None
    if payload.save_history:
        record_id = history_storage.add_record(
            source_type="url",
            source_url=payload.url,
            title=article["title"],
            full_text=article["text"],
            result=result,
        )

    return UrlPredictResponse(
        record_id=record_id,
        url=payload.url,
        domain=article["domain"],
        extracted_title=article["title"],
        extracted_text=article["text"],
        **result,
    )


def _build_batch_response(items: list[dict[str, str | None]]) -> BatchPredictResponse:
    results: list[BatchItemResult] = []
    fake_count = 0
    real_count = 0
    uncertain_count = 0

    for idx, item in enumerate(items):
        title = (item.get("title") or "").strip()
        text = (item.get("text") or "").strip()
        res = predictor_service.predict(text=text, title=title)
        if res["verdict"] == "LIKELY FAKE":
            fake_count += 1
        elif res["verdict"] == "LIKELY REAL":
            real_count += 1
        else:
            uncertain_count += 1

        preview = text.replace("\n", " ")
        if len(preview) > 140:
            preview = preview[:137] + "..."

        results.append(
            BatchItemResult(
                index=idx,
                title=title,
                text_preview=preview,
                prediction=res["prediction"],
                verdict=res["verdict"],
                risk_level=res["risk_level"],
                confidence=res["confidence"],
                fake_probability=res["fake_probability"],
                real_probability=res["real_probability"],
            )
        )

    return BatchPredictResponse(
        total=len(results),
        fake_count=fake_count,
        real_count=real_count,
        uncertain_count=uncertain_count,
        results=results,
    )


@app.post("/api/v1/predict-batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    """Analyze a batch of JSON-submitted news articles."""
    items = [{"title": item.title, "text": item.text} for item in payload.items]
    return _build_batch_response(items)


@app.post("/api/v1/predict-csv", response_model=BatchPredictResponse)
async def predict_csv(
    file: UploadFile = File(...),
    text_column: str = Query(default="text"),
    title_column: str = Query(default="title"),
) -> BatchPredictResponse:
    """Analyze articles from an uploaded CSV file."""
    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV file exceeds 5 MB limit.")

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    if text_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{text_column}' not found in CSV. Available: {list(df.columns)}",
        )
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")
    if len(df) > 500:
        raise HTTPException(status_code=400, detail="Batch CSV is limited to 500 rows per request.")

    has_title = title_column in df.columns
    items: list[dict[str, str | None]] = []
    for _, row in df.iterrows():
        text_val = "" if pd.isna(row[text_column]) else str(row[text_column]).strip()
        if not text_val:
            continue
        title_val = ""
        if has_title and not pd.isna(row[title_column]):
            title_val = str(row[title_column]).strip()
        items.append({"title": title_val, "text": text_val})

    if not items:
        raise HTTPException(status_code=400, detail="No non-empty text rows found in CSV.")

    return _build_batch_response(items)


@app.get("/api/v1/model-info")
def get_model_info() -> dict[str, Any]:
    """Return active model metrics, benchmark comparisons, and top global indicators."""
    return predictor_service.get_metrics()


@app.post("/api/v1/retrain")
def retrain_model(payload: RetrainRequest) -> dict[str, Any]:
    """Retrain the ML pipeline (optionally incorporating user-verified history feedback)."""
    feedback_samples = (
        history_storage.get_feedback_training_samples()
        if payload.include_feedback
        else []
    )
    train_and_save_model(feedback_samples=feedback_samples)
    updated_metrics = predictor_service.reload()
    return {
        "status": "retrained",
        "feedback_samples_used": len(feedback_samples),
        "metrics": updated_metrics,
    }


@app.get("/api/v1/history", response_model=HistoryResponse)
def get_history(
    limit: int = Query(default=100, ge=1, le=500),
    search: str | None = Query(default=None),
) -> HistoryResponse:
    """List past predictions and aggregate usage statistics."""
    return HistoryResponse(
        stats=history_storage.get_stats(),
        items=history_storage.list_records(limit=limit, search=search),
    )


@app.post("/api/v1/history/{record_id}/feedback")
def submit_feedback(record_id: int, payload: FeedbackRequest) -> dict[str, Any]:
    """Attach human verification feedback (REAL or FAKE) to a history record."""
    updated = history_storage.set_feedback(
        record_id=record_id,
        user_label=payload.user_label,
        note=payload.note,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="History record not found.")
    return {"status": "updated", "record_id": record_id, "user_feedback": payload.user_label}


@app.delete("/api/v1/history/{record_id}")
def delete_history_record(record_id: int) -> dict[str, Any]:
    """Delete a prediction record from SQLite history."""
    deleted = history_storage.delete_record(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="History record not found.")
    return {"status": "deleted", "record_id": record_id}
