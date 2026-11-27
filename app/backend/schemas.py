"""Pydantic v2 request and response schemas for the Fake News Detection API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    title: str | None = Field(default="", max_length=500, description="Optional article headline.")
    text: str = Field(..., min_length=1, max_length=30000, description="News article body or claim text.")
    save_history: bool = Field(default=True, description="Whether to persist the result in history.")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Article text must not be empty or whitespace.")
        return value.strip()


class UrlPredictRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000, description="Public HTTP/HTTPS article URL.")
    save_history: bool = Field(default=True)


class BatchArticleItem(BaseModel):
    title: str | None = Field(default="")
    text: str = Field(..., min_length=1, max_length=30000)

    @field_validator("text")
    @classmethod
    def check_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Each batch item must include non-empty text.")
        return value.strip()


class BatchPredictRequest(BaseModel):
    items: list[BatchArticleItem] = Field(..., min_length=1, max_length=500)


class TokenContribution(BaseModel):
    feature: str
    contribution: float
    direction: Literal["FAKE", "REAL"]


class ExplanationPayload(BaseModel):
    fake_drivers: list[TokenContribution]
    real_drivers: list[TokenContribution]
    top_contributions: list[TokenContribution]


class MatchedCues(BaseModel):
    sensational_cues: list[str]
    credibility_cues: list[str]


class PredictResponse(BaseModel):
    record_id: int | None = None
    prediction: Literal["REAL", "FAKE"]
    verdict: Literal["LIKELY REAL", "UNCERTAIN", "LIKELY FAKE"]
    risk_level: Literal["LOW", "MEDIUM", "ELEVATED", "HIGH"]
    confidence: float
    fake_probability: float
    real_probability: float
    stylistic_signals: dict[str, float]
    matched_cues: MatchedCues
    explanation: ExplanationPayload
    warnings: list[str] = Field(default_factory=list)


class UrlPredictResponse(PredictResponse):
    url: str
    domain: str
    extracted_title: str
    extracted_text: str


class BatchItemResult(BaseModel):
    index: int
    title: str
    text_preview: str
    prediction: Literal["REAL", "FAKE"]
    verdict: Literal["LIKELY REAL", "UNCERTAIN", "LIKELY FAKE"]
    risk_level: Literal["LOW", "MEDIUM", "ELEVATED", "HIGH"]
    confidence: float
    fake_probability: float
    real_probability: float


class BatchPredictResponse(BaseModel):
    total: int
    fake_count: int
    real_count: int
    uncertain_count: int
    results: list[BatchItemResult]


class FeedbackRequest(BaseModel):
    user_label: Literal["REAL", "FAKE"]
    note: str | None = Field(default=None, max_length=500)


class RetrainRequest(BaseModel):
    include_feedback: bool = Field(
        default=True,
        description="Include verified user-corrected history records in retraining.",
    )


class HistoryRecord(BaseModel):
    id: int
    created_at: str
    source_type: str
    source_url: str | None
    title: str
    text_preview: str
    prediction: Literal["REAL", "FAKE"]
    verdict: str
    risk_level: str
    confidence: float
    fake_probability: float
    real_probability: float
    user_feedback: str | None
    feedback_note: str | None


class HistoryResponse(BaseModel):
    stats: dict[str, Any]
    items: list[HistoryRecord]
