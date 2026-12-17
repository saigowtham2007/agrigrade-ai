"""Pydantic response and health schemas for the AgriGrade AI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GradeMetrics(BaseModel):
    size_score: float = Field(..., ge=0.0, le=1.0)
    color_score: float = Field(..., ge=0.0, le=1.0)
    defect_score: float = Field(..., ge=0.0, le=1.0)


class GradeResponse(BaseModel):
    receipt_id: str
    timestamp: str
    verification_hash: str
    grade: Literal["A", "B", "C", "Reject"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_manual_review: bool
    metrics: GradeMetrics
    explanation: str
    inference_time_ms: float = Field(..., ge=0.0)
    crop_type: Literal["onion", "wheat", "rice"]
    quality_warnings: list[str] = Field(default_factory=list)
    farmer_name: str | None = None
    lot_id: str | None = None
    center_name: str | None = None
    weight_kg: float | None = None
    annotated_image: str
    original_thumbnail: str
    defect_summary: dict[str, Any] = Field(default_factory=dict)
    calibration: dict[str, Any] = Field(default_factory=dict)
    tta_used: bool = False


class HistoryListResponse(BaseModel):
    items: list[GradeResponse]
    total: int = Field(..., ge=0)
    page: int = Field(..., ge=1)
    page_size: int = Field(..., ge=1)
    total_pages: int = Field(..., ge=1)


class GradeStatsResponse(BaseModel):
    total_graded: int = Field(..., ge=0)
    grade_counts: dict[str, int]
    average_confidence: float = Field(..., ge=0.0, le=1.0)
    manual_review_count: int = Field(..., ge=0)
    manual_review_rate: float = Field(..., ge=0.0, le=1.0)
    grade_a_rate: float = Field(..., ge=0.0, le=1.0)
    crop_counts: dict[str, int]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    backbone: str
    supported_crops: list[str]
    review_confidence_threshold: float
