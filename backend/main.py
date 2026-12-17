"""FastAPI inference server for AgriGrade AI."""

from __future__ import annotations

import logging
import math
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.database import DEFAULT_DB_PATH, VALID_GRADES, GradingDatabase
from backend.schemas import (
    GradeResponse,
    GradeStatsResponse,
    HealthResponse,
    HistoryListResponse,
)
from backend.service import AgriGradeService
from ml_pipeline.config import (
    CONFIDENCE_REVIEW_THRESHOLD,
    DEFAULT_CROP,
    DEFAULT_ONNX_PATH,
    MAX_UPLOAD_BYTES,
    SUPPORTED_CROPS,
)
from ml_pipeline.preprocessing import InvalidImageError

logger = logging.getLogger(__name__)

ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
GRADE_FILTER_MAP = {g.lower(): g for g in VALID_GRADES}

MAX_METADATA_LEN = 120
MAX_WEIGHT_KG = 1_000_000.0
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def _get_cors_origins() -> list[str]:
    env_origins = os.getenv("AGRIGRADE_CORS_ORIGINS", "").strip()
    if env_origins:
        return [origin.strip() for origin in env_origins.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def _parse_optional_weight(raw_weight: str | None) -> float | None:
    if raw_weight is None:
        return None
    cleaned = raw_weight.strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid weight_kg '{raw_weight}'. Expected a positive number.",
        ) from exc
    if not math.isfinite(val) or val <= 0 or val > MAX_WEIGHT_KG:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"weight_kg must be a finite number between 0 and {int(MAX_WEIGHT_KG)} kg.",
        )
    return val


def _validate_metadata_text(
    value: str | None, field_name: str, max_len: int = MAX_METADATA_LEN
) -> str | None:
    if value is None:
        return None
    cleaned = CONTROL_CHARS_RE.sub("", value).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_name} exceeds maximum length of {max_len} characters.",
        )
    return cleaned


def create_app(
    onnx_path: Path | str | None = None,
    db_path: Path | str | None = None,
) -> FastAPI:
    env_onnx = os.getenv("AGRIGRADE_ONNX_PATH")
    resolved_onnx = (
        Path(onnx_path)
        if onnx_path is not None
        else (Path(env_onnx) if env_onnx else DEFAULT_ONNX_PATH)
    )
    env_db = os.getenv("AGRIGRADE_DB_PATH")
    resolved_db = (
        Path(db_path)
        if db_path is not None
        else (Path(env_db) if env_db else DEFAULT_DB_PATH)
    )

    service = AgriGradeService(onnx_path=resolved_onnx)
    database = GradingDatabase(db_path=resolved_db)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if not service.is_ready:
            service.load_model()
        database.init_schema()
        app_instance.state.grading_service = service
        app_instance.state.grading_db = database
        yield

    app = FastAPI(
        title="AgriGrade AI Inference API",
        description=(
            "Automated agricultural produce quality grading powered by OpenCV, "
            "MobileNetV3-Small ONNX, and local SQLite receipt persistence."
        ),
        version="3.0.0",
        lifespan=lifespan,
    )
    app.state.grading_service = service
    app.state.grading_db = database

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_get_cors_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    SECURITY_HEADERS = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "SAMEORIGIN",
        "Referrer-Policy": "strict-origin-when-cross-origin",
    }

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        for header_k, header_v in SECURITY_HEADERS.items():
            response.headers.setdefault(header_k, header_v)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first_msg = errors[0].get("msg", "Invalid request parameters.") if errors else "Invalid request."
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": f"Request validation failed: {first_msg}"},
            headers=SECURITY_HEADERS,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An unexpected internal error occurred. Please retry or contact support."
            },
            headers=SECURITY_HEADERS,
        )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        svc: AgriGradeService = app.state.grading_service
        return HealthResponse(
            status="ok" if svc.is_ready else "degraded",
            model_loaded=svc.is_ready,
            backbone="mobilenet_v3_small",
            supported_crops=list(SUPPORTED_CROPS),
            review_confidence_threshold=CONFIDENCE_REVIEW_THRESHOLD,
        )

    @app.post("/api/v1/grade", response_model=GradeResponse, tags=["Grading"])
    async def grade_produce(
        file: UploadFile = File(..., description="Produce image file (JPEG, PNG, WEBP, BMP)"),
        crop_type: str = Form(DEFAULT_CROP, description="Crop type: onion, wheat, or rice"),
        farmer_name: str | None = Form(None, description="Optional farmer or seller name"),
        lot_id: str | None = Form(None, description="Optional mandi lot identifier"),
        center_name: str | None = Form(None, description="Optional procurement center name"),
        weight_kg: str | None = Form(None, description="Optional batch weight in kg"),
        use_tta: bool = Form(True, description="Enable fast 3-view Test-Time Augmentation"),
    ) -> GradeResponse:
        normalized_crop = crop_type.strip().lower()
        if normalized_crop not in SUPPORTED_CROPS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Unsupported crop_type '{crop_type}'. "
                    f"Supported options: {', '.join(SUPPORTED_CROPS)}."
                ),
            )

        clean_farmer = _validate_metadata_text(farmer_name, "farmer_name")
        clean_lot = _validate_metadata_text(lot_id, "lot_id")
        clean_center = _validate_metadata_text(center_name, "center_name")
        parsed_weight = _parse_optional_weight(weight_kg)

        content_type = (file.content_type or "").lower().split(";")[0].strip()
        filename_ext = Path(file.filename or "").suffix.lower()

        is_valid_mime = content_type in ALLOWED_MIME_TYPES
        is_generic_mime = content_type in ("", "application/octet-stream")
        if not is_valid_mime:
            if not (is_generic_mime and filename_ext in ALLOWED_EXTENSIONS):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Invalid file type '{content_type or filename_ext or 'unknown'}'. "
                        "Please upload a JPEG, PNG, WEBP, or BMP image."
                    ),
                )

        chunks: list[bytes] = []
        total_bytes = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="Uploaded image exceeds the maximum allowed size of 10 MB.",
                )
            chunks.append(chunk)

        image_bytes = b"".join(chunks)
        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )

        svc: AgriGradeService = app.state.grading_service
        if not svc.is_ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Grading model is not loaded. Run `python -m ml_pipeline.train` first.",
            )

        try:
            result = svc.grade_image(
                image_bytes,
                crop_type=normalized_crop,
                farmer_name=clean_farmer,
                lot_id=clean_lot,
                center_name=clean_center,
                weight_kg=parsed_weight,
                use_tta=use_tta,
            )
        except InvalidImageError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        db: GradingDatabase = app.state.grading_db
        db.save_record(result)
        return GradeResponse(**result)

    @app.get("/api/v1/history", response_model=HistoryListResponse, tags=["History"])
    async def list_history(
        page: int = Query(1, ge=1, le=10000),
        page_size: int = Query(20, ge=1, le=100),
        crop_type: str | None = Query(None),
        grade: str | None = Query(None),
        search: str | None = Query(None, max_length=120),
    ) -> HistoryListResponse:
        normalized_crop: str | None = None
        if crop_type and crop_type.strip():
            normalized_crop = crop_type.strip().lower()
            if normalized_crop not in SUPPORTED_CROPS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported crop_type filter '{crop_type}'.",
                )

        normalized_grade: str | None = None
        if grade and grade.strip():
            normalized_grade = GRADE_FILTER_MAP.get(grade.strip().lower())
            if normalized_grade is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported grade filter '{grade}'. Expected A, B, C, or Reject.",
                )

        clean_search = CONTROL_CHARS_RE.sub("", search).strip() if search else None

        db: GradingDatabase = app.state.grading_db
        payload = db.list_records(
            page=page,
            page_size=page_size,
            crop_type=normalized_crop,
            grade=normalized_grade,
            search=clean_search,
        )
        return HistoryListResponse(**payload)

    @app.get(
        "/api/v1/history/{receipt_id}",
        response_model=GradeResponse,
        tags=["History"],
    )
    async def get_history_record(receipt_id: str) -> GradeResponse:
        cleaned_id = CONTROL_CHARS_RE.sub("", receipt_id).strip()
        if not cleaned_id or len(cleaned_id) > 64:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid receipt_id format.",
            )
        db: GradingDatabase = app.state.grading_db
        record = db.get_record(cleaned_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Grading receipt '{cleaned_id}' not found.",
            )
        return GradeResponse(**record)

    @app.get("/api/v1/stats", response_model=GradeStatsResponse, tags=["Analytics"])
    async def get_stats(
        crop_type: str | None = Query(None),
    ) -> GradeStatsResponse:
        normalized_crop: str | None = None
        if crop_type and crop_type.strip():
            normalized_crop = crop_type.strip().lower()
            if normalized_crop not in SUPPORTED_CROPS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported crop_type filter '{crop_type}'.",
                )
        db: GradingDatabase = app.state.grading_db
        return GradeStatsResponse(**db.get_stats(crop_type=normalized_crop))

    return app


app = create_app()
