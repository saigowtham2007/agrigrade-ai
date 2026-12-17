"""ONNX Runtime + calibrated crop-specific OpenCV fusion grading service with fast TTA."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from ml_pipeline.config import (
    CLASS_NAMES,
    CONFIDENCE_REVIEW_THRESHOLD,
    DEFAULT_CROP,
    DEFAULT_METADATA_PATH,
    DEFAULT_ONNX_PATH,
    GRADE_DISPLAY_MAP,
    IMAGE_SIZE,
    SUPPORTED_CROPS,
)
from ml_pipeline.preprocessing import (
    PreprocessingResult,
    encode_image_data_url,
    prepare_model_input,
    run_preprocessing,
)

# Calibrated crop-specific fusion weights and rubrics.
# Onions penalize discoloration/rot heavier; wheat & rice penalize spot/broken kernel ratios heavier.
CROP_FUSION_RUBRICS: dict[str, dict[str, Any]] = {
    "onion": {
        "size_weight": 0.26,
        "color_weight": 0.28,
        "defect_weight": 0.46,
        "discolor_penalty_weight": 0.14,
        "spot_penalty_weight": 0.08,
        "onnx_weight": 0.85,
        "cv_weight": 0.15,
        "centers": (0.85, 0.65, 0.44, 0.18),
        "sigma": 0.16,
    },
    "wheat": {
        "size_weight": 0.20,
        "color_weight": 0.32,
        "defect_weight": 0.48,
        "discolor_penalty_weight": 0.08,
        "spot_penalty_weight": 0.14,
        "onnx_weight": 0.86,
        "cv_weight": 0.14,
        "centers": (0.84, 0.65, 0.43, 0.18),
        "sigma": 0.16,
    },
    "rice": {
        "size_weight": 0.20,
        "color_weight": 0.36,
        "defect_weight": 0.44,
        "discolor_penalty_weight": 0.10,
        "spot_penalty_weight": 0.14,
        "onnx_weight": 0.86,
        "cv_weight": 0.14,
        "centers": (0.86, 0.66, 0.44, 0.19),
        "sigma": 0.16,
    },
}


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_crop_cv_distribution(
    crop_type: str,
    size_score: float,
    color_score: float,
    defect_score: float,
    dark_spot_ratio: float = 0.0,
    discoloration_ratio: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Map OpenCV metrics via crop-specific weighted rubric into grade probabilities."""
    rubric = CROP_FUSION_RUBRICS.get(crop_type, CROP_FUSION_RUBRICS[DEFAULT_CROP])
    cleanliness = max(0.0, 1.0 - defect_score)

    # Extra penalty on severe crop-specific defect drivers
    extra_penalty = (
        rubric["discolor_penalty_weight"] * min(1.0, discoloration_ratio * 2.5)
        + rubric["spot_penalty_weight"] * min(1.0, dark_spot_ratio * 2.5)
    )
    cv_quality = float(
        np.clip(
            rubric["size_weight"] * size_score
            + rubric["color_weight"] * color_score
            + rubric["defect_weight"] * cleanliness
            - 0.25 * extra_penalty,
            0.0,
            1.0,
        )
    )

    centers = np.array(rubric["centers"], dtype=np.float32)
    sigma = float(rubric["sigma"])
    raw = np.exp(-0.5 * ((cv_quality - centers) / sigma) ** 2)

    if defect_score >= 0.45:
        raw[0] *= 0.04
        raw[1] *= 0.22
        raw[3] *= 1.0 + defect_score * 1.2

    total = float(np.sum(raw))
    if total <= 1e-8:
        return np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32), cv_quality
    return (raw / total).astype(np.float32), cv_quality


def _build_tta_batch(prep: PreprocessingResult) -> np.ndarray:
    """Build a 3-view batch (original, horizontal flip, slight 90% center zoom) for fast CPU TTA."""
    orig = prep.model_input[0]
    hflip = orig[:, :, ::-1].copy()

    norm_bgr = prep.normalized_bgr
    h, w = norm_bgr.shape[:2]
    margin_y = max(2, int(round(h * 0.05)))
    margin_x = max(2, int(round(w * 0.05)))
    cropped = norm_bgr[margin_y : h - margin_y, margin_x : w - margin_x]
    if cropped.shape[0] >= 16 and cropped.shape[1] >= 16:
        zoom_view = prepare_model_input(cropped, image_size=IMAGE_SIZE)[0]
    else:
        zoom_view = orig

    return np.stack([orig, hflip, zoom_view], axis=0).astype(np.float32)


def _build_explanation(
    grade: str,
    crop_type: str,
    prep: PreprocessingResult,
    needs_manual_review: bool,
    warnings: list[str],
) -> str:
    size_s = prep.size_metrics.size_score
    color_s = prep.color_metrics.color_score
    defect_s = prep.defect_metrics.defect_score
    spot_pct = prep.defect_metrics.spot_ratio * 100.0
    cal = prep.size_metrics.calibration

    crop_label = crop_type.capitalize()
    size_desc = f"{size_s:.0%}"
    if cal.get("reference_marker_detected") and cal.get("estimated_width_mm"):
        size_desc = (
            f"{size_s:.0%} (~{cal['estimated_width_mm']:.0f}×"
            f"{cal['estimated_height_mm']:.0f} mm coin-calibrated)"
        )

    if grade == "A":
        summary = (
            f"{crop_label} sample shows strong size fullness ({size_desc}), "
            f"high color uniformity ({color_s:.0%}), and minimal surface defects "
            f"({spot_pct:.1f}% spot area)."
        )
    elif grade == "B":
        summary = (
            f"{crop_label} sample meets standard Grade B quality with moderate size "
            f"({size_desc}), good color consistency ({color_s:.0%}), and minor surface "
            f"blemishes ({spot_pct:.1f}% spot area)."
        )
    elif grade == "C":
        summary = (
            f"{crop_label} sample exhibits reduced visual grade due to uneven coloration "
            f"({color_s:.0%}), smaller sizing ({size_desc}), or visible surface spots "
            f"({spot_pct:.1f}% spot area)."
        )
    else:
        summary = (
            f"{crop_label} sample flagged as Reject due to pronounced surface defects/"
            f"discoloration (defect index {defect_s:.0%}, {spot_pct:.1f}% affected area) "
            f"or poor produce integrity."
        )

    if warnings:
        summary = f"{summary} Notice: {' '.join(warnings)}"
    elif needs_manual_review:
        summary = (
            f"{summary} Confidence is below {CONFIDENCE_REVIEW_THRESHOLD:.0%}; "
            "manual verification is recommended."
        )
    return summary


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _compute_verification_hash(
    receipt_id: str,
    timestamp: str,
    crop_type: str,
    grade: str,
    confidence: float,
    lot_id: str | None,
    farmer_name: str | None,
    center_name: str | None,
    weight_kg: float | None,
) -> str:
    canonical = "|".join(
        [
            receipt_id,
            timestamp,
            crop_type,
            grade,
            f"{confidence:.4f}",
            lot_id or "",
            farmer_name or "",
            center_name or "",
            f"{weight_kg:.3f}" if weight_kg is not None else "",
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16].upper()


class AgriGradeService:
    """Thread-safe CPU ONNX + crop-calibrated OpenCV grading engine."""

    def __init__(
        self,
        onnx_path: Path | str = DEFAULT_ONNX_PATH,
        metadata_path: Path | str | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else (self.onnx_path.parent / "model_metadata.json")
        )
        self._session: ort.InferenceSession | None = None
        self._input_name: str | None = None
        self.temperature: float = 1.0
        self.load_model()

    def load_model(self) -> bool:
        if not self.onnx_path.exists():
            self._session = None
            self._input_name = None
            self.temperature = 1.0
            return False

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

        meta_file = (
            self.metadata_path
            if self.metadata_path.exists()
            else DEFAULT_METADATA_PATH
        )
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                self.temperature = float(meta.get("temperature", 1.0))
            except Exception:
                self.temperature = 1.0
        return True

    @property
    def is_ready(self) -> bool:
        return self._session is not None and self._input_name is not None

    def grade_image(
        self,
        image_bytes: bytes,
        crop_type: str = DEFAULT_CROP,
        farmer_name: str | None = None,
        lot_id: str | None = None,
        center_name: str | None = None,
        weight_kg: float | None = None,
        use_tta: bool = True,
    ) -> dict:
        if not self.is_ready:
            raise RuntimeError(
                f"Inference model not loaded from {self.onnx_path}. "
                "Run `python -m ml_pipeline.train` to generate the ONNX model."
            )

        normalized_crop = crop_type.strip().lower()
        if normalized_crop not in SUPPORTED_CROPS:
            raise ValueError(
                f"Unsupported crop_type '{crop_type}'. "
                f"Supported crops: {', '.join(SUPPORTED_CROPS)}."
            )

        t0 = time.perf_counter()
        prep = run_preprocessing(image_bytes, crop_type=normalized_crop)

        assert self._session is not None and self._input_name is not None
        if use_tta:
            tta_batch = _build_tta_batch(prep)
            tta_logits = self._session.run(
                ["logits"], {self._input_name: tta_batch}
            )[0].astype(np.float32)
            tta_probs = _softmax(tta_logits, temperature=self.temperature)
            view_weights = np.array([0.50, 0.25, 0.25], dtype=np.float32)
            onnx_probs = np.sum(tta_probs * view_weights[:, None], axis=0)
            tta_disagreement = float(np.std(np.max(tta_probs, axis=1)))
            tta_view_preds = np.argmax(tta_probs, axis=1)
            tta_split_vote = len(set(tta_view_preds.tolist())) > 1
        else:
            logits = self._session.run(
                ["logits"], {self._input_name: prep.model_input}
            )[0][0].astype(np.float32)
            onnx_probs = _softmax(logits, temperature=self.temperature)
            tta_disagreement = 0.0
            tta_split_vote = False

        size_score = prep.size_metrics.size_score
        color_score = prep.color_metrics.color_score
        defect_score = prep.defect_metrics.defect_score

        rubric = CROP_FUSION_RUBRICS[normalized_crop]
        cv_probs, cv_quality = compute_crop_cv_distribution(
            crop_type=normalized_crop,
            size_score=size_score,
            color_score=color_score,
            defect_score=defect_score,
            dark_spot_ratio=prep.defect_metrics.dark_spot_ratio,
            discoloration_ratio=prep.defect_metrics.discoloration_ratio,
        )
        fused_probs = (
            rubric["onnx_weight"] * onnx_probs + rubric["cv_weight"] * cv_probs
        )
        fused_probs = fused_probs / np.sum(fused_probs)

        if defect_score >= 0.78 and (onnx_probs[0] < 0.75 or prep.defect_metrics.dark_spot_ratio >= 0.25):
            fused_probs[0] *= 0.10
            fused_probs[1] *= 0.25
            fused_probs[3] = max(fused_probs[3], 0.50)
            fused_probs /= np.sum(fused_probs)
        elif defect_score >= 0.60 and onnx_probs[0] < 0.65:
            fused_probs[0] *= 0.20
            fused_probs /= np.sum(fused_probs)

        pred_idx = int(np.argmax(fused_probs))
        grade = GRADE_DISPLAY_MAP[CLASS_NAMES[pred_idx]]
        confidence = float(fused_probs[pred_idx])

        # Gentle TTA uncertainty damping when augmented views disagree on borderline produce
        if tta_split_vote or tta_disagreement > 0.14:
            confidence *= 0.92

        warnings: list[str] = []
        if prep.is_uniform_frame:
            confidence = min(confidence, 0.35)
            warnings.append(
                "No distinct produce specimen could be segmented from the frame; manual check required."
            )
        else:
            if prep.is_crop_mismatch and prep.sanity_warning:
                confidence = min(confidence * 0.55, 0.52)
                warnings.append(prep.sanity_warning)
            elif prep.low_foreground_coverage and prep.sanity_warning:
                confidence = min(confidence * 0.68, 0.62)
                warnings.append(prep.sanity_warning)

            if prep.is_overexposed:
                confidence = min(confidence * 0.72, 0.62)
                warnings.append(
                    "Severe overexposure/highlight washout detected; retake under softer lighting or verify manually."
                )
            if prep.is_underexposed:
                confidence = min(confidence * 0.72, 0.62)
                warnings.append(
                    "Severe underexposure/low lighting detected; retake under brighter illumination or verify manually."
                )
            if prep.is_blurry:
                confidence = min(confidence * 0.68, 0.64)
                warnings.append(
                    f"Low image sharpness detected (blur score {prep.blur_variance:.1f}); retake in clear focus or review manually."
                )

        confidence = round(float(np.clip(confidence, 0.0, 1.0)), 4)
        needs_manual_review = confidence < CONFIDENCE_REVIEW_THRESHOLD
        explanation = _build_explanation(
            grade=grade,
            crop_type=normalized_crop,
            prep=prep,
            needs_manual_review=needs_manual_review,
            warnings=warnings,
        )

        annotated_image = encode_image_data_url(prep.annotated_bgr, fmt="png")
        original_thumbnail = encode_image_data_url(
            prep.original_bgr, fmt="jpeg", max_side=280, jpeg_quality=84
        )

        now_utc = datetime.now(timezone.utc)
        receipt_id = f"AG-{now_utc.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        timestamp = now_utc.isoformat()

        clean_farmer = _clean_optional_text(farmer_name)
        clean_lot = _clean_optional_text(lot_id)
        clean_center = _clean_optional_text(center_name)
        clean_weight = round(float(weight_kg), 3) if weight_kg is not None else None

        verification_hash = _compute_verification_hash(
            receipt_id=receipt_id,
            timestamp=timestamp,
            crop_type=normalized_crop,
            grade=grade,
            confidence=confidence,
            lot_id=clean_lot,
            farmer_name=clean_farmer,
            center_name=clean_center,
            weight_kg=clean_weight,
        )

        inference_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        calibration_info = prep.size_metrics.calibration
        return {
            "receipt_id": receipt_id,
            "timestamp": timestamp,
            "verification_hash": verification_hash,
            "grade": grade,
            "confidence": confidence,
            "needs_manual_review": needs_manual_review,
            "metrics": {
                "size_score": round(float(size_score), 4),
                "color_score": round(float(color_score), 4),
                "defect_score": round(float(defect_score), 4),
            },
            "explanation": explanation,
            "inference_time_ms": inference_time_ms,
            "crop_type": normalized_crop,
            "quality_warnings": warnings,
            "farmer_name": clean_farmer,
            "lot_id": clean_lot,
            "center_name": clean_center,
            "weight_kg": clean_weight,
            "annotated_image": annotated_image,
            "original_thumbnail": original_thumbnail,
            "calibration": calibration_info,
            "tta_used": use_tta,
            "defect_summary": {
                "spot_ratio": prep.defect_metrics.spot_ratio,
                "dark_spot_ratio": prep.defect_metrics.dark_spot_ratio,
                "discoloration_ratio": prep.defect_metrics.discoloration_ratio,
                "segmentation_mode": prep.segmentation_mode,
                "bounding_box": prep.size_metrics.bounding_box,
                "cv_quality_index": round(cv_quality, 4),
                "calibration": calibration_info,
                "tta_used": use_tta,
            },
        }
