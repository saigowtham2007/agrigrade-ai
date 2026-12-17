"""Phase 4 unit and integration tests for crop-specific fusion, TTA stability, sanity checks, and coin calibration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.service import (
    CROP_FUSION_RUBRICS,
    AgriGradeService,
    compute_crop_cv_distribution,
)
from ml_pipeline.dataset import generate_synthetic_sample
from ml_pipeline.preprocessing import run_preprocessing


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def test_crop_specific_weighted_fusion_rubrics() -> None:
    for crop, rubric in CROP_FUSION_RUBRICS.items():
        total_w = rubric["size_weight"] + rubric["color_weight"] + rubric["defect_weight"]
        assert abs(total_w - 1.0) < 1e-6, f"Weights for {crop} must sum to 1.0"
        assert abs(rubric["onnx_weight"] + rubric["cv_weight"] - 1.0) < 1e-6

    # Onion penalizes discoloration heavier than wheat when discoloration_ratio is elevated
    _, onion_q = compute_crop_cv_distribution(
        "onion", size_score=0.80, color_score=0.70, defect_score=0.35, discoloration_ratio=0.25
    )
    _, wheat_q = compute_crop_cv_distribution(
        "wheat", size_score=0.80, color_score=0.70, defect_score=0.35, discoloration_ratio=0.25
    )
    assert onion_q != wheat_q
    assert onion_q < wheat_q


def test_tta_stability_and_latency(onnx_model_path: Path) -> None:
    svc = AgriGradeService(onnx_path=onnx_model_path)
    onion = generate_synthetic_sample("onion", "Grade_A", seed=101, image_size=256)
    flipped = cv2.flip(onion, 1)

    res_orig = svc.grade_image(_encode_png(onion), crop_type="onion", use_tta=True)
    res_flip = svc.grade_image(_encode_png(flipped), crop_type="onion", use_tta=True)
    res_no_tta = svc.grade_image(_encode_png(onion), crop_type="onion", use_tta=False)

    assert res_orig["tta_used"] is True
    assert res_no_tta["tta_used"] is False
    assert res_orig["grade"] == res_flip["grade"]
    assert abs(res_orig["confidence"] - res_flip["confidence"]) < 0.08
    assert res_orig["inference_time_ms"] < 500.0


def test_crop_sanity_mismatch_and_low_coverage_flags(onnx_model_path: Path) -> None:
    svc = AgriGradeService(onnx_path=onnx_model_path)

    # 1. Blue tarp image -> extreme hue mismatch
    blue_tarp = np.full((256, 256, 3), (210, 120, 20), dtype=np.uint8)
    cv2.circle(blue_tarp, (128, 128), 65, (235, 160, 30), -1)
    blue_res = svc.grade_image(_encode_png(blue_tarp), crop_type="onion")
    assert blue_res["needs_manual_review"] is True
    assert blue_res["confidence"] < 0.70
    assert len(blue_res["quality_warnings"]) >= 1

    # 2. Saturated red onion submitted as rice -> crop mismatch
    red_onion = generate_synthetic_sample("onion", "Grade_A", seed=101, image_size=256)
    mismatch_res = svc.grade_image(_encode_png(red_onion), crop_type="rice")
    assert mismatch_res["needs_manual_review"] is True
    assert mismatch_res["confidence"] < 0.70
    assert any("mismatch" in w.lower() for w in mismatch_res["quality_warnings"])

    # 3. Tiny foreground speck (<3.5% area) -> low foreground coverage
    tiny_fg = np.full((256, 256, 3), 232, dtype=np.uint8)
    cv2.circle(tiny_fg, (128, 128), 10, (70, 40, 145), -1)
    tiny_res = svc.grade_image(_encode_png(tiny_fg), crop_type="onion")
    assert tiny_res["needs_manual_review"] is True
    assert tiny_res["confidence"] < 0.70


def test_coin_marker_detection_and_relative_fallback(
    onnx_model_path: Path, tmp_path: Path
) -> None:
    # Without coin -> relative mode
    clean_onion = generate_synthetic_sample("onion", "Grade_A", seed=101, image_size=256)
    prep_no_coin = run_preprocessing(clean_onion, crop_type="onion")
    assert prep_no_coin.coin_circle is None
    assert prep_no_coin.size_metrics.calibration["mode"] == "relative"
    assert prep_no_coin.size_metrics.calibration["reference_marker_detected"] is False
    assert prep_no_coin.size_metrics.calibration["estimated_width_mm"] is None

    # With 25mm metallic coin placed in bottom-right corner -> coin_calibrated mode
    onion_with_coin = clean_onion.copy()
    cv2.circle(onion_with_coin, (218, 218), 16, (188, 192, 196), -1)
    cv2.circle(onion_with_coin, (218, 218), 16, (72, 76, 80), 2)
    prep_coin = run_preprocessing(onion_with_coin, crop_type="onion")
    assert prep_coin.coin_circle is not None
    assert prep_coin.size_metrics.calibration["mode"] == "coin_calibrated"
    assert prep_coin.size_metrics.calibration["reference_marker_detected"] is True
    assert prep_coin.size_metrics.calibration["mm_per_px"] > 0
    assert prep_coin.size_metrics.calibration["estimated_width_mm"] > 0

    # End-to-end API contract returns calibration and persists in history
    db_file = tmp_path / "phase4.db"
    with TestClient(create_app(onnx_path=onnx_model_path, db_path=db_file)) as client:
        res = client.post(
            "/api/v1/grade",
            data={"crop_type": "onion", "use_tta": "true"},
            files={"file": ("coin_onion.png", _encode_png(onion_with_coin), "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["tta_used"] is True
        assert body["calibration"]["mode"] == "coin_calibrated"
        assert body["calibration"]["reference_marker_detected"] is True

        hist = client.get(f"/api/v1/history/{body['receipt_id']}")
        assert hist.status_code == 200
        assert hist.json()["calibration"]["mode"] == "coin_calibrated"
