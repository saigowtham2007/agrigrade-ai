"""Phase 3 QA robustness, calibration, determinism, and latency tests for ML & OpenCV."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.service import AgriGradeService
from ml_pipeline.dataset import generate_synthetic_sample
from ml_pipeline.preprocessing import run_preprocessing


def _encode_jpg(bgr: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def _assert_bounded_result(res: dict) -> None:
    assert res["grade"] in {"A", "B", "C", "Reject"}
    assert 0.0 <= res["confidence"] <= 1.0
    assert isinstance(res["needs_manual_review"], bool)
    for key in ("size_score", "color_score", "defect_score"):
        val = res["metrics"][key]
        assert 0.0 <= val <= 1.0
        assert 0 <= round(val * 100) <= 100


@pytest.fixture(scope="module")
def qa_service(onnx_model_path: Path) -> AgriGradeService:
    return AgriGradeService(onnx_path=onnx_model_path)


def test_lighting_stress_robustness(qa_service: AgriGradeService) -> None:
    base = generate_synthetic_sample("onion", "Grade_A", seed=101, image_size=256)

    # Underexposed dark image
    dark = np.clip(base.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
    dark_res = qa_service.grade_image(_encode_jpg(dark), crop_type="onion")
    _assert_bounded_result(dark_res)
    assert dark_res["needs_manual_review"] is True

    # Overexposed washed-out highlight clipping
    overexposed = np.clip(base.astype(np.float32) * 1.9 + 115, 0, 255).astype(np.uint8)
    over_res = qa_service.grade_image(_encode_jpg(overexposed), crop_type="onion")
    _assert_bounded_result(over_res)
    assert over_res["needs_manual_review"] is True

    # Uneven directional shadow gradient across the tray
    _, xx = np.mgrid[0:256, 0:256].astype(np.float32) / 255.0
    shadow_grad = np.clip(0.28 + 0.85 * xx, 0.25, 1.0)[:, :, None]
    shadowed = np.clip(base.astype(np.float32) * shadow_grad, 0, 255).astype(np.uint8)
    shadow_res = qa_service.grade_image(_encode_jpg(shadowed), crop_type="onion")
    _assert_bounded_result(shadow_res)


def test_blur_noise_and_compression_robustness(qa_service: AgriGradeService) -> None:
    base = generate_synthetic_sample("onion", "Grade_A", seed=101, image_size=256)

    # Directional motion blur
    kernel = np.zeros((21, 21), dtype=np.float32)
    kernel[10, :] = 1.0 / 21.0
    motion_blur = cv2.filter2D(base, -1, kernel)
    motion_res = qa_service.grade_image(_encode_jpg(motion_blur), crop_type="onion")
    _assert_bounded_result(motion_res)
    assert motion_res["needs_manual_review"] is True

    # Low-resolution heavily compressed JPEG
    tiny = cv2.resize(base, (48, 48), interpolation=cv2.INTER_AREA)
    lowres = cv2.resize(tiny, (256, 256), interpolation=cv2.INTER_LINEAR)
    lowres_res = qa_service.grade_image(_encode_jpg(lowres, quality=15), crop_type="onion")
    _assert_bounded_result(lowres_res)
    assert lowres_res["needs_manual_review"] is True

    # Slight smartphone sensor noise
    rng = np.random.default_rng(77)
    noisy = np.clip(
        base.astype(np.float32) + rng.normal(0.0, 9.0, base.shape), 0, 255
    ).astype(np.uint8)
    noisy_res = qa_service.grade_image(_encode_jpg(noisy, quality=88), crop_type="onion")
    _assert_bounded_result(noisy_res)


def test_framing_edge_cases(qa_service: AgriGradeService) -> None:
    base = generate_synthetic_sample("onion", "Grade_A", seed=101, image_size=256)

    # Off-center crop near bottom-right corner on a wider canvas
    canvas = np.full((320, 320, 3), 215, dtype=np.uint8)
    canvas[64:320, 64:320] = base
    off_res = qa_service.grade_image(_encode_jpg(canvas), crop_type="onion")
    _assert_bounded_result(off_res)

    # Extreme zoom-in (center 110x110 region scaled up to 256x256)
    zoomed = cv2.resize(base[73:183, 73:183], (256, 256), interpolation=cv2.INTER_CUBIC)
    zoom_res = qa_service.grade_image(_encode_jpg(zoomed), crop_type="onion")
    _assert_bounded_result(zoom_res)

    # Blank / solid-color frames (dark, neutral, bright)
    for fill_val in (12, 135, 245):
        solid = np.full((256, 256, 3), fill_val, dtype=np.uint8)
        blank_res = qa_service.grade_image(_encode_jpg(solid), crop_type="onion")
        _assert_bounded_result(blank_res)
        assert blank_res["needs_manual_review"] is True
        assert blank_res["confidence"] < 0.70


def test_calibration_bounds_and_determinism(qa_service: AgriGradeService) -> None:
    cases = [
        ("onion", "Grade_A", 101),
        ("onion", "Reject", 202),
        ("wheat", "Grade_A", 303),
        ("rice", "Grade_B", 404),
    ]
    for crop, grade, seed in cases:
        raw_bytes = _encode_jpg(generate_synthetic_sample(crop, grade, seed=seed, image_size=256))
        runs = [qa_service.grade_image(raw_bytes, crop_type=crop) for _ in range(3)]
        first = runs[0]
        _assert_bounded_result(first)

        for subsequent in runs[1:]:
            assert subsequent["grade"] == first["grade"]
            assert subsequent["confidence"] == first["confidence"]
            assert subsequent["needs_manual_review"] == first["needs_manual_review"]
            assert subsequent["metrics"] == first["metrics"]
            assert subsequent["explanation"] == first["explanation"]
            assert subsequent["annotated_image"] == first["annotated_image"]


def test_cpu_inference_latency_budget(qa_service: AgriGradeService) -> None:
    samples = [
        ("onion", _encode_jpg(generate_synthetic_sample("onion", "Grade_A", seed=i, image_size=256)))
        for i in range(1, 6)
    ] + [
        ("wheat", _encode_jpg(generate_synthetic_sample("wheat", "Grade_B", seed=i, image_size=256)))
        for i in range(10, 15)
    ] + [
        ("rice", _encode_jpg(generate_synthetic_sample("rice", "Grade_C", seed=i, image_size=256)))
        for i in range(20, 25)
    ]

    latencies = []
    for crop, img_bytes in samples:
        t0 = time.perf_counter()
        res = qa_service.grade_image(img_bytes, crop_type=crop)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        _assert_bounded_result(res)
        prep = run_preprocessing(img_bytes, crop_type=crop)
        assert prep.model_input.shape == (1, 3, 224, 224)

    mean_ms = float(np.mean(latencies))
    assert mean_ms < 500.0, f"Mean CPU grading latency {mean_ms:.1f}ms exceeded 500ms budget"
