"""Unit tests for OpenCV preprocessing, segmentation, and feature extraction."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ml_pipeline.dataset import generate_synthetic_sample
from ml_pipeline.preprocessing import (
    InvalidImageError,
    decode_image_bytes,
    encode_image_data_url,
    extract_defect_metrics,
    normalize_lighting,
    run_preprocessing,
)


def test_decode_image_bytes_valid_and_invalid(sample_onion_a_bytes: bytes) -> None:
    bgr = decode_image_bytes(sample_onion_a_bytes)
    assert bgr.shape == (256, 256, 3)
    assert bgr.dtype == np.uint8

    with pytest.raises(InvalidImageError):
        decode_image_bytes(b"")

    with pytest.raises(InvalidImageError):
        decode_image_bytes(b"not-a-valid-image-stream")

    tiny = np.zeros((16, 16, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", tiny)
    assert ok
    with pytest.raises(InvalidImageError):
        decode_image_bytes(buf.tobytes())


def test_lighting_normalization_preserves_shape_and_range() -> None:
    dark_warm = np.full((128, 128, 3), (30, 50, 120), dtype=np.uint8)
    cv2.circle(dark_warm, (64, 64), 32, (40, 70, 180), -1)
    norm = normalize_lighting(dark_warm)
    assert norm.shape == dark_warm.shape
    assert norm.dtype == np.uint8
    assert float(norm.mean()) > float(dark_warm.mean())


def test_feature_extraction_distinguishes_clean_vs_defective_produce() -> None:
    clean_onion = generate_synthetic_sample("onion", "Grade_A", seed=11, image_size=256)
    reject_onion = generate_synthetic_sample("onion", "Reject", seed=22, image_size=256)

    clean_res = run_preprocessing(clean_onion, crop_type="onion")
    reject_res = run_preprocessing(reject_onion, crop_type="onion")

    assert clean_res.model_input.shape == (1, 3, 224, 224)
    assert clean_res.model_input.dtype == np.float32
    assert np.isfinite(clean_res.model_input).all()

    assert 0.0 <= clean_res.color_metrics.color_score <= 1.0
    assert 0.0 <= clean_res.size_metrics.size_score <= 1.0
    assert 0.0 <= clean_res.defect_metrics.defect_score <= 1.0

    # Clean Grade A onion should score higher on size/color and lower on defects than Reject
    assert clean_res.size_metrics.size_score > reject_res.size_metrics.size_score
    assert clean_res.defect_metrics.defect_score < reject_res.defect_metrics.defect_score
    assert clean_res.defect_metrics.spot_ratio < reject_res.defect_metrics.spot_ratio


def test_size_calibration_hook_computes_millimeters() -> None:
    onion = generate_synthetic_sample("onion", "Grade_A", seed=77, image_size=256)
    res = run_preprocessing(onion, crop_type="onion", reference_mm_per_px=0.25)
    cal = res.size_metrics.calibration
    assert cal["reference_marker_detected"] is True
    assert cal["mm_per_px"] == 0.25
    assert cal["estimated_width_mm"] > 0
    assert cal["estimated_height_mm"] > 0


def test_blur_and_uniform_frame_detection(
    blurry_onion_bytes: bytes, blank_frame_bytes: bytes
) -> None:
    blur_res = run_preprocessing(blurry_onion_bytes, crop_type="onion")
    assert blur_res.is_blurry is True

    blank_res = run_preprocessing(blank_frame_bytes, crop_type="onion")
    assert blank_res.is_uniform_frame is True


def test_defect_metrics_on_artificial_spots() -> None:
    img = np.full((200, 200, 3), 230, dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img, (100, 100), 65, (70, 50, 150), -1)
    cv2.circle(mask, (100, 100), 65, 255, -1)

    clean_defects = extract_defect_metrics(img, mask)

    spotted = img.copy()
    for offset in [(-25, -20), (20, -15), (0, 22), (-15, 18), (22, 18)]:
        cv2.circle(spotted, (100 + offset[0], 100 + offset[1]), 9, (15, 15, 15), -1)
    spotted_defects = extract_defect_metrics(spotted, mask)

    assert spotted_defects.spot_ratio > clean_defects.spot_ratio
    assert spotted_defects.defect_score > clean_defects.defect_score


def test_annotated_preview_differs_and_encodes_cleanly() -> None:
    reject_onion = generate_synthetic_sample("onion", "Reject", seed=202, image_size=256)
    res = run_preprocessing(reject_onion, crop_type="onion")

    assert res.annotated_bgr.shape == res.original_bgr.shape
    # Bounding box + defect overlays must alter pixels relative to raw original
    assert not np.array_equal(res.annotated_bgr, res.original_bgr)

    png_url = encode_image_data_url(res.annotated_bgr, fmt="png")
    assert png_url.startswith("data:image/png;base64,")
    jpg_url = encode_image_data_url(res.original_bgr, fmt="jpeg", max_side=160)
    assert jpg_url.startswith("data:image/jpeg;base64,")

