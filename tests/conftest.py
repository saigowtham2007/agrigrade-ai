"""Pytest fixtures and synthetic test helpers for AgriGrade AI."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import create_app
from ml_pipeline.config import DEFAULT_ONNX_PATH
from ml_pipeline.dataset import generate_synthetic_sample
from ml_pipeline.model import build_mobilenetv3_classifier, export_model_to_onnx


def encode_bgr_to_bytes(bgr: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, bgr)
    assert ok, f"Failed to encode image as {ext}"
    return buf.tobytes()


@pytest.fixture(scope="session")
def onnx_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if DEFAULT_ONNX_PATH.exists():
        return DEFAULT_ONNX_PATH
    fallback_path = tmp_path_factory.mktemp("onnx") / "test_mobilenetv3.onnx"
    model = build_mobilenetv3_classifier(num_classes=4, pretrained=False)
    export_model_to_onnx(model, fallback_path, verify_parity=True)
    return fallback_path


@pytest.fixture()
def api_client(onnx_model_path: Path, tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_agrigrade.db"
    app = create_app(onnx_path=onnx_model_path, db_path=db_file)
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def sample_onion_a_bytes() -> bytes:
    bgr = generate_synthetic_sample("onion", "Grade_A", seed=101, image_size=256)
    return encode_bgr_to_bytes(bgr, ".png")


@pytest.fixture()
def sample_onion_reject_bytes() -> bytes:
    bgr = generate_synthetic_sample("onion", "Reject", seed=202, image_size=256)
    return encode_bgr_to_bytes(bgr, ".png")


@pytest.fixture()
def sample_wheat_bytes() -> bytes:
    bgr = generate_synthetic_sample("wheat", "Grade_A", seed=303, image_size=256)
    return encode_bgr_to_bytes(bgr, ".jpg")


@pytest.fixture()
def sample_rice_bytes() -> bytes:
    bgr = generate_synthetic_sample("rice", "Grade_B", seed=404, image_size=256)
    return encode_bgr_to_bytes(bgr, ".png")


@pytest.fixture()
def blurry_onion_bytes() -> bytes:
    bgr = generate_synthetic_sample("onion", "Grade_B", seed=505, image_size=256)
    blurred = cv2.GaussianBlur(bgr, (35, 35), 12.0)
    return encode_bgr_to_bytes(blurred, ".png")


@pytest.fixture()
def blank_frame_bytes() -> bytes:
    solid = np.full((256, 256, 3), 180, dtype=np.uint8)
    return encode_bgr_to_bytes(solid, ".png")
