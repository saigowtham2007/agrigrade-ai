"""Integration tests for FastAPI inference backend endpoints."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app
from ml_pipeline.config import MAX_UPLOAD_BYTES


def test_health_endpoint(api_client: TestClient) -> None:
    res = api_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert set(body["supported_crops"]) == {"onion", "wheat", "rice"}


def test_grade_valid_onion_wheat_rice_images(
    api_client: TestClient,
    sample_onion_a_bytes: bytes,
    sample_wheat_bytes: bytes,
    sample_rice_bytes: bytes,
) -> None:
    # Default crop_type (omitted -> onion)
    res_default = api_client.post(
        "/api/v1/grade",
        files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
    )
    assert res_default.status_code == 200
    data = res_default.json()
    assert data["crop_type"] == "onion"
    assert data["grade"] in {"A", "B", "C", "Reject"}
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["needs_manual_review"] == (data["confidence"] < 0.70)
    assert 0.0 <= data["metrics"]["size_score"] <= 1.0
    assert 0.0 <= data["metrics"]["color_score"] <= 1.0
    assert 0.0 <= data["metrics"]["defect_score"] <= 1.0
    assert isinstance(data["explanation"], str) and len(data["explanation"]) > 10
    assert data["inference_time_ms"] >= 0.0

    # Wheat JPEG
    res_wheat = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "wheat"},
        files={"file": ("wheat.jpg", sample_wheat_bytes, "image/jpeg")},
    )
    assert res_wheat.status_code == 200
    assert res_wheat.json()["crop_type"] == "wheat"

    # Rice PNG
    res_rice = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "rice"},
        files={"file": ("rice.png", sample_rice_bytes, "image/png")},
    )
    assert res_rice.status_code == 200
    assert res_rice.json()["crop_type"] == "rice"


def test_grade_invalid_file_type_rejected(api_client: TestClient) -> None:
    res = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion"},
        files={"file": ("notes.txt", b"hello produce", "text/plain")},
    )
    assert res.status_code == 400
    assert "Invalid file type" in res.json()["detail"]


def test_grade_corrupted_image_rejected(api_client: TestClient) -> None:
    res = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion"},
        files={"file": ("broken.jpg", b"\xff\xd8\xff\xe0corrupted_payload", "image/jpeg")},
    )
    assert res.status_code == 400
    assert "Corrupted" in res.json()["detail"] or "unsupported" in res.json()["detail"].lower()


def test_grade_oversized_file_rejected(api_client: TestClient) -> None:
    oversized = b"\x00" * (MAX_UPLOAD_BYTES + 1024)
    res = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion"},
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert res.status_code == 413
    assert "10 MB" in res.json()["detail"]


def test_grade_unsupported_crop_rejected(
    api_client: TestClient, sample_onion_a_bytes: bytes
) -> None:
    res = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "pineapple"},
        files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
    )
    assert res.status_code == 400
    assert "Unsupported crop_type" in res.json()["detail"]


def test_grade_blurry_and_blank_images_trigger_manual_review(
    api_client: TestClient,
    blurry_onion_bytes: bytes,
    blank_frame_bytes: bytes,
) -> None:
    blur_res = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion"},
        files={"file": ("blurry.png", blurry_onion_bytes, "image/png")},
    )
    assert blur_res.status_code == 200
    blur_body = blur_res.json()
    assert blur_body["needs_manual_review"] is True
    assert blur_body["confidence"] < 0.70
    assert any("sharpness" in w.lower() or "blur" in w.lower() for w in blur_body["quality_warnings"])

    blank_res = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion"},
        files={"file": ("blank.png", blank_frame_bytes, "image/png")},
    )
    assert blank_res.status_code == 200
    blank_body = blank_res.json()
    assert blank_body["needs_manual_review"] is True
    assert blank_body["confidence"] < 0.70


def test_cors_headers_for_local_frontend(api_client: TestClient) -> None:
    res = api_client.options(
        "/api/v1/grade",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_grade_returns_annotated_image_receipt_and_persists_history(
    onnx_model_path: Path,
    tmp_path: Path,
    sample_onion_reject_bytes: bytes,
    sample_wheat_bytes: bytes,
) -> None:
    db_file = tmp_path / "persistent_mandi.db"

    with TestClient(create_app(onnx_path=onnx_model_path, db_path=db_file)) as client:
        # Empty stats check
        empty_stats = client.get("/api/v1/stats")
        assert empty_stats.status_code == 200
        assert empty_stats.json()["total_graded"] == 0

        # Submit with full batch metadata
        res1 = client.post(
            "/api/v1/grade",
            data={
                "crop_type": "onion",
                "farmer_name": "Ramesh Patil",
                "lot_id": "LOT-2026-88",
                "center_name": "Lasalgaon APMC",
                "weight_kg": "240.5",
            },
            files={"file": ("reject_onion.png", sample_onion_reject_bytes, "image/png")},
        )
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["receipt_id"].startswith("AG-")
        assert len(body1["verification_hash"]) == 16
        assert body1["farmer_name"] == "Ramesh Patil"
        assert body1["lot_id"] == "LOT-2026-88"
        assert body1["center_name"] == "Lasalgaon APMC"
        assert body1["weight_kg"] == 240.5

        # Decode annotated_image base64 PNG and verify it is a real image
        assert body1["annotated_image"].startswith("data:image/png;base64,")
        raw_png = base64.b64decode(body1["annotated_image"].split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape[0] > 32 and decoded.shape[1] > 32

        assert body1["original_thumbnail"].startswith("data:image/jpeg;base64,")

        # Submit second sample (wheat)
        res2 = client.post(
            "/api/v1/grade",
            data={"crop_type": "wheat", "farmer_name": "Anita Sharma", "lot_id": "WHT-09"},
            files={"file": ("wheat.jpg", sample_wheat_bytes, "image/jpeg")},
        )
        assert res2.status_code == 200
        receipt_id_1 = body1["receipt_id"]

    # Simulate backend restart pointing to the same SQLite database
    with TestClient(create_app(onnx_path=onnx_model_path, db_path=db_file)) as client_restarted:
        hist_res = client_restarted.get("/api/v1/history", params={"page": 1, "page_size": 10})
        assert hist_res.status_code == 200
        hist = hist_res.json()
        assert hist["total"] == 2
        assert len(hist["items"]) == 2

        # Filter by crop_type and search
        filtered = client_restarted.get("/api/v1/history", params={"crop_type": "onion", "search": "Lasalgaon"})
        assert filtered.status_code == 200
        assert filtered.json()["total"] == 1
        assert filtered.json()["items"][0]["receipt_id"] == receipt_id_1

        # Fetch specific receipt
        single = client_restarted.get(f"/api/v1/history/{receipt_id_1}")
        assert single.status_code == 200
        assert single.json()["lot_id"] == "LOT-2026-88"

        missing = client_restarted.get("/api/v1/history/AG-DOES-NOT-EXIST")
        assert missing.status_code == 404

        # Aggregate stats
        stats_res = client_restarted.get("/api/v1/stats")
        assert stats_res.status_code == 200
        stats = stats_res.json()
        assert stats["total_graded"] == 2
        assert sum(stats["grade_counts"].values()) == 2
        assert stats["crop_counts"]["onion"] == 1
        assert stats["crop_counts"]["wheat"] == 1
        assert 0.0 <= stats["average_confidence"] <= 1.0


def test_grade_invalid_weight_rejected(
    api_client: TestClient, sample_onion_a_bytes: bytes
) -> None:
    res = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion", "weight_kg": "-10"},
        files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
    )
    assert res.status_code == 400
    assert "weight_kg" in res.json()["detail"]


