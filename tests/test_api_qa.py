"""Phase 3 QA API security, validation, exception-handling, and concurrency tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app
from ml_pipeline.config import MAX_UPLOAD_BYTES


def test_invalid_mime_spoofed_and_oversized_uploads(
    api_client: TestClient,
) -> None:
    # Plain text, PDF, and spoofed JPEG carrying non-image bytes
    for fname, payload, mime in [
        ("doc.txt", b"grade this text", "text/plain"),
        ("report.pdf", b"%PDF-1.5 fake document", "application/pdf"),
        ("spoof.jpg", b"%PDF-1.5 spoofed inside jpeg", "image/jpeg"),
        ("empty.png", b"", "image/png"),
    ]:
        res = api_client.post(
            "/api/v1/grade",
            data={"crop_type": "onion"},
            files={"file": (fname, payload, mime)},
        )
        assert res.status_code == 400
        assert "detail" in res.json()

    oversized = b"\xff\xd8\xff\xe0" + b"\x00" * (MAX_UPLOAD_BYTES + 2048)
    res_big = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion"},
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert res_big.status_code == 413
    assert "10 MB" in res_big.json()["detail"]


def test_metadata_boundary_validation_and_unicode(
    api_client: TestClient,
    sample_onion_a_bytes: bytes,
) -> None:
    # Invalid weight_kg boundaries
    for bad_weight in ("0", "-12.5", "nan", "inf", "-inf", "1000005", "not-a-number"):
        res = api_client.post(
            "/api/v1/grade",
            data={"crop_type": "onion", "weight_kg": bad_weight},
            files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
        )
        assert res.status_code == 400, f"Expected 400 for weight_kg={bad_weight}"

    # Over-length metadata rejected cleanly
    res_long = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion", "farmer_name": "A" * 125},
        files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
    )
    assert res_long.status_code == 400

    # Filter validation on history & stats
    assert api_client.get("/api/v1/history", params={"crop_type": "mango"}).status_code == 400
    assert api_client.get("/api/v1/history", params={"grade": "Z"}).status_code == 400
    assert api_client.get("/api/v1/stats", params={"crop_type": "mango"}).status_code == 400

    # Valid Unicode (Hindi & Tamil) metadata + empty weight string treated as None
    res_ok = api_client.post(
        "/api/v1/grade",
        data={
            "crop_type": "onion",
            "farmer_name": "रमेश पाटिल / முருகன்",
            "lot_id": "LOT-2026-UNICODE",
            "center_name": "लासलगांव APMC",
            "weight_kg": "   ",
        },
        files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
    )
    assert res_ok.status_code == 200
    body = res_ok.json()
    assert body["farmer_name"] == "रमेश पाटिल / முருகன்"
    assert body["weight_kg"] is None


def test_sql_injection_and_wildcard_safety(
    api_client: TestClient,
    sample_onion_a_bytes: bytes,
    sample_wheat_bytes: bytes,
) -> None:
    sqli_name = "Ramesh'; DROP TABLE grading_records; --"
    res1 = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "onion", "farmer_name": sqli_name, "lot_id": "100%_LOT\\1"},
        files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
    )
    assert res1.status_code == 200

    res2 = api_client.post(
        "/api/v1/grade",
        data={"crop_type": "wheat", "farmer_name": "Clean Farmer", "lot_id": "WHT-22"},
        files={"file": ("wheat.jpg", sample_wheat_bytes, "image/jpeg")},
    )
    assert res2.status_code == 200

    # Wildcard '%' must only match records literally containing '%' (1 record, not all 2)
    res_pct = api_client.get("/api/v1/history", params={"search": "%"})
    assert res_pct.status_code == 200
    assert res_pct.json()["total"] == 1
    assert res_pct.json()["items"][0]["lot_id"] == "100%_LOT\\1"

    # SQL injection payload in search must not break or drop table
    res_sqli = api_client.get(
        "/api/v1/history", params={"search": "'; DROP TABLE grading_records; --"}
    )
    assert res_sqli.status_code == 200

    # Confirm both records still exist intact
    all_hist = api_client.get("/api/v1/history")
    assert all_hist.status_code == 200
    assert all_hist.json()["total"] == 2

    # Non-existent receipt returns clean 404
    res_404 = api_client.get("/api/v1/history/AG-20261217-NOPE99")
    assert res_404.status_code == 404
    assert "not found" in res_404.json()["detail"].lower()


def test_unhandled_exception_does_not_leak_stack_trace(
    onnx_model_path: Path,
    tmp_path: Path,
    sample_onion_a_bytes: bytes,
) -> None:
    app = create_app(onnx_path=onnx_model_path, db_path=tmp_path / "err.db")

    def boom(*args, **kwargs):
        raise RuntimeError("INTERNAL_SECRET_DB_PATH_C:/sensitive/key")

    app.state.grading_service.grade_image = boom

    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.post(
            "/api/v1/grade",
            data={"crop_type": "onion"},
            files={"file": ("onion.png", sample_onion_a_bytes, "image/png")},
        )
        assert res.status_code == 500
        body = res.json()
        assert "detail" in body
        assert "INTERNAL_SECRET" not in body["detail"]
        assert "Traceback" not in body["detail"]
        assert res.headers.get("x-content-type-options") == "nosniff"


def test_latency_and_concurrency_benchmark(
    onnx_model_path: Path,
    tmp_path: Path,
    sample_onion_a_bytes: bytes,
    sample_wheat_bytes: bytes,
) -> None:
    db_file = tmp_path / "concurrency_bench.db"
    app = create_app(onnx_path=onnx_model_path, db_path=db_file)

    with TestClient(app) as client:
        def post_one(idx: int) -> tuple[int, float, str]:
            is_wheat = idx % 2 == 1
            payload = sample_wheat_bytes if is_wheat else sample_onion_a_bytes
            crop = "wheat" if is_wheat else "onion"
            t0 = time.perf_counter()
            r = client.post(
                "/api/v1/grade",
                data={"crop_type": crop, "lot_id": f"BENCH-{idx:02d}"},
                files={"file": (f"sample_{idx}.png", payload, "image/png")},
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            receipt_id = r.json().get("receipt_id", "") if r.status_code == 200 else ""
            return r.status_code, dt_ms, receipt_id

        # 12 concurrent requests + 8 sequential requests = 20 total requests
        with ThreadPoolExecutor(max_workers=4) as pool:
            concurrent_results = list(pool.map(post_one, range(12)))
        sequential_results = [post_one(idx) for idx in range(12, 20)]

        all_results = concurrent_results + sequential_results
        assert all(status == 200 for status, _, _ in all_results)
        receipts = [rid for _, _, rid in all_results]
        assert len(set(receipts)) == 20

        latencies = [dt for _, dt, _ in all_results]
        avg_ms = float(np.mean(latencies))
        assert avg_ms < 1500.0, f"Average request latency {avg_ms:.1f}ms exceeded 1.5s budget"

        stats = client.get("/api/v1/stats").json()
        assert stats["total_graded"] == 20
        assert stats["crop_counts"]["onion"] == 10
        assert stats["crop_counts"]["wheat"] == 10
