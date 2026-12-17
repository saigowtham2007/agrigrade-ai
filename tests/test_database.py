"""Unit tests for SQLite grading persistence and aggregate analytics."""

from __future__ import annotations

from pathlib import Path

from backend.database import GradingDatabase


def _sample_record(
    receipt_id: str,
    timestamp: str,
    crop_type: str = "onion",
    grade: str = "A",
    confidence: float = 0.91,
    needs_manual_review: bool = False,
    farmer_name: str | None = "Ramesh Patil",
    lot_id: str | None = "LOT-101",
    center_name: str | None = "Lasalgaon APMC",
    weight_kg: float | None = 120.5,
) -> dict:
    return {
        "receipt_id": receipt_id,
        "timestamp": timestamp,
        "verification_hash": "ABCDEF1234567890",
        "crop_type": crop_type,
        "grade": grade,
        "confidence": confidence,
        "needs_manual_review": needs_manual_review,
        "metrics": {
            "size_score": 0.88,
            "color_score": 0.85,
            "defect_score": 0.08,
        },
        "explanation": "Synthetic test grading record.",
        "inference_time_ms": 12.4,
        "quality_warnings": [],
        "defect_summary": {"spot_ratio": 0.03},
        "farmer_name": farmer_name,
        "lot_id": lot_id,
        "center_name": center_name,
        "weight_kg": weight_kg,
        "annotated_image": "data:image/png;base64,AAAA",
        "original_thumbnail": "data:image/jpeg;base64,BBBB",
    }


def test_sqlite_persistence_across_reopen_and_filters(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    db = GradingDatabase(db_path)

    db.save_record(_sample_record("AG-20261217-000001", "2026-12-17T08:00:00+00:00", "onion", "A", 0.92, False, "Ramesh Patil", "LOT-1"))
    db.save_record(_sample_record("AG-20261217-000002", "2026-12-17T08:05:00+00:00", "wheat", "B", 0.78, False, "Sita Devi", "LOT-2"))
    db.save_record(_sample_record("AG-20261217-000003", "2026-12-17T08:10:00+00:00", "rice", "Reject", 0.58, True, "Karthik K", "LOT-3"))

    # Reopen a fresh GradingDatabase instance pointing at the same SQLite file
    reopened = GradingDatabase(db_path)
    fetched = reopened.get_record("AG-20261217-000002")
    assert fetched is not None
    assert fetched["farmer_name"] == "Sita Devi"
    assert fetched["grade"] == "B"

    # Filter & search
    res_wheat = reopened.list_records(crop_type="wheat")
    assert res_wheat["total"] == 1
    assert res_wheat["items"][0]["receipt_id"] == "AG-20261217-000002"

    res_search = reopened.list_records(search="karthik")
    assert res_search["total"] == 1
    assert res_search["items"][0]["grade"] == "Reject"

    # Pagination ordering (newest first)
    page1 = reopened.list_records(page=1, page_size=2)
    assert page1["total"] == 3
    assert page1["total_pages"] == 2
    assert len(page1["items"]) == 2
    assert page1["items"][0]["receipt_id"] == "AG-20261217-000003"

    stats = reopened.get_stats()
    assert stats["total_graded"] == 3
    assert stats["grade_counts"] == {"A": 1, "B": 1, "C": 0, "Reject": 1}
    assert stats["manual_review_count"] == 1
    assert stats["crop_counts"] == {"onion": 1, "wheat": 1, "rice": 1}
