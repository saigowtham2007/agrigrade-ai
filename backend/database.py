"""Lightweight SQLite persistence for AgriGrade AI grading records and center analytics."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ml_pipeline.config import PROJECT_ROOT, SUPPORTED_CROPS

DEFAULT_DB_PATH = PROJECT_ROOT / "backend" / "agrigrade_history.db"
VALID_GRADES = ("A", "B", "C", "Reject")


def _escape_like(value: str) -> str:
    """Escape SQLite LIKE wildcards so special characters match literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class GradingDatabase:
    """Thread-safe SQLite store for grading receipts, thumbnails, and analytics."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._lock, self._connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS grading_records (
                    receipt_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    crop_type TEXT NOT NULL,
                    grade TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    needs_manual_review INTEGER NOT NULL,
                    size_score REAL NOT NULL,
                    color_score REAL NOT NULL,
                    defect_score REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    quality_warnings_json TEXT NOT NULL,
                    defect_summary_json TEXT NOT NULL,
                    farmer_name TEXT,
                    lot_id TEXT,
                    center_name TEXT,
                    weight_kg REAL,
                    verification_hash TEXT NOT NULL,
                    annotated_image TEXT NOT NULL,
                    original_thumbnail TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_grading_timestamp ON grading_records(timestamp DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_grading_crop ON grading_records(crop_type)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_grading_grade ON grading_records(grade)"
            )

    def save_record(self, record: dict[str, Any]) -> None:
        metrics = record["metrics"]
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO grading_records (
                    receipt_id, timestamp, crop_type, grade, confidence,
                    needs_manual_review, size_score, color_score, defect_score,
                    explanation, inference_time_ms, quality_warnings_json,
                    defect_summary_json, farmer_name, lot_id, center_name,
                    weight_kg, verification_hash, annotated_image, original_thumbnail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["receipt_id"],
                    record["timestamp"],
                    record["crop_type"],
                    record["grade"],
                    float(record["confidence"]),
                    1 if record["needs_manual_review"] else 0,
                    float(metrics["size_score"]),
                    float(metrics["color_score"]),
                    float(metrics["defect_score"]),
                    record["explanation"],
                    float(record["inference_time_ms"]),
                    json.dumps(record.get("quality_warnings", [])),
                    json.dumps(record.get("defect_summary", {})),
                    record.get("farmer_name"),
                    record.get("lot_id"),
                    record.get("center_name"),
                    record.get("weight_kg"),
                    record["verification_hash"],
                    record["annotated_image"],
                    record["original_thumbnail"],
                ),
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        defect_summary = json.loads(row["defect_summary_json"])
        calibration = defect_summary.get(
            "calibration",
            {
                "mode": "relative",
                "reference_marker_detected": False,
                "mm_per_px": None,
                "estimated_width_mm": None,
                "estimated_height_mm": None,
            },
        )
        return {
            "receipt_id": row["receipt_id"],
            "timestamp": row["timestamp"],
            "crop_type": row["crop_type"],
            "grade": row["grade"],
            "confidence": float(row["confidence"]),
            "needs_manual_review": bool(row["needs_manual_review"]),
            "metrics": {
                "size_score": float(row["size_score"]),
                "color_score": float(row["color_score"]),
                "defect_score": float(row["defect_score"]),
            },
            "explanation": row["explanation"],
            "inference_time_ms": float(row["inference_time_ms"]),
            "quality_warnings": json.loads(row["quality_warnings_json"]),
            "defect_summary": defect_summary,
            "calibration": calibration,
            "tta_used": bool(defect_summary.get("tta_used", False)),
            "farmer_name": row["farmer_name"],
            "lot_id": row["lot_id"],
            "center_name": row["center_name"],
            "weight_kg": row["weight_kg"],
            "verification_hash": row["verification_hash"],
            "annotated_image": row["annotated_image"],
            "original_thumbnail": row["original_thumbnail"],
        }

    def get_record(self, receipt_id: str) -> dict[str, Any] | None:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM grading_records WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def list_records(
        self,
        page: int = 1,
        page_size: int = 20,
        crop_type: str | None = None,
        grade: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if crop_type:
            clauses.append("crop_type = ?")
            params.append(crop_type)
        if grade:
            clauses.append("grade = ?")
            params.append(grade)
        if search and search.strip():
            escaped = _escape_like(search.strip())
            like = f"%{escaped}%"
            clauses.append(
                "(LOWER(receipt_id) LIKE LOWER(?) ESCAPE '\\' OR "
                "LOWER(COALESCE(farmer_name, '')) LIKE LOWER(?) ESCAPE '\\' OR "
                "LOWER(COALESCE(lot_id, '')) LIKE LOWER(?) ESCAPE '\\' OR "
                "LOWER(COALESCE(center_name, '')) LIKE LOWER(?) ESCAPE '\\')"
            )
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = (page - 1) * page_size

        with self._lock, self._connection() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM grading_records {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0

            rows = conn.execute(
                f"""
                SELECT * FROM grading_records
                {where_sql}
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
        return {
            "items": [self._row_to_dict(row) for row in rows],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def get_stats(self, crop_type: str | None = None) -> dict[str, Any]:
        where_sql = "WHERE crop_type = ?" if crop_type else ""
        params: list[Any] = [crop_type] if crop_type else []

        with self._lock, self._connection() as conn:
            agg_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_graded,
                    COALESCE(AVG(confidence), 0.0) AS avg_confidence,
                    COALESCE(SUM(needs_manual_review), 0) AS manual_review_count
                FROM grading_records
                {where_sql}
                """,
                params,
            ).fetchone()

            grade_rows = conn.execute(
                f"""
                SELECT grade, COUNT(*) AS cnt
                FROM grading_records
                {where_sql}
                GROUP BY grade
                """,
                params,
            ).fetchall()

            crop_rows = conn.execute(
                """
                SELECT crop_type, COUNT(*) AS cnt
                FROM grading_records
                GROUP BY crop_type
                """
            ).fetchall()

        total_graded = int(agg_row["total_graded"]) if agg_row else 0
        avg_conf = float(agg_row["avg_confidence"]) if agg_row else 0.0
        manual_count = int(agg_row["manual_review_count"]) if agg_row else 0

        grade_counts = {g: 0 for g in VALID_GRADES}
        for row in grade_rows:
            if row["grade"] in grade_counts:
                grade_counts[row["grade"]] = int(row["cnt"])

        crop_counts = {c: 0 for c in SUPPORTED_CROPS}
        for row in crop_rows:
            if row["crop_type"] in crop_counts:
                crop_counts[row["crop_type"]] = int(row["cnt"])

        grade_a_rate = (
            round(grade_counts["A"] / total_graded, 4) if total_graded > 0 else 0.0
        )
        manual_rate = (
            round(manual_count / total_graded, 4) if total_graded > 0 else 0.0
        )

        return {
            "total_graded": total_graded,
            "grade_counts": grade_counts,
            "average_confidence": round(avg_conf, 4) if total_graded > 0 else 0.0,
            "manual_review_count": manual_count,
            "manual_review_rate": manual_rate,
            "grade_a_rate": grade_a_rate,
            "crop_counts": crop_counts,
        }
