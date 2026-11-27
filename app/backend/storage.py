"""SQLite persistence layer for prediction history and human-in-the-loop feedback."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import FAKE_LABEL, HISTORY_DB_PATH, REAL_LABEL


class HistoryStorage:
    """Thread-safe SQLite store for analyzed articles and user feedback."""

    def __init__(self, db_path: Path = HISTORY_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_url TEXT,
                    title TEXT NOT NULL,
                    full_text TEXT NOT NULL,
                    text_preview TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    fake_probability REAL NOT NULL,
                    real_probability REAL NOT NULL,
                    user_feedback TEXT,
                    feedback_note TEXT
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        *,
        source_type: str,
        title: str,
        full_text: str,
        result: dict[str, Any],
        source_url: str | None = None,
    ) -> int:
        preview = full_text.strip().replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:217] + "..."

        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, source_type, source_url, title, full_text, text_preview,
                    prediction, verdict, risk_level, confidence, fake_probability, real_probability
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    source_type,
                    source_url,
                    (title or "").strip(),
                    full_text,
                    preview,
                    result["prediction"],
                    result["verdict"],
                    result["risk_level"],
                    float(result["confidence"]),
                    float(result["fake_probability"]),
                    float(result["real_probability"]),
                ),
            )
            conn.commit()
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def list_records(self, limit: int = 100, search: str | None = None) -> list[dict[str, Any]]:
        query = (
            "SELECT id, created_at, source_type, source_url, title, text_preview, "
            "prediction, verdict, risk_level, confidence, fake_probability, "
            "real_probability, user_feedback, feedback_note "
            "FROM predictions "
        )
        params: list[Any] = []
        if search and search.strip():
            like = f"%{search.strip()}%"
            query += "WHERE title LIKE ? OR text_preview LIKE ? "
            params.extend([like, like])
        query += "ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN verdict = 'LIKELY FAKE' THEN 1 ELSE 0 END) AS fake_count,
                    SUM(CASE WHEN verdict = 'LIKELY REAL' THEN 1 ELSE 0 END) AS real_count,
                    SUM(CASE WHEN verdict = 'UNCERTAIN' THEN 1 ELSE 0 END) AS uncertain_count,
                    SUM(CASE WHEN user_feedback IS NOT NULL THEN 1 ELSE 0 END) AS feedback_count,
                    AVG(confidence) AS avg_confidence
                FROM predictions
                """
            ).fetchone()
            return {
                "total": int(row["total"] or 0),
                "fake_count": int(row["fake_count"] or 0),
                "real_count": int(row["real_count"] or 0),
                "uncertain_count": int(row["uncertain_count"] or 0),
                "feedback_count": int(row["feedback_count"] or 0),
                "avg_confidence": round(float(row["avg_confidence"] or 0.0), 4),
            }

    def set_feedback(self, record_id: int, user_label: str, note: str | None = None) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE predictions SET user_feedback = ?, feedback_note = ? WHERE id = ?",
                (user_label, note, record_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def delete_record(self, record_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
            conn.commit()
            return cursor.rowcount > 0

    def get_feedback_training_samples(self) -> list[tuple[str, str, int]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT title, full_text, user_feedback FROM predictions WHERE user_feedback IN ('REAL', 'FAKE')"
            ).fetchall()
            return [
                (
                    str(row["title"] or ""),
                    str(row["full_text"] or ""),
                    FAKE_LABEL if row["user_feedback"] == "FAKE" else REAL_LABEL,
                )
                for row in rows
            ]


history_storage = HistoryStorage()
