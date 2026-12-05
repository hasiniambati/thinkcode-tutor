"""SQLite persistence for ThinkCode.

One short-lived connection is opened per operation, which keeps the layer safe
under Streamlit's multi-threaded reruns. All writes use parameterised SQL.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from .models import (
    Attempt,
    Diagnosis,
    DialogueTurn,
    Learner,
    LearningRecord,
    Session,
    row_to,
)

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS learners (
    learner_id            TEXT PRIMARY KEY,
    display_name          TEXT NOT NULL,
    level                 TEXT NOT NULL,
    preferred_languages   TEXT NOT NULL DEFAULT '[]',
    learning_preferences  TEXT NOT NULL DEFAULT '{}',
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id       TEXT PRIMARY KEY,
    learner_id       TEXT NOT NULL REFERENCES learners(learner_id) ON DELETE CASCADE,
    language         TEXT NOT NULL,
    level            TEXT NOT NULL,
    code_snapshot    TEXT NOT NULL DEFAULT '',
    error_text       TEXT NOT NULL DEFAULT '',
    problem_context  TEXT NOT NULL DEFAULT '',
    expected_output  TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'active'
                     CHECK (status IN ('active', 'resolved', 'completed')),
    hint_level       INTEGER NOT NULL DEFAULT 1 CHECK (hint_level BETWEEN 1 AND 4),
    no_progress      INTEGER NOT NULL DEFAULT 0,
    turns_at_level   INTEGER NOT NULL DEFAULT 0,
    started_at       TEXT NOT NULL,
    completed_at     TEXT,
    summary          TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_learner ON sessions(learner_id, started_at DESC);

CREATE TABLE IF NOT EXISTS diagnoses (
    diagnosis_id        TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    issue_category      TEXT NOT NULL
                        CHECK (issue_category IN
                               ('syntax', 'runtime', 'logic', 'boundary', 'indexing', 'other')),
    suspected_location  TEXT NOT NULL DEFAULT '',
    suspected_line      INTEGER,
    concept             TEXT NOT NULL,
    symptom             TEXT NOT NULL,
    explanation         TEXT NOT NULL DEFAULT '',
    confidence          REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    detector_id         TEXT NOT NULL DEFAULT 'none',
    family              TEXT NOT NULL DEFAULT 'generic',
    source              TEXT NOT NULL,
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_diagnoses_session ON diagnoses(session_id, created_at);

CREATE TABLE IF NOT EXISTS dialogue_turns (
    turn_id               TEXT PRIMARY KEY,
    session_id            TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq                   INTEGER NOT NULL,
    role                  TEXT NOT NULL CHECK (role IN ('tutor', 'learner')),
    question_or_response  TEXT NOT NULL DEFAULT '',
    hint_level            INTEGER NOT NULL CHECK (hint_level BETWEEN 1 AND 4),
    learner_answer        TEXT,
    evaluation            TEXT,
    request_kind          TEXT NOT NULL DEFAULT 'answer',
    payload               TEXT NOT NULL DEFAULT '{}',
    source                TEXT NOT NULL DEFAULT '',
    guardrail_flags       TEXT NOT NULL DEFAULT '[]',
    created_at            TEXT NOT NULL,
    UNIQUE (session_id, seq)
);

CREATE TABLE IF NOT EXISTS attempts (
    attempt_id        TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    attempt_no        INTEGER NOT NULL,
    code_snapshot     TEXT NOT NULL,
    test_result       TEXT NOT NULL,
    execution_status  TEXT NOT NULL,
    resolved          INTEGER,
    verification      TEXT NOT NULL DEFAULT 'none',
    stdout            TEXT NOT NULL DEFAULT '',
    stderr            TEXT NOT NULL DEFAULT '',
    facts             TEXT NOT NULL DEFAULT '{}',
    timestamp         TEXT NOT NULL,
    UNIQUE (session_id, attempt_no)
);

CREATE TABLE IF NOT EXISTS learning_records (
    record_id             TEXT PRIMARY KEY,
    learner_id            TEXT NOT NULL REFERENCES learners(learner_id) ON DELETE CASCADE,
    concept               TEXT NOT NULL,
    mistake_pattern       TEXT NOT NULL,
    progress              TEXT NOT NULL,
    recommended_exercise  TEXT NOT NULL DEFAULT '',
    times_seen            INTEGER NOT NULL DEFAULT 1,
    times_resolved        INTEGER NOT NULL DEFAULT 0,
    last_hint_level       INTEGER NOT NULL DEFAULT 1,
    last_session_id       TEXT NOT NULL DEFAULT '',
    updated_at            TEXT NOT NULL,
    UNIQUE (learner_id, concept, mistake_pattern)
);
"""

SESSION_UPDATABLE = {
    "status",
    "hint_level",
    "no_progress",
    "turns_at_level",
    "completed_at",
    "summary",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class Database:
    """Thin repository over SQLite. Create once, share freely."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or os.environ.get("DATABASE_PATH", "data/thinkcode.db")
        if self.path != ":memory:":
            Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: Optional[sqlite3.Connection] = None
        if self.path == ":memory:":
            # A shared connection keeps the in-memory database alive for tests.
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        self._init_schema()

    # ------------------------------------------------------------------ infra
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        if self._memory_conn is not None:
            conn = self._memory_conn
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            if self._memory_conn is None:
                conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('version', ?)",
                (str(SCHEMA_VERSION),),
            )

    # --------------------------------------------------------------- learners
    def upsert_learner(
        self,
        learner_id: str,
        display_name: str,
        level: str,
        preferred_languages: Optional[Sequence[str]] = None,
        learning_preferences: Optional[dict] = None,
    ) -> Learner:
        now = utcnow()
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM learners WHERE learner_id = ?", (learner_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO learners(learner_id, display_name, level, preferred_languages, "
                    "learning_preferences, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                    (
                        learner_id,
                        display_name,
                        level,
                        _dumps(list(preferred_languages or [])),
                        _dumps(learning_preferences or {}),
                        now,
                        now,
                    ),
                )
            else:
                langs = (
                    _dumps(list(preferred_languages))
                    if preferred_languages is not None
                    else existing["preferred_languages"]
                )
                prefs = (
                    _dumps(learning_preferences)
                    if learning_preferences is not None
                    else existing["learning_preferences"]
                )
                conn.execute(
                    "UPDATE learners SET display_name=?, level=?, preferred_languages=?, "
                    "learning_preferences=?, updated_at=? WHERE learner_id=?",
                    (display_name, level, langs, prefs, now, learner_id),
                )
            row = conn.execute(
                "SELECT * FROM learners WHERE learner_id = ?", (learner_id,)
            ).fetchone()
        return row_to(Learner, row)

    def get_learner(self, learner_id: str) -> Optional[Learner]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM learners WHERE learner_id = ?", (learner_id,)
            ).fetchone()
        return row_to(Learner, row) if row else None

    # --------------------------------------------------------------- sessions
    def create_session(
        self,
        learner_id: str,
        language: str,
        level: str,
        code_snapshot: str,
        error_text: str,
        problem_context: str,
        expected_output: str = "",
    ) -> Session:
        session_id = new_id()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id, learner_id, language, level, code_snapshot, "
                "error_text, problem_context, expected_output, started_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    session_id,
                    learner_id,
                    language,
                    level,
                    code_snapshot,
                    error_text,
                    problem_context,
                    expected_output,
                    utcnow(),
                ),
            )
        session = self.get_session(session_id)
        assert session is not None
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return row_to(Session, row) if row else None

    def update_session(self, session_id: str, **fields: Any) -> None:
        unknown = set(fields) - SESSION_UPDATABLE
        if unknown:
            raise ValueError(f"Cannot update session fields: {sorted(unknown)}")
        if not fields:
            return
        values = []
        assignments = []
        for key, value in fields.items():
            assignments.append(f"{key} = ?")
            values.append(_dumps(value) if key == "summary" and value is not None else value)
        values.append(session_id)
        with self._conn() as conn:
            conn.execute(
                f"UPDATE sessions SET {', '.join(assignments)} WHERE session_id = ?", values
            )

    def list_sessions(self, learner_id: str, limit: int = 20) -> list[Session]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE learner_id = ? ORDER BY started_at DESC, rowid DESC LIMIT ?",
                (learner_id, limit),
            ).fetchall()
        return [row_to(Session, r) for r in rows]

    # -------------------------------------------------------------- diagnoses
    def add_diagnosis(
        self,
        session_id: str,
        issue_category: str,
        suspected_location: str,
        suspected_line: Optional[int],
        concept: str,
        symptom: str,
        explanation: str,
        confidence: float,
        detector_id: str,
        family: str,
        source: str,
    ) -> Diagnosis:
        diagnosis_id = new_id()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO diagnoses(diagnosis_id, session_id, issue_category, suspected_location, "
                "suspected_line, concept, symptom, explanation, confidence, detector_id, family, "
                "source, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    diagnosis_id,
                    session_id,
                    issue_category,
                    suspected_location,
                    suspected_line,
                    concept,
                    symptom,
                    explanation,
                    max(0.0, min(1.0, float(confidence))),
                    detector_id,
                    family,
                    source,
                    utcnow(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM diagnoses WHERE diagnosis_id = ?", (diagnosis_id,)
            ).fetchone()
        return row_to(Diagnosis, row)

    def get_diagnosis(self, session_id: str) -> Optional[Diagnosis]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM diagnoses WHERE session_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return row_to(Diagnosis, row) if row else None

    # ---------------------------------------------------------- dialogue turns
    def add_turn(
        self,
        session_id: str,
        role: str,
        question_or_response: str,
        hint_level: int,
        *,
        learner_answer: Optional[str] = None,
        evaluation: Optional[str] = None,
        request_kind: str = "answer",
        payload: Optional[dict] = None,
        source: str = "",
        guardrail_flags: Optional[Sequence[str]] = None,
    ) -> DialogueTurn:
        turn_id = new_id()
        with self._conn() as conn:
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM dialogue_turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO dialogue_turns(turn_id, session_id, seq, role, question_or_response, "
                "hint_level, learner_answer, evaluation, request_kind, payload, source, "
                "guardrail_flags, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    turn_id,
                    session_id,
                    seq,
                    role,
                    question_or_response,
                    hint_level,
                    learner_answer,
                    evaluation,
                    request_kind,
                    _dumps(payload or {}),
                    source,
                    _dumps(list(guardrail_flags or [])),
                    utcnow(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM dialogue_turns WHERE turn_id = ?", (turn_id,)
            ).fetchone()
        return row_to(DialogueTurn, row)

    def list_turns(self, session_id: str) -> list[DialogueTurn]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM dialogue_turns WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
        return [row_to(DialogueTurn, r) for r in rows]

    # --------------------------------------------------------------- attempts
    def add_attempt(
        self,
        session_id: str,
        code_snapshot: str,
        test_result: str,
        execution_status: str,
        resolved: Optional[bool],
        verification: str,
        stdout: str,
        stderr: str,
        facts: Optional[dict] = None,
    ) -> Attempt:
        attempt_id = new_id()
        with self._conn() as conn:
            attempt_no = conn.execute(
                "SELECT COALESCE(MAX(attempt_no), 0) + 1 FROM attempts WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO attempts(attempt_id, session_id, attempt_no, code_snapshot, test_result, "
                "execution_status, resolved, verification, stdout, stderr, facts, timestamp) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    attempt_id,
                    session_id,
                    attempt_no,
                    code_snapshot,
                    test_result,
                    execution_status,
                    None if resolved is None else int(resolved),
                    verification,
                    stdout,
                    stderr,
                    _dumps(facts or {}),
                    utcnow(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        return row_to(Attempt, row)

    def list_attempts(self, session_id: str) -> list[Attempt]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM attempts WHERE session_id = ? ORDER BY attempt_no", (session_id,)
            ).fetchall()
        return [row_to(Attempt, r) for r in rows]

    # -------------------------------------------------------- learning records
    def upsert_learning_record(
        self,
        learner_id: str,
        concept: str,
        mistake_pattern: str,
        progress: str,
        recommended_exercise: str,
        resolved: bool,
        last_hint_level: int,
        last_session_id: str,
    ) -> LearningRecord:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO learning_records(record_id, learner_id, concept, mistake_pattern, progress, "
                "recommended_exercise, times_seen, times_resolved, last_hint_level, last_session_id, "
                "updated_at) VALUES (?,?,?,?,?,?,1,?,?,?,?) "
                "ON CONFLICT(learner_id, concept, mistake_pattern) DO UPDATE SET "
                "progress = excluded.progress, "
                "recommended_exercise = excluded.recommended_exercise, "
                "times_seen = learning_records.times_seen + 1, "
                "times_resolved = learning_records.times_resolved + excluded.times_resolved, "
                "last_hint_level = excluded.last_hint_level, "
                "last_session_id = excluded.last_session_id, "
                "updated_at = excluded.updated_at",
                (
                    new_id(),
                    learner_id,
                    concept,
                    mistake_pattern,
                    progress,
                    recommended_exercise,
                    int(resolved),
                    last_hint_level,
                    last_session_id,
                    utcnow(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM learning_records WHERE learner_id = ? AND concept = ? AND mistake_pattern = ?",
                (learner_id, concept, mistake_pattern),
            ).fetchone()
        return row_to(LearningRecord, row)

    def list_learning_records(self, learner_id: str) -> list[LearningRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM learning_records WHERE learner_id = ? "
                "ORDER BY times_seen DESC, updated_at DESC",
                (learner_id,),
            ).fetchall()
        return [row_to(LearningRecord, r) for r in rows]

    def learner_stats(self, learner_id: str) -> dict:
        """Aggregate profile metrics from persisted sessions and summaries."""
        sessions = self.list_sessions(learner_id, limit=500)
        completed = [s for s in sessions if s.status == "completed" and s.summary]
        help_requests = sum(int(s.summary.get("help_requests", 0)) for s in completed)  # type: ignore[union-attr]
        learner_turns = sum(int(s.summary.get("learner_turns", 0)) for s in completed)  # type: ignore[union-attr]
        return {
            "sessions_total": len(sessions),
            "sessions_completed": len(completed),
            "resolved_sessions": sum(
                1
                for s in completed
                if str(s.summary.get("progress", "")).startswith("resolved")  # type: ignore[union-attr]
            ),
            "avg_peak_hint_level": (
                round(sum(s.hint_level for s in completed) / len(completed), 2) if completed else None
            ),
            "hint_dependency": round(help_requests / learner_turns, 2) if learner_turns else None,
        }
