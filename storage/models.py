"""Typed records that mirror the relational schema in ``storage/db.py``."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Optional, Type, TypeVar

T = TypeVar("T")


def _json_field() -> Any:
    return field(default=None, metadata={"json": True})


def _bool_field() -> Any:
    return field(default=None, metadata={"bool": True})


@dataclass
class Learner:
    learner_id: str
    display_name: str
    level: str
    created_at: str
    updated_at: str
    preferred_languages: list = _json_field()
    learning_preferences: dict = _json_field()


@dataclass
class Session:
    session_id: str
    learner_id: str
    language: str
    level: str
    code_snapshot: str
    error_text: str
    problem_context: str
    expected_output: str
    status: str  # active | resolved | completed
    hint_level: int
    no_progress: int
    turns_at_level: int
    started_at: str
    completed_at: Optional[str]
    summary: Optional[dict] = _json_field()


@dataclass
class Diagnosis:
    diagnosis_id: str
    session_id: str
    issue_category: str
    suspected_location: str
    suspected_line: Optional[int]
    concept: str
    symptom: str
    explanation: str  # internal rationale; guardrail-checked, never contains a fix
    confidence: float
    detector_id: str
    family: str
    source: str  # llm | static | generic
    created_at: str


@dataclass
class DialogueTurn:
    turn_id: str
    session_id: str
    seq: int
    role: str  # tutor | learner
    question_or_response: str
    hint_level: int
    learner_answer: Optional[str]
    evaluation: Optional[str]
    request_kind: str
    source: str  # llm | fallback | safe | learner | heuristic
    created_at: str
    payload: dict = _json_field()
    guardrail_flags: list = _json_field()


@dataclass
class Attempt:
    attempt_id: str
    session_id: str
    attempt_no: int
    code_snapshot: str
    test_result: str
    execution_status: str
    verification: str
    stdout: str
    stderr: str
    timestamp: str
    resolved: Optional[bool] = _bool_field()
    facts: dict = _json_field()


@dataclass
class LearningRecord:
    record_id: str
    learner_id: str
    concept: str
    mistake_pattern: str
    progress: str
    recommended_exercise: str
    times_seen: int
    times_resolved: int
    last_hint_level: int
    last_session_id: str
    updated_at: str


def row_to(cls: Type[T], row: sqlite3.Row) -> T:
    """Convert a sqlite row into a dataclass, decoding JSON/bool columns."""
    keys = set(row.keys())
    kwargs: dict = {}
    for f in dataclasses.fields(cls):  # type: ignore[arg-type]
        value = row[f.name] if f.name in keys else None
        if f.metadata.get("json") and isinstance(value, str):
            value = json.loads(value)
        if f.metadata.get("bool") and value is not None:
            value = bool(value)
        kwargs[f.name] = value
    return cls(**kwargs)  # type: ignore[call-arg]
