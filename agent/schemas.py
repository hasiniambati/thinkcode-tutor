"""Structured outputs the tutor expects from the model, with strict validation.

Plain dataclasses are used instead of a validation framework so that every
rule is explicit. Anything that fails validation raises ``SchemaError`` and is
retried or replaced by an offline fallback before it can reach the learner.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

ISSUE_CATEGORIES = ("syntax", "runtime", "logic", "boundary", "indexing", "other")
VERDICTS = ("understood", "partial", "off_track", "stuck")
HINT_REQUEST_KINDS = ("hint", "trace", "concept", "stuck")
LEARNER_REQUEST_KINDS = ("answer",) + HINT_REQUEST_KINDS

LEVEL_NAMES = {
    1: "Observation",
    2: "Concept",
    3: "Targeted direction",
    4: "Worked micro-example",
}


class SchemaError(ValueError):
    """Raised when model output does not match the expected structure."""


def _string(
    data: Mapping[str, Any], key: str, *, min_len: int = 0, max_len: int = 1000
) -> str:
    value = data.get(key)
    if value is None:
        if min_len > 0:
            raise SchemaError(f"'{key}' is missing")
        return ""
    if not isinstance(value, str):
        raise SchemaError(f"'{key}' must be a string")
    value = value.strip()
    if len(value) < min_len:
        raise SchemaError(f"'{key}' must not be empty")
    if len(value) > max_len:
        raise SchemaError(f"'{key}' is too long ({len(value)} > {max_len} characters)")
    return value


def parse_json_object(text: str) -> dict:
    """Extract a JSON object from model text (tolerates code fences / preamble)."""
    cleaned = (text or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.S)
    if fence:
        cleaned = fence.group(1)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise SchemaError("no JSON object found in the reply") from None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise SchemaError(f"invalid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise SchemaError("the top-level JSON value must be an object")
    return data


@dataclass(frozen=True)
class MicroExample:
    code: str
    explanation: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MicroExample":
        return cls(
            code=_string(data, "code", min_len=1, max_len=700),
            explanation=_string(data, "explanation", min_len=1, max_len=500),
        )


@dataclass(frozen=True)
class TutorTurn:
    """One Socratic turn: symptom + level-scoped hint + exactly one question."""

    symptom: str
    hint: str
    question: str
    micro_example: Optional[MicroExample] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TutorTurn":
        raw_example = data.get("micro_example")
        example: Optional[MicroExample] = None
        if raw_example not in (None, "", {}):
            if not isinstance(raw_example, Mapping):
                raise SchemaError("'micro_example' must be an object or null")
            example = MicroExample.from_dict(raw_example)
        return cls(
            symptom=_string(data, "symptom", min_len=1, max_len=600),
            hint=_string(data, "hint", min_len=1, max_len=800),
            question=_string(data, "question", min_len=1, max_len=400),
            micro_example=example,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def render(self) -> str:
        return f"{self.symptom}\n\n{self.hint}\n\n**Question:** {self.question}"


@dataclass(frozen=True)
class DiagnosisOut:
    issue_category: str
    suspected_line: Optional[int]
    concept: str
    symptom: str
    explanation: str
    confidence: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DiagnosisOut":
        category = _string(data, "issue_category", min_len=1, max_len=30).lower()
        if category not in ISSUE_CATEGORIES:
            category = "other"
        line = data.get("suspected_line")
        if isinstance(line, bool) or not (line is None or isinstance(line, (int, float, str))):
            raise SchemaError("'suspected_line' must be an integer or null")
        parsed_line: Optional[int] = None
        if line not in (None, ""):
            try:
                parsed_line = int(line)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                raise SchemaError("'suspected_line' must be an integer or null") from None
            if parsed_line < 1:
                parsed_line = None
        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            raise SchemaError("'confidence' must be a number between 0 and 1") from None
        confidence = max(0.0, min(1.0, confidence))
        return cls(
            issue_category=category,
            suspected_line=parsed_line,
            concept=_string(data, "concept", min_len=1, max_len=100),
            symptom=_string(data, "symptom", min_len=1, max_len=500),
            explanation=_string(data, "explanation", min_len=1, max_len=800),
            confidence=confidence,
        )


@dataclass(frozen=True)
class AnswerEvaluation:
    verdict: str
    rationale: str
    ready_for_attempt: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AnswerEvaluation":
        verdict = _string(data, "verdict", min_len=1, max_len=30).lower()
        if verdict not in VERDICTS:
            raise SchemaError(f"'verdict' must be one of {', '.join(VERDICTS)}")
        ready = data.get("ready_for_attempt", False)
        if not isinstance(ready, bool):
            raise SchemaError("'ready_for_attempt' must be true or false")
        return cls(
            verdict=verdict,
            rationale=_string(data, "rationale", max_len=500),
            ready_for_attempt=ready and verdict == "understood",
        )


@dataclass(frozen=True)
class FollowUpExercise:
    title: str
    concept: str
    prompt: str
    starter_code: str
    success_criteria: tuple

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FollowUpExercise":
        criteria = data.get("success_criteria")
        if not isinstance(criteria, list) or not 1 <= len(criteria) <= 4:
            raise SchemaError("'success_criteria' must be a list of 1-4 strings")
        cleaned = []
        for item in criteria:
            if not isinstance(item, str) or not item.strip() or len(item) > 200:
                raise SchemaError("each success criterion must be a short non-empty string")
            cleaned.append(item.strip())
        return cls(
            title=_string(data, "title", min_len=1, max_len=100),
            concept=_string(data, "concept", min_len=1, max_len=100),
            prompt=_string(data, "prompt", min_len=1, max_len=600),
            starter_code=_string(data, "starter_code", max_len=900),
            success_criteria=tuple(cleaned),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["success_criteria"] = list(self.success_criteria)
        return d
