"""Workflow orchestration for a ThinkCode tutoring session.

Division of labour
------------------
* The **orchestrator** (this module) owns state and decisions that must be
  predictable: hint-level escalation, attempt verification, mastery claims.
* The **model** only writes learner-facing wording and classifies answers.
* The **guardrails** validate every model output; anything rejected is retried
  once and then replaced by an offline template, so the learner never sees a
  rejected draft.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from storage.db import Database, utcnow
from storage.models import Attempt, Diagnosis, DialogueTurn, Session

from . import fallback, guardrails, prompts
from .guardrails import GuardContext
from .llm import LLMError, StructuredLLM
from .sandbox import ExecutionResult, SandboxConfig, outputs_match, run_python
from .schemas import (
    HINT_REQUEST_KINDS,
    LEARNER_REQUEST_KINDS,
    LEVEL_NAMES,
    AnswerEvaluation,
    DiagnosisOut,
    FollowUpExercise,
    TutorTurn,
)
from .static_analysis import analyze, parse_error_text, scaffold_trace_table

logger = logging.getLogger("thinkcode.orchestrator")

MAX_LEVEL = 4
NO_PROGRESS_LIMIT = 2
TURNS_AT_LEVEL_LIMIT = 4
MAX_GENERATION_TRIES = 2
SKILL_LEVELS = ("Beginner", "Intermediate")

HELP_LABELS = {
    "hint": "Asked for a hint",
    "trace": "Asked for a trace table",
    "concept": "Asked for a concept check",
    "stuck": "Said they are stuck",
}

PROGRESS_LABELS = {
    "resolved_independently": "Resolved with little guidance",
    "resolved_with_support": "Resolved with guidance",
    "resolved_unverified": "Looks addressed, but not verified by running the code",
    "unresolved": "Not resolved yet",
}


class SessionClosedError(ValueError):
    """Raised when someone tries to continue a completed session."""


# ------------------------------------------------------------------ levels
@dataclass(frozen=True)
class LevelState:
    level: int
    no_progress: int
    turns_at_level: int


@dataclass(frozen=True)
class LevelDecision:
    level: int
    no_progress: int
    turns_at_level: int
    escalated: bool
    at_cap: bool  # help was needed but the strongest level was already reached
    reason: str


def decide_next_level(
    state: LevelState, *, verdict: Optional[str], request_kind: str
) -> LevelDecision:
    """Deterministic hint-ladder policy.

    Strength rises ONLY when the learner asks for help, says they are stuck,
    shows no progress on two consecutive steps, or a level has run for several
    turns without resolution. Good reasoning never escalates the hint.

    ``verdict`` is the answer evaluation (understood/partial/off_track/stuck)
    for ``answer`` turns, or resolved/partial/off_track for ``attempt`` turns.
    """
    level, no_progress, turns = state.level, state.no_progress, state.turns_at_level
    escalate = False
    reason = "Progress at this level, so hint strength is unchanged."

    if request_kind in HINT_REQUEST_KINDS:
        escalate, reason = True, "The learner asked for more help."
    elif verdict == "stuck":
        escalate, reason = True, "The learner is stuck."
    elif verdict == "resolved":
        no_progress = 0
        reason = "The attempt resolved the issue."
    elif verdict == "understood":
        no_progress = 0
        reason = "The learner's reasoning shows they understand; no stronger hint needed."
    elif verdict in ("partial", "off_track"):
        no_progress = no_progress + 1 if verdict == "off_track" else 0
        turns += 1
        if no_progress >= NO_PROGRESS_LIMIT:
            escalate, reason = True, "No progress on two consecutive steps."
        elif turns >= TURNS_AT_LEVEL_LIMIT:
            escalate, reason = True, "Several turns at this level without resolution."
        else:
            reason = "Still working at this level."

    at_cap = False
    if escalate:
        at_cap = level >= MAX_LEVEL
        level = min(MAX_LEVEL, level + 1)
        no_progress, turns = 0, 0
    return LevelDecision(level, no_progress, turns, escalate and not at_cap, at_cap, reason)


# ------------------------------------------------------------------ results
@dataclass
class TurnResult:
    session: Session
    turn: DialogueTurn
    notices: list = field(default_factory=list)


@dataclass
class Observation:
    ran: bool
    status: str
    stdout: str = ""
    stderr: str = ""
    error_type: Optional[str] = None
    error_line: Optional[int] = None
    source: str = "none"  # sandbox | reported | none
    note: str = ""


@dataclass
class AttemptResult:
    session: Session
    attempt: Attempt
    turn: DialogueTurn
    observation: Observation
    notices: list = field(default_factory=list)


def _same_code(a: str, b: str) -> bool:
    return re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b)


_STUCK = re.compile(
    r"\b(?:i\s*(?:do not|don'?t|dont)\s*know|idk|no idea|not sure|i'?m\s+(?:stuck|lost|confused)|"
    r"stuck|lost|confused|help(?:\s+me)?|dunno)\b",
    re.I,
)


class TutorOrchestrator:
    def __init__(
        self,
        db: Database,
        llm: Optional[StructuredLLM] = None,
        sandbox: Optional[SandboxConfig] = None,
    ) -> None:
        self.db = db
        self.llm = llm
        self.sandbox = sandbox or SandboxConfig.from_env()

    # ------------------------------------------------------------- utilities
    @property
    def llm_ready(self) -> bool:
        return bool(self.llm and self.llm.available)

    @staticmethod
    def _notice(notices: list, text: str) -> None:
        if text not in notices:
            notices.append(text)

    def _ask(self, parser, system: str, prompt: str, notices: list, temperature: float = 0.4):
        """Call the model; return None (and add a notice) on any LLM failure."""
        if not self.llm_ready:
            return None
        try:
            return self.llm.ask(parser, system, prompt, temperature=temperature)  # type: ignore[union-attr]
        except LLMError as exc:
            logger.warning("LLM unavailable: %s", exc)
            self._notice(
                notices,
                "The AI tutor could not be reached, so the built-in guided hints were used instead.",
            )
            return None

    def _require_open(self, session_id: str) -> Session:
        session = self.db.get_session(session_id)
        if session is None:
            raise ValueError("That session no longer exists.")
        if session.status == "completed":
            raise SessionClosedError("This session is finished. Start a new session to keep practising.")
        return session

    def _require_diagnosis(self, session_id: str) -> Diagnosis:
        diag = self.db.get_diagnosis(session_id)
        if diag is None:
            raise ValueError("This session has no diagnosis; please start a new session.")
        return diag

    @staticmethod
    def _is_python(session: Session) -> bool:
        return session.language.strip().lower() == "python"

    @staticmethod
    def _guard_context(session: Session) -> GuardContext:
        return GuardContext.build(
            session.language, session.code_snapshot, session.error_text, session.problem_context
        )

    # ------------------------------------------------------------- diagnosis
    def _diagnose(self, session: Session, notices: list) -> dict:
        python = self._is_python(session)
        findings = analyze(session.code_snapshot, session.error_text) if python else []
        top = findings[0] if findings else None
        ctx = self._guard_context(session)
        n_lines = max(1, len(session.code_snapshot.splitlines()))

        if top is not None and top.confidence >= 0.85:
            return self._diagnosis_from_finding(top, "static")

        llm_diag: Optional[DiagnosisOut] = None
        if self.llm_ready:
            base = prompts.diagnosis_prompt(
                language=session.language,
                level=session.level,
                code=session.code_snapshot,
                error_text=session.error_text,
                problem_context=session.problem_context,
                static_findings=findings,
            )
            feedback: Optional[list] = None
            for _ in range(MAX_GENERATION_TRIES):
                prompt = base
                if feedback:
                    prompt += "\n\nYour previous draft was rejected: " + "; ".join(feedback[:4])
                candidate = self._ask(DiagnosisOut.from_dict, prompts.DIAGNOSE_SYSTEM, prompt, notices, 0.2)
                if candidate is None:
                    break
                check = guardrails.validate_diagnosis_text(candidate.symptom, candidate.explanation, ctx)
                if check.ok:
                    llm_diag = candidate
                    break
                feedback = check.violations

        if llm_diag is not None:
            line = llm_diag.suspected_line
            if line is not None and not 1 <= line <= n_lines:
                line = None
            if top is not None and top.category == llm_diag.issue_category:
                family, detector = top.family, top.detector_id
            else:
                family, detector = fallback.family_for_category(llm_diag.issue_category), "llm"
            return {
                "issue_category": llm_diag.issue_category,
                "suspected_line": line,
                "suspected_location": f"line {line}" if line else "not pinned to a single line",
                "concept": llm_diag.concept,
                "symptom": llm_diag.symptom,
                "explanation": llm_diag.explanation,
                "confidence": llm_diag.confidence,
                "detector_id": detector,
                "family": family if python else "generic",
                "source": "llm",
            }
        if top is not None:
            return self._diagnosis_from_finding(top, "static")
        return {
            "issue_category": "other",
            "suspected_line": None,
            "suspected_location": "not pinned to a single line",
            "concept": fallback.family_concept("generic"),
            "symptom": "I can't pin the problem to one spot from what you shared, so let's investigate it together.",
            "explanation": "No automated or model diagnosis was available; start from expected versus actual behaviour.",
            "confidence": 0.2,
            "detector_id": "none",
            "family": "generic",
            "source": "generic",
        }

    @staticmethod
    def _diagnosis_from_finding(finding, source: str) -> dict:
        return {
            "issue_category": finding.category,
            "suspected_line": finding.line,
            "suspected_location": f"line {finding.line}" if finding.line else "not pinned to a single line",
            "concept": finding.concept,
            "symptom": finding.summary,
            "explanation": finding.rationale,
            "confidence": finding.confidence,
            "detector_id": finding.detector_id,
            "family": finding.family,
            "source": source,
        }

    # ----------------------------------------------------------- tutor turns
    def _tutor_turn(
        self,
        session: Session,
        diag: Diagnosis,
        *,
        level: int,
        kind: str,
        learner_message: str,
        facts: Optional[dict],
        notices: list,
        note: Optional[str] = None,
        escalation_reason: Optional[str] = None,
    ) -> DialogueTurn:
        ctx = self._guard_context(session)
        history = self.db.list_turns(session.session_id)
        enforced_level: Optional[int] = None if kind == "resolved" else level
        flags: list = []
        turn: Optional[TutorTurn] = None
        source = ""

        if self.llm_ready:
            violations: Optional[list] = None
            for _ in range(MAX_GENERATION_TRIES):
                prompt = prompts.turn_prompt(
                    level=enforced_level,
                    kind=kind,
                    learner_level=session.level,
                    language=session.language,
                    code=session.code_snapshot,
                    error_text=session.error_text,
                    problem_context=session.problem_context,
                    diagnosis=diag,
                    turns=history,
                    learner_message=learner_message,
                    facts=facts,
                    violations=violations,
                )
                candidate = self._ask(TutorTurn.from_dict, prompts.TURN_SYSTEM, prompt, notices, 0.5)
                if candidate is None:
                    break
                check = guardrails.validate_turn(candidate, level=enforced_level, ctx=ctx)
                if check.ok:
                    turn, source = candidate, "llm"
                    break
                flags.extend(check.violations)
                violations = check.violations

        if turn is None:
            draft = self._fallback_turn(session, diag, level, kind, facts, history)
            check = guardrails.validate_turn(
                draft, level=enforced_level, ctx=ctx, allow_missing_micro=True
            )
            if check.ok:
                turn, source = draft, "fallback"
            else:
                flags.extend(check.violations)
                turn, source = guardrails.safe_turn(level), "safe"

        trace_table: Optional[str] = None
        if kind == "trace" and self._is_python(session):
            trace_table = scaffold_trace_table(session.code_snapshot, diag.suspected_line)

        payload = {
            **turn.to_dict(),
            "kind": kind,
            "trace_table": trace_table,
            "note": note,
            "escalation_reason": escalation_reason,
        }
        return self.db.add_turn(
            session.session_id,
            "tutor",
            turn.render(),
            level,
            request_kind=kind,
            payload=payload,
            source=source,
            guardrail_flags=flags,
        )

    def _fallback_turn(
        self,
        session: Session,
        diag: Diagnosis,
        level: int,
        kind: str,
        facts: Optional[dict],
        history: list,
    ) -> TutorTurn:
        facts = facts or {}
        if kind == "resolved":
            return fallback.build_resolved_turn(
                self._resolved_symptom(facts), self._verification_note(facts)
            )
        if kind == "answer" and facts.get("ready_for_attempt"):
            return fallback.build_ready_turn("That reasoning matches what is happening in your program.")
        symptom = diag.symptom
        if kind == "attempt":
            symptom = self._attempt_symptom(facts)
        elif kind == "answer" and facts.get("evaluation") == "partial":
            symptom = "You are moving in the right direction, but let's make your answer more precise. " + symptom
        elif kind == "answer" and facts.get("evaluation") == "off_track":
            symptom = "That is not quite what the program is doing, so let's look at it again. " + symptom
        python = self._is_python(session)
        if not python and level == 4:
            return guardrails.safe_turn(4)
        return fallback.build_turn(
            diag.family if python else "generic",
            level,
            symptom=symptom,
            line=diag.suspected_line,
            request_kind=kind,
        )

    # ------------------------------------------------------- answer evaluation
    def _evaluate_answer(
        self, session: Session, diag: Diagnosis, text: str, notices: list
    ) -> AnswerEvaluation:
        stripped = text.strip()
        if len(stripped) < 2 or (_STUCK.search(stripped) and len(stripped.split()) <= 8):
            return AnswerEvaluation("stuck", "The learner said they do not know how to continue.", False)
        turns = self.db.list_turns(session.session_id)
        last_question = ""
        for t in reversed(turns):
            if t.role == "tutor":
                last_question = (t.payload or {}).get("question", "")
                break
        ev = self._ask(
            AnswerEvaluation.from_dict,
            prompts.EVAL_SYSTEM,
            prompts.evaluation_prompt(
                level=session.hint_level,
                last_question=last_question,
                learner_answer=stripped,
                diagnosis=diag,
                code=session.code_snapshot,
                error_text=session.error_text,
            ),
            notices,
            0.1,
        )
        return ev or fallback.heuristic_evaluate(stripped, diag.family)

    # ------------------------------------------------------------- public API
    def start_session(
        self,
        *,
        learner_id: str,
        language: str,
        level: str,
        code: str,
        error_text: str = "",
        problem_context: str = "",
        expected_output: str = "",
    ) -> TurnResult:
        if self.db.get_learner(learner_id) is None:
            raise ValueError("Unknown learner; create the learner profile first.")
        code = guardrails.clean_code(code)
        error_text = guardrails.clean_learner_text(error_text)
        problem_context = guardrails.clean_learner_text(problem_context)
        expected_output = guardrails.clean_learner_text(expected_output)
        if not (code.strip() or error_text.strip() or problem_context.strip()):
            raise ValueError("Paste some code, an error message or a problem description to begin.")
        language = (language or "Python").strip()
        level = level if level in SKILL_LEVELS else "Beginner"

        session = self.db.create_session(
            learner_id, language, level, code, error_text, problem_context, expected_output
        )
        notices: list = []
        fields = self._diagnose(session, notices)
        diag = self.db.add_diagnosis(session.session_id, **fields)
        turn = self._tutor_turn(
            session, diag, level=1, kind="intake", learner_message="", facts=None, notices=notices
        )
        session = self.db.get_session(session.session_id)  # type: ignore[assignment]
        return TurnResult(session, turn, notices)

    def respond(self, session_id: str, text: str = "", request_kind: str = "answer") -> TurnResult:
        if request_kind not in LEARNER_REQUEST_KINDS:
            raise ValueError(f"Unknown request type '{request_kind}'.")
        session = self._require_open(session_id)
        diag = self._require_diagnosis(session_id)
        text = guardrails.clean_learner_text(text)
        if request_kind == "answer" and not text:
            raise ValueError("Type your answer, or use one of the help buttons.")

        notices: list = []
        answer_request = request_kind == "answer" and guardrails.is_answer_request(text)
        evaluation: Optional[AnswerEvaluation] = None
        if request_kind == "answer":
            evaluation = (
                AnswerEvaluation("stuck", "The learner asked for the answer.", False)
                if answer_request
                else self._evaluate_answer(session, diag, text, notices)
            )

        effective_kind = "stuck" if answer_request else request_kind
        decision = decide_next_level(
            LevelState(session.hint_level, session.no_progress, session.turns_at_level),
            verdict=evaluation.verdict if evaluation else None,
            request_kind=effective_kind,
        )

        self.db.add_turn(
            session_id,
            "learner",
            text or HELP_LABELS[request_kind],
            session.hint_level,
            learner_answer=text or HELP_LABELS[request_kind],
            evaluation=evaluation.verdict if evaluation else None,
            request_kind=request_kind,
            payload={"answer_request": answer_request},
            source="learner",
        )
        self.db.update_session(
            session_id,
            hint_level=decision.level,
            no_progress=decision.no_progress,
            turns_at_level=decision.turns_at_level,
        )
        session = self.db.get_session(session_id)  # type: ignore[assignment]

        if decision.at_cap:
            self._notice(
                notices,
                "You have reached the strongest hint level. ThinkCode will not reveal the solution; "
                "try an edit in the Attempt tab and I will check it with you.",
            )
        facts = {
            "evaluation": evaluation.verdict if evaluation else None,
            "evaluation_rationale": evaluation.rationale if evaluation else None,
            "ready_for_attempt": bool(evaluation and evaluation.ready_for_attempt),
            "hint_level_changed": decision.escalated,
            "reason": decision.reason,
            "already_at_strongest_level": decision.at_cap,
        }
        turn = self._tutor_turn(
            session,
            diag,
            level=decision.level,
            kind=effective_kind if effective_kind != "answer" else "answer",
            learner_message=text,
            facts=facts,
            notices=notices,
            note=guardrails.ANSWER_REFUSAL_NOTE if answer_request else None,
            escalation_reason=decision.reason if decision.escalated or decision.at_cap else None,
        )
        return TurnResult(session, turn, notices)

    # --------------------------------------------------------------- attempts
    def _observe(
        self, session: Session, code: str, syntax_ok: bool, syntax_line: Optional[int],
        stdin_text: str, observed_output: str,
    ) -> Observation:
        python = self._is_python(session)
        note = ""
        status = "skipped"
        if python and not syntax_ok:
            return Observation(
                False, "syntax_error", error_type="SyntaxError", error_line=syntax_line,
                note="Not executed: Python cannot parse the code yet.",
            )
        if python and self.sandbox.backend != "off":
            result: ExecutionResult = run_python(code, self.sandbox, stdin_text)
            if result.ran:
                return Observation(
                    True, result.status, result.stdout, result.stderr, result.error_type,
                    result.error_line, "sandbox", result.note,
                )
            status, note = result.status, result.note
        elif not python:
            status, note = "unsupported", "Automatic runs are only available for Python."
        else:
            note = "Code execution is turned off."
        if observed_output.strip():
            info = parse_error_text(observed_output)
            is_error = bool(info.exc_type) or "Traceback (most recent call last)" in observed_output
            return Observation(
                True,
                "error" if is_error else "ok",
                "" if is_error else observed_output,
                observed_output if is_error else "",
                info.exc_type,
                info.line,
                "reported",
                (note + " Using the output you reported instead.").strip(),
            )
        return Observation(False, status, note=note)

    def submit_attempt(
        self,
        session_id: str,
        code: str,
        *,
        stdin_text: str = "",
        observed_output: str = "",
        expected_output: Optional[str] = None,
    ) -> AttemptResult:
        session = self._require_open(session_id)
        diag = self._require_diagnosis(session_id)
        code = guardrails.clean_code(code)
        if not code.strip():
            raise ValueError("Paste your revised code first.")
        attempts = self.db.list_attempts(session_id)
        previous_code = attempts[-1].code_snapshot if attempts else session.code_snapshot
        if _same_code(code, previous_code):
            raise ValueError("This is identical to your previous version. Edit the code, then submit again.")
        expected = guardrails.clean_learner_text(
            expected_output if expected_output is not None else session.expected_output
        )
        stdin_text = guardrails.clean_learner_text(stdin_text)
        observed_output = guardrails.clean_learner_text(observed_output)
        python = self._is_python(session)
        notices: list = []

        # --- static verification of the original issue
        findings = analyze(code, "") if python else []
        syntax_findings = [f for f in findings if f.detector_id == "syntax_error"]
        syntax_ok = not syntax_findings
        syntax_line = syntax_findings[0].line if syntax_findings else None
        static_detector = (
            python and diag.detector_id not in ("none", "llm") and not diag.detector_id.startswith("error_")
        )
        original_still: Optional[bool] = (
            any(f.detector_id == diag.detector_id for f in findings) if static_detector else None
        )

        # --- observation (sandbox or learner-reported output)
        obs = self._observe(session, code, syntax_ok, syntax_line, stdin_text, observed_output)
        original_error = parse_error_text(session.error_text).exc_type
        if obs.ran and original_error and obs.error_type == original_error and original_still is None:
            original_still = True

        if not obs.ran:
            test_result = "syntax_error" if obs.status == "syntax_error" else "not_run"
        elif obs.status == "timeout":
            test_result = "timeout"
        elif obs.status != "ok":
            test_result = "error"
        elif expected.strip():
            test_result = "passed" if outputs_match(expected, obs.stdout) else "failed"
        else:
            test_result = "ran_clean" if obs.source == "sandbox" else "reported_clean"

        if test_result in ("passed", "failed"):
            verification = "tested"
        elif test_result in ("ran_clean", "reported_clean"):
            verification = "ran_clean"
        elif obs.ran:
            verification = "observed"
        elif python and test_result == "not_run":
            verification = "static_only"
        else:
            verification = "none"

        resolved: Optional[bool]
        if test_result in ("syntax_error", "error", "timeout", "failed") or original_still is True:
            resolved = False
        elif test_result in ("passed", "ran_clean", "reported_clean"):
            resolved = True
        else:
            resolved = None  # nothing could be run: unverified

        facts = {
            "attempt_no": len(attempts) + 1,
            "syntax_ok": syntax_ok,
            "syntax_error_line": syntax_line,
            "execution_status": obs.status,
            "execution_source": obs.source,
            "error_type_now": obs.error_type,
            "error_line_now": obs.error_line,
            "original_issue_still_present": original_still,
            "test_result": test_result,
            "verification": verification,
            "expected_output_given": bool(expected.strip()),
            "note": obs.note,
        }
        previous = attempts[-1].facts if attempts else {
            "syntax_ok": diag.issue_category != "syntax",
            "error_type_now": original_error,
            "original_issue_still_present": True if static_detector else None,
            "test_result": None,
        }
        made_progress = bool(
            resolved
            or (previous.get("syntax_ok") is False and syntax_ok)
            or (previous.get("error_type_now") and obs.error_type != previous.get("error_type_now"))
            or (previous.get("original_issue_still_present") is True and original_still is False)
            or (previous.get("test_result") == "failed" and test_result == "passed")
        )
        facts["made_progress_since_previous_version"] = made_progress

        attempt = self.db.add_attempt(
            session_id, code, test_result, obs.status, resolved, verification,
            obs.stdout, obs.stderr, facts,
        )

        verdict = "resolved" if resolved else ("partial" if made_progress else "off_track")
        decision = decide_next_level(
            LevelState(session.hint_level, session.no_progress, session.turns_at_level),
            verdict=verdict,
            request_kind="attempt",
        )
        self.db.add_turn(
            session_id,
            "learner",
            f"Submitted attempt #{attempt.attempt_no}",
            session.hint_level,
            learner_answer=f"Submitted attempt #{attempt.attempt_no}",
            evaluation=verdict,
            request_kind="attempt",
            payload={"attempt_no": attempt.attempt_no},
            source="learner",
        )
        self.db.update_session(
            session_id,
            status="resolved" if resolved else "active",
            hint_level=decision.level,
            no_progress=decision.no_progress,
            turns_at_level=decision.turns_at_level,
        )
        session = self.db.get_session(session_id)  # type: ignore[assignment]

        turn = self._tutor_turn(
            session,
            diag,
            level=decision.level,
            kind="resolved" if resolved else "attempt",
            learner_message="",
            facts=facts,
            notices=notices,
            escalation_reason=decision.reason if decision.escalated else None,
        )
        return AttemptResult(session, attempt, turn, obs, notices)

    @staticmethod
    def _attempt_symptom(facts: dict) -> str:
        parts = []
        if not facts.get("syntax_ok", True):
            where = f" near line {facts['syntax_error_line']}" if facts.get("syntax_error_line") else ""
            parts.append(f"Python still cannot read your latest version{where}.")
        else:
            status = facts.get("execution_status")
            if status == "error":
                parts.append(f"Python can read it, but running it stops with a {facts.get('error_type_now') or 'runtime error'}.")
            elif status == "timeout":
                parts.append("Your latest version ran for too long and was stopped.")
            elif facts.get("test_result") == "failed":
                parts.append("Your latest version runs, but its output does not match the expected output.")
            elif facts.get("test_result") in ("ran_clean", "reported_clean"):
                parts.append("Your latest version runs without errors.")
            else:
                parts.append("I could not run your latest version, so I only inspected it.")
        if facts.get("original_issue_still_present") is True:
            parts.append("The pattern behind the original problem is still present.")
        elif facts.get("original_issue_still_present") is False:
            parts.append("The pattern behind the original problem no longer appears.")
        if facts.get("made_progress_since_previous_version"):
            parts.append("That is real progress compared with the previous version.")
        return " ".join(parts)

    @staticmethod
    def _resolved_symptom(facts: dict) -> str:
        if facts.get("test_result") == "passed":
            return "Your latest version runs and its output matches the expected output."
        return "Your latest version runs without any errors now."

    @staticmethod
    def _verification_note(facts: dict) -> str:
        if facts.get("test_result") == "passed":
            return "That was checked against one input, so other inputs could still behave differently."
        return (
            "No error appeared, but I could not compare the output with an expected result, "
            "so this only shows the original failure is gone."
        )

    # ---------------------------------------------------------------- summary
    def finish_session(self, session_id: str) -> dict:
        session = self.db.get_session(session_id)
        if session is None:
            raise ValueError("That session no longer exists.")
        if session.status == "completed" and session.summary:
            return session.summary
        diag = self._require_diagnosis(session_id)
        turns = self.db.list_turns(session_id)
        attempts = self.db.list_attempts(session_id)
        notices: list = []

        learner_turns = [t for t in turns if t.role == "learner" and t.request_kind != "attempt"]
        answers = [t for t in learner_turns if t.request_kind == "answer"]
        help_requests = sum(
            1
            for t in learner_turns
            if t.request_kind in HINT_REQUEST_KINDS or (t.payload or {}).get("answer_request")
        )
        understood = sum(1 for t in answers if t.evaluation == "understood")
        tutor_hint_turns = [t for t in turns if t.role == "tutor" and t.request_kind != "resolved"]
        levels_used = dict(sorted(Counter(t.hint_level for t in tutor_hint_turns).items()))
        max_level = session.hint_level
        last = attempts[-1] if attempts else None

        if last is not None and last.resolved is True:
            independent = max_level <= 2 and help_requests == 0
            progress = "resolved_independently" if independent else "resolved_with_support"
        elif last is not None and last.resolved is None and last.facts.get("original_issue_still_present") is False:
            progress = "resolved_unverified"
        else:
            progress = "unresolved"

        evidence = [f"Reached hint level {max_level} of {MAX_LEVEL} ({LEVEL_NAMES[max_level]})."]
        if attempts:
            evidence.append(f"{len(attempts)} attempt(s) submitted; the latest result was '{last.test_result}'.")  # type: ignore[union-attr]
        else:
            evidence.append("No revised code was submitted, so nothing was verified.")
        evidence.append(
            f"Extra help was requested {help_requests} time(s) across {len(learner_turns)} learner message(s)."
        )
        if answers:
            evidence.append(
                f"{understood} of {len(answers)} written answer(s) were assessed as showing understanding "
                "of the cause (an automated judgement, not a test)."
            )
        caveats = [
            "This summary reflects one session and only the checks that were actually run. "
            "It is not a mastery assessment; repeat practice is needed to show the idea has stuck."
        ]
        if last is not None:
            verification = last.verification
            if verification == "ran_clean":
                caveats.append("The latest code ran without errors, but its output was not compared with an expected result.")
            elif verification == "static_only":
                caveats.append("The code could not be run here; only a static check of the original problem pattern was made.")
            elif verification == "tested":
                caveats.append("The latest result was compared with the expected output for a single input only.")

        exercise = self._make_exercise(session, diag, progress, notices)
        summary = {
            "session_id": session_id,
            "language": session.language,
            "learner_level": session.level,
            "issue_category": diag.issue_category,
            "concept": diag.concept,
            "symptom": diag.symptom,
            "progress": progress,
            "progress_label": PROGRESS_LABELS[progress],
            "attempts": [
                {"attempt_no": a.attempt_no, "test_result": a.test_result, "resolved": a.resolved, "verification": a.verification}
                for a in attempts
            ],
            "hint_levels_used": levels_used,
            "max_hint_level": max_level,
            "help_requests": help_requests,
            "learner_turns": len(learner_turns),
            "answers_total": len(answers),
            "answers_understood": understood,
            "evidence": evidence,
            "caveats": caveats,
            "follow_up": exercise.to_dict(),
            "generated_at": utcnow(),
        }
        self.db.update_session(session_id, status="completed", completed_at=utcnow(), summary=summary)
        pattern = diag.detector_id if diag.detector_id not in ("none", "llm") else diag.family
        self.db.upsert_learning_record(
            session.learner_id,
            diag.concept,
            pattern,
            progress,
            exercise.title,
            resolved=progress.startswith("resolved") and progress != "resolved_unverified",
            last_hint_level=max_level,
            last_session_id=session_id,
        )
        return summary

    def _make_exercise(
        self, session: Session, diag: Diagnosis, progress: str, notices: list
    ) -> FollowUpExercise:
        ctx = self._guard_context(session)
        if self.llm_ready:
            prompt = prompts.exercise_prompt(
                language=session.language,
                level=session.level,
                diagnosis=diag,
                code=session.code_snapshot,
                progress=PROGRESS_LABELS[progress],
            )
            for _ in range(MAX_GENERATION_TRIES):
                candidate = self._ask(FollowUpExercise.from_dict, prompts.EXERCISE_SYSTEM, prompt, notices, 0.7)
                if candidate is None:
                    break
                if guardrails.validate_exercise(candidate, ctx).ok:
                    return candidate
        python = self._is_python(session)
        chosen = fallback.build_exercise(diag.family if python else "generic")
        if not guardrails.validate_exercise(chosen, ctx).ok:
            chosen = fallback.build_exercise("generic")
        return chosen
