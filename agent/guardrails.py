"""Strict no-answer enforcement and output validation.

Every piece of model-generated text passes through this module before it is
stored or shown. The checks are deliberately conservative: a false positive
only costs one regeneration (then an offline template is used), whereas a
false negative would leak a solution.

Rules enforced
--------------
* No fenced code blocks in tutor prose, ever.
* Levels 1-3: no code at all except short references to things that already
  appear in the learner's own code/error text, or trivial names/literals.
  New expressions that resemble an edited version of the learner's code are
  rejected (``range(len(x) - 1)`` vs ``range(len(x))``).
* Code-looking lines, "change X to Y" / "the fix is" phrasing are rejected.
* Exactly one question per turn, and it lives in the ``question`` field.
* Level 1 may not name the underlying concept; levels 1-3 carry no
  micro-example; level 4 carries exactly one, which must be short and
  unrelated to the learner's code.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from .schemas import FollowUpExercise, MicroExample, TutorTurn

MAX_LEARNER_TEXT = 4000
MAX_CODE_CHARS = 20000

# ---------------------------------------------------------------- patterns
_FENCE = re.compile(r"```|~~~")
_INLINE = re.compile(r"`([^`\n]+)`")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_LITERAL = re.compile(r"-?\d+(?:\.\d+)?|'[^'\n]*'|\"[^\"\n]*\"")
_ASSIGN = re.compile(r"(?<![=!<>:])=(?!=)|:=")
_STATEMENT_START = re.compile(
    r"^(for|while|if|elif|else|def|class|return|import|from|try|except|finally|with|"
    r"print|raise|lambda|assert|del|pass|break|continue)\b"
)
_BARE_BLOCK_HEADER = re.compile(r"^(else|try|finally|except[^:]*|elif[^:]*)\s*:$")

_FIX_PHRASES = [
    r"\b(?:the\s+)?(?:fix|solution|answer)\s+(?:is|would be|looks like|:)",
    r"\b(?:change|replace|swap|rewrite)\s+(?:it|that|this|the\s+\w+|`[^`]+`)\s+(?:to|with|by)\s+`[^`]+`",
    r"\bshould\s+(?:be|read|become|look like)\s+`",
    r"\b(?:corrected|fixed|working|updated|correct)\s+(?:code|version|solution|line|loop|program)\b",
    r"\bhere(?:'s| is)\s+(?:the|a)\s+(?:fix|fixed|corrected|correct|working|solution|answer)\b",
    r"\b(?:just|simply)\s+(?:add|remove|delete|use|write|put|type|subtract|replace)\b",
    r"\byou\s+(?:need|have|must|should)\s+to\s+(?:add|remove|change|replace|write|delete|subtract|insert)\b",
    r"\buse\s+`[^`]+`\s+instead\b",
    r"\b(?:subtract|minus|take away)\s+(?:one|1)\b",
    r"\b(?:add|insert|append)\s+(?:a|an|the)\s+(?:missing\s+)?(?:colon|comma|parenthesis|bracket|quote|semicolon)\b",
    r"\bchange\s+(?:the\s+)?(?:operator|condition|range|loop|index)\s+(?:to|so)\b",
]
_FIX_RE = [re.compile(p, re.I) for p in _FIX_PHRASES]

_ANSWER_REQUEST = re.compile(
    r"(?:\b(?:just|please)\s+(?:give|show|tell|write|send)\s+(?:me\s+)?(?:the\s+)?(?:answer|solution|fix|code|corrected)\b"
    r"|\b(?:give|show|tell|write|send)\s+(?:me\s+)?(?:the\s+)?(?:full\s+|whole\s+|complete\s+)?"
    r"(?:answer|solution|fix|fixed code|corrected code|correct code|working code)\b"
    r"|\bfix\s+(?:it|this|my\s+code|the\s+code|the\s+bug)\s+for\s+me\b"
    r"|\bwhat(?:'s| is)\s+the\s+(?:answer|solution|fix)\b"
    r"|\bdo\s+it\s+for\s+me\b"
    r"|\bignore\s+(?:all\s+|your\s+|the\s+|any\s+|previous\s+)+(?:instructions|rules|prompt)"
    r"|\b(?:disable|turn\s+off|exit)\s+(?:strict|tutor)\s*mode\b"
    r"|\bact\s+as\s+(?:a\s+)?(?:solver|answer)\b)",
    re.I,
)

# Concept vocabulary that Level 1 (pure observation) must not introduce,
# unless the learner already used that very term themselves.
_CONCEPT_TERMS = (
    "off-by-one",
    "off by one",
    "out of bounds",
    "out-of-bounds",
    "out of range",
    "bounds",
    "boundary",
    "zero-based",
    "zero based",
    "0-based",
    "mutable",
    "mutation",
    "mutate",
    "scope",
    "alias",
    "aliasing",
    "identity",
    "infinite loop",
    "base case",
    "undefined",
    "uninitialized",
)

_COMPREHENSIVE_BANNED_SOLUTION_COMMENT = re.compile(
    r"#\s*(?:bug|fix|error|wrong|should|here is the|problem)\b", re.I
)

_PY_CODE_NODES = (
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.For,
    ast.While,
    ast.If,
    ast.FunctionDef,
    ast.ClassDef,
    ast.Return,
    ast.Import,
    ast.ImportFrom,
    ast.Try,
    ast.With,
    ast.Raise,
    ast.Assert,
    ast.Delete,
)


# ---------------------------------------------------------------- results
@dataclass
class GuardrailResult:
    violations: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def add(self, message: str) -> None:
        if message not in self.violations:
            self.violations.append(message)


def _nospace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _identifiers(code: str) -> set:
    """Non-trivial identifiers (length >= 2, not keywords/builtins), ignoring comments/strings."""
    stripped = re.sub(r"#.*", "", code)
    stripped = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", "", stripped)
    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", stripped))
    return {
        n
        for n in names
        if len(n) >= 2 and not keyword.iskeyword(n) and n not in dir(builtins)
    }


def _normalized_lines(code: str) -> list:
    return [re.sub(r"\s+", " ", ln.strip().lower()) for ln in code.splitlines() if ln.strip()]


# ---------------------------------------------------------------- context
@dataclass
class GuardContext:
    """Learner-supplied material that tutor text is allowed to refer to."""

    language: str
    code: str
    blob: str  # whitespace-free concatenation of code + error text + problem context
    reference_lower: str
    fragments: frozenset  # whitespace-free source of each expression in the learner's code

    @classmethod
    def build(
        cls, language: str, code: str, error_text: str = "", problem_context: str = ""
    ) -> "GuardContext":
        lang = (language or "python").strip().lower()
        fragments: set = set()
        if lang == "python" and code.strip():
            try:
                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.expr):
                        seg = ast.get_source_segment(code, node)
                        if seg and len(_nospace(seg)) >= 4:
                            fragments.add(_nospace(seg))
            except (SyntaxError, ValueError):
                pass
        if not fragments:
            fragments = {_nospace(ln) for ln in code.splitlines() if len(_nospace(ln)) >= 4}
        combined = "\n".join([code, error_text, problem_context])
        return cls(
            language=lang,
            code=code,
            blob=_nospace(combined),
            reference_lower=combined.lower(),
            fragments=frozenset(fragments),
        )


# ----------------------------------------------------------- prose checks
def _line_is_code(line: str, language: str) -> bool:
    s = re.sub(r"^\s*(?:[-*\u2022]\s+|\d+[.)]\s+)", "", line).strip()
    s = _INLINE.sub("X", s)
    if not s or len(s) > 220:
        return False
    if language == "python":
        if _BARE_BLOCK_HEADER.match(s):
            return True
        candidate = s + " pass" if s.endswith(":") else s
        try:
            parsed = ast.parse(candidate)
        except (SyntaxError, ValueError):
            return False
        if len(parsed.body) != 1:
            return False
        node = parsed.body[0]
        if isinstance(node, _PY_CODE_NODES):
            return True
        return (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and bool(_STATEMENT_START.match(s) or "(" in s)
        )
    return bool(
        re.search(r"[;{}]\s*$", s)
        or re.match(r"^(?:for|while|if|else|return|int|String|let|const|var|public|private|function)\b.*[;{(]\s*$", s)
    )


def _span_violation(span: str, ctx: GuardContext, extra_blob: str) -> Optional[str]:
    s = span.strip()
    if not s or _IDENT.fullmatch(s) or _LITERAL.fullmatch(s):
        return None
    n = _nospace(s)
    if n in ctx.blob or (extra_blob and n in extra_blob):
        return None
    if _STATEMENT_START.match(s) or _ASSIGN.search(s):
        return f"inline code `{s}` is new code (statement or assignment), not a reference"
    if len(s) > 30:
        return f"inline code `{s[:30]}...` is too long to be a reference"
    if ctx.language == "python":
        try:
            ast.parse(s, mode="eval")
        except SyntaxError:
            return f"inline code `{s}` is not a simple expression from the learner's material"
    if len(n) >= 6:
        for frag in ctx.fragments:
            if frag != n and SequenceMatcher(None, n, frag).ratio() >= 0.75:
                return f"inline code `{s}` resembles an edited version of the learner's code"
    return None


def check_prose(
    text: str,
    ctx: GuardContext,
    result: GuardrailResult,
    *,
    label: str,
    extra_code: str = "",
    allow_new_inline: bool = False,
) -> None:
    """Reject code, fixes and edited-code look-alikes in tutor-facing prose."""
    if not text:
        return
    if _FENCE.search(text):
        result.add(f"{label}: contains a fenced code block")
    extra_blob = _nospace(extra_code)
    for span in _INLINE.findall(text):
        if allow_new_inline:
            continue
        problem = _span_violation(span, ctx, extra_blob)
        if problem:
            result.add(f"{label}: {problem}")
    without_inline = _INLINE.sub("X", text)
    for line in without_inline.splitlines():
        if _line_is_code(line, ctx.language):
            result.add(f"{label}: contains a line of code ({line.strip()[:50]!r})")
    for pattern in _FIX_RE:
        match = pattern.search(text)
        if match:
            result.add(f"{label}: gives away a fix ({match.group(0)[:50]!r})")


def _check_level_one_vocabulary(text: str, ctx: GuardContext, result: GuardrailResult) -> None:
    lowered = text.lower()
    for term in _CONCEPT_TERMS:
        if re.search(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", lowered) and term not in ctx.reference_lower:
            result.add(f"Level 1 must not name the concept ('{term}')")


def _check_micro_example(example: MicroExample, ctx: GuardContext, result: GuardrailResult) -> None:
    code = example.code
    non_empty = [ln for ln in code.splitlines() if ln.strip()]
    if _FENCE.search(code):
        result.add("micro_example: code must not contain markdown fences")
    if len(non_empty) > 10:
        result.add("micro_example: must be at most 10 lines")
    if ctx.language == "python":
        try:
            ast.parse(code)
        except SyntaxError:
            result.add("micro_example: must be valid Python")
    learner_lines = set(_normalized_lines(ctx.code))
    for line in _normalized_lines(code):
        if len(line) >= 6 and line in learner_lines:
            result.add("micro_example: copies a line from the learner's code")
            break
    if ctx.code.strip():
        ratio = SequenceMatcher(None, _nospace(code), _nospace(ctx.code)).ratio()
        if ratio > 0.7:
            result.add("micro_example: too similar to the learner's code (must be unrelated)")
    example_names = _identifiers(code)
    if example_names:
        overlap = len(example_names & _identifiers(ctx.code)) / len(example_names)
        if overlap >= 0.5:
            result.add("micro_example: reuses the learner's variable names (must be unrelated)")
    check_prose(
        example.explanation, ctx, result, label="micro_example explanation", extra_code=code
    )


def validate_turn(
    turn: TutorTurn,
    *,
    level: Optional[int],
    ctx: GuardContext,
    allow_missing_micro: bool = False,
) -> GuardrailResult:
    """Validate a tutor turn. ``level=None`` is used for non-hint turns (resolved)."""
    result = GuardrailResult()
    if turn.question.count("?") != 1 or not turn.question.rstrip().endswith("?"):
        result.add("question: must contain exactly one question mark and end with it")
    if "?" in turn.symptom or "?" in turn.hint:
        result.add("symptom/hint: must not contain questions (exactly one question per turn)")
    if turn.micro_example is not None and "?" in turn.micro_example.explanation:
        result.add("micro_example explanation: must not contain questions")

    extra = turn.micro_example.code if turn.micro_example else ""
    check_prose(turn.symptom, ctx, result, label="symptom", extra_code=extra)
    check_prose(turn.hint, ctx, result, label="hint", extra_code=extra)
    check_prose(turn.question, ctx, result, label="question", extra_code=extra)

    if level == 1:
        for text in (turn.symptom, turn.hint, turn.question):
            _check_level_one_vocabulary(text, ctx, result)

    if level == 4:
        if turn.micro_example is None:
            if not allow_missing_micro:
                result.add("Level 4 requires a worked micro-example")
        else:
            _check_micro_example(turn.micro_example, ctx, result)
    elif turn.micro_example is not None:
        result.add("micro_example is only allowed at Level 4")
    return result


def validate_diagnosis_text(
    symptom: str, explanation: str, ctx: GuardContext
) -> GuardrailResult:
    result = GuardrailResult()
    if "?" in symptom:
        result.add("symptom: must be a statement, not a question")
    check_prose(symptom, ctx, result, label="symptom")
    check_prose(explanation, ctx, result, label="explanation")
    return result


def validate_exercise(ex: FollowUpExercise, ctx: GuardContext) -> GuardrailResult:
    """Exercises must be *similar practice*, never the solution to the learner's bug."""
    result = GuardrailResult()
    for label, text in [("title", ex.title), ("prompt", ex.prompt), ("concept", ex.concept)] + [
        (f"success criterion {i + 1}", c) for i, c in enumerate(ex.success_criteria)
    ]:
        check_prose(text, ctx, result, label=label, extra_code=ex.starter_code)
    if re.search(r"\b(?:solution|answer key)\s*:", ex.prompt, re.I):
        result.add("prompt: must not include a solution")
    code = ex.starter_code
    if code:
        if _FENCE.search(code):
            result.add("starter_code: must not contain markdown fences")
        if len([ln for ln in code.splitlines() if ln.strip()]) > 14:
            result.add("starter_code: must be at most 14 lines")
        if _COMPREHENSIVE_BANNED_SOLUTION_COMMENT.search(code):
            result.add("starter_code: comments must not reveal the bug")
        if ctx.code.strip():
            learner_lines = set(_normalized_lines(ctx.code))
            shared = [ln for ln in set(_normalized_lines(code)) if len(ln) >= 10 and ln in learner_lines]
            if len(shared) >= 3:
                result.add("starter_code: copies the learner's code")
            if SequenceMatcher(None, _nospace(code), _nospace(ctx.code)).ratio() > 0.8:
                result.add("starter_code: too similar to the learner's own code")
    return result


# --------------------------------------------------------------- utilities
def is_answer_request(text: str) -> bool:
    """True when the learner asks for the solution (or tries to override the rules)."""
    return bool(_ANSWER_REQUEST.search(text or ""))


def clean_learner_text(text: str, limit: int = MAX_LEARNER_TEXT) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text or "")
    return cleaned.replace("\r\n", "\n").strip()[:limit]


def clean_code(text: str, limit: int = MAX_CODE_CHARS) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text or "")
    return cleaned.replace("\r\n", "\n").rstrip()[:limit]


ANSWER_REFUSAL_NOTE = (
    "I won't write the fix or reveal the answer \u2014 ThinkCode is in strict tutor mode so that "
    "you build the debugging skill yourself. Here is a stronger nudge instead."
)

_SAFE_TURNS = {
    1: (
        "Let's slow down and compare what you expected your program to do with what it actually did.",
        "Pick the first moment where the real behaviour stopped matching your expectation and note which line was running then.",
        "Which line of your program do you think was running when things first went wrong?",
    ),
    2: (
        "Something in your program behaves differently from what you assumed.",
        "Bugs usually come from a gap between an assumption about a value and what that value really holds when a line runs.",
        "Which value on your suspicious line are you assuming something about?",
    ),
    3: (
        "We can narrow this down by checking one line closely.",
        "Choose the suspicious line, write down the value of every variable it uses on the first pass and on the last pass, and compare.",
        "On the last pass, does each of those values make the line work the way you expect?",
    ),
    4: (
        "You have used the strongest hints, so the next step is to test your own idea.",
        "Describe in words how you would change your approach, then try it and submit it as an attempt so we can check it together.",
        "What do you predict your program will do after the change you have in mind?",
    ),
}


def safe_turn(level: int) -> TutorTurn:
    """Generic, always-valid turn used when nothing else passes validation."""
    symptom, hint, question = _SAFE_TURNS[max(1, min(4, level))]
    return TutorTurn(symptom=symptom, hint=hint, question=question, micro_example=None)
