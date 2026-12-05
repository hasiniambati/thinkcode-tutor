"""Deterministic, side-effect-free analysis of Python code and error text.

Nothing here executes learner code: it only parses it with ``ast``. Findings
carry a learner-safe ``summary`` (symptom only) and an internal ``rationale``
(plain-language, never a corrected line).
"""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass(frozen=True)
class Finding:
    detector_id: str
    category: str  # syntax | runtime | logic | boundary | indexing | other
    concept: str
    family: str  # template family used by the offline fallback
    line: Optional[int]
    summary: str
    rationale: str
    confidence: float


@dataclass(frozen=True)
class ErrorInfo:
    exc_type: Optional[str]
    message: str
    line: Optional[int]


# --------------------------------------------------------------- error text
_EXC_LINE = re.compile(
    r"^\s*([A-Za-z_][\w.]*(?:Error|Exception|Interrupt))\s*(?::\s*(.*))?$", re.M
)
_LINE_REF = re.compile(r"\bline (\d+)")

_ERROR_MAP = {
    "IndexError": ("error_index", "indexing", "list positions and valid indices", "indexing"),
    "KeyError": ("error_key", "runtime", "dictionary keys and lookups", "key"),
    "NameError": ("error_name", "runtime", "variable names and scope", "name"),
    "UnboundLocalError": ("error_name", "runtime", "variable names and scope", "name"),
    "TypeError": ("error_type", "runtime", "data types and operators", "type"),
    "ZeroDivisionError": ("error_zero", "runtime", "safe division", "zero_div"),
    "AttributeError": ("error_attribute", "runtime", "objects, attributes and None", "attribute"),
    "ValueError": ("error_value", "runtime", "valid values and conversions", "generic"),
    "RecursionError": ("error_recursion", "logic", "recursion and base cases", "generic"),
    "SyntaxError": ("syntax_error", "syntax", "Python syntax rules", "syntax"),
    "IndentationError": ("syntax_error", "syntax", "Python syntax rules", "syntax"),
    "TabError": ("syntax_error", "syntax", "Python syntax rules", "syntax"),
}


def parse_error_text(text: str) -> ErrorInfo:
    """Pull the exception type, message and last referenced line from a traceback."""
    if not text or not text.strip():
        return ErrorInfo(None, "", None)
    matches = list(_EXC_LINE.finditer(text))
    exc_type: Optional[str] = None
    message = ""
    if matches:
        last = matches[-1]
        exc_type = last.group(1).split(".")[-1]
        message = (last.group(2) or "").strip()
    refs = _LINE_REF.findall(text)
    return ErrorInfo(exc_type, message, int(refs[-1]) if refs else None)


def finding_from_error(info: ErrorInfo) -> Optional[Finding]:
    if not info.exc_type:
        return None
    mapped = _ERROR_MAP.get(info.exc_type)
    where = f" at line {info.line}" if info.line else ""
    detail = f": {info.message}" if info.message and len(info.message) <= 80 else ""
    if mapped is None:
        return Finding(
            "error_other",
            "runtime",
            "reading error messages",
            "generic",
            info.line,
            f"Your program stops with a {info.exc_type}{where}{detail}.",
            f"The traceback reports {info.exc_type}; the cause needs to be traced.",
            0.4,
        )
    detector_id, category, concept, family = mapped
    return Finding(
        detector_id,
        category,
        concept,
        family,
        info.line,
        f"Your program stops with a {info.exc_type}{where}{detail}.",
        f"The traceback reports {info.exc_type}, which relates to {concept}.",
        0.6,
    )


# ---------------------------------------------------------------- detectors
def _is_name(node: ast.AST, name: Optional[str] = None) -> bool:
    return isinstance(node, ast.Name) and (name is None or node.id == name)


def _is_len_call(node: ast.AST, seq: Optional[str] = None) -> bool:
    return (
        isinstance(node, ast.Call)
        and _is_name(node.func, "len")
        and len(node.args) == 1
        and _is_name(node.args[0])
        and (seq is None or node.args[0].id == seq)  # type: ignore[attr-defined]
    )


def _range_len(node: ast.AST) -> Optional[tuple[str, int]]:
    """Match ``range(len(x))`` or ``range(len(x) + k)``; return (x, k)."""
    if not (isinstance(node, ast.Call) and _is_name(node.func, "range") and len(node.args) == 1):
        return None
    arg = node.args[0]
    extra = 0
    if (
        isinstance(arg, ast.BinOp)
        and isinstance(arg.op, ast.Add)
        and isinstance(arg.right, ast.Constant)
        and isinstance(arg.right.value, int)
        and not isinstance(arg.right.value, bool)
    ):
        extra = arg.right.value
        arg = arg.left
    if _is_len_call(arg):
        return arg.args[0].id, extra  # type: ignore[attr-defined]
    return None


def _walk_stmts(stmts: list) -> Iterator[ast.AST]:
    for stmt in stmts:
        yield from ast.walk(stmt)


def _detect_index_offset(tree: ast.AST) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.For) and isinstance(node.target, ast.Name)):
            continue
        matched = _range_len(node.iter)
        if not matched:
            continue
        seq, extra = matched
        body_nodes = list(_walk_stmts(node.body))
        if any(_is_len_call(n, seq) for n in body_nodes):
            continue  # the body already compares against the length: likely guarded
        var = node.target.id
        for sub in body_nodes:
            if not (isinstance(sub, ast.Subscript) and _is_name(sub.value, seq)):
                continue
            idx = sub.slice
            if (
                isinstance(idx, ast.BinOp)
                and isinstance(idx.op, ast.Add)
                and _is_name(idx.left, var)
                and isinstance(idx.right, ast.Constant)
                and isinstance(idx.right.value, int)
                and idx.right.value > 0
            ):
                out.append(
                    Finding(
                        "index_offset",
                        "indexing",
                        "list positions and loop limits",
                        "indexing",
                        sub.lineno,
                        f"A list lookup on line {sub.lineno} uses a position that is "
                        "shifted away from the loop counter while the loop covers every "
                        "valid position of the list.",
                        "The loop visits each valid position, but the lookup asks for a "
                        "position past the current one, so the final pass reaches beyond "
                        "the list.",
                        0.9,
                    )
                )
                break
            if extra > 0 and _is_name(idx, var):
                out.append(
                    Finding(
                        "loop_overrun",
                        "boundary",
                        "list positions and loop limits",
                        "indexing",
                        sub.lineno,
                        f"The loop header covers more passes than the list has elements, "
                        f"and the lookup on line {sub.lineno} uses the loop counter directly.",
                        "The loop runs more times than the list has positions, so the last "
                        "pass asks for a position that does not exist.",
                        0.85,
                    )
                )
                break
    return out


def _detect_while_len_le(tree: ast.AST) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.While):
            continue
        test = node.test
        if not (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.LtE)
            and _is_name(test.left)
            and _is_len_call(test.comparators[0])
        ):
            continue
        var = test.left.id  # type: ignore[attr-defined]
        seq = test.comparators[0].args[0].id  # type: ignore[attr-defined]
        for sub in _walk_stmts(node.body):
            if (
                isinstance(sub, ast.Subscript)
                and _is_name(sub.value, seq)
                and _is_name(sub.slice, var)
            ):
                out.append(
                    Finding(
                        "while_len_le",
                        "boundary",
                        "list positions and loop limits",
                        "indexing",
                        sub.lineno,
                        f"The while condition near line {node.lineno} lets the counter "
                        f"reach a value that the lookup on line {sub.lineno} cannot use.",
                        "The loop condition permits one more pass than the list has "
                        "positions, so the final lookup goes past the end.",
                        0.9,
                    )
                )
                break
    return out


_MUTATORS = {"remove", "append", "insert", "pop", "extend", "clear"}


def _detect_mutation_while_iterating(tree: ast.AST) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.For) and _is_name(node.iter)):
            continue
        seq = node.iter.id  # type: ignore[attr-defined]
        nodes = list(_walk_stmts(node.body))
        if any(isinstance(n, ast.Break) for n in nodes):
            continue
        for n in nodes:
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in _MUTATORS
                and _is_name(n.func.value, seq)
            ):
                out.append(
                    Finding(
                        "mutate_while_iterating",
                        "logic",
                        "changing a list while looping over it",
                        "mutation",
                        n.lineno,
                        f"The loop starting on line {node.lineno} changes the same list "
                        "it is walking through, and some items end up skipped or repeated.",
                        "The list is modified during iteration, so positions shift under "
                        "the loop and some elements are never visited.",
                        0.85,
                    )
                )
                break
    return out


def _detect_mutable_default(tree: ast.AST) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        positional = node.args.posonlyargs + node.args.args
        pairs = list(zip(positional[len(positional) - len(node.args.defaults) :], node.args.defaults))
        pairs += [(a, d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None]
        for arg, default in pairs:
            is_container = isinstance(default, (ast.List, ast.Dict, ast.Set)) or (
                isinstance(default, ast.Call)
                and isinstance(default.func, ast.Name)
                and default.func.id in {"list", "dict", "set"}
                and not default.args
            )
            if not is_container:
                continue
            mutated = False
            for n in _walk_stmts(node.body):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and _is_name(n.func.value, arg.arg)
                    and n.func.attr in _MUTATORS | {"update", "add", "setdefault"}
                ):
                    mutated = True
                elif isinstance(n, (ast.Assign, ast.AugAssign)):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    if any(isinstance(t, ast.Subscript) and _is_name(t.value, arg.arg) for t in targets):
                        mutated = True
                    if isinstance(n, ast.AugAssign) and _is_name(n.target, arg.arg):
                        mutated = True
            if mutated:
                out.append(
                    Finding(
                        "mutable_default",
                        "logic",
                        "default argument values are created once",
                        "default_arg",
                        node.lineno,
                        f"The function defined on line {node.lineno} gives different "
                        "results on repeated calls even when called the same way.",
                        "A container used as a default value is shared across calls and "
                        "the function modifies it.",
                        0.9,
                    )
                )
    return out


def _detect_identity_compare(tree: ast.AST) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        for op, left, right in zip(node.ops, sides, sides[1:]):
            if not isinstance(op, (ast.Is, ast.IsNot)):
                continue
            for side in (left, right):
                if (
                    isinstance(side, ast.Constant)
                    and isinstance(side.value, (int, float, str, bytes))
                    and not isinstance(side.value, bool)
                ):
                    out.append(
                        Finding(
                            "identity_compare",
                            "logic",
                            "equality versus identity",
                            "identity",
                            node.lineno,
                            f"The condition on line {node.lineno} gives a result that "
                            "does not match what the two values look like.",
                            "A literal is compared using the identity operator instead of "
                            "the equality operator.",
                            0.85,
                        )
                    )
                    return out
    return out


def _detect_infinite_while(tree: ast.AST) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.While):
            continue
        test_nodes = list(ast.walk(node.test))
        if any(isinstance(n, (ast.Call, ast.Attribute, ast.Subscript, ast.Await)) for n in test_nodes):
            continue
        if isinstance(node.test, ast.Constant):
            continue
        names = {n.id for n in test_nodes if isinstance(n, ast.Name)}
        if not names:
            continue
        body_nodes = list(_walk_stmts(node.body))
        if any(isinstance(n, (ast.Break, ast.Return, ast.Raise, ast.Yield, ast.YieldFrom)) for n in body_nodes):
            continue
        assigned: set[str] = set()
        for n in body_nodes:
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                assigned.add(n.id)
        if names & assigned:
            continue
        out.append(
            Finding(
                "infinite_while",
                "logic",
                "loop conditions must eventually become false",
                "loop",
                node.lineno,
                f"The while loop starting on line {node.lineno} never seems to finish.",
                "No variable used in the loop condition is updated inside the loop body.",
                0.8,
            )
        )
    return out


_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _walk_scope(nodes: list) -> Iterator[ast.AST]:
    """Yield nodes of one scope without descending into nested function/class bodies."""
    stack = list(nodes)
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, _SCOPE_NODES):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                stack.extend(n.args.defaults)
                stack.extend(d for d in n.args.kw_defaults if d is not None)
            if isinstance(n, ast.ClassDef):
                stack.extend(n.bases)
            if not isinstance(n, ast.Lambda):
                stack.extend(n.decorator_list)
            continue
        stack.extend(ast.iter_child_nodes(n))


def _arg_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _scope_bindings(scope_nodes: list[ast.AST]) -> set[str]:
    bound: set[str] = set()
    for n in scope_nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for alias in n.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            bound.update(n.names)
        elif type(n).__name__ in {"MatchAs", "MatchStar"} and getattr(n, "name", None):
            bound.add(n.name)  # type: ignore[attr-defined]
        elif type(n).__name__ == "MatchMapping" and getattr(n, "rest", None):
            bound.add(n.rest)  # type: ignore[attr-defined]
    return bound


def _undefined_in_scope(
    body: list, inherited: set[str], local_args: set[str], universal: set[str]
) -> list[tuple[str, int]]:
    nodes = list(_walk_scope(body))
    bound = inherited | _scope_bindings(nodes) | local_args | universal
    found = [
        (n.id, n.lineno)
        for n in nodes
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound
    ]
    for n in nodes:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found += _undefined_in_scope(n.body, bound, _arg_names(n.args), universal)
        elif isinstance(n, ast.Lambda):
            found += _undefined_in_scope([n.body], bound, _arg_names(n.args), universal)
        elif isinstance(n, ast.ClassDef):
            found += _undefined_in_scope(n.body, bound, set(), universal)
    return found


def _detect_undefined_name(tree: ast.Module) -> list[Finding]:
    universal = set(dir(builtins)) | {"__file__"}
    universal |= {
        name
        for n in ast.walk(tree)
        if isinstance(n, (ast.Global, ast.Nonlocal))
        for name in n.names
    }
    undefined = _undefined_in_scope(tree.body, set(), set(), universal)
    if not undefined:
        return []
    name, line = min(undefined, key=lambda item: item[1])
    return [
        Finding(
            "name_undefined",
            "runtime",
            "variable names and scope",
            "name",
            line,
            f"Line {line} uses a name that Python cannot find at that point in the program.",
            f"The name '{name}' is read where no assignment, definition or parameter makes it visible.",
            0.8,
        )
    ]


_DETECTORS = (
    _detect_index_offset,
    _detect_while_len_le,
    _detect_mutation_while_iterating,
    _detect_mutable_default,
    _detect_identity_compare,
    _detect_infinite_while,
    _detect_undefined_name,
)


def analyze(code: str, error_text: str = "") -> list[Finding]:
    """Return findings sorted best-first. Never raises on bad input."""
    findings: list[Finding] = []
    error_finding = finding_from_error(parse_error_text(error_text))
    tree: Optional[ast.Module] = None
    if code.strip():
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            line = exc.lineno
            findings.append(
                Finding(
                    "syntax_error",
                    "syntax",
                    "Python syntax rules",
                    "syntax",
                    line,
                    f"Python cannot read your program: it stops parsing near line {line}, "
                    "so nothing runs at all."
                    if line
                    else "Python cannot read your program, so nothing runs at all.",
                    f"The parser reported a syntax problem ({exc.msg}).",
                    0.95,
                )
            )
        except (ValueError, RecursionError, MemoryError):
            tree = None
    if tree is not None:
        for detector in _DETECTORS:
            try:
                findings.extend(detector(tree))
            except Exception:  # a detector bug must never break tutoring
                continue
    if error_finding is not None:
        agree = [f for f in findings if f.family == error_finding.family]
        if agree:
            boosted = agree[0]
            findings = [
                Finding(
                    boosted.detector_id,
                    boosted.category,
                    boosted.concept,
                    boosted.family,
                    boosted.line,
                    boosted.summary,
                    boosted.rationale,
                    round(min(0.98, boosted.confidence + 0.05), 2),
                )
                if f is boosted
                else f
                for f in findings
            ]
        else:
            findings.append(error_finding)
    findings.sort(key=lambda f: (-f.confidence, f.line or 0))
    return findings


# --------------------------------------------------------- trace scaffolding
def scaffold_trace_table(code: str, line: Optional[int], rows: int = 3) -> str:
    """Markdown trace table with the learner's own variables and *blank* cells."""
    columns: list[str] = []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        tree = None
    if tree is not None and line:
        best: Optional[ast.AST] = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While)):
                end = getattr(node, "end_lineno", node.lineno)
                if node.lineno <= line <= end:
                    if best is None or (end - node.lineno) < (
                        getattr(best, "end_lineno", best.lineno) - best.lineno  # type: ignore[attr-defined]
                    ):
                        best = node
        if isinstance(best, ast.For):
            columns = [n.id for n in ast.walk(best.target) if isinstance(n, ast.Name)]
        elif isinstance(best, ast.While):
            for n in ast.walk(best.test):
                if isinstance(n, ast.Name) and n.id not in columns:
                    columns.append(n.id)
    columns = columns[:3]
    target = f"result of the expression on line {line}" if line else "what happens on this step"
    if columns:
        header = ["pass #", *columns, target, "does it work?"]
    else:
        header = ["step", "variable values", target]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for i in range(1, rows + 1):
        cells = [str(i)] + [" "] * (len(header) - 1)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
