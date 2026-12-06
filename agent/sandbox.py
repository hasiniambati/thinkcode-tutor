"""Isolated execution of learner code with time, memory and output limits.

Untrusted code is NEVER executed inside the Streamlit process. Two backends:

* ``subprocess`` (default): a separate, isolated Python process (``-I``) in a
  throw-away directory with a scrubbed environment, a static AST allow-list
  gate, wall-clock and memory limits (``psutil`` watchdog; plus ``resource``
  rlimits on POSIX), an output cap and a network-denying runner. Works on
  Windows. This is a *best-effort* guard, not a security boundary.
* ``docker``: the same runner inside a container with ``--network none``,
  memory/CPU/pids limits, a read-only root filesystem and all capabilities
  dropped. Use this whenever the app is exposed to people you do not trust.

``off`` disables execution entirely; the tutor then asks for observed output.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:  # psutil provides the cross-platform memory watchdog
    import psutil
except ImportError:  # pragma: no cover - psutil is in requirements.txt
    psutil = None  # type: ignore[assignment]

RAN_STATUSES = {"ok", "error", "timeout", "memory_limit", "output_limit"}

ALLOWED_IMPORTS = {
    "math", "random", "statistics", "itertools", "functools", "collections", "string",
    "re", "json", "datetime", "decimal", "fractions", "typing", "dataclasses", "heapq",
    "bisect", "copy", "operator", "textwrap", "enum", "abc", "array",
}
BLOCKED_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "breakpoint", "exit", "quit", "help", "memoryview",
}
BLOCKED_NAMES = {
    "__builtins__", "__import__", "__loader__", "__spec__", "__file__", "__build_class__",
}
ALLOWED_DUNDER_ATTRS = {"__init__", "__name__", "__doc__", "__len__", "__str__", "__repr__"}
MAX_SOURCE_CHARS = 20000

_RUNNER = r'''
import os, runpy, sys, traceback

path, memory_mb, timeout_s = sys.argv[1], int(sys.argv[2]), int(float(sys.argv[3]))
try:
    import resource
    limit = max(memory_mb, 256) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CPU, (timeout_s + 1, timeout_s + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass

try:
    import socket
    def _deny(*args, **kwargs):
        raise PermissionError("network access is disabled in the ThinkCode sandbox")
    socket.socket = _deny
    socket.create_connection = _deny
    socket.getaddrinfo = _deny
except Exception:
    pass

class _Cap:
    def __init__(self, stream, limit):
        self._s, self._n, self._limit = stream, 0, limit
    def write(self, text):
        self._n += len(text)
        if self._n > self._limit:
            self._s.write("\n[output limit reached]\n")
            self._s.flush()
            os._exit(3)
        return self._s.write(text)
    def flush(self):
        self._s.flush()
    def __getattr__(self, name):
        return getattr(self._s, name)

sys.stdout = _Cap(sys.stdout, 65536)
sys.stderr = _Cap(sys.stderr, 65536)

try:
    runpy.run_path(path, run_name="__main__")
except SystemExit as exc:
    code = exc.code
    sys.exit(code if isinstance(code, int) else (0 if code is None else 1))
except BaseException as exc:
    tb = exc.__traceback__
    while tb is not None and os.path.basename(tb.tb_frame.f_code.co_filename) != os.path.basename(path):
        tb = tb.tb_next
    traceback.print_exception(type(exc), exc, tb, file=sys.stderr)
    sys.exit(1)
'''


@dataclass
class SandboxConfig:
    backend: str = "subprocess"  # subprocess | docker | off
    timeout_s: float = 5.0
    memory_mb: int = 128
    max_output_bytes: int = 8192
    docker_image: str = "python:3.12-slim"

    @classmethod
    def from_env(cls) -> "SandboxConfig":
        backend = os.environ.get("SANDBOX_BACKEND", "subprocess").strip().lower()
        if backend not in {"subprocess", "docker", "off"}:
            backend = "subprocess"

        def _num(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, default))
            except ValueError:
                return default

        return cls(
            backend=backend,
            timeout_s=max(1.0, min(30.0, _num("SANDBOX_TIMEOUT_S", 5.0))),
            memory_mb=int(max(32, min(1024, _num("SANDBOX_MEMORY_MB", 128)))),
            max_output_bytes=int(max(1024, min(65536, _num("SANDBOX_MAX_OUTPUT_BYTES", 8192)))),
            docker_image=os.environ.get("SANDBOX_DOCKER_IMAGE", "python:3.12-slim"),
        )


@dataclass
class ExecutionResult:
    status: str  # ok|error|timeout|memory_limit|output_limit|syntax_error|blocked|skipped|unavailable|unsupported
    stdout: str = ""
    stderr: str = ""
    exit_code: Optional[int] = None
    duration_ms: int = 0
    error_type: Optional[str] = None
    error_line: Optional[int] = None
    blocked_reasons: list = field(default_factory=list)
    note: str = ""

    @property
    def ran(self) -> bool:
        return self.status in RAN_STATUSES


# ------------------------------------------------------------------ safety
def scan_code(code: str) -> list:
    """Static allow-list gate. Returns reasons the code must not be executed."""
    reasons: list = []
    if len(code) > MAX_SOURCE_CHARS:
        return [f"source is longer than {MAX_SOURCE_CHARS} characters"]
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []  # syntax problems are reported separately and nothing is executed
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    reasons.append(f"import of '{root}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORTS:
                reasons.append(f"import from '{node.module or '.'}' is not allowed")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else None
            if name in BLOCKED_CALLS:
                reasons.append(f"call to '{name}' is not allowed")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDER_ATTRS:
                reasons.append(f"access to '{attr}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            reasons.append(f"use of '{node.id}' is not allowed")
    seen: set = set()
    unique = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique


# --------------------------------------------------------------- execution
def _truncate(data: bytes, limit: int) -> str:
    text = data.decode("utf-8", errors="replace")
    if len(data) > limit:
        text = text[:limit] + "\n[output truncated]"
    return text.replace("\r\n", "\n")


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if psutil is not None:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
            parent.kill()
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _tree_rss_mb(pid: int) -> float:
    if psutil is None:
        return 0.0
    try:
        parent = psutil.Process(pid)
        procs = [parent, *parent.children(recursive=True)]
        return sum(p.memory_info().rss for p in procs if p.is_running()) / (1024 * 1024)
    except Exception:
        return 0.0


def _error_details(stderr: str) -> tuple:
    exc_type: Optional[str] = None
    last_lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
    if last_lines:
        m = re.match(r"^([A-Za-z_][\w.]*)(?::|$)", last_lines[-1])
        if m:
            exc_type = m.group(1).split(".")[-1]
    refs = re.findall(r'File ".*?user_code\.py", line (\d+)', stderr)
    return exc_type, int(refs[-1]) if refs else None


def _run_process(
    cmd: list,
    cwd: str,
    stdin_text: str,
    config: SandboxConfig,
    *,
    watch_memory: bool,
    scrub_env: bool = True,
    on_kill=None,
) -> ExecutionResult:
    env: Optional[dict] = None
    if scrub_env:
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        if os.name == "nt":
            for key in ("SYSTEMROOT", "SYSTEMDRIVE"):
                if key in os.environ:
                    env[key] = os.environ[key]
        else:
            env["PATH"] = "/usr/bin:/bin"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
    except FileNotFoundError:
        return ExecutionResult("unavailable", note=f"Could not start '{cmd[0]}'.")
    except OSError as exc:
        return ExecutionResult("unavailable", note=f"Could not start the sandbox: {exc}")

    data_in: Optional[bytes] = (stdin_text or "").encode("utf-8")
    status = "running"
    out = err = b""
    while True:
        try:
            out, err = proc.communicate(input=data_in, timeout=0.05)
            break
        except subprocess.TimeoutExpired:
            data_in = None  # input may only be supplied on the first call
            elapsed = time.monotonic() - started
            if elapsed > config.timeout_s:
                status = "timeout"
            elif watch_memory and _tree_rss_mb(proc.pid) > config.memory_mb:
                status = "memory_limit"
            if status != "running":
                _kill_tree(proc)
                if on_kill:
                    on_kill()
                try:
                    out, err = proc.communicate(timeout=3)
                except Exception:
                    out, err = b"", b""
                break
    duration = int((time.monotonic() - started) * 1000)
    stdout = _truncate(out or b"", config.max_output_bytes)
    stderr = _truncate(err or b"", config.max_output_bytes)
    code = proc.returncode
    if status == "running":
        if code == 0:
            status = "ok"
        elif code == 3:
            status = "output_limit"
        elif code == 137:
            status = "memory_limit"
        else:
            status = "error"
    exc_type, line = _error_details(stderr) if status == "error" else (None, None)
    note = {
        "timeout": f"Stopped after {config.timeout_s:g} seconds (possible infinite loop).",
        "memory_limit": f"Stopped after using more than {config.memory_mb} MB of memory.",
        "output_limit": "Stopped because the program printed too much output.",
    }.get(status, "")
    return ExecutionResult(
        status, stdout, stderr, code, duration, exc_type, line, note=note
    )


def run_python(code: str, config: SandboxConfig, stdin_text: str = "") -> ExecutionResult:
    """Run learner code in the configured sandbox. Never raises."""
    if config.backend == "off":
        return ExecutionResult("skipped", note="Code execution is disabled (SANDBOX_BACKEND=off).")
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return ExecutionResult(
            "syntax_error",
            stderr=f"SyntaxError: {exc.msg} (line {exc.lineno})",
            error_type="SyntaxError",
            error_line=exc.lineno,
            note="The code was not executed because Python cannot parse it.",
        )
    except ValueError as exc:
        return ExecutionResult("syntax_error", stderr=f"ValueError: {exc}", note="Not executed.")
    reasons = scan_code(code)
    if reasons:
        return ExecutionResult(
            "blocked",
            blocked_reasons=reasons,
            note="Not executed: " + "; ".join(reasons) + ".",
        )

    workdir = tempfile.mkdtemp(prefix="thinkcode_")
    try:
        Path(workdir, "user_code.py").write_text(code, encoding="utf-8")
        Path(workdir, "runner.py").write_text(_RUNNER, encoding="utf-8")
        if config.backend == "docker":
            return _run_docker(workdir, config, stdin_text)
        cmd = [
            sys.executable, "-I", "runner.py", "user_code.py",
            str(config.memory_mb), str(config.timeout_s),
        ]
        return _run_process(cmd, workdir, stdin_text, config, watch_memory=True)
    except Exception as exc:  # never let the sandbox take the app down
        return ExecutionResult("unavailable", note=f"Sandbox failure: {type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _run_docker(workdir: str, config: SandboxConfig, stdin_text: str) -> ExecutionResult:
    if shutil.which("docker") is None:
        return ExecutionResult(
            "unavailable", note="Docker was not found; set SANDBOX_BACKEND=subprocess or install Docker."
        )
    name = f"thinkcode-{uuid.uuid4().hex[:12]}"
    mem = f"{config.memory_mb}m"
    cmd = [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--memory", mem, "--memory-swap", mem,
        "--cpus", "0.5", "--pids-limit", "64",
        "--read-only", "--tmpfs", "/tmp:size=16m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "-v", f"{workdir}:/sandbox:ro", "-w", "/sandbox",
        config.docker_image,
        "python", "-I", "runner.py", "user_code.py",
        str(config.memory_mb), str(config.timeout_s),
    ]

    def _kill_container() -> None:
        subprocess.run(
            ["docker", "kill", name], capture_output=True, timeout=10, check=False
        )

    result = _run_process(
        cmd, workdir, stdin_text, config, watch_memory=False, scrub_env=False, on_kill=_kill_container
    )
    if result.status == "error" and "Unable to find image" in result.stderr:
        result.status = "unavailable"
        result.note = f"Docker image '{config.docker_image}' is not available locally."
    return result


# ------------------------------------------------------- output comparison
def normalize_output(text: str) -> str:
    lines = [ln.rstrip() for ln in (text or "").replace("\r\n", "\n").strip().split("\n")]
    return "\n".join(lines).strip()


def outputs_match(expected: str, actual: str) -> bool:
    return normalize_output(expected) == normalize_output(actual)

def normalize_output_lines(text: str) -> list[str]:
    """Normalize line endings, trim trailing spaces per line, and drop blank lines."""
    if not text:
        return []
    return [line.strip() for line in text.replace("\r\n", "\n").splitlines() if line.strip()]


def outputs_match(actual_stdout: str, expected_output: str | None) -> bool:
    """Compare actual stdout against expected_output flexibly across lines and spaces."""
    if not expected_output or not expected_output.strip():
        return True

    actual_clean = actual_stdout.replace("\r\n", "\n").strip()
    expected_clean = expected_output.replace("\r\n", "\n").strip()

    # 1. Exact trimmed match
    if actual_clean == expected_clean:
        return True

    actual_lines = normalize_output_lines(actual_clean)
    expected_lines = normalize_output_lines(expected_clean)

    # 2. Line-by-line match ignoring trailing/leading spaces on each line
    if actual_lines == expected_lines:
        return True

    # 3. Token-level match (handles single-line "10 20 30 40" vs multi-line "10\n20\n30\n40")
    actual_tokens = actual_clean.split()
    expected_tokens = expected_clean.split()
    if actual_tokens and actual_tokens == expected_tokens:
        return True

    return False