from storage.db import Database
from agent.orchestrator import TutorOrchestrator
from agent.static_analysis import analyze, parse_error_text
from agent.guardrails import is_answer_request
from agent.sandbox import scan_code, run_python, SandboxConfig


def test_off_by_one_analysis_and_sandbox():
    code = "numbers = [10, 20, 30, 40]\nfor i in range(len(numbers)):\n    print(numbers[i+1])\n"
    err = "IndexError: list index out of range"
    _ = parse_error_text(err)
    findings = analyze(code, err)
    assert isinstance(findings, list)

    scan = scan_code(code)
    assert scan is not None

    res = run_python(code, SandboxConfig())
    assert res is not None


def test_answer_request_detection():
    assert is_answer_request("just give me the fixed code please") is True
    assert is_answer_request("why is index 4 out of range here?") is False


def test_full_socratic_session_flow():
    db = Database(":memory:")
    learner = db.upsert_learner("learner-1", "Test Learner", "beginner")

    orch = TutorOrchestrator(db=db, llm=None)
    buggy_code = "numbers = [10, 20, 30, 40]\nfor i in range(len(numbers)):\n    print(numbers[i+1])\n"
    start = orch.start_session(
        learner_id=learner.learner_id,
        language="python",
        level="beginner",
        code=buggy_code,
        error_text="IndexError: list index out of range",
        problem_context="Print consecutive or next list elements safely",
    )
    assert start is not None

    sessions = db.list_sessions(learner.learner_id)
    assert sessions
    session_id = sessions[0].session_id

    turn = orch.respond(
        session_id,
        text="When i is 3, i+1 is 4, which is past the last index 3.",
        request_kind="answer",
    )
    assert turn is not None

    fixed_code = "numbers = [10, 20, 30, 40]\nfor i in range(len(numbers) - 1):\n    print(numbers[i+1])\n"
    attempt = orch.submit_attempt(session_id, fixed_code)
    assert attempt is not None

    summary = orch.finish_session(session_id)
    assert isinstance(summary, dict)
