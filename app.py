from dotenv import load_dotenv
import streamlit as st

from storage.db import Database
from agent.orchestrator import TutorOrchestrator
import agent.llm as llm_mod

load_dotenv()

st.set_page_config(
    page_title="ThinkCode — Socratic Debugging Tutor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "preset_choice" not in st.session_state:
    st.session_state.preset_choice = "Off-by-One Loop (IndexError)"

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.75rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .hero-banner {
        box-sizing: border-box;
        width: 100%;
        background: linear-gradient(125deg, #312e81 0%, #4f46e5 55%, #7c3aed 100%);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-top: 0.35rem;
        margin-bottom: 1.15rem;
        color: #ffffff;
        overflow: visible;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.25;
        color: #ffffff;
        margin: 0 0 0.45rem 0;
    }
    .hero-sub {
        color: #e0e7ff;
        font-size: 0.98rem;
        line-height: 1.5;
        margin: 0 0 1rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .pill {
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.16);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.32);
    }
    .pill-ok {
        background: #10b981;
        color: #ffffff;
        border: 1px solid #34d399;
    }
    .pill-warn {
        background: #f59e0b;
        color: #ffffff;
        border: 1px solid #fbbf24;
    }
    .step-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.15rem;
    }
    .step-card {
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-top: 4px solid #6366f1;
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
    }
    .step-num {
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        color: #6366f1;
    }
    .step-title {
        font-size: 0.88rem;
        font-weight: 700;
        margin-top: 0.15rem;
    }
    .diag-callout {
        border-left: 5px solid #4f46e5;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.9rem;
        background: rgba(79, 70, 229, 0.10);
    }
    .followup-callout {
        border-left: 5px solid #10b981;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin-top: 0.65rem;
        background: rgba(16, 185, 129, 0.12);
    }
    @media (max-width: 768px) {
        .step-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_BUGS = {
    "Off-by-One Loop (IndexError)": {
        "language": "python",
        "code": (
            "numbers = [10, 20, 30, 40]\n"
            "for i in range(len(numbers)):\n"
            "    print(numbers[i+1])\n"
        ),
        "error": "IndexError: list index out of range",
        "context": "Print consecutive next elements safely without crashing on the last item",
        "expected": "20\n30\n40",
    },
    "Unquoted Text (SyntaxError)": {
        "language": "python",
        "code": "print(Welcome to ThinkCode)\n",
        "error": "SyntaxError: invalid syntax. Perhaps you forgot a comma?",
        "context": "Display a welcome greeting on screen",
        "expected": "Welcome to ThinkCode",
    },
    "Missing Dictionary Key (KeyError)": {
        "language": "python",
        "code": (
            "scores = {'alice': 92, 'bob': 85}\n"
            "for name in ['alice', 'charlie', 'bob']:\n"
            "    print(name, scores[name])\n"
        ),
        "error": "KeyError: 'charlie'",
        "context": "Print each student's score safely even if they are not in the dictionary",
        "expected": "",
    },
}


def build_llm():
    for factory_name in ("from_env", "create_default", "build_default_llm"):
        fn = getattr(llm_mod.StructuredLLM, factory_name, None) or getattr(llm_mod, factory_name, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    backend_cls = getattr(llm_mod, "GeminiBackend", None)
    if callable(backend_cls):
        try:
            return llm_mod.StructuredLLM(backend_cls())
        except Exception:
            pass
    return None


@st.cache_resource
def get_services():
    db = Database("thinkcode.db")
    llm = build_llm()
    orch = TutorOrchestrator(db=db, llm=llm)
    return db, orch

import os
if not os.path.exists("thinkcode.db") or os.path.getsize("thinkcode.db") == 0:
    st.cache_resource.clear()


db, orch = get_services()

raw_ready = getattr(orch, "llm_ready", None)
llm_ok = (
    raw_ready()
    if callable(raw_ready)
    else (bool(raw_ready) if raw_ready is not None else bool(orch.llm and getattr(orch.llm, "available", False)))
)

# Sidebar
with st.sidebar:
    st.markdown("### Learner Profile")
    learner_id = st.text_input("Learner ID", value="hasini")
    display_name = st.text_input("Display Name", value="Hasini")
    level = st.selectbox("Experience Level", ["beginner", "intermediate", "advanced"], index=0)

    clean_id = learner_id.strip() or "guest"
    clean_name = display_name.strip() or clean_id
    db.upsert_learner(clean_id, clean_name, level)

    if st.button("Save Profile", use_container_width=True):
        st.toast(f"Saved profile for {clean_name}")

    st.divider()
    st.markdown("### Engine Status")
    if llm_ok:
        st.success("Gemini Live Active")
    else:
        st.info("Offline Heuristic Mode")
    if orch.llm and getattr(orch.llm, "init_error", None):
        st.caption(f"Fallback note: {orch.llm.init_error}")

    stats = db.learner_stats(clean_id) or {}
    st.divider()
    st.markdown("### Progress Overview")
    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Sessions", stats.get("sessions_total", 0))
    m_col2.metric("Resolved", stats.get("resolved_sessions", 0))
    avg_hint = stats.get("avg_peak_hint_level")
    st.caption(f"Avg Peak Hint: {round(avg_hint, 1) if avg_hint is not None else '—'} / 4")

# Hero & 4-Step Flow
engine_pill = (
    '<span class="pill pill-ok">Gemini Live</span>'
    if llm_ok
    else '<span class="pill pill-warn">Offline Fallback</span>'
)
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">ThinkCode — Socratic Debugging Tutor</div>
        <p class="hero-sub">Guided root-cause reasoning, 4-level progressive hints, and isolated sandbox verification—without spoiling the answer.</p>
        <div class="pill-row">
            {engine_pill}
            <span class="pill">Strict No-Answer Guardrails</span>
            <span class="pill">Sandbox Code Verification</span>
        </div>
    </div>
    <div class="step-grid">
        <div class="step-card"><div class="step-num">Step 01</div><div class="step-title">Static Root Diagnosis</div></div>
        <div class="step-card"><div class="step-num">Step 02</div><div class="step-title">4-Level Socratic Hints</div></div>
        <div class="step-card"><div class="step-num">Step 03</div><div class="step-title">Sandboxed Fix Check</div></div>
        <div class="step-card"><div class="step-num">Step 04</div><div class="step-title">Summary & Follow-Up</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Setup Panel
with st.expander("Start a New Debugging Session", expanded=st.session_state.session_id is None):
    preset_col, _ = st.columns([1.3, 2.2])
    with preset_col:
        chosen_preset = st.selectbox(
            "Load a Quick Example (or edit below)",
            list(SAMPLE_BUGS.keys()),
            index=list(SAMPLE_BUGS.keys()).index(st.session_state.preset_choice),
        )
        st.session_state.preset_choice = chosen_preset

    preset = SAMPLE_BUGS[chosen_preset]
    left_in, right_in = st.columns([1.65, 1], gap="large")
    with left_in:
        code_input = st.text_area("Buggy Code", value=preset["code"], height=185)
    with right_in:
        langs = ["python", "java", "c", "cpp", "javascript"]
        language = st.selectbox("Language", langs, index=langs.index(preset["language"]))
        error_text = st.text_area("Error Message / Traceback", value=preset["error"], height=72)
        problem_context = st.text_input("Goal / Context (optional)", value=preset["context"])
        expected_output = st.text_input("Expected Output (optional)", value=preset["expected"])

    if st.button("Start Socratic Session", type="primary"):
        if not code_input.strip():
            st.warning("Paste a code snippet before starting.")
        else:
            res = orch.start_session(
                learner_id=clean_id,
                language=language,
                level=level,
                code=code_input,
                error_text=error_text,
                problem_context=problem_context,
                expected_output=expected_output,
            )
            st.session_state.session_id = res.session.session_id
            st.session_state.summary = None
            st.rerun()

# Active Workspace
sid = st.session_state.session_id
if sid:
    session = db.get_session(sid)
    turns = db.list_turns(sid)
    attempts = db.list_attempts(sid)
    diagnosis = db.get_diagnosis(sid)

    st.divider()
    top_l, top_m, top_r = st.columns([2.7, 1, 0.9])
    with top_l:
        st.subheader(f"Active Session · #{sid[:8]}")
    with top_m:
        st.metric("Hint Level", f"{session.hint_level} / 4")
    with top_r:
        st.write("")
        if st.button("New Session", use_container_width=True):
            st.session_state.session_id = None
            st.session_state.summary = None
            st.rerun()

    if diagnosis:
        st.markdown(
            f"""
            <div class="diag-callout">
                <strong>Diagnosis:</strong> <code>{diagnosis.issue_category}</code> &nbsp;·&nbsp;
                <strong>Concept:</strong> <code>{diagnosis.concept}</code> &nbsp;·&nbsp;
                <strong>Location:</strong> {diagnosis.suspected_location} ({diagnosis.confidence:.0%} confidence)
            </div>
            """,
            unsafe_allow_html=True,
        )

    chat_col, code_col = st.columns([1.15, 1], gap="large")

    with chat_col:
        st.markdown("#### Socratic Dialogue")
        chat_container = st.container(border=True, height=340)
        with chat_container:
            for t in turns:
                if t.role == "learner":
                    msg = t.question_or_response or t.learner_answer
                    if msg:
                        with st.chat_message("user"):
                            st.write(msg)
                            st.caption(f"Level {t.hint_level} · learner")
                else:
                    if t.question_or_response:
                        with st.chat_message("assistant"):
                            st.markdown(t.question_or_response)
                            src_label = "Gemini LLM" if t.source == "llm" else "Heuristic Fallback"
                            st.caption(f"Level {t.hint_level} · {src_label}")

        reply_text = st.text_area(
            "Your explanation or question",
            placeholder="Share your hypothesis or ask for a nudge...",
            key="reply_box",
            height=82,
        )
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Send Reasoning", type="primary", use_container_width=True):
                if reply_text.strip():
                    orch.respond(sid, text=reply_text.strip(), request_kind="answer")
                    st.rerun()
                else:
                    st.warning("Enter your reasoning first.")
        with b2:
            if st.button("Stronger Hint", use_container_width=True):
                orch.respond(sid, text=reply_text.strip() or "Give me a stronger hint.", request_kind="hint")
                st.rerun()
        with b3:
            if st.button("I'm Stuck", use_container_width=True):
                orch.respond(sid, text=reply_text.strip() or "I am stuck on what to check next.", request_kind="stuck")
                st.rerun()

    with code_col:
        st.markdown("#### Sandbox Fix & Verification")
        latest_code = attempts[-1].code_snapshot if attempts else session.code_snapshot
        revised_code = st.text_area("Revised Code", value=latest_code, height=215, key="revised_code_box")
        stdin_text = st.text_input("Program Input (stdin, optional)", value="")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Run & Verify", type="primary", use_container_width=True):
                try:
                    orch.submit_attempt(sid, revised_code, stdin_text=stdin_text)
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))
        with c2:
            if st.button("Finish Session", use_container_width=True):
                st.session_state.summary = orch.finish_session(sid)
                st.rerun()

        if attempts:
            last = attempts[-1]
            with st.container(border=True):
                badge = "RESOLVED" if last.resolved else last.test_result.upper()
                st.markdown(f"**Attempt #{last.attempt_no}** · `{last.execution_status}` · **{badge}**")
                if last.resolved:
                    st.success("Verified in sandbox — issue resolved!")
                if last.stdout:
                    st.code(last.stdout, language="text")
                if last.stderr:
                    st.error(last.stderr)

    if st.session_state.summary:
        summary = st.session_state.summary
        st.divider()
        st.subheader("Session Summary & Follow-Up Practice")

        s1, s2, s3 = st.columns(3)
        s1.metric("Outcome", summary.get("progress_label", "Completed"))
        s2.metric("Concept", summary.get("concept", "—"))
        s3.metric("Peak Hint", f"{summary.get('max_hint_level', 1)} / 4")

        for ev in summary.get("evidence", []):
            st.markdown(f"- {ev}")
        for cav in summary.get("caveats", []):
            st.caption(f"Note: {cav}")

        fu = summary.get("follow_up")
        if fu:
            st.markdown(
                f"""
                <div class="followup-callout">
                    <strong>Follow-Up Drill: {fu.get('title', 'Practice Problem')}</strong><br/>
                    <span>{fu.get('prompt', '')}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if fu.get("starter_code"):
                st.code(fu["starter_code"], language=session.language)

import sqlite3
import pandas as pd

def load_db_tables(db_path: str = "thinkcode.db") -> dict[str, pd.DataFrame]:
    conn = sqlite3.connect(db_path)
    try:
        table_names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        return {name: pd.read_sql_query(f"SELECT * FROM {name}", conn) for name in table_names}
    finally:
        conn.close()

with st.expander("Database Inspector (SQLite Tables)", expanded=False):
    try:
        tables = load_db_tables("thinkcode.db")
        if not tables:
            st.info("No tables found yet. Start a session to populate thinkcode.db.")
        else:
            chosen_table = st.selectbox("Select Table", list(tables.keys()))
            df = tables[chosen_table]
            st.caption(f"Rows in {chosen_table}: {len(df)}")
            st.dataframe(df, use_container_width=True)
    except Exception as exc:
        st.warning(f"Database not initialized yet: {exc}")

import sqlite3

def load_db_tables(db_path: str = "thinkcode.db") -> dict[str, list[dict]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        table_names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        result: dict[str, list[dict]] = {}
        for name in table_names:
            rows = conn.execute(f"SELECT * FROM {name}").fetchall()
            result[name] = [dict(row) for row in rows]
        return result
    finally:
        conn.close()
