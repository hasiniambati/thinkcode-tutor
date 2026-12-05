# ThinkCode — Socratic Debugging Tutor

**ThinkCode** is an AI-powered Socratic debugging tutor built for **Genesis2026 (Project 4)**. Instead of handing over fixed code, ThinkCode diagnoses the root cause of a bug, guides learners through a 4-level progressive hint ladder, enforces strict no-answer guardrails, verifies learner revisions in an isolated sandbox, persists all 6 logical entities in SQLite with a built-in Database Inspector, and generates an evidence-backed summary with a follow-up drill.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://thinkcode-tutor.streamlit.app/)

**Live Demo:** [https://thinkcode-tutor.streamlit.app/](https://thinkcode-tutor.streamlit.app/)


---

## Core Capabilities

- **Static Root-Cause Diagnosis (`agent/static_analysis.py`):** Inspects syntax, boundary, indexing, type, and lookup errors, mapping each issue to `issue_category`, `concept`, `suspected_location`, explanation, and confidence score.
- **4-Level Progressive Hint Ladder (`agent/orchestrator.py`, `agent/prompts.py`):**
  1. **Level 1 — Observation:** Directs attention to the failing line or symptom.
  2. **Level 2 — Concept:** Explains the underlying language or runtime rule.
  3. **Level 3 — Targeted Direction:** Narrows down the exact edge case or boundary condition.
  4. **Level 4 — Worked Micro-Example:** Shows a small analogous pattern without solving the learner's code.
- **Strict No-Answer Guardrails (`agent/guardrails.py`):** Detects direct solution requests and sanitizes outputs so complete corrected code is never leaked.
- **Isolated Sandbox Execution (`agent/sandbox.py`):** Executes revised code safely with timeout/safety restrictions, blocks unsafe imports/calls, and checks `stdout` against expected output.
- **Live Gemini + Offline Heuristic Fallback (`agent/llm.py`, `agent/fallback.py`):** Uses Google Gemini (`StructuredLLM`) when `GEMINI_API_KEY` is present and switches seamlessly to deterministic Socratic heuristics if offline or rate-limited.
- **SQLite Persistence & Live Database Inspector (`storage/db.py`, `storage/models.py`, `app.py`):** Persists `Learner`, `Session`, `Diagnosis`, `DialogueTurn`, `Attempt`, and `LearningRecord` rows in `thinkcode.db` and exposes a **Database Inspector (SQLite Tables)** panel directly inside the UI.

---

## Logical Data Model

| Entity | Key Attributes |
| :--- | :--- |
| `Learner` | `learner_id`, `display_name`, `level`, `preferred_languages`, `learning_preferences` |
| `Session` | `session_id`, `learner_id`, `language`, `code_snapshot`, `error_text`, `problem_context`, `hint_level`, `started_at`, `completed_at` |
| `Diagnosis` | `diagnosis_id`, `session_id`, `issue_category`, `concept`, `suspected_location`, `explanation`, `confidence` |
| `DialogueTurn` | `turn_id`, `session_id`, `role`, `question_or_response`, `hint_level`, `learner_answer`, `evaluation`, `source` |
| `Attempt` | `attempt_id`, `session_id`, `attempt_no`, `code_snapshot`, `test_result`, `execution_status`, `resolved`, `stdout`, `stderr`, `timestamp` |
| `LearningRecord` | `record_id`, `learner_id`, `session_id`, `concept`, `mistake_pattern`, `progress`, `recommended_exercise` |

---

## Project Structure

```text
thinkcode-tutor/
├── agent/
│   ├── __init__.py
│   ├── fallback.py          # Offline heuristic Socratic fallback engine
│   ├── guardrails.py        # Direct-answer detection & response sanitization
│   ├── llm.py               # StructuredLLM wrapper for Gemini API
│   ├── orchestrator.py      # End-to-end Socratic session state machine
│   ├── prompts.py           # Structured prompts for each hint level
│   ├── sandbox.py           # Isolated code execution & output verification
│   ├── schemas.py           # Structured output schemas
│   └── static_analysis.py   # Static bug & traceback analyzer
├── storage/
│   ├── __init__.py
│   ├── db.py                # SQLite persistence layer (all 6 logical entities)
│   └── models.py            # Dataclass models
├── tests/
│   ├── test_core.py         # Unit & end-to-end Socratic flow tests
│   └── test_smoke.py        # Module import smoke tests
├── app.py                   # Streamlit web interface + live Database Inspector
├── requirements.txt         # Python dependencies
├── .gitignore               # Excludes .env, .venv, local DB, and build artifacts
└── README.md                # Project documentation
```

---

## Quickstart

### 1. Activate Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Configure Gemini API Key (Optional)

Create a `.env` file in the root directory to enable live Gemini responses (if omitted, ThinkCode automatically runs in offline heuristic mode):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Launch the Streamlit App

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. Expand **Database Inspector (SQLite Tables)** at the bottom of the page to inspect live rows across `learners`, `sessions`, `diagnoses`, `dialogue_turns`, `attempts`, and `learning_records`.

### 4. Run Automated Tests

```powershell
python -m pytest -v
```

---

## Demo Walkthrough (Sample Case)

1. Select the built-in **Off-by-One Loop (IndexError)** preset (`numbers = [10, 20, 30, 40]`).
2. Click **Start Socratic Session** to generate the root-cause diagnosis and Level 1 guiding question.
3. Reply with your hypothesis (e.g., `3`) or test the strict guardrail by asking for the full solution.
4. Update the loop bound in **Sandbox Fix & Verification** (`for i in range(len(numbers) - 1):`) and click **Run & Verify**.
<<<<<<< HEAD
5. Click **Finish Session** to view the evidence-backed summary, follow-up practice drill, and updated SQLite records in the **Database Inspector**.
=======
5. Click **Finish Session** to view the evidence-backed summary, follow-up practice drill, and updated SQLite records in the **Database Inspector**.
>>>>>>> a2162ba7eb861f438e18dcb69b5163d3dd38a82b
