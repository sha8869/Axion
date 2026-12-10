"""FastAPIGateway: Core deterministic router and persistence controller for MisTrack."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.ast_extractor import ASTExtractor
from backend.dag_regression import DAGRegressionEngine
from backend.database import db_session
from backend.diagnostic_lab import DiagnosticLabEngine
from backend.llm_adapter import DEFAULT_LLM_MODEL, GROQ_MODELS, LLMAdapter, LLMUnavailableError
from backend.mission_validator import MissionValidator
from backend.reverse_ast_gate import ReverseASTGate
from backend.seed_db import SHORT_CONCEPT_NAMES, seed_database
from backend.taxonomy_matcher import TaxonomyMatcher


class SessionCreateRequest(BaseModel):
    username: str = Field(default="CS1 Student", min_length=1, max_length=64)
    role: str = Field(default="student")
    start_node_id: str = Field(default="N01_VARS_ASSIGN")
    regression_threshold: int = Field(default=3, ge=1, le=20)
    llm_model: str = Field(default=DEFAULT_LLM_MODEL)
    use_fallback: bool = Field(default=False)


class SessionSettingsUpdate(BaseModel):
    active_node_id: str | None = None
    regression_threshold: int | None = Field(default=None, ge=1, le=20)
    llm_model: str | None = None
    use_fallback: bool | None = None
    reset_failed_turns: bool = False


class LLMConfigureRequest(BaseModel):
    api_key: str = Field(default="")
    model: str = Field(default=DEFAULT_LLM_MODEL)
    verify: bool = Field(default=True)


class AnalyzeCodeRequest(BaseModel):
    session_id: str
    raw_code: str
    student_note: str = ""
    pipeline_mode: str = "CS1"


class ChatFollowupRequest(BaseModel):
    session_id: str
    user_message: str = Field(..., min_length=1, max_length=2000)
    pipeline_mode: str = "CS1"
    diagnostic_session_id: str | None = None
    problem_statement: str = ""
    raw_code: str = ""


class DiagnosticAnalyzeRequest(BaseModel):
    problem_statement: str = Field(default="", max_length=1000)
    raw_code: str = Field(..., min_length=1)
    llm_model: str = Field(default=DEFAULT_LLM_MODEL)
    use_fallback: bool = Field(default=False)


class DiagnosticSettingsUpdate(BaseModel):
    llm_model: str | None = None
    use_fallback: bool | None = None


class DiagnosticAnswerRequest(BaseModel):
    user_answer: str = ""
    selected_option_index: int | None = None


class DiagnosticVerifyRequest(BaseModel):
    revised_code: str = Field(..., min_length=1)


# Singleton deterministic pipeline modules
ast_extractor = ASTExtractor()
taxonomy_matcher = TaxonomyMatcher()
mission_validator = MissionValidator()
reverse_ast_gate = ReverseASTGate()
llm_adapter = LLMAdapter(gate=reverse_ast_gate)
dag_engine = DAGRegressionEngine()
diagnostic_lab = DiagnosticLabEngine(
    extractor=ast_extractor,
    matcher=taxonomy_matcher,
    llm_adapter=llm_adapter,
    gate=reverse_ast_gate,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    seed_database()
    yield


app = FastAPI(
    title="MisTrack — FastAPIGateway",
    description="Local Neuro-Symbolic Python Tutoring Engine (Core CS1 Adaptive Curriculum + Standalone Code Diagnostic Lab).",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(LLMUnavailableError)
async def _ollama_unavailable_handler(_request: Request, exc: LLMUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc), "code": "LLM_UNAVAILABLE"})


def _enrich_node(node: dict[str, Any] | None) -> dict[str, Any] | None:
    if not node:
        return None
    enriched = dict(node)
    enriched["short_name"] = SHORT_CONCEPT_NAMES.get(enriched["node_id"], enriched["concept_name"])
    return enriched


def _build_session_snapshot(conn, session_id: str) -> dict[str, Any]:
    session = conn.execute(
        """
        SELECT s.*, u.username, u.role
        FROM SESSIONS s
        JOIN USERS u ON u.user_id = s.user_id
        WHERE s.session_id = ?
        """,
        (session_id,),
    ).fetchone()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    active_node = conn.execute(
        "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
        (session["active_node_id"],),
    ).fetchone()

    mastery_rows = conn.execute(
        """
        SELECT c.node_id, c.concept_name, c.prerequisite_node_id, c.difficulty_order,
               c.learning_objective, c.starter_prompt, c.starter_code,
               COALESCE(m.status, 'locked') AS status,
               COALESCE(m.attempts, 0) AS attempts,
               COALESCE(m.clean_passes, 0) AS clean_passes,
               COALESCE(m.misconceptions_extinguished, 0) AS misconceptions_extinguished
        FROM CURRICULUM_DAG c
        LEFT JOIN USER_MASTERY m
            ON m.node_id = c.node_id AND m.session_id = ?
        ORDER BY c.difficulty_order ASC
        """,
        (session_id,),
    ).fetchall()

    logs = conn.execute(
        """
        SELECT l.*, t.title AS misconception_title, t.category AS misconception_category,
               t.misconception_description, t.correct_mental_model, t.source_reference
        FROM DIALOGUE_LOGS l
        LEFT JOIN AST_TAXONOMY t ON t.misconception_id = l.detected_misconception_id
        WHERE l.session_id = ?
        ORDER BY l.log_id DESC
        LIMIT 50
        """,
        (session_id,),
    ).fetchall()

    chat_messages = conn.execute(
        """
        SELECT * FROM CHAT_MESSAGES
        WHERE session_id = ? AND pipeline_mode = 'CS1'
        ORDER BY chat_id ASC
        LIMIT 60
        """,
        (session_id,),
    ).fetchall()

    events = conn.execute(
        """
        SELECT * FROM ADAPTIVE_EVENTS
        WHERE session_id = ?
        ORDER BY event_id ASC
        LIMIT 60
        """,
        (session_id,),
    ).fetchall()

    return {
        "session": dict(session),
        "active_node": _enrich_node(dict(active_node) if active_node else None),
        "curriculum_progress": [_enrich_node(dict(r)) for r in mastery_rows],
        "dialogue_logs": [dict(r) for r in logs],
        "chat_messages": [dict(r) for r in chat_messages],
        "adaptive_events": [dict(r) for r in events],
    }


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "MisTrack FastAPIGateway",
        "status": "running",
        "workbench_ui": "http://127.0.0.1:8501",
        "api_docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    configured = llm_adapter.is_configured()
    with db_session() as conn:
        nodes = conn.execute("SELECT COUNT(*) FROM CURRICULUM_DAG").fetchone()[0]
        taxonomy = conn.execute("SELECT COUNT(*) FROM AST_TAXONOMY").fetchone()[0]
        sessions = conn.execute("SELECT COUNT(*) FROM SESSIONS").fetchone()[0]
    return {
        "status": "ok",
        "pipelines": ["CS1", "DIAGNOSTIC_LAB"],
        "curriculum_nodes": nodes,
        "taxonomy_entries": taxonomy,
        "active_sessions": sessions,
        "llm_configured": configured,
        "llm_provider": "groq",
        "llm_models": GROQ_MODELS,
    }


@app.post("/api/llm/configure")
def configure_llm(payload: LLMConfigureRequest) -> dict[str, Any]:
    """Configure and optionally verify GROQ_API_KEY in memory."""
    if payload.verify:
        return llm_adapter.verify_api_connection(
            api_key=payload.api_key,
            model=payload.model,
        )
    llm_adapter.set_runtime_api_key(payload.api_key)
    return {
        "configured": llm_adapter.is_configured(),
        "provider": "groq",
        "model": payload.model or GROQ_MODELS[0],
        "message": "Saved Groq API key.",
    }


@app.post("/api/sessions")
def create_session(payload: SessionCreateRequest) -> dict[str, Any]:
    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())

    with db_session() as conn:
        node = conn.execute(
            "SELECT node_id FROM CURRICULUM_DAG WHERE node_id = ?",
            (payload.start_node_id,),
        ).fetchone()
        if not node:
            raise HTTPException(status_code=400, detail=f"Invalid start_node_id: {payload.start_node_id}")

        conn.execute(
            "INSERT INTO USERS (user_id, username, role) VALUES (?, ?, ?)",
            (user_id, payload.username, payload.role),
        )
        conn.execute(
            """
            INSERT INTO SESSIONS (
                session_id, user_id, pipeline_mode, active_node_id,
                failed_turns, regression_threshold, llm_model, use_fallback
            )
            VALUES (?, ?, 'CS1', ?, 0, ?, ?, ?)
            """,
            (
                session_id,
                user_id,
                payload.start_node_id,
                payload.regression_threshold,
                payload.llm_model,
                1 if payload.use_fallback else 0,
            ),
        )
        dag_engine.initialize_session_mastery(conn, session_id, payload.start_node_id)
        return _build_session_snapshot(conn, session_id)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    with db_session() as conn:
        return _build_session_snapshot(conn, session_id)


@app.patch("/api/sessions/{session_id}/settings")
def update_session_settings(session_id: str, payload: SessionSettingsUpdate) -> dict[str, Any]:
    with db_session() as conn:
        existing = conn.execute(
            "SELECT * FROM SESSIONS WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Session not found")

        new_node = payload.active_node_id or existing["active_node_id"]
        if payload.active_node_id:
            valid = conn.execute(
                "SELECT 1 FROM CURRICULUM_DAG WHERE node_id = ?", (payload.active_node_id,)
            ).fetchone()
            if not valid:
                raise HTTPException(status_code=400, detail=f"Unknown node_id: {payload.active_node_id}")
            conn.execute(
                """
                UPDATE USER_MASTERY
                SET status = CASE WHEN status = 'mastered' THEN 'mastered' ELSE 'active' END,
                    updated_at = datetime('now')
                WHERE session_id = ? AND node_id = ?
                """,
                (session_id, new_node),
            )

        new_threshold = (
            payload.regression_threshold
            if payload.regression_threshold is not None
            else existing["regression_threshold"]
        )
        new_model = payload.llm_model if payload.llm_model is not None else existing["llm_model"]
        new_fallback = (
            (1 if payload.use_fallback else 0)
            if payload.use_fallback is not None
            else existing["use_fallback"]
        )
        new_failed = 0 if (payload.reset_failed_turns or payload.active_node_id) else existing["failed_turns"]

        conn.execute(
            """
            UPDATE SESSIONS
            SET active_node_id = ?, failed_turns = ?, regression_threshold = ?,
                llm_model = ?, use_fallback = ?, updated_at = datetime('now')
            WHERE session_id = ?
            """,
            (new_node, new_failed, new_threshold, new_model, new_fallback, session_id),
        )
        return _build_session_snapshot(conn, session_id)


@app.get("/api/curriculum")
def list_curriculum() -> dict[str, Any]:
    with db_session() as conn:
        nodes = conn.execute(
            """
            SELECT c.*, COUNT(t.misconception_id) AS misconception_count
            FROM CURRICULUM_DAG c
            LEFT JOIN AST_TAXONOMY t ON t.node_id = c.node_id
            GROUP BY c.node_id
            ORDER BY c.difficulty_order ASC
            """
        ).fetchall()
    return {"nodes": [_enrich_node(dict(n)) for n in nodes]}


@app.get("/api/taxonomy")
def list_taxonomy() -> dict[str, Any]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT t.*, c.concept_name
            FROM AST_TAXONOMY t
            JOIN CURRICULUM_DAG c ON c.node_id = t.node_id
            ORDER BY c.difficulty_order ASC, t.misconception_id ASC
            """
        ).fetchall()
    return {"taxonomy": [dict(r) for r in rows]}


@app.post("/api/analyze")
def analyze_code(payload: AnalyzeCodeRequest) -> dict[str, Any]:
    """
    Core CS1 Pipeline:
    FastAPIGateway -> ASTExtractor -> TaxonomyMatcher -> MissionValidator
    -> DAGRegressionEngine -> LLMAdapter (Ollama-first) -> ReverseASTGate -> SQLite Persistence.
    """
    if payload.pipeline_mode != "CS1":
        raise HTTPException(
            status_code=400,
            detail="Use /api/diagnostic/analyze for Code Diagnostic Lab; /api/analyze handles pipeline_mode='CS1'.",
        )

    with db_session() as conn:
        session = conn.execute(
            "SELECT * FROM SESSIONS WHERE session_id = ?",
            (payload.session_id,),
        ).fetchone()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        active_node = dict(
            conn.execute(
                "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
                (session["active_node_id"],),
            ).fetchone()
        )

    extraction = ast_extractor.extract(payload.raw_code)
    matches = taxonomy_matcher.match(extraction, active_node_id=active_node["node_id"])
    primary_match = matches[0] if matches else None
    mission_check = mission_validator.validate(payload.raw_code, active_node["node_id"])

    is_clean_pass = extraction.syntax_valid and (primary_match is None) and mission_check.satisfied
    mission_hint = (
        mission_check.socratic_hint
        if (extraction.syntax_valid and primary_match is None and not mission_check.satisfied)
        else None
    )

    with db_session() as conn:
        if is_clean_pass:
            transition = dag_engine.record_clean_pass(conn, payload.session_id)
        else:
            transition = dag_engine.record_failure(
                conn,
                payload.session_id,
                misconception_id=primary_match.misconception_id if primary_match else None,
            )

        updated_active_node = dict(
            conn.execute(
                "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
                (transition.active_node_id,),
            ).fetchone()
        )

        tutor_result = llm_adapter.generate_socratic_response(
            raw_code=payload.raw_code,
            student_note=payload.student_note,
            match=primary_match,
            active_node=active_node if is_clean_pass else updated_active_node,
            model=session["llm_model"],
            use_fallback=bool(session["use_fallback"]),
            syntax_error=extraction.syntax_error,
            regression_note=transition.note,
            clean_pass=is_clean_pass,
            advanced_to=transition.advanced_to_node,
            mission_hint=mission_hint,
        )

        if tutor_result.leak_retries > 0:
            conn.execute(
                """
                INSERT INTO ADAPTIVE_EVENTS (
                    session_id, event_type, from_node_id, to_node_id, trigger_failed_turns, details
                )
                VALUES (?, 'CODE_LEAK_BLOCKED', ?, ?, ?, ?)
                """,
                (
                    payload.session_id,
                    transition.active_node_id,
                    transition.active_node_id,
                    transition.failed_turns,
                    f"ReverseASTGate blocked {tutor_result.leak_retries} code leak attempt(s): {tutor_result.gate_reason}",
                ),
            )

        cursor = conn.execute(
            """
            INSERT INTO DIALOGUE_LOGS (
                session_id, submitted_code, detected_misconception_id,
                message_text, visual_trigger, gate_status, leak_retries, llm_source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.session_id,
                payload.raw_code,
                primary_match.misconception_id if primary_match else None,
                tutor_result.tutor_message,
                tutor_result.visual_trigger,
                tutor_result.gate_status,
                tutor_result.leak_retries,
                tutor_result.llm_source,
            ),
        )
        log_id = cursor.lastrowid

        short_name = SHORT_CONCEPT_NAMES.get(active_node["node_id"], active_node["concept_name"])
        user_summary = (
            f"Submitted code for {short_name}: {payload.student_note.strip()}"
            if payload.student_note.strip()
            else f"Submitted code for {short_name} diagnosis."
        )
        conn.execute(
            """
            INSERT INTO CHAT_MESSAGES (session_id, pipeline_mode, role, message_text, gate_status, leak_retries, llm_source)
            VALUES (?, 'CS1', 'user', ?, 'APPROVED', 0, 'user')
            """,
            (payload.session_id, user_summary),
        )
        conn.execute(
            """
            INSERT INTO CHAT_MESSAGES (session_id, pipeline_mode, role, message_text, gate_status, leak_retries, llm_source)
            VALUES (?, 'CS1', 'assistant', ?, ?, ?, ?)
            """,
            (
                payload.session_id,
                tutor_result.tutor_message,
                tutor_result.gate_status,
                tutor_result.leak_retries,
                tutor_result.llm_source,
            ),
        )

        snapshot = _build_session_snapshot(conn, payload.session_id)

    return {
        "log_id": log_id,
        "is_clean_pass": is_clean_pass,
        "extraction": extraction.to_dict(),
        "primary_match": primary_match.to_dict() if primary_match else None,
        "all_matches": [m.to_dict() for m in matches],
        "mission_check": mission_check.to_dict(),
        "adaptive_transition": transition.to_dict(),
        "tutor_response": {
            "tutor_message": tutor_result.tutor_message,
            "visual_trigger": tutor_result.visual_trigger,
            "llm_source": tutor_result.llm_source,
            "gate_status": tutor_result.gate_status,
            "leak_retries": tutor_result.leak_retries,
            "gate_reason": tutor_result.gate_reason,
        },
        "snapshot": snapshot,
    }


@app.post("/api/chat")
def socratic_followup_chat(payload: ChatFollowupRequest) -> dict[str, Any]:
    """
    Dynamic multi-turn interactive Socratic follow-up chat for Core CS1 and Code Diagnostic Lab.
    Uses local Ollama exclusively when online & not in Deterministic Mode; enforces ReverseASTGate.
    """
    mode = payload.pipeline_mode.upper()
    with db_session() as conn:
        if mode == "DIAGNOSTIC_LAB":
            import json as _json

            diag_id = payload.diagnostic_session_id
            active_code = payload.raw_code
            problem_statement = payload.problem_statement
            active_concept = "Custom Python Code"
            detected_concepts: list[str] = []
            dag_status = "Pre-analysis (ready to analyze or answer conceptual questions)"
            latest_diag: dict[str, Any] | None = None

            sess_row = conn.execute(
                "SELECT llm_model FROM SESSIONS WHERE session_id = ?",
                (payload.session_id,),
            ).fetchone()
            model = sess_row["llm_model"] if sess_row else DEFAULT_LLM_MODEL

            if diag_id:
                diag_row = conn.execute(
                    "SELECT * FROM DIAGNOSTIC_SESSIONS WHERE diagnostic_session_id = ?",
                    (diag_id,),
                ).fetchone()
                if not diag_row:
                    raise HTTPException(status_code=404, detail="Diagnostic session not found")
                active_code = diag_row["submitted_code"]
                problem_statement = diag_row["problem_statement"]
                active_concept = SHORT_CONCEPT_NAMES.get(diag_row["target_node_id"], diag_row["target_node_id"])
                model = diag_row["llm_model"]
                dag_status = f"Status: {diag_row['status']} | Current Check: {SHORT_CONCEPT_NAMES.get(diag_row['current_check_node_id'], diag_row['current_check_node_id'])}"
                try:
                    dc = _json.loads(diag_row["detected_concepts_json"] or "{}")
                    detected_concepts = [n.get("short_name", "") for n in dc.get("dag_nodes", []) if n.get("short_name")]
                except Exception:
                    detected_concepts = []
                if diag_row["misconception_id"]:
                    tax = conn.execute(
                        "SELECT * FROM AST_TAXONOMY WHERE misconception_id = ?",
                        (diag_row["misconception_id"],),
                    ).fetchone()
                    if tax:
                        latest_diag = {
                            "title": tax["title"],
                            "line": diag_row["misconception_line"],
                            "correct_mental_model": tax["correct_mental_model"],
                        }

                hist_rows = conn.execute(
                    """
                    SELECT role, message_text FROM CHAT_MESSAGES
                    WHERE diagnostic_session_id = ?
                    ORDER BY chat_id DESC
                    LIMIT 8
                    """,
                    (diag_id,),
                ).fetchall()
            else:
                hist_rows = conn.execute(
                    """
                    SELECT role, message_text FROM CHAT_MESSAGES
                    WHERE session_id = ? AND pipeline_mode = 'DIAGNOSTIC_LAB' AND diagnostic_session_id IS NULL
                    ORDER BY chat_id DESC
                    LIMIT 8
                    """,
                    (payload.session_id,),
                ).fetchall()

            history = [{"role": r["role"], "content": r["message_text"]} for r in reversed(hist_rows)]

            reply = llm_adapter.generate_followup_chat(
                user_message=payload.user_message,
                history=history,
                active_code=active_code,
                active_concept=active_concept,
                latest_diagnosis=latest_diag,
                model=model,
                pipeline_mode="DIAGNOSTIC_LAB",
                problem_statement=problem_statement,
                detected_concepts=detected_concepts,
                dag_status=dag_status,
            )

            conn.execute(
                """
                INSERT INTO CHAT_MESSAGES (
                    session_id, pipeline_mode, diagnostic_session_id, role, message_text,
                    gate_status, leak_retries, llm_source
                )
                VALUES (?, 'DIAGNOSTIC_LAB', ?, 'user', ?, 'APPROVED', 0, 'user')
                """,
                (payload.session_id, diag_id, payload.user_message),
            )
            conn.execute(
                """
                INSERT INTO CHAT_MESSAGES (
                    session_id, pipeline_mode, diagnostic_session_id, role, message_text,
                    gate_status, leak_retries, llm_source
                )
                VALUES (?, 'DIAGNOSTIC_LAB', ?, 'assistant', ?, ?, ?, ?)
                """,
                (
                    payload.session_id,
                    diag_id,
                    reply.tutor_message,
                    reply.gate_status,
                    reply.leak_retries,
                    reply.llm_source,
                ),
            )
            if diag_id:
                updated_chat = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM CHAT_MESSAGES WHERE diagnostic_session_id = ? ORDER BY chat_id ASC LIMIT 60",
                        (diag_id,),
                    ).fetchall()
                ]
            else:
                updated_chat = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM CHAT_MESSAGES WHERE session_id = ? AND pipeline_mode = 'DIAGNOSTIC_LAB' AND diagnostic_session_id IS NULL ORDER BY chat_id ASC LIMIT 60",
                        (payload.session_id,),
                    ).fetchall()
                ]
            return {
                "tutor_message": reply.tutor_message,
                "gate_status": reply.gate_status,
                "leak_retries": reply.leak_retries,
                "llm_source": reply.llm_source,
                "gate_reason": reply.gate_reason,
                "chat_messages": updated_chat,
            }

        session = conn.execute(
            "SELECT * FROM SESSIONS WHERE session_id = ?",
            (payload.session_id,),
        ).fetchone()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        active_node = conn.execute(
            "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
            (session["active_node_id"],),
        ).fetchone()
        active_concept = SHORT_CONCEPT_NAMES.get(
            session["active_node_id"],
            active_node["concept_name"] if active_node else session["active_node_id"],
        )

        last_log = conn.execute(
            """
            SELECT l.*, t.title AS misconception_title, t.correct_mental_model, t.socratic_baseline
            FROM DIALOGUE_LOGS l
            LEFT JOIN AST_TAXONOMY t ON t.misconception_id = l.detected_misconception_id
            WHERE l.session_id = ?
            ORDER BY l.log_id DESC
            LIMIT 1
            """,
            (payload.session_id,),
        ).fetchone()

        active_code = last_log["submitted_code"] if last_log else (active_node["starter_code"] if active_node else "")
        latest_diag = None
        if last_log and last_log["detected_misconception_id"]:
            latest_diag = {
                "title": last_log["misconception_title"],
                "correct_mental_model": last_log["correct_mental_model"],
                "socratic_baseline": last_log["socratic_baseline"],
            }

        hist_rows = conn.execute(
            """
            SELECT role, message_text FROM CHAT_MESSAGES
            WHERE session_id = ? AND pipeline_mode = 'CS1'
            ORDER BY chat_id DESC
            LIMIT 6
            """,
            (payload.session_id,),
        ).fetchall()
        history = [{"role": r["role"], "content": r["message_text"]} for r in reversed(hist_rows)]

        reply = llm_adapter.generate_followup_chat(
            user_message=payload.user_message,
            history=history,
            active_code=active_code,
            active_concept=active_concept,
            latest_diagnosis=latest_diag,
            model=session["llm_model"],
            pipeline_mode="CS1",
            mission_objective=active_node["learning_objective"] if active_node else "",
            mission_task=active_node["starter_prompt"] if active_node else "",
            dag_status=f"Active Node: {active_concept} | Failed Turns: {session['failed_turns']}/{session['regression_threshold']}",
        )

        conn.execute(
            """
            INSERT INTO CHAT_MESSAGES (session_id, pipeline_mode, role, message_text, gate_status, leak_retries, llm_source)
            VALUES (?, 'CS1', 'user', ?, 'APPROVED', 0, 'user')
            """,
            (payload.session_id, payload.user_message),
        )
        conn.execute(
            """
            INSERT INTO CHAT_MESSAGES (session_id, pipeline_mode, role, message_text, gate_status, leak_retries, llm_source)
            VALUES (?, 'CS1', 'assistant', ?, ?, ?, ?)
            """,
            (
                payload.session_id,
                reply.tutor_message,
                reply.gate_status,
                reply.leak_retries,
                reply.llm_source,
            ),
        )
        if reply.leak_retries > 0:
            conn.execute(
                """
                INSERT INTO ADAPTIVE_EVENTS (
                    session_id, event_type, from_node_id, to_node_id, trigger_failed_turns, details
                )
                VALUES (?, 'CODE_LEAK_BLOCKED', ?, ?, ?, ?)
                """,
                (
                    payload.session_id,
                    session["active_node_id"],
                    session["active_node_id"],
                    session["failed_turns"],
                    f"ReverseASTGate blocked {reply.leak_retries} code leak attempt(s) in chat.",
                ),
            )

        snapshot = _build_session_snapshot(conn, payload.session_id)

    return {
        "tutor_message": reply.tutor_message,
        "gate_status": reply.gate_status,
        "leak_retries": reply.leak_retries,
        "llm_source": reply.llm_source,
        "gate_reason": reply.gate_reason,
        "chat_messages": snapshot["chat_messages"],
        "snapshot": snapshot,
    }


# ---------------- CODE DIAGNOSTIC LAB ENDPOINTS ----------------

@app.post("/api/diagnostic/analyze")
def diagnostic_analyze(payload: DiagnosticAnalyzeRequest) -> dict[str, Any]:
    with db_session() as conn:
        return diagnostic_lab.start_session(
            conn=conn,
            problem_statement=payload.problem_statement,
            raw_code=payload.raw_code,
            llm_model=payload.llm_model,
            use_fallback=payload.use_fallback,
        )


@app.get("/api/diagnostic/sessions/{diagnostic_session_id}")
def diagnostic_get_session(diagnostic_session_id: str) -> dict[str, Any]:
    with db_session() as conn:
        try:
            return diagnostic_lab.get_session_snapshot(conn, diagnostic_session_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/api/diagnostic/sessions/{diagnostic_session_id}/settings")
def diagnostic_update_settings(diagnostic_session_id: str, payload: DiagnosticSettingsUpdate) -> dict[str, Any]:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM DIAGNOSTIC_SESSIONS WHERE diagnostic_session_id = ?",
            (diagnostic_session_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Diagnostic session not found")
        new_model = payload.llm_model if payload.llm_model is not None else row["llm_model"]
        new_fb = (1 if payload.use_fallback else 0) if payload.use_fallback is not None else row["use_fallback"]
        conn.execute(
            """
            UPDATE DIAGNOSTIC_SESSIONS
            SET llm_model = ?, use_fallback = ?, updated_at = datetime('now')
            WHERE diagnostic_session_id = ?
            """,
            (new_model, new_fb, diagnostic_session_id),
        )
        return diagnostic_lab.get_session_snapshot(conn, diagnostic_session_id)


@app.post("/api/diagnostic/sessions/{diagnostic_session_id}/answer")
def diagnostic_submit_answer(diagnostic_session_id: str, payload: DiagnosticAnswerRequest) -> dict[str, Any]:
    with db_session() as conn:
        try:
            return diagnostic_lab.submit_answer(
                conn=conn,
                diagnostic_session_id=diagnostic_session_id,
                user_answer=payload.user_answer,
                selected_option_index=payload.selected_option_index,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/diagnostic/sessions/{diagnostic_session_id}/verify")
def diagnostic_verify_fix(diagnostic_session_id: str, payload: DiagnosticVerifyRequest) -> dict[str, Any]:
    with db_session() as conn:
        try:
            return diagnostic_lab.verify_fix(
                conn=conn,
                diagnostic_session_id=diagnostic_session_id,
                revised_code=payload.revised_code,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/analytics/{session_id}")
def get_analytics(session_id: str) -> dict[str, Any]:
    with db_session() as conn:
        total_turns = conn.execute(
            "SELECT COUNT(*) FROM DIALOGUE_LOGS WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        clean_turns = conn.execute(
            "SELECT COUNT(*) FROM DIALOGUE_LOGS WHERE session_id = ? AND visual_trigger = 'mastery_checkpoint_cleared'",
            (session_id,),
        ).fetchone()[0]
        leaks_blocked = conn.execute(
            "SELECT COALESCE(SUM(leak_retries), 0) FROM DIALOGUE_LOGS WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        chat_leaks_blocked = conn.execute(
            "SELECT COALESCE(SUM(leak_retries), 0) FROM CHAT_MESSAGES WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        regressions = conn.execute(
            "SELECT COUNT(*) FROM ADAPTIVE_EVENTS WHERE session_id = ? AND event_type = 'REGRESSION'",
            (session_id,),
        ).fetchone()[0]
        mastered_nodes = conn.execute(
            "SELECT COUNT(*) FROM USER_MASTERY WHERE session_id = ? AND status = 'mastered'",
            (session_id,),
        ).fetchone()[0]
        extinguished = conn.execute(
            "SELECT COALESCE(SUM(misconceptions_extinguished), 0) FROM USER_MASTERY WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
    return {
        "session_id": session_id,
        "total_submissions": total_turns,
        "clean_submissions": clean_turns,
        "code_leaks_blocked": leaks_blocked + chat_leaks_blocked,
        "regression_events": regressions,
        "mastered_nodes": mastered_nodes,
        "misconceptions_extinguished": extinguished,
    }
