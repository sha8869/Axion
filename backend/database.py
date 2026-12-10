"""SQLite database connection and schema initialization for MisTrack."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "mistrack.db"


def get_db_path() -> Path:
    """Resolve the active SQLite database path, falling back to /tmp if repo dir is read-only on Cloud."""
    import tempfile

    env_path = os.getenv("MISTRACK_DB_PATH")
    if env_path:
        path = Path(env_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    try:
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        probe = DEFAULT_DB_PATH.parent / ".write_probe"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
        return DEFAULT_DB_PATH
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "mistrack_cloud.db"
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return fallback


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    resolved = Path(db_path) if db_path else get_db_path()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS USERS (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL DEFAULT 'CS1 Student',
    role TEXT NOT NULL DEFAULT 'student',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS CURRICULUM_DAG (
    node_id TEXT PRIMARY KEY,
    concept_name TEXT NOT NULL,
    prerequisite_node_id TEXT,
    difficulty_order INTEGER NOT NULL,
    learning_objective TEXT NOT NULL,
    starter_prompt TEXT NOT NULL,
    starter_code TEXT NOT NULL,
    target_concepts TEXT NOT NULL,
    FOREIGN KEY (prerequisite_node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS SESSIONS (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    pipeline_mode TEXT NOT NULL DEFAULT 'CS1',
    active_node_id TEXT NOT NULL,
    failed_turns INTEGER NOT NULL DEFAULT 0,
    regression_threshold INTEGER NOT NULL DEFAULT 3,
    llm_model TEXT NOT NULL DEFAULT 'qwen/qwen3.8-27b',
    use_fallback INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES USERS(user_id),
    FOREIGN KEY (active_node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS AST_TAXONOMY (
    misconception_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    ast_target_pattern TEXT NOT NULL,
    misconception_description TEXT NOT NULL,
    correct_mental_model TEXT NOT NULL,
    socratic_baseline TEXT NOT NULL,
    visual_trigger TEXT NOT NULL,
    severity INTEGER NOT NULL DEFAULT 2,
    source_reference TEXT NOT NULL,
    FOREIGN KEY (node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS DIALOGUE_LOGS (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    submitted_code TEXT NOT NULL,
    detected_misconception_id TEXT,
    message_text TEXT NOT NULL,
    visual_trigger TEXT NOT NULL,
    gate_status TEXT NOT NULL DEFAULT 'APPROVED',
    leak_retries INTEGER NOT NULL DEFAULT 0,
    llm_source TEXT NOT NULL DEFAULT 'fallback',
    FOREIGN KEY (session_id) REFERENCES SESSIONS(session_id),
    FOREIGN KEY (detected_misconception_id) REFERENCES AST_TAXONOMY(misconception_id)
);

CREATE TABLE IF NOT EXISTS CHAT_MESSAGES (
    chat_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    pipeline_mode TEXT NOT NULL DEFAULT 'CS1',
    diagnostic_session_id TEXT,
    role TEXT NOT NULL,
    message_text TEXT NOT NULL,
    gate_status TEXT NOT NULL DEFAULT 'APPROVED',
    leak_retries INTEGER NOT NULL DEFAULT 0,
    llm_source TEXT NOT NULL DEFAULT 'deterministic_fallback',
    timestamp TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS USER_MASTERY (
    mastery_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'locked',
    attempts INTEGER NOT NULL DEFAULT 0,
    clean_passes INTEGER NOT NULL DEFAULT 0,
    misconceptions_extinguished INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(session_id, node_id),
    FOREIGN KEY (session_id) REFERENCES SESSIONS(session_id),
    FOREIGN KEY (node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS ADAPTIVE_EVENTS (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    from_node_id TEXT,
    to_node_id TEXT,
    trigger_failed_turns INTEGER NOT NULL DEFAULT 0,
    details TEXT NOT NULL,
    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (session_id) REFERENCES SESSIONS(session_id),
    FOREIGN KEY (from_node_id) REFERENCES CURRICULUM_DAG(node_id),
    FOREIGN KEY (to_node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS DIAGNOSTIC_SESSIONS (
    diagnostic_session_id TEXT PRIMARY KEY,
    problem_statement TEXT NOT NULL,
    submitted_code TEXT NOT NULL,
    detected_concepts_json TEXT NOT NULL DEFAULT '[]',
    target_node_id TEXT NOT NULL,
    current_check_node_id TEXT NOT NULL,
    misconception_id TEXT,
    misconception_title TEXT,
    misconception_detail TEXT,
    misconception_line INTEGER,
    status TEXT NOT NULL DEFAULT 'diagnosing',
    understood_nodes_json TEXT NOT NULL DEFAULT '[]',
    backtrack_history_json TEXT NOT NULL DEFAULT '[]',
    current_question_json TEXT NOT NULL DEFAULT '{}',
    final_feedback_json TEXT NOT NULL DEFAULT '{}',
    llm_model TEXT NOT NULL DEFAULT 'qwen/qwen3.8-27b',
    use_fallback INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (target_node_id) REFERENCES CURRICULUM_DAG(node_id),
    FOREIGN KEY (current_check_node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS DIAGNOSTIC_GOALS (
    goal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    diagnostic_session_id TEXT NOT NULL,
    step_order INTEGER NOT NULL,
    node_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (diagnostic_session_id) REFERENCES DIAGNOSTIC_SESSIONS(diagnostic_session_id)
);

CREATE TABLE IF NOT EXISTS DIAGNOSTIC_LOGS (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    diagnostic_session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    node_id TEXT,
    question_text TEXT,
    user_answer TEXT,
    is_correct INTEGER,
    feedback_text TEXT NOT NULL,
    gate_status TEXT NOT NULL DEFAULT 'APPROVED',
    leak_retries INTEGER NOT NULL DEFAULT 0,
    llm_source TEXT NOT NULL DEFAULT 'deterministic_fallback',
    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (diagnostic_session_id) REFERENCES DIAGNOSTIC_SESSIONS(diagnostic_session_id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON SESSIONS(user_id);
CREATE INDEX IF NOT EXISTS idx_taxonomy_pattern ON AST_TAXONOMY(ast_target_pattern);
CREATE INDEX IF NOT EXISTS idx_taxonomy_node ON AST_TAXONOMY(node_id);
CREATE INDEX IF NOT EXISTS idx_dialogue_session ON DIALOGUE_LOGS(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_chat_session ON CHAT_MESSAGES(session_id, chat_id);
CREATE INDEX IF NOT EXISTS idx_chat_diag ON CHAT_MESSAGES(diagnostic_session_id, chat_id);
CREATE INDEX IF NOT EXISTS idx_mastery_session ON USER_MASTERY(session_id);
CREATE INDEX IF NOT EXISTS idx_events_session ON ADAPTIVE_EVENTS(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_diag_goals ON DIAGNOSTIC_GOALS(diagnostic_session_id, step_order);
CREATE INDEX IF NOT EXISTS idx_diag_logs ON DIAGNOSTIC_LOGS(diagnostic_session_id, log_id);
"""


def init_db(db_path: Path | str | None = None) -> Path:
    """Create all MisTrack tables and indexes if they do not exist."""
    resolved = Path(db_path) if db_path else get_db_path()
    with db_session(resolved) as conn:
        conn.executescript(SCHEMA_SQL)
    return resolved
