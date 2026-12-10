"""DAGRegressionEngine: Algorithm III — Knowledge Tracing, Prerequisite Regression & Forward Mastery."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class AdaptiveTransition:
    """Outcome of updating session knowledge state on a submission."""

    transition_type: str  # "NONE" | "REGRESSION" | "ADVANCEMENT" | "MASTERED_FINAL"
    previous_node_id: str
    active_node_id: str
    failed_turns: int
    regression_threshold: int
    note: str | None = None
    active_node_name: str = ""
    advanced_to_node: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DAGRegressionEngine:
    """
    Algorithm III:
    - Increments `failed_turns` (k) in SESSIONS on every failed/misconception submission.
    - When `k >= regression_threshold` (default 6), queries `CURRICULUM_DAG` for
      `prerequisite_node_id`, silently updates `SESSIONS.active_node_id`, resets `k = 0`,
      and persists a REGRESSION event in `ADAPTIVE_EVENTS`.
    - When a submission is clean (syntax valid + zero misconceptions), marks the active
      node mastered in `USER_MASTERY`, resets `k = 0`, and advances to the next DAG node.
    """

    def initialize_session_mastery(self, conn: sqlite3.Connection, session_id: str, start_node_id: str) -> None:
        """Seed USER_MASTERY rows for all curriculum nodes when a new session begins."""
        nodes = conn.execute(
            "SELECT node_id FROM CURRICULUM_DAG ORDER BY difficulty_order ASC"
        ).fetchall()
        for row in nodes:
            status = "active" if row["node_id"] == start_node_id else "locked"
            conn.execute(
                """
                INSERT OR IGNORE INTO USER_MASTERY (session_id, node_id, status)
                VALUES (?, ?, ?)
                """,
                (session_id, row["node_id"], status),
            )

    def record_failure(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        misconception_id: str | None = None,
    ) -> AdaptiveTransition:
        """Increment failed_turns and trigger prerequisite regression if k >= threshold."""
        session = conn.execute(
            "SELECT active_node_id, failed_turns, regression_threshold FROM SESSIONS WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not session:
            raise ValueError(f"Session not found: {session_id}")

        current_node_id: str = session["active_node_id"]
        threshold: int = int(session["regression_threshold"])
        new_k: int = int(session["failed_turns"]) + 1

        # Update attempt counter on current node
        conn.execute(
            """
            UPDATE USER_MASTERY
            SET attempts = attempts + 1, updated_at = datetime('now')
            WHERE session_id = ? AND node_id = ?
            """,
            (session_id, current_node_id),
        )

        node_row = conn.execute(
            "SELECT node_id, concept_name, prerequisite_node_id FROM CURRICULUM_DAG WHERE node_id = ?",
            (current_node_id,),
        ).fetchone()

        prereq_id: str | None = node_row["prerequisite_node_id"] if node_row else None

        # Check Algorithm III regression condition: k >= threshold
        if new_k >= threshold and prereq_id:
            prereq_row = conn.execute(
                "SELECT node_id, concept_name FROM CURRICULUM_DAG WHERE node_id = ?",
                (prereq_id,),
            ).fetchone()
            prereq_name = prereq_row["concept_name"] if prereq_row else prereq_id

            conn.execute(
                """
                UPDATE SESSIONS
                SET active_node_id = ?, failed_turns = 0, updated_at = datetime('now')
                WHERE session_id = ?
                """,
                (prereq_id, session_id),
            )
            conn.execute(
                """
                UPDATE USER_MASTERY
                SET status = 'regressed', updated_at = datetime('now')
                WHERE session_id = ? AND node_id = ?
                """,
                (session_id, current_node_id),
            )
            conn.execute(
                """
                UPDATE USER_MASTERY
                SET status = 'active', updated_at = datetime('now')
                WHERE session_id = ? AND node_id = ?
                """,
                (session_id, prereq_id),
            )
            detail = (
                f"Reached {new_k}/{threshold} failed turns on {current_node_id}"
                + (f" (last misconception: {misconception_id})" if misconception_id else "")
                + f". Stepped back to prerequisite {prereq_id}."
            )
            conn.execute(
                """
                INSERT INTO ADAPTIVE_EVENTS (
                    session_id, event_type, from_node_id, to_node_id, trigger_failed_turns, details
                )
                VALUES (?, 'REGRESSION', ?, ?, ?, ?)
                """,
                (session_id, current_node_id, prereq_id, new_k, detail),
            )

            note = (
                f"Let's briefly revisit a foundational building block ({prereq_name}) so the next step feels effortless."
            )
            return AdaptiveTransition(
                transition_type="REGRESSION",
                previous_node_id=current_node_id,
                active_node_id=prereq_id,
                failed_turns=0,
                regression_threshold=threshold,
                note=note,
                active_node_name=prereq_name,
            )

        # No prerequisite (root node) or threshold not yet reached
        conn.execute(
            """
            UPDATE SESSIONS
            SET failed_turns = ?, updated_at = datetime('now')
            WHERE session_id = ?
            """,
            (new_k, session_id),
        )
        return AdaptiveTransition(
            transition_type="NONE",
            previous_node_id=current_node_id,
            active_node_id=current_node_id,
            failed_turns=new_k,
            regression_threshold=threshold,
            note=None,
            active_node_name=node_row["concept_name"] if node_row else current_node_id,
        )

    def record_clean_pass(
        self,
        conn: sqlite3.Connection,
        session_id: str,
    ) -> AdaptiveTransition:
        """Mark active node mastered, log error extinction, reset k=0, and advance along CURRICULUM_DAG."""
        session = conn.execute(
            "SELECT active_node_id, failed_turns, regression_threshold FROM SESSIONS WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not session:
            raise ValueError(f"Session not found: {session_id}")

        current_node_id: str = session["active_node_id"]
        prior_failures: int = int(session["failed_turns"])
        threshold: int = int(session["regression_threshold"])

        current_node = conn.execute(
            "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
            (current_node_id,),
        ).fetchone()

        # Mark current node mastered and record extinguished misconceptions if user overcame prior failures
        extinguished_inc = 1 if prior_failures > 0 else 0
        conn.execute(
            """
            UPDATE USER_MASTERY
            SET status = 'mastered',
                attempts = attempts + 1,
                clean_passes = clean_passes + 1,
                misconceptions_extinguished = misconceptions_extinguished + ?,
                updated_at = datetime('now')
            WHERE session_id = ? AND node_id = ?
            """,
            (extinguished_inc, session_id, current_node_id),
        )

        # Find next unmastered node in difficulty order
        next_node = conn.execute(
            """
            SELECT c.*
            FROM CURRICULUM_DAG c
            LEFT JOIN USER_MASTERY m
                ON m.node_id = c.node_id AND m.session_id = ?
            WHERE c.difficulty_order > ?
              AND COALESCE(m.status, 'locked') != 'mastered'
            ORDER BY c.difficulty_order ASC
            LIMIT 1
            """,
            (session_id, current_node["difficulty_order"] if current_node else 0),
        ).fetchone()

        if next_node:
            next_dict = dict(next_node)
            next_id = next_dict["node_id"]
            conn.execute(
                """
                UPDATE SESSIONS
                SET active_node_id = ?, failed_turns = 0, updated_at = datetime('now')
                WHERE session_id = ?
                """,
                (next_id, session_id),
            )
            conn.execute(
                """
                UPDATE USER_MASTERY
                SET status = 'active', updated_at = datetime('now')
                WHERE session_id = ? AND node_id = ?
                """,
                (session_id, next_id),
            )
            conn.execute(
                """
                INSERT INTO ADAPTIVE_EVENTS (
                    session_id, event_type, from_node_id, to_node_id, trigger_failed_turns, details
                )
                VALUES (?, 'ADVANCEMENT', ?, ?, ?, ?)
                """,
                (
                    session_id,
                    current_node_id,
                    next_id,
                    prior_failures,
                    f"Mastered {current_node_id} and advanced to {next_id}.",
                ),
            )
            return AdaptiveTransition(
                transition_type="ADVANCEMENT",
                previous_node_id=current_node_id,
                active_node_id=next_id,
                failed_turns=0,
                regression_threshold=threshold,
                note=None,
                active_node_name=next_dict["concept_name"],
                advanced_to_node=next_dict,
            )

        # Final node mastered
        conn.execute(
            "UPDATE SESSIONS SET failed_turns = 0, updated_at = datetime('now') WHERE session_id = ?",
            (session_id,),
        )
        return AdaptiveTransition(
            transition_type="MASTERED_FINAL",
            previous_node_id=current_node_id,
            active_node_id=current_node_id,
            failed_turns=0,
            regression_threshold=threshold,
            note=None,
            active_node_name=current_node["concept_name"] if current_node else current_node_id,
        )
