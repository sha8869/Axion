"""DiagnosticLabEngine: Standalone custom-code misconception & DAG backtracking pipeline (Ollama-first)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from backend.ast_extractor import ASTExtractor
from backend.llm_adapter import DEFAULT_LLM_MODEL, LLMAdapter
from backend.reverse_ast_gate import ReverseASTGate
from backend.seed_db import SHORT_CONCEPT_NAMES
from backend.taxonomy_matcher import TaxonomyMatcher

# Fallback conceptual diagnostic bank (used ONLY when Deterministic Mode is selected or Ollama is offline)
CONCEPT_DIAGNOSTIC_BANK: dict[str, dict[str, Any]] = {
    "N01_VARS_ASSIGN": {
        "question": "When Python executes a new assignment to a variable name that already holds a value, what happens to the previous value?",
        "options": [
            "The variable overwrites its previous binding and now refers only to the new value.",
            "The variable stores a running history of every value ever assigned to it.",
            "Python refuses to overwrite the variable until the old value is printed.",
            "Both the old and new values are automatically merged together.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["overwrite", "replace", "new value", "single", "rebind", "lost"],
        "correct_feedback": "Exactly right—each variable name binds to one value at a time, and reassigning replaces the earlier binding.",
        "incorrect_feedback": "Not quite. Remember that a variable name only points to its most recent binding; assigning a new value replaces the old one immediately.",
    },
    "N02_TYPES_EXPRESSIONS": {
        "question": "Why does Python raise an error when you try to add text digits directly to a whole number with the plus operator?",
        "options": [
            "Python is strongly typed and requires explicit type conversion before combining text and numbers.",
            "Python automatically converts text into numbers only inside loops.",
            "The plus operator cannot be used with integers in Python.",
            "Text digits are automatically treated as zero during addition.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["convert", "type", "string", "number", "strongly", "int"],
        "correct_feedback": "Spot on—Python never silently guesses whether you want numeric addition or text joining, so explicit conversion is required.",
        "incorrect_feedback": "Close, but Python is strongly typed. Let's double-check the foundational concept of how variables store values first.",
    },
    "N03_BOOLEAN_CONDITIONALS": {
        "question": "In a compound `or` condition, how does Python evaluate the expression on the right-hand side of the word `or`?",
        "options": [
            "As its own independent truth test, where any non-empty text literal always evaluates to True.",
            "By automatically copying the equality comparison from the left-hand side.",
            "Only if the variable is an integer.",
            "By ignoring non-empty strings inside conditions.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["independent", "truthy", "true", "separate", "non-empty", "own"],
        "correct_feedback": "Exactly right—each side of `or` is evaluated as a standalone boolean expression, so a bare non-empty string is always truthy.",
        "incorrect_feedback": "Not quite—Python does not distribute an equality test across `or`. Let's check the prerequisite concept to solidify this.",
    },
    "N04_WHILE_LOOPS": {
        "question": "What must happen inside a `while` loop so that it does not run forever?",
        "options": [
            "The state tested by the loop condition must be updated (or exited via a guarded break) so the condition eventually becomes False.",
            "The loop condition automatically turns False after ten repetitions.",
            "Printing the loop variable is enough to decrease its value.",
            "The control variable must be reset to its starting value on every pass.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["update", "change", "false", "terminate", "modify", "break"],
        "correct_feedback": "Correct—a `while` loop re-checks its condition every round, so the loop body must move that state toward termination.",
        "incorrect_feedback": "Not quite—a `while` loop never changes its own condition automatically. Let's step back to the prerequisite concept.",
    },
    "N05_FOR_LOOPS_RANGE": {
        "question": "If you initialize an accumulator variable (such as a running total or a growing text string) INSIDE a `for` loop body instead of before the loop, what happens on each iteration?",
        "options": [
            "Its previous progress is wiped out and reset to the starting value on every pass, leaving only the last iteration's result.",
            "Python ignores the initialization after the first iteration.",
            "Each iteration automatically appends to the previous iteration's value anyway.",
            "The loop stops immediately after the first pass.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["reset", "wiped", "overwrite", "every", "before", "last"],
        "correct_feedback": "Exactly right—initializing an accumulator inside the loop erases prior iterations, so it must be initialized once before the loop starts.",
        "incorrect_feedback": "Not quite—every statement indented inside the loop runs again on every single pass. Let's step back to the prerequisite loop-state concept.",
    },
    "N06_LISTS_INDEXING": {
        "question": "When you call an in-place list method like appending or sorting, what value does the method return to the caller?",
        "options": [
            "It mutates the existing list directly in memory and returns None.",
            "It returns a brand-new copy of the list while leaving the original unchanged.",
            "It returns the new length of the list.",
            "It returns the last item added to the list.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["none", "in-place", "in place", "mutates", "directly", "memory"],
        "correct_feedback": "Spot on—in-place list methods change the list directly and hand back None, so assigning their return value wipes out the list reference.",
        "incorrect_feedback": "Not quite—in-place list methods return None rather than the modified list. Let's check the prerequisite concept.",
    },
    "N07_ALIASING_MUTABILITY": {
        "question": "When you assign an existing list variable directly to a second variable name, what happens in memory?",
        "options": [
            "Both variable names point to the exact same list object, so mutating one also changes the other.",
            "Python creates a completely independent duplicate list automatically.",
            "The original variable becomes read-only so it cannot change.",
            "Only the first element is shared between the two variables.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["same", "alias", "reference", "shared", "both", "point"],
        "correct_feedback": "Exactly right—direct assignment creates an alias to the same list object; an explicit copy is needed to keep them independent.",
        "incorrect_feedback": "Not quite—assignment in Python binds another name to the same list object rather than copying it. Let's review the prerequisite list concept.",
    },
    "N08_FUNCTIONS_RETURN": {
        "question": "If a function displays a computed result using `print` but has no `return` statement, what value does the caller receive?",
        "options": [
            "The caller receives None because printing only writes text to the screen.",
            "The caller receives the printed number automatically.",
            "The caller receives the printed output as a string.",
            "Python raises a syntax error if a function has no return.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["none", "screen", "console", "display", "return"],
        "correct_feedback": "Correct—displaying text to the screen does not send data back to the caller; only an explicit return hands a value back.",
        "incorrect_feedback": "Not quite—`print` and `return` serve completely different roles. Let's check the prerequisite concept first.",
    },
    "N09_SCOPE_LEGB": {
        "question": "Why does reading and reassigning an outer variable inside a function without passing it as a parameter (or declaring it global) cause an error?",
        "options": [
            "Assigning to a name inside a function makes Python treat it as a local variable for the entire function before it has a local value.",
            "Functions in Python can never read any variable defined outside them.",
            "Python deletes outer variables whenever a function is called.",
            "Outer variables can only be integers, not counters.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["local", "unbound", "parameter", "scope", "before", "global"],
        "correct_feedback": "Spot on—an assignment anywhere in a function body marks that name as local, so reading it before local assignment fails.",
        "incorrect_feedback": "Not quite—Python determines local vs. global scope at function compile time. Let's revisit the prerequisite function concept.",
    },
    "N10_RECURSION_BASE": {
        "question": "What role does a base case play in a recursive function?",
        "options": [
            "It provides a conditional stopping point that returns a direct result without making another recursive call.",
            "It forces the function to call itself at least ten times.",
            "It converts recursion automatically into a `while` loop.",
            "It stores global variables across calls.",
        ],
        "correct_index": 0,
        "rubric_keywords": ["stop", "terminat", "direct", "without", "base", "condition"],
        "correct_feedback": "Exactly right—without a conditional base case that returns directly, recursion never unwinds and hits the call-stack limit.",
        "incorrect_feedback": "Not quite—every recursive function needs a stopping condition that avoids further self-calls. Let's step back to the prerequisite scope concept.",
    },
}


class DiagnosticLabEngine:
    """
    Implements the standalone Code Diagnostic Lab flowchart with Ollama-first dynamic generation:
    Student UI -> Code Analysis (AST) -> Misconception Analysis & Mini-Goals Roadmap
    -> Check User's Understanding -> [No: Backtrack Using DAG -> Ask Prerequisite -> Repeat]
    -> [Yes: Update Knowledge State -> Target Understood? -> Final Feedback + Re-Verify Fix].
    """

    def __init__(
        self,
        extractor: ASTExtractor,
        matcher: TaxonomyMatcher,
        llm_adapter: LLMAdapter,
        gate: ReverseASTGate,
    ) -> None:
        self.extractor = extractor
        self.matcher = matcher
        self.llm_adapter = llm_adapter
        self.gate = gate

    def _get_dag_map(self, conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
        rows = conn.execute("SELECT * FROM CURRICULUM_DAG ORDER BY difficulty_order ASC").fetchall()
        return {r["node_id"]: dict(r) for r in rows}

    def _get_prereq_chain(self, dag_map: dict[str, dict[str, Any]], node_id: str) -> list[str]:
        chain: list[str] = []
        curr = node_id
        visited: set[str] = set()
        while curr and curr in dag_map and curr not in visited:
            visited.add(curr)
            chain.append(curr)
            curr = dag_map[curr].get("prerequisite_node_id")
        return chain

    def _build_question(
        self,
        node_id: str,
        problem_statement: str,
        raw_code: str,
        misconception_title: str | None = None,
        misconception_detail: str | None = None,
        misconception_line: int | None = None,
        is_backtrack: bool = False,
        model: str = DEFAULT_LLM_MODEL,
        use_fallback: bool = True,
    ) -> dict[str, Any]:
        short = SHORT_CONCEPT_NAMES.get(node_id, node_id)
        q_data = self.llm_adapter.generate_diagnostic_question(
            concept_short_name=short,
            problem_statement=problem_statement,
            submitted_code=raw_code,
            misconception_title=misconception_title or f"{short} Concept Check",
            model=model,
        )
        return {
            "node_id": node_id,
            "short_name": short,
            "question": q_data["question"],
            "options": q_data["options"],
            "correct_index": int(q_data["correct_index"]),
            "is_backtrack": is_backtrack,
            "llm_source": q_data.get("llm_source", f"ollama:{model}"),
        }

    def _build_mini_goals(
        self,
        target_node_id: str,
        prereq_node_id: str | None,
        problem_statement: str,
        misconception_title: str | None,
        misconception_line: int | None,
    ) -> list[dict[str, Any]]:
        target_short = SHORT_CONCEPT_NAMES.get(target_node_id, target_node_id)
        prob_preview = (problem_statement.strip()[:65] + "...") if len(problem_statement.strip()) > 65 else problem_statement.strip()
        line_hint = f" around line {misconception_line}" if misconception_line else ""

        goals: list[dict[str, Any]] = [
            {
                "step_order": 1,
                "node_id": target_node_id,
                "title": f"Trace {target_short} State",
                "description": f"Follow how values evolve{line_hint} while building: {prob_preview or 'your custom snippet'}.",
                "status": "understood",
            },
            {
                "step_order": 2,
                "node_id": target_node_id,
                "title": f"Master {target_short} Concept",
                "description": (
                    f"Diagnose why {misconception_title.lower()} breaks your expected output."
                    if misconception_title
                    else f"Verify your mental model of {target_short} in this code."
                ),
                "status": "active",
            },
        ]
        if prereq_node_id:
            prereq_short = SHORT_CONCEPT_NAMES.get(prereq_node_id, prereq_node_id)
            goals.append(
                {
                    "step_order": 3,
                    "node_id": prereq_node_id,
                    "title": f"Prerequisite ({prereq_short})",
                    "description": f"Available DAG backtrack target if {target_short} needs reinforcement.",
                    "status": "pending",
                }
            )
            final_order = 4
        else:
            final_order = 3

        goals.append(
            {
                "step_order": final_order,
                "node_id": target_node_id,
                "title": "Revise & Re-Verify Code",
                "description": "Apply your conceptual insight to update the code and pass static AST verification.",
                "status": "pending",
            }
        )
        return goals

    def start_session(
        self,
        conn: sqlite3.Connection,
        problem_statement: str,
        raw_code: str,
        llm_model: str = DEFAULT_LLM_MODEL,
        use_fallback: bool = False,
    ) -> dict[str, Any]:
        """Step 1–4 of Flowchart: Code Analysis -> Misconception Analysis -> Mini-Goals -> First Diagnostic Question."""
        dag_map = self._get_dag_map(conn)
        extraction = self.extractor.extract(raw_code)
        concepts_info = self.extractor.extract_concepts(raw_code)
        matches = self.matcher.match(extraction)
        primary = matches[0] if matches else None

        if primary:
            target_node_id = primary.node_id
            misc_id = primary.misconception_id
            misc_title = primary.title
            misc_detail = primary.matched_detail
            misc_line = primary.matched_line
        elif concepts_info["dag_nodes"]:
            target_node_id = concepts_info["dag_nodes"][-1]["node_id"]
            misc_id = None
            misc_title = (
                f"Syntax Issue ({extraction.syntax_error})"
                if not extraction.syntax_valid
                else f"{SHORT_CONCEPT_NAMES.get(target_node_id, target_node_id)} Behavior Check"
            )
            misc_detail = (
                extraction.syntax_error
                or f"No taxonomy bug flagged; verifying conceptual understanding of {SHORT_CONCEPT_NAMES.get(target_node_id, target_node_id)}."
            )
            misc_line = extraction.syntax_error_line
        else:
            target_node_id = "N01_VARS_ASSIGN"
            misc_id = None
            misc_title = f"Syntax Issue ({extraction.syntax_error})" if not extraction.syntax_valid else "Code Structure Check"
            misc_detail = extraction.syntax_error or "Reviewing foundational variable and statement structure."
            misc_line = extraction.syntax_error_line

        prereq_id = dag_map.get(target_node_id, {}).get("prerequisite_node_id")
        diag_id = str(uuid.uuid4())
        question = self._build_question(
            node_id=target_node_id,
            problem_statement=problem_statement.strip() or "Custom Python Code Diagnosis",
            raw_code=raw_code,
            misconception_title=misc_title if primary else None,
            misconception_detail=misc_detail,
            misconception_line=misc_line if primary else None,
            is_backtrack=False,
            model=llm_model,
            use_fallback=use_fallback,
        )
        goals = self._build_mini_goals(
            target_node_id=target_node_id,
            prereq_node_id=prereq_id,
            problem_statement=problem_statement,
            misconception_title=misc_title if primary else None,
            misconception_line=misc_line,
        )

        conn.execute(
            """
            INSERT INTO DIAGNOSTIC_SESSIONS (
                diagnostic_session_id, problem_statement, submitted_code,
                detected_concepts_json, target_node_id, current_check_node_id,
                misconception_id, misconception_title, misconception_detail, misconception_line,
                status, understood_nodes_json, backtrack_history_json,
                current_question_json, final_feedback_json, llm_model, use_fallback
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'diagnosing', '[]', '[]', ?, '{}', ?, ?)
            """,
            (
                diag_id,
                problem_statement.strip() or "Custom Python Code Diagnosis",
                raw_code,
                json.dumps(concepts_info),
                target_node_id,
                target_node_id,
                misc_id,
                misc_title,
                misc_detail,
                misc_line,
                json.dumps(question),
                llm_model,
                1 if use_fallback else 0,
            ),
        )

        for g in goals:
            conn.execute(
                """
                INSERT INTO DIAGNOSTIC_GOALS (
                    diagnostic_session_id, step_order, node_id, title, description, status
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (diag_id, g["step_order"], g["node_id"], g["title"], g["description"], g["status"]),
            )

        conn.execute(
            """
            INSERT INTO DIAGNOSTIC_LOGS (
                diagnostic_session_id, event_type, node_id, question_text, feedback_text, gate_status, leak_retries, llm_source
            )
            VALUES (?, 'ANALYSIS_STARTED', ?, ?, ?, 'APPROVED', 0, ?)
            """,
            (
                diag_id,
                target_node_id,
                question["question"],
                f"Identified target concept {SHORT_CONCEPT_NAMES.get(target_node_id, target_node_id)}: {misc_detail}",
                question.get("llm_source", "deterministic_fallback"),
            ),
        )

        return self.get_session_snapshot(conn, diag_id)

    def _build_final_feedback(
        self,
        conn: sqlite3.Connection,
        session_row: dict[str, Any],
        understood_nodes: list[str],
        backtrack_history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        target_id = session_row["target_node_id"]
        target_short = SHORT_CONCEPT_NAMES.get(target_id, target_id)
        misc_id = session_row.get("misconception_id")
        misc_line = session_row.get("misconception_line")

        tax_row = None
        if misc_id:
            r = conn.execute("SELECT * FROM AST_TAXONOMY WHERE misconception_id = ?", (misc_id,)).fetchone()
            if r:
                tax_row = dict(r)

        if tax_row:
            line_str = f" near line {misc_line}" if misc_line else ""
            likely_misc = (
                f"{tax_row['title']}{line_str}: {tax_row['misconception_description']} "
                f"({session_row.get('misconception_detail', '')})"
            )
            raw_hints = [
                tax_row["socratic_baseline"],
                f"Mental model to keep in mind: {tax_row['correct_mental_model']}",
            ]
        else:
            likely_misc = (
                session_row.get("misconception_detail")
                or f"Your code centers on {target_short}; double-check edge cases against your problem statement."
            )
            raw_hints = [
                f"Trace each step of your {target_short} logic using a small concrete input to verify every variable's final state.",
                "Confirm that initialization happens in the right scope before values are updated or returned.",
            ]

        safe_hints: list[str] = []
        for h in raw_hints:
            verdict = self.gate.inspect(json.dumps({"tutor_message": h, "visual_trigger": "final_hint"}))
            if verdict.approved:
                safe_hints.append(verdict.safe_text)
            else:
                safe_hints.append(
                    f"Trace your {target_short} logic step by step in plain English and check where the state diverges from your goal."
                )

        practice_task = (
            f"Revise your snippet below to resolve the {target_short} issue for "
            f"\"{session_row['problem_statement']}\" without changing your intended goal, then click Re-Verify Fix."
        )

        understood_names = [SHORT_CONCEPT_NAMES.get(n, n) for n in understood_nodes]
        backtracked_names = [SHORT_CONCEPT_NAMES.get(b["to_node_id"], b["to_node_id"]) for b in backtrack_history]
        progress_update = (
            f"Target concept understood: {target_short}. "
            f"Concepts verified ({len(understood_names)}): {', '.join(understood_names) or target_short}."
            + (
                f" Prerequisites reinforced via DAG backtrack: {', '.join(dict.fromkeys(backtracked_names))}."
                if backtracked_names
                else " Cleared directly without needing prerequisite backtracking."
            )
        )

        return self.llm_adapter.generate_diagnostic_final_feedback(
            problem_statement=session_row["problem_statement"],
            submitted_code=session_row["submitted_code"],
            target_short_name=target_short,
            misconception_title=session_row.get("misconception_title") or target_short,
            misconception_detail=session_row.get("misconception_detail") or likely_misc,
            understood_short_names=understood_names or [target_short],
            model=session_row["llm_model"],
        )

    def submit_answer(
        self,
        conn: sqlite3.Connection,
        diagnostic_session_id: str,
        user_answer: str = "",
        selected_option_index: int | None = None,
    ) -> dict[str, Any]:
        """Step 5–6 of Flowchart: Grade answer -> Backtrack using DAG on NO, or Update Knowledge State & Final Feedback on YES."""
        row = conn.execute(
            "SELECT * FROM DIAGNOSTIC_SESSIONS WHERE diagnostic_session_id = ?",
            (diagnostic_session_id,),
        ).fetchone()
        if not row:
            raise ValueError("Diagnostic session not found")

        sess = dict(row)
        dag_map = self._get_dag_map(conn)
        current_node_id: str = sess["current_check_node_id"]
        target_node_id: str = sess["target_node_id"]
        question = json.loads(sess["current_question_json"] or "{}")
        understood_nodes: list[str] = json.loads(sess["understood_nodes_json"] or "[]")
        backtrack_history: list[dict[str, Any]] = json.loads(sess["backtrack_history_json"] or "[]")

        eval_res = self.llm_adapter.evaluate_diagnostic_answer(
            question=question.get("question", ""),
            concept_name=SHORT_CONCEPT_NAMES.get(current_node_id, current_node_id),
            expected_keywords=[],
            user_answer=user_answer,
            selected_option_index=selected_option_index,
            correct_option_index=int(question.get("correct_index", 0)),
            model=sess["llm_model"],
        )

        display_answer = (
            question["options"][selected_option_index]
            if selected_option_index is not None and 0 <= selected_option_index < len(question.get("options", []))
            else user_answer
        )

        if not eval_res.is_correct:
            prereq_id = dag_map.get(current_node_id, {}).get("prerequisite_node_id")
            if prereq_id and prereq_id not in understood_nodes:
                next_check_id = prereq_id
                backtrack_history.append(
                    {
                        "from_node_id": current_node_id,
                        "to_node_id": prereq_id,
                        "from_short": SHORT_CONCEPT_NAMES.get(current_node_id, current_node_id),
                        "to_short": SHORT_CONCEPT_NAMES.get(prereq_id, prereq_id),
                        "reason": f"Answer on {SHORT_CONCEPT_NAMES.get(current_node_id, current_node_id)} indicated a gap; checking prerequisite {SHORT_CONCEPT_NAMES.get(prereq_id, prereq_id)}.",
                    }
                )
                new_status = "backtracking"
                conn.execute(
                    """
                    UPDATE DIAGNOSTIC_GOALS
                    SET status = 'backtracking', updated_at = datetime('now')
                    WHERE diagnostic_session_id = ? AND step_order = 2
                    """,
                    (diagnostic_session_id,),
                )
                conn.execute(
                    """
                    UPDATE DIAGNOSTIC_GOALS
                    SET status = 'active', node_id = ?,
                        title = ?,
                        description = ?,
                        updated_at = datetime('now')
                    WHERE diagnostic_session_id = ? AND step_order = 3
                    """,
                    (
                        prereq_id,
                        f"Backtrack: {SHORT_CONCEPT_NAMES.get(prereq_id, prereq_id)}",
                        f"Reinforcing prerequisite {SHORT_CONCEPT_NAMES.get(prereq_id, prereq_id)} before re-checking {SHORT_CONCEPT_NAMES.get(target_node_id, target_node_id)}.",
                        diagnostic_session_id,
                    ),
                )
                next_q = self._build_question(
                    prereq_id,
                    problem_statement=sess["problem_statement"],
                    raw_code=sess["submitted_code"],
                    is_backtrack=True,
                    model=sess["llm_model"],
                    use_fallback=bool(sess["use_fallback"]),
                )
                event_type = "DAG_BACKTRACK"
            else:
                next_check_id = current_node_id
                new_status = "diagnosing"
                next_q = self._build_question(
                    current_node_id,
                    problem_statement=sess["problem_statement"],
                    raw_code=sess["submitted_code"],
                    is_backtrack=(current_node_id != target_node_id),
                    model=sess["llm_model"],
                    use_fallback=bool(sess["use_fallback"]),
                )
                event_type = "REASSESS"

            conn.execute(
                """
                UPDATE DIAGNOSTIC_SESSIONS
                SET current_check_node_id = ?, status = ?,
                    backtrack_history_json = ?, current_question_json = ?,
                    updated_at = datetime('now')
                WHERE diagnostic_session_id = ?
                """,
                (
                    next_check_id,
                    new_status,
                    json.dumps(backtrack_history),
                    json.dumps(next_q),
                    diagnostic_session_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO DIAGNOSTIC_LOGS (
                    diagnostic_session_id, event_type, node_id, question_text,
                    user_answer, is_correct, feedback_text, gate_status, leak_retries, llm_source
                )
                VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    diagnostic_session_id,
                    event_type,
                    current_node_id,
                    question.get("question", ""),
                    display_answer,
                    eval_res.feedback_text,
                    eval_res.gate_status,
                    eval_res.leak_retries,
                    eval_res.llm_source,
                ),
            )
            return {
                "is_correct": False,
                "action": event_type,
                "feedback_text": eval_res.feedback_text,
                "snapshot": self.get_session_snapshot(conn, diagnostic_session_id),
            }

        if current_node_id not in understood_nodes:
            understood_nodes.append(current_node_id)

        target_understood = target_node_id in understood_nodes

        if not target_understood:
            chain = self._get_prereq_chain(dag_map, target_node_id)
            if current_node_id in chain:
                idx = chain.index(current_node_id)
                next_check_id = chain[max(0, idx - 1)]
            else:
                next_check_id = target_node_id

            conn.execute(
                """
                UPDATE DIAGNOSTIC_GOALS
                SET status = 'understood', updated_at = datetime('now')
                WHERE diagnostic_session_id = ? AND step_order = 3
                """,
                (diagnostic_session_id,),
            )
            conn.execute(
                """
                UPDATE DIAGNOSTIC_GOALS
                SET status = 'active', updated_at = datetime('now')
                WHERE diagnostic_session_id = ? AND step_order = 2
                """,
                (diagnostic_session_id,),
            )

            next_q = self._build_question(
                next_check_id,
                problem_statement=sess["problem_statement"],
                raw_code=sess["submitted_code"],
                misconception_title=sess.get("misconception_title") if next_check_id == target_node_id else None,
                misconception_detail=sess.get("misconception_detail") if next_check_id == target_node_id else None,
                misconception_line=sess.get("misconception_line") if next_check_id == target_node_id else None,
                is_backtrack=(next_check_id != target_node_id),
                model=sess["llm_model"],
                use_fallback=bool(sess["use_fallback"]),
            )
            conn.execute(
                """
                UPDATE DIAGNOSTIC_SESSIONS
                SET current_check_node_id = ?, status = 'diagnosing',
                    understood_nodes_json = ?, current_question_json = ?,
                    updated_at = datetime('now')
                WHERE diagnostic_session_id = ?
                """,
                (
                    next_check_id,
                    json.dumps(understood_nodes),
                    json.dumps(next_q),
                    diagnostic_session_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO DIAGNOSTIC_LOGS (
                    diagnostic_session_id, event_type, node_id, question_text,
                    user_answer, is_correct, feedback_text, gate_status, leak_retries, llm_source
                )
                VALUES (?, 'PREREQ_UNDERSTOOD', ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    diagnostic_session_id,
                    current_node_id,
                    question.get("question", ""),
                    display_answer,
                    eval_res.feedback_text,
                    eval_res.gate_status,
                    eval_res.leak_retries,
                    eval_res.llm_source,
                ),
            )
            return {
                "is_correct": True,
                "action": "RETURN_TO_TARGET",
                "feedback_text": eval_res.feedback_text,
                "snapshot": self.get_session_snapshot(conn, diagnostic_session_id),
            }

        final_feedback = self._build_final_feedback(conn, sess, understood_nodes, backtrack_history)
        conn.execute(
            """
            UPDATE DIAGNOSTIC_GOALS
            SET status = 'understood', updated_at = datetime('now')
            WHERE diagnostic_session_id = ? AND step_order IN (1, 2, 3) AND title NOT LIKE 'Revise%'
            """,
            (diagnostic_session_id,),
        )
        conn.execute(
            """
            UPDATE DIAGNOSTIC_GOALS
            SET status = 'active', updated_at = datetime('now')
            WHERE diagnostic_session_id = ? AND title LIKE 'Revise%'
            """,
            (diagnostic_session_id,),
        )
        conn.execute(
            """
            UPDATE DIAGNOSTIC_SESSIONS
            SET status = 'completed',
                understood_nodes_json = ?,
                final_feedback_json = ?,
                updated_at = datetime('now')
            WHERE diagnostic_session_id = ?
            """,
            (
                json.dumps(understood_nodes),
                json.dumps(final_feedback),
                diagnostic_session_id,
            ),
        )
        conn.execute(
            """
            INSERT INTO DIAGNOSTIC_LOGS (
                diagnostic_session_id, event_type, node_id, question_text,
                user_answer, is_correct, feedback_text, gate_status, leak_retries, llm_source
            )
            VALUES (?, 'TARGET_UNDERSTOOD', ?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (
                diagnostic_session_id,
                current_node_id,
                question.get("question", ""),
                display_answer,
                eval_res.feedback_text,
                eval_res.gate_status,
                eval_res.leak_retries,
                eval_res.llm_source,
            ),
        )
        return {
            "is_correct": True,
            "action": "FINAL_FEEDBACK",
            "feedback_text": eval_res.feedback_text,
            "final_feedback": final_feedback,
            "snapshot": self.get_session_snapshot(conn, diagnostic_session_id),
        }

    def verify_fix(
        self,
        conn: sqlite3.Connection,
        diagnostic_session_id: str,
        revised_code: str,
    ) -> dict[str, Any]:
        """Re-verify the user's revised custom code via static ASTExtractor + TaxonomyMatcher."""
        row = conn.execute(
            "SELECT * FROM DIAGNOSTIC_SESSIONS WHERE diagnostic_session_id = ?",
            (diagnostic_session_id,),
        ).fetchone()
        if not row:
            raise ValueError("Diagnostic session not found")

        extraction = self.extractor.extract(revised_code)
        matches = self.matcher.match(extraction)
        primary = matches[0] if matches else None

        is_fixed = extraction.syntax_valid and primary is None
        if is_fixed:
            msg = (
                "Fix verified cleanly via static AST inspection—zero structural misconceptions remain. "
                "All mini-goals for this custom code session are complete."
            )
            conn.execute(
                """
                UPDATE DIAGNOSTIC_SESSIONS
                SET submitted_code = ?, status = 'verified', updated_at = datetime('now')
                WHERE diagnostic_session_id = ?
                """,
                (revised_code, diagnostic_session_id),
            )
            conn.execute(
                """
                UPDATE DIAGNOSTIC_GOALS
                SET status = 'understood', updated_at = datetime('now')
                WHERE diagnostic_session_id = ?
                """,
                (diagnostic_session_id,),
            )
        elif primary:
            msg = (
                f"Almost there—static analysis still detects {primary.title} near line {primary.matched_line}. "
                f"{primary.socratic_baseline}"
            )
        else:
            msg = (
                f"Python could not parse the revised snippet ({extraction.syntax_error}). "
                "Check indentation, colons, and parentheses near that line."
            )

        verdict = self.gate.inspect(json.dumps({"tutor_message": msg, "visual_trigger": "verify_fix"}))
        safe_msg = verdict.safe_text if verdict.approved else msg

        conn.execute(
            """
            INSERT INTO DIAGNOSTIC_LOGS (
                diagnostic_session_id, event_type, node_id, user_answer, is_correct,
                feedback_text, gate_status, leak_retries, llm_source
            )
            VALUES (?, ?, ?, ?, ?, ?, 'APPROVED', 0, 'deterministic_fallback')
            """,
            (
                diagnostic_session_id,
                "FIX_VERIFIED" if is_fixed else "FIX_INCOMPLETE",
                row["target_node_id"],
                revised_code,
                1 if is_fixed else 0,
                safe_msg,
            ),
        )

        return {
            "verified": is_fixed,
            "message": safe_msg,
            "extraction": extraction.to_dict(),
            "primary_match": primary.to_dict() if primary else None,
            "snapshot": self.get_session_snapshot(conn, diagnostic_session_id),
        }

    def get_session_snapshot(self, conn: sqlite3.Connection, diagnostic_session_id: str) -> dict[str, Any]:
        row = conn.execute(
            "SELECT * FROM DIAGNOSTIC_SESSIONS WHERE diagnostic_session_id = ?",
            (diagnostic_session_id,),
        ).fetchone()
        if not row:
            raise ValueError("Diagnostic session not found")
        sess = dict(row)

        goals = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM DIAGNOSTIC_GOALS WHERE diagnostic_session_id = ? ORDER BY step_order ASC",
                (diagnostic_session_id,),
            ).fetchall()
        ]
        logs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM DIAGNOSTIC_LOGS WHERE diagnostic_session_id = ? ORDER BY log_id ASC",
                (diagnostic_session_id,),
            ).fetchall()
        ]
        chat_messages = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM CHAT_MESSAGES
                WHERE diagnostic_session_id = ?
                ORDER BY chat_id ASC
                LIMIT 60
                """,
                (diagnostic_session_id,),
            ).fetchall()
        ]

        return {
            "diagnostic_session_id": sess["diagnostic_session_id"],
            "problem_statement": sess["problem_statement"],
            "submitted_code": sess["submitted_code"],
            "detected_concepts": json.loads(sess["detected_concepts_json"] or "{}"),
            "target_node_id": sess["target_node_id"],
            "target_short_name": SHORT_CONCEPT_NAMES.get(sess["target_node_id"], sess["target_node_id"]),
            "current_check_node_id": sess["current_check_node_id"],
            "current_check_short_name": SHORT_CONCEPT_NAMES.get(sess["current_check_node_id"], sess["current_check_node_id"]),
            "misconception_id": sess["misconception_id"],
            "misconception_title": sess["misconception_title"],
            "misconception_detail": sess["misconception_detail"],
            "misconception_line": sess["misconception_line"],
            "status": sess["status"],
            "llm_model": sess["llm_model"],
            "use_fallback": bool(sess["use_fallback"]),
            "understood_nodes": json.loads(sess["understood_nodes_json"] or "[]"),
            "backtrack_history": json.loads(sess["backtrack_history_json"] or "[]"),
            "current_question": json.loads(sess["current_question_json"] or "{}"),
            "final_feedback": json.loads(sess["final_feedback_json"] or "{}"),
            "goals": goals,
            "logs": logs,
            "chat_messages": chat_messages,
        }
