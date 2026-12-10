"""End-to-end verification tests for MisTrack (Single-Key Groq API + Deterministic System Context + Static AST Engine)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.ast_extractor import ASTExtractor
from backend.dag_regression import DAGRegressionEngine
from backend.database import db_session
from backend.gateway import app, llm_adapter
from backend.llm_adapter import LLMAdapter, build_system_context_prompt
from backend.mission_validator import MissionValidator
from backend.reverse_ast_gate import ReverseASTGate
from backend.seed_db import CURRICULUM_NODES, seed_database
from backend.taxonomy_matcher import TaxonomyMatcher


class TestMisTrackGroq(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_mistrack.db"
        os.environ["MISTRACK_DB_PATH"] = str(self.db_path)
        self._saved_key = os.environ.pop("GROQ_API_KEY", None)
        llm_adapter._runtime_api_key = ""

        self.counts = seed_database(self.db_path)
        self.extractor = ASTExtractor()
        self.matcher = TaxonomyMatcher(self.db_path)
        self.validator = MissionValidator()
        self.gate = ReverseASTGate()
        self.dag = DAGRegressionEngine()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        if self._saved_key is not None:
            os.environ["GROQ_API_KEY"] = self._saved_key
        else:
            os.environ.pop("GROQ_API_KEY", None)
        llm_adapter._runtime_api_key = ""
        self._tmp.cleanup()

    def test_database_seeded_completely(self) -> None:
        self.assertEqual(self.counts["curriculum_nodes"], 10)
        self.assertEqual(self.counts["taxonomy_entries"], 28)

    def test_deterministic_system_context_prompt_before_first_query(self) -> None:
        prompt = build_system_context_prompt(
            pipeline_mode="DIAGNOSTIC_LAB",
            active_concept="For Loops",
            problem_statement="Random password generator",
            active_code="for i in range(8):\n    password = ''\n",
            detected_concepts=["Variables", "For Loops"],
        )
        self.assertIn("SYSTEM IDENTITY & ROLE", prompt)
        self.assertIn("WHAT YOU CAN DO", prompt)
        self.assertIn("WHAT YOU WILL DO", prompt)
        self.assertIn("Random password generator", prompt)
        self.assertIn("for i in range(8):", prompt)

    def test_missing_groq_key_returns_503_zero_canned_chat(self) -> None:
        sess = self.client.post("/api/sessions", json={"start_node_id": "N01_VARS_ASSIGN"}).json()
        sid = sess["session"]["session_id"]

        resp = self.client.post(
            "/api/chat",
            json={"session_id": sid, "user_message": "who are you?", "pipeline_mode": "CS1"},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["code"], "LLM_UNAVAILABLE")

    def test_single_groq_key_configure_and_both_pipeline_chats(self) -> None:
        with patch.object(LLMAdapter, "_call_groq_api", return_value="OK"):
            cfg = self.client.post(
                "/api/llm/configure",
                json={"api_key": "gsk_test_key", "model": "qwen/qwen3.8-27b", "verify": True},
            )
            self.assertEqual(cfg.status_code, 200)
            self.assertTrue(cfg.json()["configured"])

        health = self.client.get("/api/health").json()
        self.assertTrue(health["llm_configured"])
        self.assertEqual(health["llm_provider"], "groq")

        sess = self.client.post("/api/sessions", json={"start_node_id": "N03_BOOLEAN_CONDITIONALS"}).json()
        sid = sess["session"]["session_id"]

        captured: list[list[dict[str, str]]] = []

        def fake_groq(model, messages, api_key, **kwargs):
            captured.append(messages)
            return "I am MisTrack, your AI Python tutor. Python has 6 comparison operators (`==`, `!=`, `<`, `>`, `<=`, `>=`) and 3 logical operators (`and`, `or`, `not`)."

        with patch.object(LLMAdapter, "_call_groq_api", side_effect=fake_groq):
            r1 = self.client.post(
                "/api/chat",
                json={"session_id": sid, "user_message": "what are the conditional operators in python?", "pipeline_mode": "CS1"},
            )
            self.assertEqual(r1.status_code, 200)
            self.assertIn("==", r1.json()["tutor_message"])
            self.assertIn("groq:", r1.json()["llm_source"])
            self.assertIn("SYSTEM IDENTITY & ROLE", captured[-1][0]["content"])

            r2 = self.client.post(
                "/api/chat",
                json={
                    "session_id": sid,
                    "user_message": "who are you?",
                    "pipeline_mode": "DIAGNOSTIC_LAB",
                    "problem_statement": "Random password generator",
                    "raw_code": "for i in range(8):\n    password = ''\n",
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("Code Diagnostic Lab", captured[-1][0]["content"])
            self.assertIn("Random password generator", captured[-1][0]["content"])

    def test_false_pass_bug_fixed_across_all_10_nodes(self) -> None:
        trivial_code = "a = 10\nb = 20\n"
        for node in CURRICULUM_NODES:
            nid = node["node_id"]
            with self.subTest(node=nid):
                self.assertFalse(self.validator.validate(trivial_code, nid).satisfied)

        llm_adapter.set_runtime_api_key("gsk_test_key")
        sess = self.client.post("/api/sessions", json={"start_node_id": "N01_VARS_ASSIGN"}).json()
        sid = sess["session"]["session_id"]

        with patch.object(
            LLMAdapter,
            "_call_groq_api",
            return_value="Your code initializes both variables, but their values have not been swapped yet.",
        ):
            resp = self.client.post(
                "/api/analyze",
                json={"session_id": sid, "raw_code": trivial_code, "pipeline_mode": "CS1"},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["is_clean_pass"])
        self.assertFalse(body["mission_check"]["satisfied"])
        self.assertEqual(body["adaptive_transition"]["active_node_id"], "N01_VARS_ASSIGN")

    def test_valid_solutions_pass_all_10_nodes(self) -> None:
        valid_solutions: list[tuple[str, str]] = [
            ("N01_VARS_ASSIGN", "a = 10\nb = 20\ntemp = a\na = b\nb = temp\n"),
            ("N01_VARS_ASSIGN", "a = 10\nb = 20\na, b = b, a\n"),
            ("N02_TYPES_EXPRESSIONS", "age_text = '19'\nnext_age = int(age_text) + 5\n"),
            ("N03_BOOLEAN_CONDITIONALS", "choice = 'yes'\nif choice == 'yes' or choice == 'y':\n    status = 'accepted'\n"),
            ("N04_WHILE_LOOPS", "n = 5\nwhile n > 0:\n    print(n)\n    n -= 1\n"),
            ("N05_FOR_LOOPS_RANGE", "total = 0\nfor i in range(1, 6):\n    total += i\n"),
            ("N06_LISTS_INDEXING", "scores = [10, 20, 30]\nscores.append(40)\n"),
            ("N07_ALIASING_MUTABILITY", "original = [1, 2, 3]\nbackup = original.copy()\nbackup.append(99)\n"),
            ("N08_FUNCTIONS_RETURN", "def double_value(x):\n    return x * 2\n\nresult = double_value(7)\n"),
            ("N09_SCOPE_LEGB", "def increment(count):\n    return count + 1\n"),
            ("N10_RECURSION_BASE", "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n"),
        ]
        for nid, code in valid_solutions:
            with self.subTest(node=nid):
                ext = self.extractor.extract(code)
                self.assertTrue(ext.syntax_valid)
                self.assertEqual(len(self.matcher.match(ext, active_node_id=nid)), 0)
                self.assertTrue(self.validator.validate(code, nid).satisfied)

    def test_reverse_ast_gate_blocks_code_allows_inline_symbols(self) -> None:
        self.assertFalse(self.gate.inspect(json.dumps({"tutor_message": "a, b = b, a", "visual_trigger": "x"})).approved)
        self.assertFalse(
            self.gate.inspect(
                json.dumps({"tutor_message": "Use `if choice == 'yes' or choice == 'y':` here.", "visual_trigger": "x"})
            ).approved
        )
        conceptual = json.dumps(
            {
                "tutor_message": "Comparison operators include `==`, `!=`, `<`, `>`, `<=`, `>=` and logical operators `and`, `or`, `not`.",
                "visual_trigger": "chat_followup",
            }
        )
        self.assertTrue(self.gate.inspect(conceptual).approved)

    def test_code_diagnostic_lab_full_flowchart_with_groq(self) -> None:
        llm_adapter.set_runtime_api_key("gsk_test_key")
        buggy_code = (
            "import random\n"
            "chars = 'abc123XYZ'\n"
            "for i in range(8):\n"
            "    password = ''\n"
            "    password = password + random.choice(chars)\n"
            "print(password)\n"
        )
        q_for = json.dumps(
            {
                "question": "Why does password only keep one character after the loop finishes?",
                "options": [
                    "It is reset to an empty string inside every loop iteration.",
                    "random.choice only runs once per program.",
                    "Strings cannot be joined inside a loop.",
                ],
                "correct_index": 0,
            }
        )
        q_while = json.dumps(
            {
                "question": "Where should a loop state variable be initialized so it persists across iterations?",
                "options": [
                    "Once before the loop starts.",
                    "At the start of every loop iteration.",
                    "After the loop finishes.",
                ],
                "correct_index": 0,
            }
        )
        final_fb = json.dumps(
            {
                "likely_misconception": "The accumulator variable was reset inside the loop body on every pass.",
                "targeted_hints": [
                    "Move the initial empty string setup before the loop begins.",
                    "Keep only the update step inside the indented loop block.",
                ],
                "practice_task": "Update your snippet so all 8 characters accumulate, then click Re-Verify Fix.",
                "progress_update": "Verified understanding of While Loops and For Loops.",
            }
        )

        side_effects = [
            q_for,
            "Think about what happens to the variable at the top of each pass.",
            q_while,
            "Correct! Initializing before the loop preserves state across passes.",
            q_for,
            "Spot on! Resetting inside the loop erases prior characters.",
            final_fb,
        ]

        with patch.object(LLMAdapter, "_call_groq_api", side_effect=side_effects):
            start_resp = self.client.post(
                "/api/diagnostic/analyze",
                json={"problem_statement": "Random password generator", "raw_code": buggy_code},
            )
            self.assertEqual(start_resp.status_code, 200)
            did = start_resp.json()["diagnostic_session_id"]

            wrong = self.client.post(f"/api/diagnostic/sessions/{did}/answer", json={"selected_option_index": 2})
            self.assertEqual(wrong.json()["action"], "DAG_BACKTRACK")

            prereq_ok = self.client.post(f"/api/diagnostic/sessions/{did}/answer", json={"selected_option_index": 0})
            self.assertEqual(prereq_ok.json()["action"], "RETURN_TO_TARGET")

            target_ok = self.client.post(f"/api/diagnostic/sessions/{did}/answer", json={"selected_option_index": 0})
            self.assertEqual(target_ok.json()["action"], "FINAL_FEEDBACK")
            self.assertIn("groq:", target_ok.json()["final_feedback"]["llm_source"])

        fixed_code = (
            "import random\n"
            "chars = 'abc123XYZ'\n"
            "password = ''\n"
            "for i in range(8):\n"
            "    password = password + random.choice(chars)\n"
            "print(password)\n"
        )
        vresp = self.client.post(f"/api/diagnostic/sessions/{did}/verify", json={"revised_code": fixed_code})
        self.assertEqual(vresp.status_code, 200)
        self.assertTrue(vresp.json()["verified"])

    def test_dag_regression_and_core_endpoints(self) -> None:
        with db_session(self.db_path) as conn:
            conn.execute("INSERT INTO USERS (user_id, username, role) VALUES ('u1', 'Tester', 'student')")
            conn.execute(
                "INSERT INTO SESSIONS (session_id, user_id, pipeline_mode, active_node_id, failed_turns, regression_threshold) VALUES ('s1', 'u1', 'CS1', 'N03_BOOLEAN_CONDITIONALS', 0, 3)"
            )
            self.dag.initialize_session_mastery(conn, "s1", "N03_BOOLEAN_CONDITIONALS")
            self.dag.record_failure(conn, "s1", "M09_OR_TRUTHY_TRAP")
            self.dag.record_failure(conn, "s1", "M09_OR_TRUTHY_TRAP")
            t3 = self.dag.record_failure(conn, "s1", "M09_OR_TRUTHY_TRAP")
            self.assertEqual(t3.transition_type, "REGRESSION")
            self.assertEqual(t3.active_node_id, "N02_TYPES_EXPRESSIONS")

        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/health").status_code, 200)


if __name__ == "__main__":
    unittest.main()
