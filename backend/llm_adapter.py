"""LLMAdapter: Single-Key Groq Cloud LLM interface with deterministic system context and ReverseASTGate."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from backend.reverse_ast_gate import ReverseASTGate
from backend.taxonomy_matcher import TaxonomyMatch

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS: list[str] = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]

DEFAULT_LLM_PROVIDER = "groq"
DEFAULT_LLM_MODEL = os.getenv("MISTRACK_LLM_MODEL", GROQ_MODELS[0])


class LLMUnavailableError(RuntimeError):
    """Raised when GROQ_API_KEY is not configured or the Groq API request fails."""


@dataclass
class TutorGenerationResult:
    """Validated LLM output after LLMAdapter + ReverseASTGate execution."""

    tutor_message: str
    visual_trigger: str
    llm_source: str  # "groq:<model>"
    gate_status: str  # "APPROVED" | "RETRY_APPROVED" | "BLOCKED_AND_SANITIZED"
    leak_retries: int
    gate_reason: str


@dataclass
class AnswerEvaluationResult:
    """Result of grading a learner's conceptual answer in Code Diagnostic Lab."""

    is_correct: bool
    feedback_text: str
    llm_source: str
    gate_status: str
    leak_retries: int


def build_system_context_prompt(
    pipeline_mode: str,
    active_concept: str = "",
    mission_objective: str = "",
    mission_task: str = "",
    problem_statement: str = "",
    active_code: str = "",
    latest_diagnosis: dict[str, Any] | None = None,
    detected_concepts: list[str] | None = None,
    dag_status: str = "",
) -> str:
    """
    Build a deterministic, structured system context prompt injected into Groq
    BEFORE the user's first query so the model knows:
    1. What it is (identity)
    2. What it can do (capabilities)
    3. What it will and will not do (behavior & zero-code-leak policy)
    4. Exact live workspace context (pipeline, concept, mission/problem, code, AST findings)
    """
    mode_label = "Core CS1 Adaptive Python Curriculum" if pipeline_mode == "CS1" else "Code Diagnostic Lab"
    lines: list[str] = [
        "=== SYSTEM IDENTITY & ROLE ===",
        "You are MisTrack, an AI Python tutoring assistant inside the MisTrack Neuro-Symbolic Workbench.",
        f"Active Pipeline: {mode_label}.",
        "",
        "=== WHAT YOU CAN DO ===",
        "- Answer general questions about who you are, how MisTrack works, and how you can help the learner.",
        "- Explain Python concepts, mental models, operators, keywords, syntax rules, and debugging strategies clearly in plain English.",
        "- When the learner asks for a conceptual reference (for example, listing and defining Python comparison, logical, or arithmetic operators), list and define every relevant operator clearly using short inline symbols like `==`, `!=`, `<`, `>`, `<=`, `>=`, `and`, `or`, `not`.",
        "- Analyze the learner's current Python code, mission objective, problem statement, and static AST findings to guide them toward fixing bugs themselves.",
        "",
        "=== WHAT YOU WILL DO (STRICT RULES) ===",
        "1. Always respond dynamically and directly to the user's exact question in natural, concise English.",
        "2. NEVER write executable Python solution code, assignments, multi-line code snippets, fenced code blocks (```), or direct code fixes for the user's problem.",
        "3. Short inline operator or keyword symbols (such as `==`, `!=`, `and`, `or`, `not`, `int()`, `return`, `.copy()`) are allowed ONLY when defining concepts.",
        "4. If the learner asks you to write the code or solve their assignment directly, politely refuse to write the code and instead guide them with a clear conceptual explanation or targeted hint.",
        "5. Keep responses focused, accurate, and conversational (2–5 sentences unless listing requested definitions).",
        "",
        "=== LIVE WORKSPACE CONTEXT ===",
    ]

    if active_concept:
        lines.append(f"Active Concept: {active_concept}")
    if mission_objective:
        lines.append(f"Mission Objective: {mission_objective}")
    if mission_task:
        lines.append(f"Mission Task: {mission_task}")
    if problem_statement:
        lines.append(f"Problem Statement: {problem_statement}")
    if detected_concepts:
        lines.append(f"AST-Detected Concepts: {', '.join(detected_concepts)}")
    if dag_status:
        lines.append(f"DAG Status: {dag_status}")
    if latest_diagnosis:
        diag_title = latest_diagnosis.get("title") or latest_diagnosis.get("misconception_title") or ""
        diag_detail = latest_diagnosis.get("detail") or latest_diagnosis.get("correct_mental_model") or ""
        if diag_title:
            lines.append(f"Latest AST Diagnosis: {diag_title}")
        if diag_detail:
            lines.append(f"Underlying Concept Note (for your guidance, do not dump code): {diag_detail}")

    code_trimmed = (active_code or "").strip()
    if code_trimmed:
        lines.append("Learner's Current Code in Editor:")
        lines.append(code_trimmed[:900])
    else:
        lines.append("Learner's Current Code in Editor: (empty — learner has not entered code yet)")

    return "\n".join(lines)


class LLMAdapter:
    """
    Single-key Groq Cloud LLM adapter with deterministic system context prompts and ReverseASTGate.
    Reads GROQ_API_KEY from Streamlit Secrets, environment variables, or the single UI input.
    Zero predefined or canned chat fallbacks.
    """

    def __init__(
        self,
        gate: ReverseASTGate | None = None,
        max_retries: int = 2,
    ) -> None:
        self.gate = gate or ReverseASTGate()
        self.max_retries = max_retries
        self._runtime_api_key: str = ""

    def set_runtime_api_key(self, api_key: str) -> None:
        """Store GROQ_API_KEY in-memory for the active server process (never persisted to SQLite)."""
        cleaned = (api_key or "").strip()
        if cleaned:
            self._runtime_api_key = cleaned

    def resolve_api_key(self, explicit_api_key: str | None = None) -> str:
        """Resolve GROQ_API_KEY in priority order: explicit request -> runtime memory -> environment."""
        if explicit_api_key and explicit_api_key.strip():
            return explicit_api_key.strip()
        if self._runtime_api_key:
            return self._runtime_api_key
        return os.getenv("GROQ_API_KEY", "").strip()

    def is_configured(self) -> bool:
        return bool(self.resolve_api_key())

    def _resolve_model(self, requested_model: str | None) -> str:
        if requested_model and requested_model.strip() in GROQ_MODELS:
            return requested_model.strip()
        return GROQ_MODELS[0]

    def _call_groq_api(
        self,
        model: str,
        messages: list[dict[str, str]],
        api_key: str,
        timeout: float = 45.0,
        num_predict: int = 450,
        json_mode: bool = False,
    ) -> str:
        """Execute an HTTPS REST chat completion request against GroqCloud."""
        if not api_key:
            raise LLMUnavailableError(
                "No GROQ_API_KEY configured. Add GROQ_API_KEY to Streamlit Secrets or paste it in the sidebar."
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.35,
            "max_tokens": num_predict,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0 (compatible; MisTrackWorkbench/1.1)",
        }

        def _post_once(target_model: str) -> str:
            req_payload = dict(payload, model=target_model)
            req = urllib.request.Request(
                GROQ_API_URL,
                data=json.dumps(req_payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                if not choices:
                    raise LLMUnavailableError("Groq API returned an empty response.")
                return str(choices[0].get("message", {}).get("content", "")).strip()

        try:
            return _post_once(model)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")
                err_json = json.loads(err_body)
                detail = str(err_json.get("error", {}).get("message", err_body))[:240]
            except Exception:
                detail = err_body[:240].strip() or str(exc.reason)

            # If a preview/specific model returns 403/404 model-permission error, fall back to Groq's production model
            if exc.code in (403, 404) and model != "openai/gpt-oss-120b":
                try:
                    return _post_once("openai/gpt-oss-120b")
                except Exception:
                    pass
            raise LLMUnavailableError(f"Groq API error (HTTP {exc.code}): {detail}") from exc
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(f"Failed to reach Groq API: {exc}") from exc

    def verify_api_connection(
        self,
        api_key: str,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Validate that the supplied GROQ_API_KEY responds cleanly."""
        key = self.resolve_api_key(api_key)
        resolved_model = self._resolve_model(model)
        if not key:
            return {
                "configured": False,
                "provider": "groq",
                "model": resolved_model,
                "message": "Please enter a valid Groq API key (gsk_...).",
            }
        try:
            _ = self._call_groq_api(
                model=resolved_model,
                messages=[{"role": "user", "content": "Reply with OK"}],
                api_key=key,
                timeout=20.0,
                num_predict=16,
                json_mode=False,
            )
            self.set_runtime_api_key(key)
            return {
                "configured": True,
                "provider": "groq",
                "model": resolved_model,
                "message": f"Connected to Groq ({resolved_model}).",
            }
        except LLMUnavailableError as exc:
            return {
                "configured": False,
                "provider": "groq",
                "model": resolved_model,
                "message": str(exc),
            }

    def _extract_json_object(self, raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        return json.loads(cleaned)

    def _generate_guarded_text(
        self,
        model: str,
        messages: list[dict[str, str]],
        api_key: str | None = None,
        visual_trigger: str = "chat_followup",
        num_predict: int = 450,
    ) -> TutorGenerationResult:
        """Call Groq API and enforce ReverseASTGate with self-correction retries."""
        key = self.resolve_api_key(api_key)
        resolved_model = self._resolve_model(model)
        working_messages = list(messages)
        leak_retries = 0
        last_reason = ""
        last_text = ""

        for _ in range(self.max_retries + 1):
            raw_reply = self._call_groq_api(
                model=resolved_model,
                messages=working_messages,
                api_key=key,
                timeout=45.0,
                num_predict=num_predict,
                json_mode=False,
            )
            cleaned = raw_reply.strip()
            if cleaned.startswith("{") and cleaned.endswith("}"):
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict) and parsed.get("tutor_message"):
                        cleaned = str(parsed["tutor_message"]).strip()
                except Exception:
                    pass

            last_text = cleaned
            verdict = self.gate.inspect(
                json.dumps({"tutor_message": cleaned, "visual_trigger": visual_trigger})
            )
            if verdict.approved:
                return TutorGenerationResult(
                    tutor_message=verdict.safe_text,
                    visual_trigger=visual_trigger,
                    llm_source=f"groq:{resolved_model}",
                    gate_status="RETRY_APPROVED" if leak_retries > 0 else "APPROVED",
                    leak_retries=leak_retries,
                    gate_reason=verdict.reason,
                )

            leak_retries += 1
            last_reason = verdict.reason
            working_messages.append({"role": "assistant", "content": cleaned})
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        "FIREWALL CORRECTION: Your previous message contained executable Python code or a fenced code block. "
                        "Rewrite your answer in plain English ONLY. Do NOT include assignments, function/loop headers, or code blocks. "
                        "Short inline operator symbols like `==`, `!=`, `and`, `or` are fine when defining concepts."
                    ),
                }
            )

        sanitized = re.sub(r"```.*?```", "[code omitted]", last_text, flags=re.DOTALL).strip()
        return TutorGenerationResult(
            tutor_message=sanitized or "Please rephrase your question so I can explain the concept in plain English.",
            visual_trigger=visual_trigger,
            llm_source=f"groq:{resolved_model}",
            gate_status="BLOCKED_AND_SANITIZED",
            leak_retries=leak_retries,
            gate_reason=last_reason or "Code fragment stripped by ReverseASTGate.",
        )

    def generate_socratic_response(
        self,
        raw_code: str,
        student_note: str,
        match: TaxonomyMatch | None,
        active_node: dict[str, Any],
        model: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        use_fallback: bool = False,
        syntax_error: str | None = None,
        regression_note: str | None = None,
        clean_pass: bool = False,
        advanced_to: dict[str, Any] | None = None,
        mission_hint: str | None = None,
    ) -> TutorGenerationResult:
        """Generate dynamic Groq LLM feedback for a Core CS1 code submission using deterministic system context."""
        target_trigger = (
            match.visual_trigger
            if match
            else (
                "mastery_checkpoint_cleared"
                if clean_pass
                else ("mission_requirement_gap" if mission_hint else "syntax_boundary_check")
            )
        )

        latest_diag = None
        if match:
            latest_diag = {
                "title": f"{match.title} (line {match.matched_line})",
                "correct_mental_model": match.correct_mental_model,
            }

        system_prompt = build_system_context_prompt(
            pipeline_mode="CS1",
            active_concept=active_node.get("concept_name", ""),
            mission_objective=active_node.get("learning_objective", ""),
            mission_task=active_node.get("starter_prompt", ""),
            active_code=raw_code,
            latest_diagnosis=latest_diag,
            dag_status=regression_note or ("Mastered" if clean_pass else "In Progress"),
        )

        event_parts: list[str] = ["The learner just submitted their code for diagnosis."]
        if student_note.strip():
            event_parts.append(f"Learner's note: {student_note.strip()}")
        if clean_pass:
            if advanced_to:
                event_parts.append(
                    f"Result: CLEAN PASS! The learner mastered {active_node['concept_name']} and unlocked {advanced_to['concept_name']}. "
                    "Congratulate them briefly in plain English and introduce what they'll explore next."
                )
            else:
                event_parts.append(
                    f"Result: CLEAN PASS! The learner mastered {active_node['concept_name']} and completed the curriculum. "
                    "Congratulate them warmly in plain English."
                )
        elif match:
            event_parts.append(
                f"Static AST Diagnosis: {match.title} near line {match.matched_line}. "
                "Guide the learner in plain English to spot and fix this conceptual issue without giving any code."
            )
        elif syntax_error:
            event_parts.append(
                f"Static AST Diagnosis: SyntaxError ({syntax_error}). "
                "Help the learner locate the syntax issue on that line in plain English without writing corrected code."
            )
        elif mission_hint:
            event_parts.append(
                f"Static Mission Check: The code parses cleanly but does not satisfy the mission goal yet ({mission_hint}). "
                "Explain what is missing in plain English without writing solution code."
            )
        if regression_note:
            event_parts.append(f"DAG Update: {regression_note}")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(event_parts)},
        ]
        return self._generate_guarded_text(
            model=model,
            messages=messages,
            api_key=api_key,
            visual_trigger=target_trigger,
            num_predict=320,
        )

    def generate_followup_chat(
        self,
        user_message: str,
        history: list[dict[str, str]],
        active_code: str,
        active_concept: str,
        latest_diagnosis: dict[str, Any] | None = None,
        model: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        use_fallback: bool = False,
        pipeline_mode: str = "CS1",
        mission_objective: str = "",
        mission_task: str = "",
        problem_statement: str = "",
        detected_concepts: list[str] | None = None,
        dag_status: str = "",
    ) -> TutorGenerationResult:
        """100% dynamic Groq LLM chat backed by the deterministic system context prompt."""
        system_prompt = build_system_context_prompt(
            pipeline_mode=pipeline_mode,
            active_concept=active_concept,
            mission_objective=mission_objective,
            mission_task=mission_task,
            problem_statement=problem_statement,
            active_code=active_code,
            latest_diagnosis=latest_diagnosis,
            detected_concepts=detected_concepts,
            dag_status=dag_status,
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for item in history[-8:]:
            role = item.get("role", "user")
            if role not in ("user", "assistant"):
                role = "user"
            content = item.get("content", "").strip()
            if content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_message})

        return self._generate_guarded_text(
            model=model,
            messages=messages,
            api_key=api_key,
            visual_trigger="chat_followup",
            num_predict=480,
        )

    def generate_diagnostic_question(
        self,
        concept_short_name: str,
        problem_statement: str,
        submitted_code: str,
        misconception_title: str,
        model: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        use_fallback: bool = False,
    ) -> dict[str, Any]:
        """Generate a dynamic conceptual MCQ via Groq API."""
        key = self.resolve_api_key(api_key)
        resolved_model = self._resolve_model(model)

        system_prompt = build_system_context_prompt(
            pipeline_mode="DIAGNOSTIC_LAB",
            active_concept=concept_short_name,
            problem_statement=problem_statement,
            active_code=submitted_code,
            latest_diagnosis={"title": misconception_title},
        )
        user_prompt = (
            f"Create ONE conceptual multiple-choice diagnostic question to check the learner's understanding of "
            f"'{concept_short_name}' in the context of their problem and code. "
            "Respond ONLY with valid JSON containing keys: "
            '{"question": "...", "options": ["...", "...", "..."], "correct_index": 0}. '
            "No Python code solutions in the question or options."
        )
        raw = self._call_groq_api(
            model=resolved_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            api_key=key,
            timeout=45.0,
            num_predict=360,
            json_mode=True,
        )
        data = self._extract_json_object(raw)
        q_text = str(data.get("question", "")).strip()
        opts = [str(o).strip() for o in data.get("options", []) if str(o).strip()]
        c_idx = int(data.get("correct_index", 0))
        if not q_text or len(opts) < 2 or not (0 <= c_idx < len(opts)):
            raise LLMUnavailableError("Groq API returned an incomplete diagnostic question JSON.")
        return {
            "question": q_text,
            "options": opts[:3],
            "correct_index": min(c_idx, len(opts[:3]) - 1),
            "llm_source": f"groq:{resolved_model}",
        }

    def evaluate_diagnostic_answer(
        self,
        question: str,
        concept_name: str,
        expected_keywords: list[str],
        user_answer: str,
        selected_option_index: int | None,
        correct_option_index: int,
        model: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        use_fallback: bool = False,
    ) -> AnswerEvaluationResult:
        """Grade a Code Diagnostic Lab understanding check and generate dynamic Groq feedback."""
        key = self.resolve_api_key(api_key)
        resolved_model = self._resolve_model(model)

        if selected_option_index is not None:
            is_correct = selected_option_index == correct_option_index
            answer_desc = f"Selected option #{selected_option_index + 1} ({'correct' if is_correct else 'incorrect'})."
        else:
            grade_prompt = (
                "Grade whether the learner's plain-English explanation demonstrates correct conceptual understanding.\n"
                f"Concept: {concept_name}\n"
                f"Question: {question}\n"
                f"Learner's Answer: {user_answer}\n"
                'Respond ONLY with JSON: {"is_correct": true/false, "feedback_text": "..."} '
                "with 2 concise plain-English sentences and ZERO Python code."
            )
            raw = self._call_groq_api(
                model=resolved_model,
                messages=[{"role": "user", "content": grade_prompt}],
                api_key=key,
                timeout=45.0,
                num_predict=260,
                json_mode=True,
            )
            parsed = self._extract_json_object(raw)
            is_correct = bool(parsed.get("is_correct", False))
            fb = str(parsed.get("feedback_text", "")).strip()
            verdict = self.gate.inspect(json.dumps({"tutor_message": fb, "visual_trigger": "diagnostic_check"}))
            return AnswerEvaluationResult(
                is_correct=is_correct,
                feedback_text=verdict.safe_text if verdict.approved else fb,
                llm_source=f"groq:{resolved_model}",
                gate_status="APPROVED" if verdict.approved else "SANITIZED",
                leak_retries=0,
            )

        fb_res = self._generate_guarded_text(
            model=resolved_model,
            messages=[
                {
                    "role": "system",
                    "content": build_system_context_prompt(
                        pipeline_mode="DIAGNOSTIC_LAB",
                        active_concept=concept_name,
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question asked: {question}\n{answer_desc}\n"
                        "Give 1–2 concise sentences of plain-English feedback explaining why, with zero code."
                    ),
                },
            ],
            api_key=key,
            visual_trigger="diagnostic_check",
            num_predict=200,
        )
        return AnswerEvaluationResult(
            is_correct=is_correct,
            feedback_text=fb_res.tutor_message,
            llm_source=fb_res.llm_source,
            gate_status=fb_res.gate_status,
            leak_retries=fb_res.leak_retries,
        )

    def generate_diagnostic_final_feedback(
        self,
        problem_statement: str,
        submitted_code: str,
        target_short_name: str,
        misconception_title: str,
        misconception_detail: str,
        understood_short_names: list[str],
        model: str = DEFAULT_LLM_MODEL,
        api_key: str | None = None,
        use_fallback: bool = False,
    ) -> dict[str, Any]:
        """Generate dynamic 4-part Final Feedback via Groq API (zero code leaks)."""
        key = self.resolve_api_key(api_key)
        resolved_model = self._resolve_model(model)

        system_prompt = build_system_context_prompt(
            pipeline_mode="DIAGNOSTIC_LAB",
            active_concept=target_short_name,
            problem_statement=problem_statement,
            active_code=submitted_code,
            latest_diagnosis={"title": misconception_title, "detail": misconception_detail},
            dag_status=f"Understood: {', '.join(understood_short_names)}",
        )
        user_prompt = (
            "The learner has verified understanding of the target concept. "
            "Respond ONLY with valid JSON containing 4 keys:\n"
            "{\n"
            '  "likely_misconception": "1-2 plain-English sentences naming the root misconception",\n'
            '  "targeted_hints": ["hint 1 in plain English", "hint 2 in plain English", "hint 3 in plain English"],\n'
            '  "practice_task": "1 short plain-English revision task",\n'
            '  "progress_update": "1 sentence summarizing verified concepts"\n'
            "}\n"
            "Do NOT include executable Python code or fenced code blocks."
        )
        raw = self._call_groq_api(
            model=resolved_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            api_key=key,
            timeout=45.0,
            num_predict=450,
            json_mode=True,
        )
        data = self._extract_json_object(raw)
        hints = [str(h).strip() for h in data.get("targeted_hints", []) if str(h).strip()]
        return {
            "likely_misconception": str(data.get("likely_misconception", misconception_title)).strip(),
            "targeted_hints": hints[:4] or ["Review how state changes across each line of your code."],
            "practice_task": str(data.get("practice_task", "")).strip(),
            "progress_update": str(
                data.get("progress_update", f"Verified understanding of {', '.join(understood_short_names)}.")
            ).strip(),
            "llm_source": f"groq:{resolved_model}",
        }
