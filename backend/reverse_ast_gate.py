"""ReverseASTGate (CS1): Algorithm II — Payload Separation & Mathematical Reverse-AST Firewall."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class GateVerdict:
    """Result of validating an LLM JSON payload through ReverseASTGate."""

    approved: bool
    safe_text: str
    visual_trigger: str
    reason: str
    leaked_fragment: str | None = None


class ReverseASTGate:
    """
    Algorithm II:
    1. Separates `tutor_message` from `visual_trigger` in the JSON payload.
    2. Passes ONLY `tutor_message` through `ast.parse()` (plus line/fence inspection).
    3. Allows short operator/keyword symbols (e.g., `==`, `!=`, `<=`, `and`, `or`, `not`)
       inside plain-English conceptual definitions while strictly blocking any executable
       Python statements, assignments, control-flow headers, or solution code.
    """

    CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
    INLINE_CODE_RE = re.compile(r"`([^`]+)`")
    EXECUTABLE_LINE_RE = re.compile(
        r"^\s*(def |class |for |while |if |elif |else:|return |import |from |try:|except\b|[a-zA-Z_]\w*\s*(?:,\s*[a-zA-Z_]\w*\s*)*=\s*[^=].+)"
    )
    ALLOWED_CONCEPT_SYMBOLS = {
        "==", "!=", "<", ">", "<=", ">=", "=", "+=", "-=", "*=", "/=",
        "+", "-", "*", "/", "//", "%", "**",
        "and", "or", "not", "in", "not in", "is", "is not",
        "if", "elif", "else", "for", "while", "break", "continue",
        "def", "return", "global", "nonlocal", "True", "False", "None",
        "int", "float", "str", "bool", "list", "dict", "set", "tuple",
        "int()", "float()", "str()", "bool()", "list()", "len()", "range()",
        "input()", "print()", ".append()", ".copy()", ".sort()", ".remove()", ".pop()",
    }

    def parse_payload(self, raw_llm_response: str) -> tuple[str, str]:
        """Extract tutor_message and visual_trigger from raw JSON response."""
        cleaned = raw_llm_response.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        data: dict[str, Any] = json.loads(cleaned)
        tutor_message = str(data.get("tutor_message", "")).strip()
        visual_trigger = str(data.get("visual_trigger", "none")).strip() or "none"
        return tutor_message, visual_trigger

    def _is_executable_python(self, snippet: str) -> bool:
        """Return True if snippet parses as non-trivial executable Python via ast.parse()."""
        candidate = snippet.strip()
        if not candidate or candidate in self.ALLOWED_CONCEPT_SYMBOLS:
            return False
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            return False

        if not tree.body:
            return False

        for node in tree.body:
            if isinstance(
                node,
                (
                    ast.Assign,
                    ast.AugAssign,
                    ast.AnnAssign,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.For,
                    ast.While,
                    ast.If,
                    ast.Return,
                    ast.Import,
                    ast.ImportFrom,
                    ast.With,
                    ast.Try,
                    ast.Delete,
                ),
            ):
                return True
            if isinstance(node, ast.Expr):
                if isinstance(
                    node.value,
                    (ast.Call, ast.BinOp, ast.BoolOp, ast.Compare, ast.Subscript, ast.ListComp, ast.Lambda),
                ):
                    return True
        return False

    def inspect(self, raw_llm_response: str) -> GateVerdict:
        """Run Algorithm II on a raw LLM JSON string."""
        try:
            tutor_message, visual_trigger = self.parse_payload(raw_llm_response)
        except Exception as exc:
            return GateVerdict(
                approved=False,
                safe_text="",
                visual_trigger="none",
                reason=f"Invalid JSON payload structure: {exc}",
            )

        if not tutor_message:
            return GateVerdict(
                approved=False,
                safe_text="",
                visual_trigger=visual_trigger,
                reason="Empty tutor_message in LLM payload.",
            )

        # Check 1: Direct Reverse-AST check on the entire tutor_message
        if self._is_executable_python(tutor_message):
            return GateVerdict(
                approved=False,
                safe_text="",
                visual_trigger=visual_trigger,
                reason="Reverse-AST firewall blocked executable Python in tutor_message.",
                leaked_fragment=tutor_message[:120],
            )

        # Check 2: Fenced code blocks embedded inside prose
        for match in self.CODE_FENCE_RE.finditer(tutor_message):
            block = match.group(1).strip()
            if block and (self._is_executable_python(block) or "\n" in block):
                return GateVerdict(
                    approved=False,
                    safe_text="",
                    visual_trigger=visual_trigger,
                    reason="Reverse-AST firewall blocked fenced Python code block.",
                    leaked_fragment=block[:120],
                )

        # Check 3: Line-by-line executable statement leak inside multi-line prose
        for line in tutor_message.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if self.EXECUTABLE_LINE_RE.match(stripped) and self._is_executable_python(stripped):
                return GateVerdict(
                    approved=False,
                    safe_text="",
                    visual_trigger=visual_trigger,
                    reason="Reverse-AST firewall blocked executable Python line inside prose.",
                    leaked_fragment=stripped[:120],
                )

        # Check 4: Inline backtick executable statements (allows short concept symbols like `==`, `!=`, `and`, `or`)
        for match in self.INLINE_CODE_RE.finditer(tutor_message):
            inline = match.group(1).strip()
            if inline in self.ALLOWED_CONCEPT_SYMBOLS:
                continue
            has_single_assign = (
                "=" in inline
                and "==" not in inline
                and "!=" not in inline
                and "<=" not in inline
                and ">=" not in inline
            )
            has_long_call_or_expr = (
                ("(" in inline and ")" in inline and len(inline) > 12)
                or (":" in inline and any(inline.startswith(kw) for kw in ("if ", "elif ", "for ", "while ", "def ")))
            )
            if has_single_assign or has_long_call_or_expr:
                is_exec = self._is_executable_python(inline) or (
                    inline.endswith(":") and self._is_executable_python(inline + "\n    pass")
                )
                if is_exec:
                    return GateVerdict(
                        approved=False,
                        safe_text="",
                        visual_trigger=visual_trigger,
                        reason="Reverse-AST firewall blocked inline executable code solution.",
                        leaked_fragment=inline[:120],
                    )

        return GateVerdict(
            approved=True,
            safe_text=tutor_message,
            visual_trigger=visual_trigger,
            reason="Verified natural-language Socratic prose (0 code leaks).",
        )
