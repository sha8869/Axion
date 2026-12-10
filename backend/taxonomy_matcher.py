"""TaxonomyMatcher (CS1): Matches ASTExtractor feature vectors against SQLite AST_TAXONOMY."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from backend.ast_extractor import ExtractionResult
from backend.database import db_session


@dataclass
class TaxonomyMatch:
    """Matched misconception entry plus strict Socratic context rules."""

    misconception_id: str
    node_id: str
    category: str
    title: str
    ast_target_pattern: str
    misconception_description: str
    correct_mental_model: str
    socratic_baseline: str
    visual_trigger: str
    severity: int
    source_reference: str
    matched_line: int
    matched_detail: str
    context_rules: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaxonomyMatcher:
    """Queries SQLite AST_TAXONOMY to bind structural feature vectors to pedagogical rules."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = db_path

    def match(
        self,
        extraction: ExtractionResult,
        active_node_id: str | None = None,
    ) -> list[TaxonomyMatch]:
        if not extraction.feature_vectors:
            return []

        patterns = [f.pattern for f in extraction.feature_vectors]
        placeholders = ",".join("?" for _ in patterns)

        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT misconception_id, node_id, category, title, ast_target_pattern,
                       misconception_description, correct_mental_model, socratic_baseline,
                       visual_trigger, severity, source_reference
                FROM AST_TAXONOMY
                WHERE ast_target_pattern IN ({placeholders})
                """,
                patterns,
            ).fetchall()

        row_by_pattern = {row["ast_target_pattern"]: dict(row) for row in rows}
        matches: list[TaxonomyMatch] = []

        for feat in extraction.feature_vectors:
            row = row_by_pattern.get(feat.pattern)
            if not row:
                continue
            context_rules = (
                f"Guide the learner using Socratic questioning only. "
                f"NEVER output executable Python code, assignments, or code blocks. "
                f"Focus on misconception '{row['title']}' at line {feat.line}: {feat.detail} "
                f"Steer the learner toward this mental model in plain English: {row['correct_mental_model']}"
            )
            matches.append(
                TaxonomyMatch(
                    misconception_id=row["misconception_id"],
                    node_id=row["node_id"],
                    category=row["category"],
                    title=row["title"],
                    ast_target_pattern=row["ast_target_pattern"],
                    misconception_description=row["misconception_description"],
                    correct_mental_model=row["correct_mental_model"],
                    socratic_baseline=row["socratic_baseline"],
                    visual_trigger=row["visual_trigger"],
                    severity=row["severity"],
                    source_reference=row["source_reference"],
                    matched_line=feat.line,
                    matched_detail=feat.detail,
                    context_rules=context_rules,
                )
            )

        # Prioritize matches belonging to the active DAG node, then highest severity
        matches.sort(
            key=lambda m: (
                0 if (active_node_id and m.node_id == active_node_id) else 1,
                -m.severity,
                m.matched_line,
            )
        )
        return matches
