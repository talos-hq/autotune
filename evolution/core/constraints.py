"""Constraint validators for evolved artifacts.

Every candidate variant must pass ALL constraints before it can be
considered valid. Failed constraints = immediate rejection.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from evolution.core.config import EvolutionConfig


class ArtifactType(Enum):
    """Typed artifact kinds validated during evolution."""

    SKILL = "skill"
    TOOL_DESCRIPTION = "tool_description"
    PARAM_DESCRIPTION = "param_description"
    PROMPT_SECTION = "prompt_section"

    @classmethod
    def parse(cls, value: ArtifactType | str) -> ArtifactType | None:  # pyrighter: edge
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError:
            return None

    def to_wire(self) -> str:
        return self.value


class ConstraintName(Enum):
    """Machine-readable names for built-in constraint checks."""

    SIZE_LIMIT = "size_limit"
    GROWTH_LIMIT = "growth_limit"
    NON_EMPTY = "non_empty"
    SKILL_STRUCTURE = "skill_structure"
    TEST_SUITE = "test_suite"
    CONTENT_SHRINK = "content_shrink"

    def to_wire(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class ConstraintResult:
    """Result of constraint validation."""

    passed: bool
    constraint_name: str
    message: str
    details: Optional[str] = None


class ConstraintValidator:
    """Validates evolved artifacts against hard constraints."""

    def __init__(self, config: EvolutionConfig):
        self.config = config

    def validate_all(
        self,
        artifact_text: str,
        artifact_type: ArtifactType | str,
        baseline_text: Optional[str] = None,
    ) -> list[ConstraintResult]:
        """Run all applicable constraints. Returns list of results."""
        kind = ArtifactType.parse(artifact_type)
        results: list[ConstraintResult] = []

        # 1. Size limits
        results.append(self._check_size(artifact_text, kind))

        # 2. Growth limit (if baseline provided)
        if baseline_text:
            results.append(self._check_growth(artifact_text, baseline_text, kind))

        # 3. Non-empty
        results.append(self._check_non_empty(artifact_text))

        # 4. Structural integrity
        if kind is ArtifactType.SKILL:
            results.append(self._check_skill_structure(artifact_text))

        return results

    def run_test_suite(self, hermes_repo: Path) -> ConstraintResult:
        """Run the full hermes-agent test suite. Must pass 100%."""
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/", "-q", "--tb=no"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                cwd=str(hermes_repo),
            )

            if result.returncode == 0:
                return ConstraintResult(
                    passed=True,
                    constraint_name=ConstraintName.TEST_SUITE.to_wire(),
                    message="All tests passed",
                    details=result.stdout.strip().split("\n")[-1] if result.stdout else "",
                )
            last_lines = result.stdout.strip().split("\n")[-5:] if result.stdout else []
            return ConstraintResult(
                passed=False,
                constraint_name=ConstraintName.TEST_SUITE.to_wire(),
                message="Test suite failed",
                details="\n".join(last_lines),
            )
        except subprocess.TimeoutExpired:
            return ConstraintResult(
                passed=False,
                constraint_name=ConstraintName.TEST_SUITE.to_wire(),
                message="Test suite timed out (300s)",
            )
        except Exception as e:
            return ConstraintResult(
                passed=False,
                constraint_name=ConstraintName.TEST_SUITE.to_wire(),
                message=f"Failed to run tests: {e}",
            )

    def _size_limit_for(self, kind: ArtifactType | None) -> int:
        limits: dict[ArtifactType, int] = {
            ArtifactType.SKILL: self.config.max_skill_size,
            ArtifactType.TOOL_DESCRIPTION: self.config.max_tool_desc_size,
            ArtifactType.PARAM_DESCRIPTION: self.config.max_param_desc_size,
        }
        if kind is None:
            return self.config.max_skill_size
        return limits.get(kind, self.config.max_skill_size)

    def _check_size(self, text: str, artifact_type: ArtifactType | str | None) -> ConstraintResult:
        kind = None if artifact_type is None else ArtifactType.parse(artifact_type)
        size = len(text)
        limit = self._size_limit_for(kind)

        if size <= limit:
            return ConstraintResult(
                passed=True,
                constraint_name=ConstraintName.SIZE_LIMIT.to_wire(),
                message=f"Size OK: {size}/{limit} chars",
            )
        return ConstraintResult(
            passed=False,
            constraint_name=ConstraintName.SIZE_LIMIT.to_wire(),
            message=f"Size exceeded: {size}/{limit} chars ({size - limit} over)",
        )

    def _check_growth(
        self,
        text: str,
        baseline: str,
        artifact_type: ArtifactType | str | None,
    ) -> ConstraintResult:
        _ = artifact_type
        growth = (len(text) - len(baseline)) / max(1, len(baseline))
        max_growth = self.config.max_prompt_growth

        if growth <= max_growth:
            return ConstraintResult(
                passed=True,
                constraint_name=ConstraintName.GROWTH_LIMIT.to_wire(),
                message=f"Growth OK: {growth:+.1%} (max {max_growth:+.1%})",
            )
        return ConstraintResult(
            passed=False,
            constraint_name=ConstraintName.GROWTH_LIMIT.to_wire(),
            message=f"Growth exceeded: {growth:+.1%} (max {max_growth:+.1%})",
        )

    def _check_non_empty(self, text: str) -> ConstraintResult:
        if text.strip():
            return ConstraintResult(
                passed=True,
                constraint_name=ConstraintName.NON_EMPTY.to_wire(),
                message="Artifact is non-empty",
            )
        return ConstraintResult(
            passed=False,
            constraint_name=ConstraintName.NON_EMPTY.to_wire(),
            message="Artifact is empty",
        )

    def _check_skill_structure(self, text: str) -> ConstraintResult:
        """Check that a skill file has valid YAML frontmatter and markdown body."""
        has_frontmatter = text.strip().startswith("---")
        has_name = "name:" in text[:500] if has_frontmatter else False
        has_description = "description:" in text[:500] if has_frontmatter else False

        if has_frontmatter and has_name and has_description:
            return ConstraintResult(
                passed=True,
                constraint_name=ConstraintName.SKILL_STRUCTURE.to_wire(),
                message="Skill has valid frontmatter (name + description)",
            )
        missing: list[str] = []
        if not has_frontmatter:
            missing.append("YAML frontmatter (---)")
        if not has_name:
            missing.append("name field")
        if not has_description:
            missing.append("description field")
        return ConstraintResult(
            passed=False,
            constraint_name=ConstraintName.SKILL_STRUCTURE.to_wire(),
            message=f"Skill missing: {', '.join(missing)}",
        )
