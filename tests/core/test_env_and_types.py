"""Verify docs/env.json parity with EnvKey, portable evolve launcher, and plain Enums."""

from __future__ import annotations

import json
from pathlib import Path

from evolution.core._env import EnvKey, get_env, get_env_optional
from evolution.core.constraints import ArtifactType, ConstraintName
from evolution.core.dataset_builder import DatasetSplit
from evolution.core.external_importers import Difficulty, ImportSource
from evolution.skills.evolve_skill import EvalSource, OptimizerKind, ProposerKind, RunMode

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_env_json_matches_env_key_enum() -> None:
    env_doc = json.loads((REPO_ROOT / "docs" / "env.json").read_text(encoding="utf-8"))
    json_names = {entry["name"] for entry in env_doc["keys"]}
    enum_names = {key.value for key in EnvKey}
    assert json_names == enum_names


def test_env_helpers_read_environment(monkeypatch) -> None:
    monkeypatch.setenv("HERMES_AGENT_REPO", "/tmp/demo-repo")
    assert get_env_optional(EnvKey.HERMES_AGENT_REPO) == "/tmp/demo-repo"
    assert get_env(EnvKey.HERMES_AGENT_REPO) == "/tmp/demo-repo"
    monkeypatch.delenv("HERMES_AGENT_REPO")
    assert get_env_optional(EnvKey.HERMES_AGENT_REPO) is None
    assert get_env(EnvKey.HERMES_AGENT_REPO, "fallback") == "fallback"


def test_evolve_script_has_no_hardcoded_user_home() -> None:
    evolve_text = (REPO_ROOT / "evolve").read_text(encoding="utf-8")
    assert "/home/niteris" not in evolve_text
    assert "HERMES_HOME" in evolve_text
    assert "SE_SKILL_SOURCES" in evolve_text


def test_domain_enums_are_plain_enums() -> None:
    for enum_cls in (
        EnvKey,
        ArtifactType,
        ConstraintName,
        DatasetSplit,
        ImportSource,
        Difficulty,
        EvalSource,
        RunMode,
        OptimizerKind,
        ProposerKind,
    ):
        assert not issubclass(enum_cls, str), f"{enum_cls.__name__} must be a plain Enum"
