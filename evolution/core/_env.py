"""Typed environment access for autotune (hermes-agent-self-evolution).

This module is the sole authorized boundary for ``os.environ`` reads and writes
in Python code. Every key is declared in :class:`EnvKey` and mirrored in
``docs/env.json``.
"""

from __future__ import annotations

import os
from enum import Enum

__all__ = [
    "EnvKey",
    "get_env",
    "get_env_optional",
    "set_default_env",
]


class EnvKey(Enum):
    """Declared environment variable keys (mirrors ``docs/env.json``)."""

    HERMES_AGENT_REPO = "HERMES_AGENT_REPO"
    HERMES_HOME = "HERMES_HOME"
    HERMES_ENV_FILE = "HERMES_ENV_FILE"
    SE_SKILL_SOURCES = "SE_SKILL_SOURCES"
    SE_OPTIMIZER_MODEL = "SE_OPTIMIZER_MODEL"
    SE_EVAL_MODEL = "SE_EVAL_MODEL"
    SE_OVERLAY = "SE_OVERLAY"
    SE_WEEKLY_ITERATIONS = "SE_WEEKLY_ITERATIONS"
    SE_WEEKLY_NO_COMMIT = "SE_WEEKLY_NO_COMMIT"
    LINT_NO_CACHE = "LINT_NO_CACHE"
    OPENROUTER_API_KEY = "OPENROUTER_API_KEY"
    OPENAI_API_KEY = "OPENAI_API_KEY"


def get_env_optional(key: EnvKey) -> str | None:
    """Return ``os.environ.get(key.value)``."""
    return os.environ.get(key.value)


def get_env(key: EnvKey, default: str = "") -> str:
    """Return ``os.environ.get(key.value, default)``."""
    return os.environ.get(key.value, default)


def set_default_env(key: EnvKey, value: str) -> str:
    """Set ``key`` in ``os.environ`` only if unset and return the active value."""
    return os.environ.setdefault(key.value, value)
