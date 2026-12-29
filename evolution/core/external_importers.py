"""Import session data from external AI tools into golden eval datasets.

Bridges the gap between existing tool usage (Claude Code, GitHub Copilot)
and Hermes self-evolution by mining real session history for skill-relevant
evaluation examples. Solves the cold-start problem: new Hermes users don't
have golden datasets, but they do have session history from tools they
already use.

Supported sources:
  - Claude Code (~/.claude/history.jsonl) — user inputs only
  - GitHub Copilot (~/.copilot/session-state/*/events.jsonl) — full conversations
  - Hermes Agent (~/.hermes/sessions/*.json) — user + assistant + tool context

Usage as standalone CLI:
    python -m evolution.core.external_importers \\
        --source all --skill my-skill --dry-run

    python -m evolution.core.external_importers \\
        --source claude-code --skill my-skill --model openrouter/google/gemini-2.5-flash

Usage from evolve_skill.py:
    python -m evolution.skills.evolve_skill --skill my-skill --eval-source sessiondb
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Protocol

import click
import dspy
from rich.console import Console
from rich.progress import Progress

from evolution.core.dataset_builder import EvalDataset, EvalExample

console = Console()

# ── Typed Domain Enums & Records ──────────────────────────────────────────


class ImportSource(Enum):
    """Supported external session history sources."""

    CLAUDE_CODE = "claude-code"
    COPILOT = "copilot"
    HERMES = "hermes"

    @classmethod
    def parse(cls, value: ImportSource | str) -> ImportSource | None:  # pyrighter: edge
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError:
            return None

    def to_wire(self) -> str:
        return self.value


class _CliSourceChoice(Enum):
    """CLI ``--source`` flag options."""

    CLAUDE_CODE = "claude-code"
    COPILOT = "copilot"
    HERMES = "hermes"
    ALL = "all"

    @classmethod
    def parse(cls, value: str) -> _CliSourceChoice:  # pyrighter: edge
        try:
            return cls(value)
        except ValueError as err:
            raise ValueError(f"Unknown source choice: {value!r}") from err

    def to_wire(self) -> str:
        return self.value


class Difficulty(Enum):
    """Normalized difficulty levels for mined evaluation examples."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

    @classmethod
    def parse(cls, value: Difficulty | str | None) -> Difficulty | None:  # pyrighter: edge
        if value is None:
            return None
        if isinstance(value, Difficulty):
            return value
        normalized = value.strip().lower()
        try:
            return cls(normalized)
        except ValueError:
            return None

    def to_wire(self) -> str:
        return self.value


class _CopilotEventType(Enum):
    """Event kinds recognized in GitHub Copilot ``events.jsonl`` streams."""

    USER_MESSAGE = "user.message"
    ASSISTANT_MESSAGE = "assistant.message"

    @classmethod
    def parse(cls, raw: object) -> _CopilotEventType | None:  # pyrighter: edge
        if not isinstance(raw, str):
            return None
        try:
            return cls(raw)
        except ValueError:
            return None


class _HermesRole(Enum):
    """Message roles recognized in Hermes session JSON transcripts."""

    USER = "user"
    ASSISTANT = "assistant"

    @classmethod
    def parse(cls, raw: object) -> _HermesRole | None:  # pyrighter: edge
        if not isinstance(raw, str):
            return None
        try:
            return cls(raw)
        except ValueError:
            return None


@dataclass(frozen=True, slots=True)
class ImportedMessage:
    """Normalized message extracted from an external AI session source."""

    source: ImportSource
    task_input: str
    assistant_response: str = ""
    project: str = ""
    session_id: str = ""
    timestamp: int | float = 0


@dataclass(frozen=True, slots=True)
class ScoringResult:
    """Typed output of the LLM relevance scorer."""

    relevant: bool
    expected_behavior: str = ""
    difficulty: str = Difficulty.MEDIUM.to_wire()
    category: str = "general"


@dataclass(frozen=True, slots=True)
class ValidatedExample:
    """Validated and normalized fields ready to become an EvalExample."""

    task_input: str
    expected_behavior: str
    difficulty: Difficulty
    category: str

    def to_eval_example(self, source: ImportSource) -> EvalExample:
        return EvalExample(
            task_input=self.task_input,
            expected_behavior=self.expected_behavior,
            difficulty=self.difficulty.to_wire(),
            category=self.category,
            source=source.to_wire(),
        )


@dataclass(frozen=True, slots=True)
class _ClaudeHistoryEntry:
    display: str
    project: str
    session_id: str
    timestamp: int | float


@dataclass(frozen=True, slots=True)
class _CopilotEvent:
    event_type: _CopilotEventType | None
    content: str


@dataclass(frozen=True, slots=True)
class _HermesChatMessage:
    role: _HermesRole | None
    content: str


@dataclass(frozen=True, slots=True)
class _HermesSession:
    session_id: str
    messages: tuple[_HermesChatMessage, ...]


class _MessageImporter(Protocol):
    @staticmethod
    def extract_messages(limit: int = 0) -> list[ImportedMessage]: ...


@dataclass(frozen=True, slots=True)
class _ImporterSpec:
    label: str
    importer: type[_MessageImporter]


# ── Secret Detection ──────────────────────────────────────────────────────

# Patterns that indicate secrets — NEVER include these in datasets.
# Each pattern is intentionally anchored to known key formats to minimize
# false positives on normal prose.
SECRET_PATTERNS = re.compile(
    r"("
    r"sk-ant-api\S+"  # Anthropic API keys
    r"|sk-or-v1-\S+"  # OpenRouter API keys
    r"|sk-\S{20,}"  # Generic OpenAI-style keys (20+ chars after sk-)
    r"|ghp_\S+"  # GitHub personal access tokens
    r"|ghu_\S+"  # GitHub user tokens
    r"|xoxb-\S+"  # Slack bot tokens
    r"|xapp-\S+"  # Slack app tokens
    r"|ntn_\S+"  # Notion integration tokens
    r"|AKIA[0-9A-Z]{16}"  # AWS access key IDs
    r"|Bearer\s+\S{20,}"  # Bearer auth headers (20+ char tokens)
    r"|-----BEGIN\s+(RSA\s+)?PRIVATE\sKEY-----"  # PEM private keys
    r"|ANTHROPIC_API_KEY"  # Known env var names (exact match)
    r"|OPENAI_API_KEY"
    r"|OPENROUTER_API_KEY"
    r"|SLACK_BOT_TOKEN"
    r"|GITHUB_TOKEN"
    r"|AWS_SECRET_ACCESS_KEY"
    r"|DATABASE_URL"
    r"|\bpassword\s*[=:]\s*\S+"  # password assignments (password=xxx, password: xxx)
    r"|\bsecret\s*[=:]\s*\S+"  # secret assignments (secret=xxx, secret: xxx)
    r"|\btoken\s*[=:]\s*\S{10,}"  # token assignments with 10+ char values
    r")",
    re.IGNORECASE,
)


VALID_DIFFICULTIES = frozenset(level.to_wire() for level in Difficulty)

MIN_DATASET_SIZE = 3  # Minimum examples needed to produce a meaningful split


def _contains_secret(text: str) -> bool:
    """Check if text contains potential API keys or tokens."""
    return bool(SECRET_PATTERNS.search(text))


def _validate_eval_example(
    task_input: Optional[str],
    expected_behavior: Optional[str],
    difficulty: Optional[Difficulty | str],
    category: Optional[str],
) -> Optional[ValidatedExample]:
    """Validate and normalize fields before creating an EvalExample.

    Returns:
        ValidatedExample, or None if the example should be skipped.
    """
    # task_input and expected_behavior must be non-empty
    if not task_input or not task_input.strip():
        return None
    if not expected_behavior or not expected_behavior.strip():
        return None

    resolved_difficulty = Difficulty.parse(difficulty) or Difficulty.MEDIUM

    # Category must be non-empty
    normalized_category = category.strip() if category else "general"
    if not normalized_category:
        normalized_category = "general"

    # Cap task_input length to prevent bloated datasets
    capped_input = task_input[:2000]

    return ValidatedExample(
        task_input=capped_input,
        expected_behavior=expected_behavior.strip(),
        difficulty=resolved_difficulty,
        category=normalized_category,
    )


def _is_relevant_to_skill(text: str, skill_name: str, skill_text: str) -> bool:
    """Quick heuristic check if a message might be relevant to a skill.

    Uses keyword overlap between the message and skill description/name.
    This is a cheap pre-filter before the LLM does proper relevance scoring.
    Returns True if the message shares enough vocabulary with the skill.
    """
    text_lower = text.lower()
    skill_lower = skill_name.lower().replace("-", " ").replace("_", " ")

    # Exact full skill name match (handles short names like "mcp", "tdd", "git")
    if skill_lower in text_lower:
        return True

    # Individual word match (only words > 3 chars to avoid false positives
    # from short fragments like "run", "use", etc.)
    for word in skill_lower.split():
        if len(word) > 3 and word in text_lower:
            return True

    # Extract meaningful keywords from skill text (first 500 chars)
    skill_keywords: set[str] = set()
    for word in skill_text[:500].lower().split():
        word = re.sub(r"[^a-z]", "", word)
        if len(word) > 4:
            skill_keywords.add(word)

    # Require at least 2 keyword matches
    message_words = set(re.sub(r"[^a-z\s]", "", text_lower).split())
    overlap = message_words & skill_keywords
    return len(overlap) >= 2


# ── Edge Parsers ──────────────────────────────────────────────────────────


def parse_claude_history_line(line: str) -> _ClaudeHistoryEntry | None:
    """Parse one JSONL line from Claude Code ``history.jsonl`` at the I/O edge."""
    try:
        loaded: object = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(loaded, dict):
        return None
    display = loaded.get("display", "")
    project = loaded.get("project", "")
    session_id = loaded.get("sessionId", "")
    raw_ts = loaded.get("timestamp", 0)
    timestamp: int | float = (
        raw_ts if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool) else 0
    )
    return _ClaudeHistoryEntry(
        display=display if isinstance(display, str) else "",
        project=project if isinstance(project, str) else "",
        session_id=session_id if isinstance(session_id, str) else "",
        timestamp=timestamp,
    )


def parse_copilot_event_line(line: str) -> _CopilotEvent | None:
    """Parse one JSONL line from Copilot ``events.jsonl`` at the I/O edge."""
    try:
        loaded: object = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(loaded, dict):
        return None
    event_type = _CopilotEventType.parse(loaded.get("type"))
    raw_data = loaded.get("data")
    content = ""
    if isinstance(raw_data, dict):
        raw_content = raw_data.get("content", "")
        if isinstance(raw_content, str):
            content = raw_content
    return _CopilotEvent(event_type=event_type, content=content)


def parse_hermes_session_file(session_file: Path) -> _HermesSession | None:
    """Parse one Hermes session JSON transcript at the filesystem edge."""
    try:
        loaded: object = json.loads(session_file.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(loaded, dict):
        return None
    raw_messages = loaded.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    raw_session_id = loaded.get("session_id")
    session_id = (
        raw_session_id if isinstance(raw_session_id, str) and raw_session_id else session_file.stem
    )
    parsed_messages: list[_HermesChatMessage] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        raw_content = item.get("content")
        parsed_messages.append(
            _HermesChatMessage(
                role=_HermesRole.parse(item.get("role")),
                content=raw_content if isinstance(raw_content, str) else "",
            )
        )
    return _HermesSession(session_id=session_id, messages=tuple(parsed_messages))


# ── Importers ─────────────────────────────────────────────────────────────


class ClaudeCodeImporter:
    """Import user prompts from Claude Code history.jsonl.

    Claude Code stores a flat JSONL of user messages at ~/.claude/history.jsonl.
    Each line has: display (user text), timestamp, project, sessionId.
    Only user inputs are available — no assistant responses.
    """

    HISTORY_PATH = Path.home() / ".claude" / "history.jsonl"

    @staticmethod
    def extract_messages(limit: int = 0) -> list[ImportedMessage]:
        """Read user messages from Claude Code history.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of typed ImportedMessage records.
        """
        if not ClaudeCodeImporter.HISTORY_PATH.exists():
            return []

        messages: list[ImportedMessage] = []
        with open(ClaudeCodeImporter.HISTORY_PATH) as f:
            for line in f:
                if not line.strip():
                    continue
                entry = parse_claude_history_line(line)
                if entry is None:
                    continue

                text = entry.display
                if not text or len(text) < 10:
                    continue
                if _contains_secret(text):
                    continue

                messages.append(
                    ImportedMessage(
                        source=ImportSource.CLAUDE_CODE,
                        task_input=text,
                        project=entry.project,
                        session_id=entry.session_id,
                        timestamp=entry.timestamp,
                    )
                )

                if limit and len(messages) >= limit:
                    break

        return messages


class CopilotImporter:
    """Import conversations from GitHub Copilot session events.

    Copilot stores sessions at ~/.copilot/session-state/<session-id>/.
    Each session has workspace.yaml (project context) and events.jsonl
    (chronological stream of user.message / assistant.message events).
    Files can be 100MB+ so we stream line-by-line.

    Note: This path is the default Copilot CLI session storage location.
    Override SESSION_DIR for non-standard installations.
    """

    SESSION_DIR = Path.home() / ".copilot" / "session-state"

    @staticmethod
    def extract_messages(limit: int = 0) -> list[ImportedMessage]:
        """Read user/assistant message pairs from Copilot sessions.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of typed ImportedMessage records.
        """
        if not CopilotImporter.SESSION_DIR.exists():
            return []

        messages: list[ImportedMessage] = []
        event_files = list(CopilotImporter.SESSION_DIR.glob("*/events.jsonl"))

        with Progress() as progress:
            task = progress.add_task("Reading Copilot sessions...", total=len(event_files))

            for events_path in event_files:
                session_id = events_path.parent.name
                project = _read_copilot_workspace(events_path.parent / "workspace.yaml")

                pairs = _parse_copilot_events(events_path, session_id, project)
                messages.extend(pairs)

                progress.update(task, advance=1)

                if limit and len(messages) >= limit:
                    messages = messages[:limit]
                    break

        return messages


def _read_copilot_workspace(workspace_path: Path) -> str:
    """Extract cwd from a Copilot workspace.yaml file."""
    if not workspace_path.exists():
        return ""
    try:
        for line in workspace_path.read_text().split("\n"):
            if line.startswith("cwd:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def _parse_copilot_events(
    events_path: Path,
    session_id: str,
    project: str,
) -> list[ImportedMessage]:
    """Parse a single Copilot events.jsonl into user/assistant pairs."""
    pairs: list[ImportedMessage] = []
    current_user_msg: Optional[str] = None
    current_assistant_msg: Optional[str] = None

    try:
        with open(events_path) as f:
            for line in f:
                if not line.strip():
                    continue
                event = parse_copilot_event_line(line)
                if event is None:
                    continue

                if event.event_type is _CopilotEventType.USER_MESSAGE:
                    # Save previous pair before starting new one
                    if current_user_msg and current_assistant_msg:
                        if not _contains_secret(current_user_msg) and not _contains_secret(
                            current_assistant_msg
                        ):
                            pairs.append(
                                ImportedMessage(
                                    source=ImportSource.COPILOT,
                                    task_input=current_user_msg,
                                    assistant_response=current_assistant_msg,
                                    project=project,
                                    session_id=session_id,
                                )
                            )

                    current_user_msg = event.content
                    current_assistant_msg = None

                elif event.event_type is _CopilotEventType.ASSISTANT_MESSAGE:
                    content = event.content
                    if content and current_user_msg:
                        if current_assistant_msg:
                            current_assistant_msg += "\n" + content
                        else:
                            current_assistant_msg = content

        # Don't forget the last pair in the file
        if current_user_msg and current_assistant_msg:
            if not _contains_secret(current_user_msg) and not _contains_secret(
                current_assistant_msg
            ):
                pairs.append(
                    ImportedMessage(
                        source=ImportSource.COPILOT,
                        task_input=current_user_msg,
                        assistant_response=current_assistant_msg,
                        project=project,
                        session_id=session_id,
                    )
                )

    except Exception as e:
        console.print(f"[dim]Skipped {session_id}: {e}[/dim]")

    return pairs


class HermesSessionImporter:
    """Import conversations from Hermes Agent session files.

    Hermes stores session transcripts as JSON files in ~/.hermes/sessions/.
    Each file contains an OpenAI-format message list with user, assistant,
    and tool messages — providing richer signal than Claude Code (user-only)
    or Copilot (user+assistant without tool context).

    This mines user messages paired with the assistant's final response,
    giving the LLM judge both the task and how it was actually handled.
    """

    SESSION_DIR = Path.home() / ".hermes" / "sessions"

    @staticmethod
    def extract_messages(limit: int = 0) -> list[ImportedMessage]:
        """Read user/assistant pairs from Hermes session files.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of typed ImportedMessage records.
        """
        if not HermesSessionImporter.SESSION_DIR.exists():
            return []

        messages: list[ImportedMessage] = []
        session_files = sorted(
            HermesSessionImporter.SESSION_DIR.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,  # newest first
        )

        for session_file in session_files:
            session = parse_hermes_session_file(session_file)
            if session is None:
                continue

            msg_list = session.messages
            # Walk messages: pair each user message with the next assistant
            # response (skipping tool messages in between).
            for i, msg in enumerate(msg_list):
                if msg.role is not _HermesRole.USER:
                    continue
                user_text = msg.content
                if not user_text or len(user_text) < 10:
                    continue
                if _contains_secret(user_text):
                    continue

                # Find the next assistant response
                assistant_text = ""
                for j in range(i + 1, len(msg_list)):
                    next_msg = msg_list[j]
                    if next_msg.role is _HermesRole.ASSISTANT:
                        if next_msg.content:
                            assistant_text = next_msg.content
                            break
                    elif next_msg.role is _HermesRole.USER:
                        break  # next user turn, no assistant response found

                if assistant_text and _contains_secret(assistant_text):
                    continue

                messages.append(
                    ImportedMessage(
                        source=ImportSource.HERMES,
                        task_input=user_text,
                        assistant_response=assistant_text,
                        session_id=session.session_id,
                    )
                )

                if limit and len(messages) >= limit:
                    return messages

        return messages


# ── Relevance Filtering ───────────────────────────────────────────────────


class RelevanceFilter:
    """Use LLM-as-judge to determine which messages are relevant to a skill.

    Two-stage pipeline:
      1. Cheap heuristic pre-filter (_is_relevant_to_skill)
      2. LLM scoring for final relevance + eval metadata generation
    """

    class ScoreRelevance(dspy.Signature):
        """Score whether a user message is relevant to a specific agent skill.

        Return a JSON object with:
        - relevant: boolean (true if the message relates to what this skill does)
        - expected_behavior: string (if relevant, what should a good response do?)
        - difficulty: string (easy, medium, or hard)
        - category: string (what aspect of the skill this tests)
        """

        skill_name: str = dspy.InputField(desc="Name of the skill")
        skill_description: str = dspy.InputField(desc="First 800 chars of the skill file")
        user_message: str = dspy.InputField(desc="The user's message to evaluate")
        assistant_response: str = dspy.InputField(
            desc="The assistant's actual response (may be empty)"
        )
        scoring: str = dspy.OutputField(
            desc="JSON object with: relevant, expected_behavior, difficulty, category"
        )

    def __init__(self, model: str):
        self.scorer = dspy.ChainOfThought(self.ScoreRelevance)
        self.model = model

    def filter_and_score(
        self,
        messages: Sequence[ImportedMessage],
        skill_name: str,
        skill_text: str,
        max_examples: int = 50,
    ) -> list[EvalExample]:
        """Filter messages by relevance and generate eval examples.

        Args:
            messages: Typed messages from importers.
            skill_name: Name of the target skill.
            skill_text: Full text of the SKILL.md file.
            max_examples: Maximum eval examples to produce.

        Returns:
            List of EvalExample objects for relevant messages.
        """
        skill_desc = skill_text[:800]

        # Stage 0: drop messages missing required text
        valid_messages = [m for m in messages if m.task_input]

        # Stage 1: cheap heuristic pre-filter
        candidates = [
            m for m in valid_messages if _is_relevant_to_skill(m.task_input, skill_name, skill_text)
        ]

        # If heuristics found too few, sample remaining messages
        if len(candidates) < max_examples:
            candidate_ids = {id(m) for m in candidates}
            remaining = [m for m in valid_messages if id(m) not in candidate_ids]
            random.shuffle(remaining)
            candidates.extend(remaining[: max_examples * 2])

        # Cap candidates to control LLM costs
        candidates = candidates[: max_examples * 3]

        console.print(
            f"  Pre-filtered to {len(candidates)} candidates (from {len(valid_messages)} total)"
        )

        # Stage 2: LLM relevance scoring
        examples: list[EvalExample] = []
        errors = 0
        lm = dspy.LM(self.model)

        with Progress() as progress:
            task = progress.add_task("Scoring relevance...", total=len(candidates))

            for msg in candidates:
                try:
                    with dspy.context(lm=lm):
                        result = self.scorer(
                            skill_name=skill_name,
                            skill_description=skill_desc,
                            user_message=msg.task_input[:1000],
                            assistant_response=msg.assistant_response[:1000],
                        )

                    scoring = _parse_scoring_json(result.scoring)
                    if scoring is None:
                        errors += 1
                        progress.update(task, advance=1)
                        continue

                    if scoring.relevant:
                        validated = _validate_eval_example(
                            task_input=msg.task_input,
                            expected_behavior=scoring.expected_behavior,
                            difficulty=scoring.difficulty,
                            category=scoring.category,
                        )
                        if validated is not None:
                            examples.append(validated.to_eval_example(msg.source))

                except Exception:
                    errors += 1

                progress.update(task, advance=1)

                if len(examples) >= max_examples:
                    break

        # Report error rate so users know if the LLM is misbehaving
        total_scored = len(candidates)
        if errors > 0:
            console.print(
                f"  [yellow]LLM scoring: {errors}/{total_scored} failed "
                f"({errors / max(1, total_scored) * 100:.0f}% error rate)[/yellow]"
            )

        return examples


def _parse_scoring_object(raw: object) -> Optional[ScoringResult]:
    if not isinstance(raw, dict):
        return None
    relevant = bool(raw.get("relevant", False))
    expected_behavior = raw.get("expected_behavior", "")
    difficulty = raw.get("difficulty", Difficulty.MEDIUM.value)
    category = raw.get("category", "general")
    return ScoringResult(
        relevant=relevant,
        expected_behavior=expected_behavior if isinstance(expected_behavior, str) else "",
        difficulty=difficulty if isinstance(difficulty, str) else Difficulty.MEDIUM.value,
        category=category if isinstance(category, str) else "general",
    )


def _parse_scoring_json(text: str) -> Optional[ScoringResult]:
    """Extract a typed ScoringResult from LLM scoring output.

    Strategy:
      1. Try direct json.loads (handles clean LLM output)
      2. Fall back to balanced-brace extraction (handles text-wrapped or fenced JSON)

    Returns:
        Parsed ScoringResult or None if no valid JSON object found.
    """
    if not text:
        return None

    # Fast path: LLM returned clean JSON
    try:
        result: object = json.loads(text)
        return _parse_scoring_object(result)
    except json.JSONDecodeError:
        pass

    # Slow path: find balanced {...} block using brace counting.
    # Simple regex like r'\{[^}]+\}' breaks on nested braces
    # (e.g. "handle {edge} cases" in a string value).
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    extracted: object = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return _parse_scoring_object(extracted)

    return None


# ── Orchestration ─────────────────────────────────────────────────────────

_IMPORTERS: dict[ImportSource, _ImporterSpec] = {
    ImportSource.CLAUDE_CODE: _ImporterSpec("Claude Code", ClaudeCodeImporter),
    ImportSource.COPILOT: _ImporterSpec("Copilot", CopilotImporter),
    ImportSource.HERMES: _ImporterSpec("Hermes Agent", HermesSessionImporter),
}


def build_dataset_from_external(
    skill_name: str,
    skill_text: str,
    sources: Sequence[ImportSource | str],
    output_path: Path,
    model: str,
    max_examples: int = 50,
) -> EvalDataset:
    """Extract messages from external tools, filter for relevance, and save.

    This is the main entry point called by both the standalone CLI and
    evolve_skill.py when --eval-source sessiondb is used.

    Args:
        skill_name: Name of the target skill.
        skill_text: Full text of the SKILL.md file.
        sources: Sequence of ImportSource members or source names.
        output_path: Directory to write train/val/holdout JSONL files.
        model: LiteLLM model string for relevance scoring.
        max_examples: Maximum eval examples to generate.

    Returns:
        EvalDataset with train/val/holdout splits.
    """
    all_messages: list[ImportedMessage] = []

    for raw_source in sources:
        source = ImportSource.parse(raw_source)
        if source is None:
            continue
        spec = _IMPORTERS[source]
        console.print(f"\n[bold]Importing from {spec.label}...[/bold]")
        msgs = spec.importer.extract_messages()
        console.print(f"  Found {len(msgs)} messages")
        all_messages.extend(msgs)

    if not all_messages:
        console.print("[red]No messages found from any source.[/red]")
        return EvalDataset()

    console.print(f"\n[bold]Total messages: {len(all_messages)}[/bold]")
    console.print(f"[bold]Filtering for relevance to skill: {skill_name}[/bold]")

    relevance_filter = RelevanceFilter(model=model)
    examples = relevance_filter.filter_and_score(
        all_messages,
        skill_name,
        skill_text,
        max_examples=max_examples,
    )

    console.print(f"\n[bold green]Found {len(examples)} relevant examples[/bold green]")

    if not examples:
        console.print(
            "[yellow]No relevant examples found. Try a different skill or broader sources.[/yellow]"
        )
        return EvalDataset()

    if len(examples) < MIN_DATASET_SIZE:
        console.print(
            f"[yellow]⚠ Only {len(examples)} examples found (minimum {MIN_DATASET_SIZE} "
            f"recommended for meaningful train/val/holdout split)[/yellow]"
        )

    # Split into train/val/holdout (50/25/25)
    random.shuffle(examples)
    n = len(examples)
    n_train = max(1, int(n * 0.5))
    n_val = max(1, int(n * 0.25))

    dataset = EvalDataset(
        train=examples[:n_train],
        val=examples[n_train : n_train + n_val],
        holdout=examples[n_train + n_val :],
    )

    dataset.save(output_path)
    console.print(f"\n[bold]Saved to {output_path}/[/bold]")
    console.print(
        f"  train: {len(dataset.train)}  val: {len(dataset.val)}  holdout: {len(dataset.holdout)}"
    )

    source_counts: dict[str, int] = {}
    for ex in examples:
        source_counts[ex.source] = source_counts.get(ex.source, 0) + 1
    for src, count in sorted(source_counts.items()):
        console.print(f"  {src}: {count}")

    return dataset


@dataclass(frozen=True, slots=True)
class _LoadedSkill:
    name: str
    text: str


def _load_skill_text(skill_name: str, skills_dir: Optional[Path] = None) -> _LoadedSkill:
    """Load skill text from the installed Hermes skills directory.

    This is used by the standalone CLI only. When called via evolve_skill.py,
    skill loading goes through skill_module.find_skill() + load_skill() instead,
    which searches the hermes-agent repo path rather than installed skills.

    Args:
        skill_name: Name of the skill directory.
        skills_dir: Override skills directory (default: ~/.hermes/skills).

    Returns:
        Typed _LoadedSkill with skill name and file contents.

    Raises:
        FileNotFoundError: If no SKILL.md found for the given name.
    """
    if skills_dir is None:
        skills_dir = Path.home() / ".hermes" / "skills"

    # Try direct match, then subdirectory search
    for pattern in [skill_name, f"*/{skill_name}"]:
        for skill_dir in skills_dir.glob(pattern):
            skill_file = skill_dir / "SKILL.md"
            if skill_file.exists():
                return _LoadedSkill(name=skill_name, text=skill_file.read_text())

    raise FileNotFoundError(f"Skill '{skill_name}' not found in {skills_dir}")


# ── CLI ───────────────────────────────────────────────────────────────────


@click.command()
@click.option(
    "--source",
    type=click.Choice([choice.to_wire() for choice in _CliSourceChoice]),
    default=_CliSourceChoice.ALL.to_wire(),
    help="Which tool to import from",
)
@click.option("--skill", required=True, help="Skill name to generate eval data for")
@click.option(
    "--output",
    type=click.Path(),
    default=None,
    help="Output directory (default: datasets/skills/<skill>/)",
)
@click.option(
    "--model",
    default="openrouter/google/gemini-2.5-flash",
    help="LiteLLM model string for relevance scoring",
)
@click.option("--max-examples", default=50, help="Max eval examples to generate")
@click.option("--dry-run", is_flag=True, help="Show message counts without LLM scoring")
def main(source, skill, output, model, max_examples, dry_run):
    """Import external session data into golden eval datasets for self-evolution."""
    console.print(
        f"\n[bold cyan]External Session Importer[/bold cyan] — skill: [bold]{skill}[/bold]\n"
    )

    try:
        loaded = _load_skill_text(skill)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise SystemExit(1)

    skill_name, skill_text = loaded.name, loaded.text

    console.print(f"  Loaded skill: {skill_name} ({len(skill_text):,} chars)")

    choice = _CliSourceChoice.parse(source)
    if choice is _CliSourceChoice.ALL:
        selected_sources: list[ImportSource] = list(ImportSource)
    else:
        parsed_source = ImportSource.parse(choice.value)
        selected_sources = [parsed_source] if parsed_source is not None else []

    if dry_run:
        for src in selected_sources:
            msgs = _IMPORTERS[src].importer.extract_messages()
            console.print(f"  {src.value}: {len(msgs)} messages")
        console.print("\n[bold green]DRY RUN — no LLM calls made.[/bold green]")
        return

    if output is None:
        output = Path(__file__).parent.parent.parent / "datasets" / "skills" / skill_name
    else:
        output = Path(output)

    build_dataset_from_external(
        skill_name=skill_name,
        skill_text=skill_text,
        sources=selected_sources,
        output_path=output,
        model=model,
        max_examples=max_examples,
    )


if __name__ == "__main__":
    main()  # pyright: ignore[reportCallIssue]
