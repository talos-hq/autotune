"""Evaluation dataset generation for hermes-agent-self-evolution.

Sources:
A) Synthetic generation — LLM reads a skill/tool/prompt and generates test cases
B) SessionDB mining — extract real usage patterns and score with LLM-as-judge
C) Golden sets — hand-curated JSONL files
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, TypedDict

import dspy

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ArtifactType


class DatasetSplit(Enum):
    """Named evaluation dataset splits."""

    TRAIN = "train"
    VAL = "val"
    HOLDOUT = "holdout"

    @classmethod
    def parse(cls, value: DatasetSplit | str) -> DatasetSplit:  # pyrighter: edge
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as err:
            raise ValueError(f"Unknown dataset split: {value!r}") from err

    def to_wire(self) -> str:
        return self.value


class EvalExampleJson(TypedDict):
    """Wire JSON schema for a single JSONL evaluation example."""

    task_input: str
    expected_behavior: str
    difficulty: str
    category: str
    source: str


def parse_eval_example(raw: Mapping[str, object]) -> EvalExample:
    """Parse a raw JSON mapping into a typed EvalExample at the serialization edge."""
    task_input = raw.get("task_input")
    expected_behavior = raw.get("expected_behavior")
    difficulty = raw.get("difficulty")
    category = raw.get("category")
    source = raw.get("source")
    return EvalExample(
        task_input="" if task_input is None else str(task_input),
        expected_behavior="" if expected_behavior is None else str(expected_behavior),
        difficulty="medium" if difficulty is None else str(difficulty),
        category="general" if category is None else str(category),
        source="synthetic" if source is None else str(source),
    )


def parse_eval_example_line(line: str) -> EvalExample:
    """Parse one JSONL line into an EvalExample at the file-reading edge."""
    loaded: object = json.loads(line)
    if not isinstance(loaded, dict):
        raise ValueError("Expected JSON object for EvalExample")
    return parse_eval_example(loaded)


def parse_generated_cases(raw_text: str) -> list[EvalExample]:
    """Parse an LLM JSON array of synthetic test cases at the model-output edge."""
    try:
        cases_raw: object = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", raw_text, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse test cases from LLM output: {raw_text[:200]}")
        cases_raw = json.loads(match.group())

    if not isinstance(cases_raw, list):
        raise ValueError(f"Expected JSON array of test cases, got {type(cases_raw).__name__}")

    examples: list[EvalExample] = []
    for item in cases_raw:
        if not isinstance(item, dict):
            continue
        task_input = item.get("task_input")
        expected_behavior = item.get("expected_behavior")
        if not task_input or not expected_behavior:
            continue
        examples.append(
            EvalExample(
                task_input=str(task_input),
                expected_behavior=str(expected_behavior),
                difficulty=str(item.get("difficulty") or "medium"),
                category=str(item.get("category") or "general"),
                source="synthetic",
            )
        )
    return examples


@dataclass(frozen=True, slots=True)
class EvalExample:
    """A single evaluation example."""

    task_input: str  # What the user asks
    expected_behavior: str  # Rubric — what a good response looks like
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"  # Category for stratified eval
    source: str = "synthetic"  # synthetic, sessiondb, golden

    def to_dict(self) -> EvalExampleJson:
        return {
            "task_input": self.task_input,
            "expected_behavior": self.expected_behavior,
            "difficulty": self.difficulty,
            "category": self.category,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> EvalExample:  # pyrighter: edge
        return parse_eval_example(d)


@dataclass
class EvalDataset:
    """Train/val/holdout split of evaluation examples."""

    train: list[EvalExample] = field(default_factory=list)
    val: list[EvalExample] = field(default_factory=list)
    holdout: list[EvalExample] = field(default_factory=list)

    @property
    def all_examples(self) -> list[EvalExample]:
        return self.train + self.val + self.holdout

    def examples_for(self, split: DatasetSplit) -> list[EvalExample]:
        if split is DatasetSplit.TRAIN:
            return self.train
        if split is DatasetSplit.VAL:
            return self.val
        return self.holdout

    def set_split(self, split: DatasetSplit, examples: list[EvalExample]) -> None:
        if split is DatasetSplit.TRAIN:
            self.train = examples
        elif split is DatasetSplit.VAL:
            self.val = examples
        else:
            self.holdout = examples

    def save(self, path: Path) -> None:
        """Save dataset splits to JSONL files."""
        path.mkdir(parents=True, exist_ok=True)
        for split in DatasetSplit:
            with open(path / f"{split.to_wire()}.jsonl", "w") as f:
                for ex in self.examples_for(split):
                    f.write(json.dumps(ex.to_dict()) + "\n")

    @classmethod
    def load(cls, path: Path) -> EvalDataset:
        """Load dataset splits from JSONL files."""
        dataset = cls()
        for split in DatasetSplit:
            split_file = path / f"{split.to_wire()}.jsonl"
            if split_file.exists():
                examples: list[EvalExample] = []
                with open(split_file) as f:
                    for line in f:
                        if line.strip():
                            examples.append(parse_eval_example_line(line))
                dataset.set_split(split, examples)
        return dataset

    def to_dspy_examples(
        self, split: DatasetSplit | str = DatasetSplit.TRAIN
    ) -> list[dspy.Example]:
        """Convert a split to DSPy Example objects."""
        data = self.examples_for(DatasetSplit.parse(split))
        return [
            dspy.Example(
                task_input=ex.task_input,
                expected_behavior=ex.expected_behavior,
            ).with_inputs("task_input")
            for ex in data
        ]


class SyntheticDatasetBuilder:
    """Generate evaluation datasets using a strong LLM.

    Reads the target artifact (skill file, tool description, etc.)
    and generates realistic (task_input, expected_behavior) pairs.
    """

    class GenerateTestCases(dspy.Signature):
        """Generate realistic evaluation test cases for an agent skill or tool.

        Given the full text of a skill/tool description, generate diverse test cases
        that would exercise different aspects of the skill. Each test case should include:
        - A realistic task_input (what a user would actually ask)
        - An expected_behavior rubric (what a good response should contain/do, NOT exact text)
        - A difficulty level (easy, medium, hard)
        - A category (what aspect of the skill this tests)
        """

        artifact_text: str = dspy.InputField(
            desc="The full text of the skill/tool/prompt being tested"
        )
        artifact_type: str = dspy.InputField(
            desc="Type: 'skill', 'tool_description', or 'prompt_section'"
        )
        num_cases: int = dspy.InputField(desc="Number of test cases to generate")
        test_cases: str = dspy.OutputField(
            desc="JSON array of test cases, each with: task_input, expected_behavior, difficulty, category"
        )

    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.generator = dspy.ChainOfThought(self.GenerateTestCases)

    def generate(
        self,
        artifact_text: str,
        artifact_type: ArtifactType | str = ArtifactType.SKILL,
        num_cases: Optional[int] = None,
    ) -> EvalDataset:
        """Generate a full eval dataset with train/val/holdout splits."""
        n = num_cases or self.config.eval_dataset_size
        resolved_type = ArtifactType.parse(artifact_type)
        type_label = resolved_type.to_wire() if resolved_type is not None else str(artifact_type)

        # Configure DSPy to use the judge model for generation
        lm = dspy.LM(self.config.judge_model)

        with dspy.context(lm=lm):
            result = self.generator(
                artifact_text=artifact_text,
                artifact_type=type_label,
                num_cases=n,
            )

        examples = parse_generated_cases(str(result.test_cases))

        # Shuffle and split
        random.shuffle(examples)
        n_total = len(examples)
        n_train = max(1, int(n_total * self.config.train_ratio))
        n_val = max(1, int(n_total * self.config.val_ratio))

        return EvalDataset(
            train=examples[:n_train],
            val=examples[n_train : n_train + n_val],
            holdout=examples[n_train + n_val :],
        )


class GoldenDatasetLoader:
    """Load hand-curated evaluation datasets from JSONL files."""

    @staticmethod
    def load(path: Path) -> EvalDataset:
        """Load a golden dataset. If no splits exist, auto-split the single file."""
        if (path / f"{DatasetSplit.TRAIN.to_wire()}.jsonl").exists():
            return EvalDataset.load(path)

        # Single file — auto-split
        golden_file = path if path.suffix == ".jsonl" else path / "golden.jsonl"
        if not golden_file.exists():
            raise FileNotFoundError(f"No golden dataset found at {golden_file}")

        examples: list[EvalExample] = []
        with open(golden_file) as f:
            for line in f:
                if line.strip():
                    examples.append(parse_eval_example_line(line))

        random.shuffle(examples)
        n = len(examples)
        n_train = max(1, int(n * 0.5))
        n_val = max(1, int(n * 0.25))

        return EvalDataset(
            train=examples[:n_train],
            val=examples[n_train : n_train + n_val],
            holdout=examples[n_train + n_val :],
        )
