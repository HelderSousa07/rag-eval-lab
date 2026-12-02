"""Data contracts shared by every part of the harness.

These are frozen after wave 0: changing a field needs the project owner's approval.

The corpus is the English FastAPI docs only. A *section* is identified by `doc` (the page path
inside the corpus, e.g. `tutorial/query-params.md`) and `heading` (the anchor id FastAPI writes
after each heading, e.g. `## Optional parameters { #optional-parameters }` -> `optional-parameters`).
Questions may be in English or Portuguese; every answerable Portuguese question is `cross_lingual`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Language = Literal["pt", "en"]
QuestionType = Literal["factual", "multi_hop", "cross_lingual", "unanswerable"]
QUESTION_TYPES: tuple[str, ...] = QuestionType.__args__


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- configs/*.yaml ---------------------------------------------------------


class RagConfig(_Strict):
    # chunk_size and chunk_overlap are measured in characters
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    embedding_model: str = Field(min_length=1)
    top_k: int = Field(ge=1)
    hybrid: bool
    generator_model: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def _overlap_below_chunk_size(self) -> RagConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


def config_hash(config: RagConfig) -> str:
    """Stable short hash of a config; CI uses it to tell whether committed judge results are stale."""
    canonical = json.dumps(config.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_config(path: str | Path) -> RagConfig:
    return RagConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


# --- data/golden/*.jsonl ----------------------------------------------------


class Section(_Strict):
    doc: str = Field(min_length=1)
    heading: str = Field(min_length=1)


class FilterScores(_Strict):
    grounded: int = Field(ge=1, le=5)
    self_contained: int = Field(ge=1, le=5)
    realistic: int = Field(ge=1, le=5)


class Review(_Strict):
    status: Literal["pending", "accepted", "rejected"]
    reviewer: str | None = None
    notes: str | None = None


class GoldenCase(_Strict):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    language: Language
    type: QuestionType
    expected_answer: str = Field(min_length=1)
    relevant_sections: list[Section]
    origin: Literal["synthetic", "manual"]
    filter_scores: FilterScores | None = None
    review: Review

    @model_validator(mode="after")
    def _consistent_with_type(self) -> GoldenCase:
        if self.type == "unanswerable":
            if self.relevant_sections:
                raise ValueError("an unanswerable case has no relevant sections")
        elif not self.relevant_sections:
            raise ValueError(f"a {self.type} case needs at least one relevant section")
        if self.type == "multi_hop" and len(self.relevant_sections) < 2:
            raise ValueError("a multi_hop case needs at least two relevant sections")
        if self.type == "cross_lingual" and self.language != "pt":
            raise ValueError("a cross_lingual case asks in pt about the en docs")
        if self.type in ("factual", "multi_hop") and self.language != "en":
            raise ValueError(f"a {self.type} case asks in en; answerable pt questions are cross_lingual")
        if self.origin == "synthetic" and self.filter_scores is None:
            raise ValueError("a synthetic case must carry its filter_scores")
        return self


def _unique_ids(ids: list[str], what: str) -> None:
    dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
    if dupes:
        raise ValueError(f"duplicate {what} ids: {dupes}")


def load_golden(path: str | Path) -> list[GoldenCase]:
    cases = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(GoldenCase.model_validate_json(line))
        except ValueError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    _unique_ids([c.id for c in cases], "golden case")
    return cases


# --- results/runs/<run_id>.json ---------------------------------------------


class RetrievedChunk(_Strict):
    doc: str = Field(min_length=1)
    heading: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    score: float


class CaseResult(_Strict):
    id: str = Field(min_length=1)
    retrieved: list[RetrievedChunk]
    answer: str
    latency_ms: float = Field(ge=0)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    judge_reasons: dict[str, str] = Field(default_factory=dict)


class Run(_Strict):
    run_id: str = Field(min_length=1)
    config_hash: str
    config: RagConfig
    created_at: datetime
    cases: list[CaseResult]
    aggregates: dict[QuestionType | Literal["all"], dict[str, float | None]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _hash_matches_config(self) -> Run:
        if self.config_hash != config_hash(self.config):
            raise ValueError("config_hash does not match config")
        _unique_ids([c.id for c in self.cases], "case result")
        return self


def load_run(path: str | Path) -> Run:
    return Run.model_validate_json(Path(path).read_text(encoding="utf-8"))


# --- data/human_labels/{labels,relabels}.csv --------------------------------

LABEL_COLUMNS = ["id", "run_id", "split", "correct", "faithful", "notes"]


class Label(_Strict):
    id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    split: Literal["dev", "test"]
    # "pass" / "fail"; None while the row is still unlabeled
    correct: Literal["pass", "fail"] | None
    faithful: Literal["pass", "fail"] | None
    notes: str = ""


def load_labels(path: str | Path, *, require_complete: bool = False) -> list[Label]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != LABEL_COLUMNS:
            raise ValueError(f"{path}: columns must be {LABEL_COLUMNS}, got {reader.fieldnames}")
        rows = [
            {k: (v.strip() or None) if k in ("correct", "faithful") else v for k, v in r.items()}
            for r in reader
        ]
    labels = [Label.model_validate(r) for r in rows]
    _unique_ids([lb.id for lb in labels], "label")
    if require_complete:
        missing = [lb.id for lb in labels if lb.correct is None or lb.faithful is None]
        if missing:
            raise ValueError(f"{path}: unlabeled rows: {missing}")
    return labels
