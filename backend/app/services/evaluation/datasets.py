"""Evaluation datasets: small, hand-written, versioned with the code.

The RAG cases are written against `backend/sample_data/*.txt` (the corpus the evaluation ingests into a throw-away project);
each case lists the files that answer it and the facts a good answer states. The agent cases say which tools a sensible
research run should (and should not) use. Both are loaded from JSON in `data/` and validated.

Twenty or fifteen cases are enough to catch regressions and to compare two configurations. They are far too few to claim
a statistically meaningful quality level, and the reports label them as an internal benchmark.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
SAMPLE_DIR = Path(__file__).resolve().parents[3] / "sample_data"

AGENT_CATEGORIES = {"documents_only", "web_only", "combined", "conflict", "failure_fallback", "out_of_corpus"}


@dataclass(frozen=True)
class RagCase:
    id: str
    question: str
    expected_sources: list[str]
    expected_answer_points: list[str]
    answerable: bool = True  # False: the corpus does not contain the answer; the right behaviour is to say so


@dataclass(frozen=True)
class AgentCase:
    id: str
    question: str
    category: str
    expected_tools: list[str]  # tools that must be used (any order)
    expected_order: list[str] = field(default_factory=list)  # ...and this must appear as a subsequence of the calls
    forbidden_tools: list[str] = field(default_factory=list)
    max_tool_calls: int = 8  # calls beyond this count as unnecessary
    requires_verification: bool = False
    expects_conflict: bool = False
    expects_abstention: bool = False  # the right answer is "the evidence doesn't say"
    expected_sources: list[str] = field(default_factory=list)
    expected_answer_points: list[str] = field(default_factory=list)
    scenario: str = "default"  # offline mode only: which scripted web world the case runs in


class DatasetError(ValueError):
    pass


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise DatasetError(message)


def load_rag_cases(path: Path | None = None) -> list[RagCase]:
    raw = json.loads((path or DATA_DIR / "rag_cases.json").read_text(encoding="utf-8"))
    cases = [RagCase(**c) for c in raw]
    ids = [c.id for c in cases]
    _require(len(ids) == len(set(ids)), "duplicate RAG case ids")
    for c in cases:
        _require(bool(c.question.strip()), f"{c.id}: empty question")
        if c.answerable:
            _require(bool(c.expected_sources) and bool(c.expected_answer_points), f"{c.id}: answerable cases need sources and points")
            for name in c.expected_sources:
                _require((SAMPLE_DIR / name).exists(), f"{c.id}: unknown sample file {name}")
        else:
            _require(not c.expected_sources, f"{c.id}: an unanswerable case has no expected sources")
    return cases


def load_agent_cases(path: Path | None = None) -> list[AgentCase]:
    raw = json.loads((path or DATA_DIR / "agent_cases.json").read_text(encoding="utf-8"))
    cases = [AgentCase(**c) for c in raw]
    ids = [c.id for c in cases]
    _require(len(ids) == len(set(ids)), "duplicate agent case ids")
    known_tools = {"document_search", "web_search", "web_fetch", "evidence_compare", "source_verify"}
    for c in cases:
        _require(c.category in AGENT_CATEGORIES, f"{c.id}: unknown category {c.category}")
        _require(set(c.expected_tools) <= known_tools and set(c.forbidden_tools) <= known_tools and set(c.expected_order) <= known_tools, f"{c.id}: unknown tool name")
        _require(not set(c.expected_tools) & set(c.forbidden_tools), f"{c.id}: a tool is both expected and forbidden")
        _require(set(c.expected_order) <= set(c.expected_tools), f"{c.id}: expected_order must be among expected_tools")
    return cases
