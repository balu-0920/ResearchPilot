"""Runs the evaluations, builds the report and stores / loads it.

`run_evaluation` is the only function the CLI and the tests call. The report always says where it came from (mode, embedder,
LLM, web provider) and carries the "internal benchmark" notice, so a number can never be read out of context.
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.services.evaluation.agent_evaluator import run_agent_evaluation
from app.services.evaluation.datasets import AgentCase, RagCase, load_agent_cases, load_rag_cases
from app.services.evaluation.environment import EvalEnvironment, ingest_corpus
from app.services.evaluation.rag_evaluator import run_rag_evaluation

logger = logging.getLogger("researchpilot.evaluation")

BUNDLED_REPORT = Path(__file__).resolve().parent / "data" / "baseline_report.json"
NOTICE = (
    "INTERNAL BENCHMARK. Small hand-written datasets, scored with deterministic token-overlap heuristics. Use it to compare "
    "two configurations or to catch regressions; do not read it as a measure of absolute answer quality or as scientifically exact."
)


def run_evaluation(env: EvalEnvironment, which: tuple[str, ...] = ("rag", "agent"),
                   rag_cases: list[RagCase] | None = None, agent_cases: list[AgentCase] | None = None) -> dict:
    if env.project_id is None and set(which) & {"rag", "agent"}:
        ingest_corpus(env)
    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notice": NOTICE,
        "environment": {"mode": env.mode, **env.description},
        "caveats": caveats(env),
    }
    if "rag" in which:
        report["rag"] = run_rag_evaluation(env, rag_cases if rag_cases is not None else load_rag_cases())
    if "agent" in which:
        if env.llm is None:
            report["agent"] = {"skipped": "no LLM configured; the agent cannot run"}
        else:
            report["agent"] = run_agent_evaluation(env, agent_cases if agent_cases is not None else load_agent_cases())
    if "retrieval" in which:
        from app.services.evaluation.retrieval_evaluator import run_retrieval_evaluation

        section = run_retrieval_evaluation(env)
        for strategy in section["chunking"].values():  # keep the stored report small: per-question rows stay out of it
            for config in strategy["configs"]:
                config.pop("per_case", None)
        report["retrieval"] = section
    return report


def caveats(env: EvalEnvironment) -> list[str]:
    notes = ["The datasets are small (about 20 RAG questions and 15 agent cases); differences of a few percent are noise."]
    if env.mode == "offline":
        notes += [
            "OFFLINE RUN: embeddings are a deterministic hashing bag-of-words, the 'LLM' is a scripted stand-in and the web is a scripted fixture. "
            "These numbers prove the evaluation harness and the pipeline wiring work; they say nothing about the quality of a real model.",
        ]
    else:
        notes.append("Live web results change over time, so agent cases that use the web are not perfectly repeatable.")
    return notes


def render_text(report: dict) -> str:
    """The human-readable summary (what the CLI prints)."""
    def pct(m: dict | None) -> str:
        return "n/a" if not m or m.get("mean") is None else f"{m['mean'] * 100:.1f}%"

    def num(m: dict | None) -> str:
        return "n/a" if not m or m.get("mean") is None else f"{m['mean']:.2f}"

    env = report["environment"]
    lines = [f"ResearchPilot evaluation  [{env['mode']}]  {report['generated_at']}", report["notice"], ""]
    lines.append("Environment: " + ", ".join(f"{k}={v}" for k, v in env.items() if k != "mode"))
    rag = report.get("rag")
    if rag:
        m = rag["metrics"]
        lines += ["", "RAG Evaluation", f"Questions evaluated: {rag['questions']} ({rag['answerable']} answerable, {rag['unanswerable']} not in the corpus)",
                  f"Retrieval precision@{rag['top_k']}: {pct(m['retrieval_precision'])}", f"Source recall: {pct(m['source_recall'])}",
                  f"Context relevance: {pct(m['context_relevance'])}", f"Context recall: {pct(m['context_recall'])}",
                  f"Answer relevance: {pct(m['answer_relevance'])}", f"Answer correctness (expected points): {pct(m['answer_correctness'])}",
                  f"Faithfulness: {pct(m['faithfulness'])}", f"Citation accuracy: {pct(m['citation_accuracy'])}",
                  f"Citation completeness: {pct(m['citation_completeness'])}", f"Abstention accuracy: {pct(m['abstention_accuracy'])}"]
    retrieval = report.get("retrieval")
    if retrieval:
        from app.services.evaluation.retrieval_evaluator import render_retrieval_text

        for strategy in retrieval["chunking"]:
            lines += ["", render_retrieval_text(retrieval, strategy)]
    agent = report.get("agent")
    if agent and "skipped" in agent:
        lines += ["", "Agent Evaluation", f"Skipped: {agent['skipped']}"]
    elif agent:
        m = agent["metrics"]
        lines += ["", "Agent Evaluation", f"Cases: {agent['cases']}", f"Tool selection accuracy: {pct(m['tool_selection_accuracy'])}",
                  f"Completion rate: {pct(m['completion_rate'])}", f"Verification success: {pct(m['verification_success'])}",
                  f"Average tool calls: {num(m['avg_tool_calls'])}", f"Average iterations: {num(m['avg_iterations'])}",
                  f"Average unnecessary tool calls: {num(m['avg_unnecessary_tool_calls'])}", f"Source quality: {pct(m['source_quality'])}",
                  f"Answer quality (expected points): {pct(m['answer_quality'])}"]
    lines += ["", "Caveats:"] + [f"- {c}" for c in report["caveats"]]
    return "\n".join(lines)


def save_report(report: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def load_report(path: Path | None = None) -> dict | None:
    """The report at `path` if it exists, else the one bundled with the code (an offline baseline), else None."""
    for candidate in (path, BUNDLED_REPORT):
        if candidate is not None and candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                logger.warning("evaluation report %s is unreadable", candidate.name)
    return None
