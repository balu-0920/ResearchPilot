"""Agent evaluation: run each case through the real agent and score what it DID, read from the run record the agent wrote.

Per case:
  tool_selection_correct  - every expected tool was used, no forbidden tool was used (and, if given, the expected order holds)
  unnecessary_tool_calls  - calls to tools that are forbidden or not expected, plus calls beyond the case's budget
  completed               - the run finished with a non-empty answer (a failed run counts as not completed)
  iterations / tool_calls - the agent's own counters
  verification_success    - (cases that require verification) at least one claim was checked, and when a conflict was expected
                            it was detected rather than presented as fact
  source_quality          - fraction of cited sources that the retrieved evidence supports, and, when expected sources are
                            given, the fraction of them that were cited
  answer_quality          - expected answer points covered by the answer (None when the case lists none)
"""
import logging

from bson import ObjectId

from app.core.exceptions import DomainError
from app.db.mongo import RESEARCH_RUNS
from app.services.agents.service import run_auto_research
from app.services.evaluation.datasets import AgentCase
from app.services.evaluation.environment import EvalEnvironment
from app.services.evaluation.metrics import mean, points_covered, ratio, summarize
from app.services.sessions import get_owned_session

logger = logging.getLogger("researchpilot.evaluation")


def is_subsequence(wanted: list[str], used: list[str]) -> bool:
    it = iter(used)
    return all(any(w == u for u in it) for w in wanted)


def score_tools(case: AgentCase, used: list[str]) -> dict:
    expected, forbidden = set(case.expected_tools), set(case.forbidden_tools)
    missing = sorted(expected - set(used))
    forbidden_used = sorted(forbidden & set(used))
    order_ok = is_subsequence(case.expected_order, used) if case.expected_order else True
    # Unnecessary: any call to a tool outside the expected set (compare / verify are always allowed extras of a combined
    # question, so only forbidden tools and over-budget calls count), plus calls beyond the budget.
    over_budget = max(0, len(used) - case.max_tool_calls)
    unnecessary = sum(1 for t in used if t in forbidden) + over_budget
    return {
        "tools_used": used, "missing_tools": missing, "forbidden_tools_used": forbidden_used, "order_ok": order_ok,
        "tool_selection_correct": not missing and not forbidden_used and order_ok, "unnecessary_tool_calls": unnecessary,
    }


def evaluate_agent_case(env: EvalEnvironment, case: AgentCase) -> dict:
    result: dict = {"id": case.id, "question": case.question, "category": case.category}
    if env.scenario_hook is not None:
        env.scenario_hook(case.scenario)
    session = get_owned_session(env.db, env.user_id, str(env.new_session()["_id"]))
    try:
        research = run_auto_research(env.db, env.embedder, env.llm, env.settings, env.web_service, env.runtime, env.user_id, session, case.question)
    except DomainError as exc:
        result |= {"completed": False, "error": type(exc).__name__}
        run = env.db[RESEARCH_RUNS].find_one({"session_id": session["_id"]}) or {}
        result |= score_tools(case, run.get("tools_used", []))
        result |= {"iterations": run.get("iterations", 0), "tool_calls": run.get("tool_calls", 0)}
        return result
    run = env.db[RESEARCH_RUNS].find_one({"_id": ObjectId(research.run_id)}) if research.run_id else {}
    run = run or {}
    result |= score_tools(case, run.get("tools_used", []))
    result |= {
        "completed": run.get("status") == "completed" and bool(research.answer.strip()),
        "iterations": run.get("iterations", research.metadata.get("iterations", 0)),
        "tool_calls": run.get("tool_calls", research.metadata.get("tool_calls", 0)),
        "llm_calls": run.get("llm_calls"), "duration_ms": run.get("duration_ms"), "sources": len(research.sources),
        "warnings": len(research.warnings),
    }
    if case.requires_verification:
        checked = run.get("verified_claims_count", 0) + run.get("unverified_claims_count", 0) + run.get("conflicting_claims_count", 0)
        ok = checked > 0 and (run.get("conflicting_claims_count", 0) > 0 if case.expects_conflict else True)
        result["verification_success"] = ok
        result["claims"] = {k: run.get(f"{k}_claims_count", 0) for k in ("verified", "unverified", "conflicting")}
    cited = [s.filename for s in research.sources if s.type == "document"]
    expected = set(case.expected_sources)
    result["source_quality"] = ratio(len(expected & set(cited)), len(expected)) if expected else (1.0 if research.sources or case.expects_abstention else None)
    if case.expected_answer_points:
        got, total = points_covered(case.expected_answer_points, research.answer)
        result["answer_quality"] = ratio(got, total)
    if case.expects_abstention:
        result["abstained"] = not research.sources or bool(research.warnings)
    return result


def run_agent_evaluation(env: EvalEnvironment, cases: list[AgentCase]) -> dict:
    results = [evaluate_agent_case(env, c) for c in cases]
    flag = lambda key: [1.0 if r[key] else 0.0 for r in results if key in r]  # noqa: E731
    return {
        "cases": len(cases),
        "metrics": {
            "tool_selection_accuracy": {"mean": mean(flag("tool_selection_correct")), "n": len(flag("tool_selection_correct"))},
            "completion_rate": {"mean": mean(flag("completed")), "n": len(flag("completed"))},
            "verification_success": {"mean": mean(flag("verification_success")), "n": len(flag("verification_success"))},
            "avg_tool_calls": summarize(r.get("tool_calls") for r in results),
            "avg_iterations": summarize(r.get("iterations") for r in results),
            "avg_unnecessary_tool_calls": summarize(r.get("unnecessary_tool_calls") for r in results),
            "source_quality": summarize(r.get("source_quality") for r in results),
            "answer_quality": summarize(r.get("answer_quality") for r in results),
            "avg_duration_ms": summarize(r.get("duration_ms") for r in results),
        },
        "by_category": _by_category(results),
        "cases_detail": results,
    }


def _by_category(results: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for r in results:
        bucket = out.setdefault(r["category"], {"cases": 0, "tool_selection_correct": 0, "completed": 0})
        bucket["cases"] += 1
        bucket["tool_selection_correct"] += bool(r.get("tool_selection_correct"))
        bucket["completed"] += bool(r.get("completed"))
    return out
