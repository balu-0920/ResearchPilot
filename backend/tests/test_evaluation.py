"""The evaluation framework: metrics, citation checks, datasets, the evaluators on test doubles, report, API."""
import json
from pathlib import Path

import mongomock
import pytest

from app.core.config import Settings
from app.db.mongo import USERS
from app.services.evaluation import load_report, render_text, run_evaluation, save_report
from app.services.evaluation.agent_evaluator import is_subsequence, score_tools
from app.services.evaluation.citation_evaluator import evaluate_citations
from app.services.evaluation.cli import build_offline_env, main as cli_main
from app.services.evaluation.datasets import AgentCase, DatasetError, RagCase, load_agent_cases, load_rag_cases
from app.services.evaluation.environment import ingest_corpus
from app.services.evaluation.metrics import (
    faithfulness, mean, point_covered, points_covered, precision_at_k, question_term_coverage, ratio, sentence_supported, summarize,
)
from tests.conftest import auth_headers, register


# ------------------------------------------------------------------ metrics ---
def test_basic_ratios():
    assert precision_at_k([True, False, True, True]) == 0.75 and precision_at_k([]) is None
    assert ratio(1, 3) == 0.3333 and ratio(1, 0) is None
    assert mean([1, None, 0.5]) == 0.75 and mean([]) is None
    assert summarize([1, None, 0]) == {"mean": 0.5, "n": 2}


def test_point_coverage_is_computed_from_text():
    text = "Chunks that are too large dilute the meaning of an embedding, while overlap preserves boundary sentences."
    assert point_covered("chunks too large dilute the meaning of an embedding", text)
    assert not point_covered("reinforcement learning from human feedback", text)
    assert points_covered(["chunks too large dilute meaning", "quantum entanglement of photons"], text) == (1, 2)


def test_sentence_support_checks_words_and_numbers():
    evidence = "The term was coined in 1955 for the Dartmouth workshop held in 1956."
    assert sentence_supported("The term was coined in 1955 for the Dartmouth workshop.", evidence)
    assert not sentence_supported("The term was coined in 1965 for the Dartmouth workshop.", evidence)  # wrong number
    assert not sentence_supported("Bananas are rich in potassium and grow in tropical climates.", evidence)


def test_faithfulness_counts_supported_sentences():
    evidence = ["Retrieval augmented generation retrieves passages and the model answers using those passages."]
    answer = "RAG retrieves passages and the model answers using those passages [1]. Bananas are rich in potassium and grow in tropical climates."
    assert faithfulness(answer, evidence) == (1, 2)


def test_answer_relevance_proxy():
    assert question_term_coverage("What are the building blocks of agentic AI?", "Planning, memory and tool use are building blocks of agentic AI.") > 0.8
    assert question_term_coverage("What are the building blocks of agentic AI?", "Bananas are yellow.") < 0.3


# ------------------------------------------------------------------ citations ---
def test_citation_evaluation():
    ev = {1: "RAG retrieves passages relevant to the question and answers using them.", 2: "Bananas are rich in potassium and grow in tropical climates."}
    answer = ("RAG retrieves passages relevant to the question [1]. Bananas are rich in potassium and grow in tropical climates [1]. "
              "Pigs can fly across the ocean every single morning [9]. This sentence has no citation but states a fact about nothing.")
    r = evaluate_citations(answer, {1, 2}, ev)
    assert r.markers == 3 and r.valid_markers == 2 and r.invalid_indexes == [9]
    assert r.supported_markers == 1 and r.correctness == 0.5          # the banana sentence is not supported by source 1
    assert r.factual_sentences == 4 and r.cited_sentences == 2 and r.completeness == 0.5
    assert r.validity == round(2 / 3, 4)


def test_citation_evaluation_multi_marker_and_empty():
    r = evaluate_citations("Planning and memory are building blocks of agents [1, 2].", {1, 2}, {1: "Planning and memory are building blocks of agents.", 2: "Planning and memory are building blocks."})
    assert r.markers == 2 and r.supported_markers == 2 and r.correctness == 1.0
    assert evaluate_citations("", set(), {}).correctness is None


# ------------------------------------------------------------------ datasets ---
def test_bundled_datasets_are_valid_and_sized():
    rag, agent = load_rag_cases(), load_agent_cases()
    assert len(rag) == 20 and sum(not c.answerable for c in rag) == 2
    assert len(agent) == 15 and {c.category for c in agent} >= {"documents_only", "web_only", "combined", "conflict" if False else "combined", "failure_fallback", "out_of_corpus"}
    assert all(c.expected_answer_points for c in rag if c.answerable)
    # every expected answer point is really in the expected source (the dataset itself is checked against the corpus)
    sample = Path(__file__).resolve().parent.parent / "sample_data"
    for c in rag:
        text = " ".join((sample / s).read_text() for s in c.expected_sources)
        for point in c.expected_answer_points:
            assert point_covered(point, text), f"{c.id}: point not found in its source: {point}"


@pytest.mark.parametrize("bad", [
    [{"id": "x", "question": "q", "expected_sources": ["nope.txt"], "expected_answer_points": ["p"]}],
    [{"id": "x", "question": "q", "expected_sources": [], "expected_answer_points": []}],
    [{"id": "x", "question": " ", "expected_sources": ["agentic_ai.txt"], "expected_answer_points": ["p"]}],
    [{"id": "x", "question": "q", "expected_sources": ["agentic_ai.txt"], "expected_answer_points": ["p"]}] * 2,
])
def test_invalid_rag_datasets_are_rejected(tmp_path, bad):
    f = tmp_path / "d.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(DatasetError):
        load_rag_cases(f)


def test_invalid_agent_datasets_are_rejected(tmp_path):
    base = {"id": "a", "question": "q", "category": "web_only", "expected_tools": ["web_search"]}
    for bad in (dict(base, category="nonsense"), dict(base, expected_tools=["rm_rf"]), dict(base, forbidden_tools=["web_search"]), dict(base, expected_order=["web_fetch"])):
        f = tmp_path / "a.json"
        f.write_text(json.dumps([bad]))
        with pytest.raises(DatasetError):
            load_agent_cases(f)


# ------------------------------------------------------------------ tool scoring ---
def case(**kw) -> AgentCase:
    return AgentCase(**{"id": "c", "question": "q", "category": "web_only", "expected_tools": ["web_search"], **kw})


def test_subsequence():
    assert is_subsequence(["a", "c"], ["a", "b", "c"]) and not is_subsequence(["c", "a"], ["a", "b", "c"]) and is_subsequence([], [])


def test_tool_scoring():
    c = case(expected_tools=["document_search", "web_search"], expected_order=["document_search", "web_search"], forbidden_tools=["web_fetch"], max_tool_calls=3)
    ok = score_tools(c, ["document_search", "web_search"])
    assert ok["tool_selection_correct"] and ok["unnecessary_tool_calls"] == 0
    bad = score_tools(c, ["web_search", "document_search", "web_fetch", "web_fetch"])
    assert not bad["tool_selection_correct"] and bad["forbidden_tools_used"] == ["web_fetch"] and not bad["order_ok"]
    assert bad["unnecessary_tool_calls"] == 3  # 2 forbidden calls + 1 over budget (4 calls, budget 3)
    assert score_tools(c, ["document_search"])["missing_tools"] == ["web_search"]


# ------------------------------------------------------------------ evaluators on the doubles ---
@pytest.fixture(scope="module")
def offline():
    env, cleanup = build_offline_env()
    ingest_corpus(env)
    yield env
    cleanup()


def test_rag_evaluation_end_to_end(offline):
    cases = load_rag_cases()
    report = run_evaluation(offline, ("rag",), rag_cases=cases)
    rag = report["rag"]
    assert rag["questions"] == 20 and rag["answerable"] == 18 and rag["errors"] == 0
    m = rag["metrics"]
    for name in ("retrieval_precision", "source_recall", "context_relevance", "context_recall", "faithfulness", "answer_relevance",
                 "citation_accuracy", "citation_completeness"):
        assert m[name]["n"] > 0 and 0.0 <= m[name]["mean"] <= 1.0, name
    assert m["source_recall"]["mean"] == 1.0  # the hashing embedder finds the right file for these questions
    assert len(rag["cases"]) == 20 and all("retrieved_files" in c for c in rag["cases"])
    assert report["environment"]["mode"] == "offline" and "INTERNAL BENCHMARK" in report["notice"] and any("OFFLINE" in c for c in report["caveats"])


def test_metrics_change_when_the_system_gets_worse(offline):
    """Proof the numbers are computed, not typed in: break retrieval and recall drops."""
    cases = [c for c in load_rag_cases() if c.answerable][:6]
    good = run_evaluation(offline, ("rag",), rag_cases=cases)["rag"]["metrics"]
    saved = offline.embedder
    from tests.fakes import FakeEmbedder

    class Wrong(FakeEmbedder):  # queries are embedded as unrelated text
        def embed_query(self, query):
            return super().embed_query("zzzz qqqq xxxx " + str(len(query)))

    offline.embedder = Wrong()
    try:
        bad = run_evaluation(offline, ("rag",), rag_cases=cases)["rag"]["metrics"]
    finally:
        offline.embedder = saved
    assert bad["source_recall"]["mean"] < good["source_recall"]["mean"]
    assert bad["context_recall"]["mean"] < good["context_recall"]["mean"]


def test_unanswerable_questions_use_the_pipelines_own_flag(offline):
    from app.services.evaluation.rag_evaluator import evaluate_rag_case

    r = evaluate_rag_case(offline, RagCase("u", "What is the capital of France?", [], [], answerable=False))
    assert "abstention_correct" in r and "retrieval_precision" not in r  # no ground truth => no precision, only the abstention check


def test_rag_answer_metrics_are_skipped_without_an_llm_not_invented(offline):
    from dataclasses import replace

    from app.services.evaluation.rag_evaluator import evaluate_rag_case

    saved = offline.llm
    offline.llm = None
    try:
        r = evaluate_rag_case(offline, load_rag_cases()[0])
    finally:
        offline.llm = saved
    assert r["answer_skipped"] and "faithfulness" not in r and r["retrieval_precision"] is not None


def test_agent_evaluation_end_to_end(offline):
    cases = load_agent_cases()
    report = run_evaluation(offline, ("agent",), agent_cases=cases)["agent"]
    assert report["cases"] == 15
    m = report["metrics"]
    assert m["tool_selection_accuracy"]["mean"] == 1.0 and m["completion_rate"]["mean"] == 1.0
    assert m["avg_tool_calls"]["mean"] >= 1 and m["avg_iterations"]["mean"] >= 1
    detail = {c["id"]: c for c in report["cases_detail"]}
    assert detail["A01"]["tools_used"][0] == "document_search"  # a document question starts with the documents...
    assert not {"web_search", "web_fetch"} & set(detail["A01"]["tools_used"])  # ...and never touches the web
    assert "web_search" not in detail["A01"]["tools_used"] and "document_search" not in detail["A05"]["tools_used"]
    assert detail["A05"]["tools_used"][:2] == ["web_search", "web_fetch"]
    assert {"document_search", "web_search", "evidence_compare"} <= set(detail["A08"]["tools_used"])
    assert "document_search" in detail["A12"]["tools_used"] and detail["A12"]["completed"]  # web down: still answers from documents
    assert report["by_category"]["web_only"]["cases"] == 4


def test_agent_evaluation_sees_a_tool_selection_failure(offline):
    """A planner that insists on the web for a documents question must be caught by the evaluation."""
    wrong = AgentCase(id="W", question="What does my uploaded document say about guardrails for agents?", category="documents_only",
                      expected_tools=["document_search"], forbidden_tools=["web_search"], max_tool_calls=3)
    saved = offline.llm.plan
    offline.llm.plan = {"use_web": True}
    try:
        res = run_evaluation(offline, ("agent",), agent_cases=[wrong])["agent"]
    finally:
        offline.llm.plan = saved
    assert res["metrics"]["tool_selection_accuracy"]["mean"] == 0.0
    assert res["cases_detail"][0]["forbidden_tools_used"] == ["web_search"] and res["metrics"]["avg_unnecessary_tool_calls"]["mean"] >= 1


def test_the_evaluation_runs_in_a_throwaway_project_and_leaves_no_trace_for_users(offline):
    # the offline workspace is isolated from every real database; the project belongs to the evaluation user only
    assert offline.db[USERS].count_documents({}) == 1


# ------------------------------------------------------------------ report ---
def test_report_text_save_and_load(offline, tmp_path):
    report = run_evaluation(offline, ("rag",), rag_cases=load_rag_cases()[:3])
    text = render_text(report)
    assert "RAG Evaluation" in text and "Questions evaluated: 3" in text and "INTERNAL BENCHMARK" in text and "Retrieval precision@" in text
    path = save_report(report, tmp_path / "sub" / "r.json")
    assert load_report(path)["rag"]["questions"] == 3
    assert load_report(tmp_path / "missing.json")["environment"]["mode"] == "offline"  # falls back to the bundled baseline


def test_bundled_baseline_report_is_labelled_and_complete():
    r = load_report(None)
    assert r["environment"]["mode"] == "offline" and "INTERNAL BENCHMARK" in r["notice"] and any("say nothing about the quality" in c for c in r["caveats"])
    assert r["rag"]["questions"] == 20 and r["agent"]["cases"] == 15


def test_cli_writes_a_report(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert cli_main(["--mode", "offline", "--only", "rag", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["rag"]["questions"] == 20
    assert "RAG Evaluation" in capsys.readouterr().out


# ------------------------------------------------------------------ API ---
def test_report_api_requires_login_and_returns_the_report(client):
    assert client.get("/api/evaluation/report").status_code == 401
    h = auth_headers(register(client)["access_token"])
    r = client.get("/api/evaluation/report", headers=h)
    assert r.status_code == 200
    body = r.json()
    assert "INTERNAL BENCHMARK" in body["notice"] and body["rag"]["questions"] == 20 and body["agent"]["cases"] == 15


def test_report_api_serves_a_newer_report_when_present(make_client, tmp_path):
    report = {"generated_at": "2026-01-01T00:00:00+00:00", "notice": "INTERNAL BENCHMARK custom", "environment": {"mode": "live"}, "caveats": [], "rag": {"questions": 1}}
    path = save_report(report, tmp_path / "latest.json")
    c = make_client(evaluation_report_path=str(path))
    h = auth_headers(register(c)["access_token"])
    assert c.get("/api/evaluation/report", headers=h).json()["environment"]["mode"] == "live"
