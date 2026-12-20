"""The retrieval evaluator on the offline doubles: dataset integrity, labelling, all 7 configurations, oracle wiring check, report/API/CLI."""
import json

import pytest

from app.db.mongo import CHUNKS, DOCUMENTS
from app.services.evaluation import retrieval_evaluator as ev
from app.services.evaluation.cli import build_offline_env
from app.services.evaluation.evaluation_service import render_text, run_evaluation
from app.services.retrieval.reranker import CrossEncoderReranker, override_reranker


@pytest.fixture(scope="module")
def offline():
    env, cleanup = build_offline_env()
    yield env
    cleanup()


def test_dataset_is_valid_and_labels_exist_in_the_corpus():
    cases = ev.load_retrieval_cases()
    assert len(cases) >= 30
    assert {c.category for c in cases} == set(ev.CATEGORIES)
    names = {p.name for p in ev.CORPUS_DIR.glob("*.md")}
    for c in cases:
        assert set(c.relevant_docs) <= names
        assert c.answerable == bool(c.relevant_docs)
        text = {d: ev._norm((ev.CORPUS_DIR / d).read_text()) for d in c.relevant_docs}
        for phrase in c.evidence:
            assert any(ev._norm(phrase) in t for t in text.values()), (c.id, phrase)


def test_seven_configurations_run_on_the_same_dataset(offline):
    cases = ev.load_retrieval_cases()
    report = ev.run_retrieval_evaluation(offline, cases, k=5, chunking_strategies=("fixed",))
    configs = report["chunking"]["fixed"]["configs"]
    assert [c["name"] for c in configs] == [n for n, _ in ev.CONFIGS] and len(configs) == 7
    assert report["chunking"]["fixed"]["unlabelled_answerable_cases"] == []
    for c in configs:
        assert len(c["per_case"]) == len(cases)  # identical dataset for every configuration
        assert 0 <= c["metrics"]["mrr"] <= 1 and c["latency_ms"]["total_mean"] > 0
    rerank = {c["name"]: c for c in configs}["5_hybrid_rrf_rerank"]
    assert rerank["reranker_applied"] == f"{len(cases)}/{len(cases)}"
    assert "OFFLINE" in report["note"]
    # the throw-away projects are removed
    assert offline.db[CHUNKS].count_documents({}) == 0 or offline.db[DOCUMENTS].count_documents({"filename": "api_error_codes.md"}) == 0


def test_bm25_beats_dense_on_exact_keyword_cases(offline):
    """Exact codes are what BM25 is for: with the hashing embedder this is the one robust ordering we can assert."""
    cases = [c for c in ev.load_retrieval_cases() if c.category == "exact_keyword"]
    report = ev.run_retrieval_evaluation(offline, cases, k=3, chunking_strategies=("fixed",), configs=ev.CONFIGS[:2])
    dense, bm25 = report["chunking"]["fixed"]["configs"]
    assert bm25["metrics"]["mrr"] >= dense["metrics"]["mrr"]


def test_oracle_reranker_proves_rerank_wiring(offline):
    cases = [c for c in ev.load_retrieval_cases() if c.answerable][:12]
    project_id, settings = ev.ingest_retrieval_corpus(offline, "structure")
    relevant = ev.label_chunks(offline, project_id, cases)
    texts = {str(c["_id"]): c["text"] for c in offline.db[CHUNKS].find({"project_id": project_id})}
    good = {c.question: {texts[i] for i in relevant[c.id]} for c in cases}

    class Oracle:
        def predict(self, pairs, batch_size=16):
            return [1.0 if t in good.get(q, ()) else 0.0 for q, t in pairs]

    override_reranker(CrossEncoderReranker("oracle", scorer=Oracle()))
    try:
        overrides = {"retrieval_mode": "hybrid", "rerank_enabled": True}
        result = ev.run_config(offline, project_id, settings, "5_hybrid_rrf_rerank", overrides, cases, relevant, 5)
    finally:
        override_reranker(None)
    assert result["metrics"]["mrr"] == pytest.approx(1.0)  # a perfect scorer must put a relevant chunk first whenever one is in the pool


def test_report_section_render_and_json(offline):
    report = run_evaluation(offline, ("retrieval",))
    assert "rag" not in report and "agent" not in report
    json.dumps(report)  # serialisable
    assert all("per_case" not in c for s in report["retrieval"]["chunking"].values() for c in s["configs"])
    text = render_text(report)
    assert "Hybrid + RRF" in text and "BM25 only" in text and "OFFLINE" in text


def test_evaluation_api_exposes_retrieval(make_client, tmp_path):
    from tests.conftest import auth_headers, register

    path = tmp_path / "r.json"
    path.write_text(json.dumps({"generated_at": "now", "notice": "n", "environment": {"mode": "offline"}, "caveats": [], "retrieval": {"k": 5, "chunking": {}}}))
    c = make_client(evaluation_report_path=str(path))
    h = auth_headers(register(c)["access_token"])
    assert c.get("/api/evaluation/report", headers=h).json()["retrieval"]["k"] == 5
