"""Retrieval evaluation: the same labelled questions run through seven retrieval configurations (and two chunking strategies).

Configurations (all use the real retrieval engine; only the settings differ):
  1 dense                       vector search only
  2 bm25                        independent project-wide BM25 only
  3 hybrid (linear)             dense + BM25 fused by weighted min-max score fusion
  4 hybrid + RRF                dense + BM25 fused by reciprocal rank fusion
  5 hybrid + RRF + rerank       ... then cross-encoder reranking of the fused pool
  6 query transformation + hybrid + RRF
  7 query transformation + hybrid + RRF + rerank

Relevance labels are chunk-level and mechanical: a stored chunk is relevant to a case when it comes from one of the case's
documents AND contains one of its evidence phrases. That makes the labels independent of the chunking strategy, so strategies
can be compared on identical questions. Cases without relevant documents (unanswerable / underspecified) are reported separately.

HONESTY: with the offline doubles, "dense" uses a hashing bag-of-words embedder and the reranker is a lexical stand-in, so those
numbers verify the harness and the wiring only. Use `--mode live` to measure the real embedding model and the real cross-encoder.
"""
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from app.db.mongo import CHUNKS, DOCUMENTS
from app.schemas.projects import ProjectCreate
from app.services.documents.ingestion import process_document
from app.services.evaluation import retrieval_metrics as rm
from app.services.evaluation.datasets import DATA_DIR
from app.services.evaluation.environment import EvalEnvironment
from app.services.projects import create_project
from app.services.rag.retrieval import retrieve_with_trace
from app.services.text_analysis import term_list
from app.services.retrieval.reranker import CrossEncoderReranker, get_reranker, override_reranker

CORPUS_DIR = DATA_DIR / "retrieval_corpus"
CASES_PATH = DATA_DIR / "retrieval_cases.json"
CATEGORIES = ["exact_keyword", "semantic", "technical_terminology", "multi_section", "similar_documents", "ambiguous", "insufficient_evidence"]

CONFIGS: list[tuple[str, dict]] = [
    ("1_dense", {"retrieval_mode": "dense"}),
    ("2_bm25", {"retrieval_mode": "bm25"}),
    ("3_hybrid_linear", {"retrieval_mode": "hybrid", "hybrid_fusion": "linear"}),
    ("4_hybrid_rrf", {"retrieval_mode": "hybrid", "hybrid_fusion": "rrf"}),
    ("5_hybrid_rrf_rerank", {"retrieval_mode": "hybrid", "hybrid_fusion": "rrf", "rerank_enabled": True}),
    ("6_query_transform_hybrid", {"retrieval_mode": "hybrid", "hybrid_fusion": "rrf", "query_expansion": True, "query_multi": True}),
    ("7_query_transform_hybrid_rerank", {"retrieval_mode": "hybrid", "hybrid_fusion": "rrf", "query_expansion": True, "query_multi": True, "rerank_enabled": True}),
]
LABELS = {
    "1_dense": "Dense only", "2_bm25": "BM25 only", "3_hybrid_linear": "Dense + BM25 (linear fusion)", "4_hybrid_rrf": "Hybrid + RRF",
    "5_hybrid_rrf_rerank": "Hybrid + RRF + reranker", "6_query_transform_hybrid": "Query transformation + hybrid",
    "7_query_transform_hybrid_rerank": "Query transformation + hybrid + reranker",
}


@dataclass(frozen=True)
class RetrievalCase:
    id: str
    category: str
    question: str
    relevant_docs: list[str]
    evidence: list[str]
    answerable: bool


def load_retrieval_cases(path: Path = CASES_PATH) -> list[RetrievalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))["cases"]
    cases = [RetrievalCase(c["id"], c["category"], c["question"], c.get("relevant_docs", []), c.get("evidence", []), bool(c.get("answerable", True))) for c in raw]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("duplicate retrieval case ids")
    unknown = {c.category for c in cases} - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown retrieval categories: {sorted(unknown)}")
    return cases


class LexicalStandIn:
    """Offline stand-in for a cross-encoder scorer: fraction of the query's words found in the passage. NOT a quality signal."""

    def predict(self, pairs, batch_size: int = 16):
        out = []
        for query, text in pairs:
            q = set(term_list(query))
            t = set(term_list(text))
            out.append(len(q & t) / len(q) if q else 0.0)
        return out


def ingest_retrieval_corpus(env: EvalEnvironment, strategy: str) -> tuple:
    """A fresh project holding the retrieval corpus chunked with `strategy`. Returns (project_id, settings used for ingestion)."""
    from datetime import datetime, timezone

    settings = env.settings.model_copy(update={"chunking_strategy": strategy})
    project = create_project(env.db, env.user_id, ProjectCreate(title=f"Retrieval evaluation ({strategy})", description="Created by the evaluation run"))
    for path in sorted(CORPUS_DIR.glob("*.md")):
        content = path.read_bytes()
        now = datetime.now(timezone.utc)
        doc_id = env.db[DOCUMENTS].insert_one({
            "project_id": project["_id"], "filename": path.name, "file_type": "md", "file_size": len(content), "status": "UPLOADED",
            "chunk_count": 0, "error": None, "created_at": now, "updated_at": now,
        }).inserted_id
        process_document(env.db, env.embedder, settings, doc_id, content, "md")
    expected = len(list(CORPUS_DIR.glob("*.md")))
    ready = env.db[DOCUMENTS].count_documents({"project_id": project["_id"], "status": "READY"})
    if ready != expected:
        raise RuntimeError(f"Only {ready} of {expected} retrieval documents were processed.")
    return project["_id"], settings


def _norm(text: str) -> str:
    return rm._norm(text)


def label_chunks(env: EvalEnvironment, project_id, cases: list[RetrievalCase]) -> dict[str, set[str]]:
    """case id -> ids of the stored chunks that are relevant (document in the case's list AND an evidence phrase present)."""
    chunks = list(env.db[CHUNKS].find({"project_id": project_id}, {"text": 1, "metadata": 1}))
    labelled: dict[str, set[str]] = {}
    for case in cases:
        phrases = [_norm(e) for e in case.evidence]
        labelled[case.id] = {
            str(c["_id"]) for c in chunks
            if (c.get("metadata") or {}).get("filename") in case.relevant_docs and any(p in _norm(c["text"]) for p in phrases)
        }
    return labelled


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def run_config(env: EvalEnvironment, project_id, base_settings, name: str, overrides: dict, cases: list[RetrievalCase],
               relevant: dict[str, set[str]], k: int) -> dict:
    settings = base_settings.model_copy(update={**overrides, "top_k": k})
    per_case, answerable_scores, unanswerable_scores = [], [], []
    retrieval_ms, rerank_ms, total_ms, rerank_applied, rerank_expected = [], [], [], 0, 0
    for case in cases:
        t0 = time.perf_counter()
        chunks, result = retrieve_with_trace(env.db, env.embedder, settings, project_id, case.question, k)
        wall_ms = (time.perf_counter() - t0) * 1000
        t = result.trace.timings
        retrieval_ms.append(t.total_ms - t.rerank_ms)
        rerank_ms.append(t.rerank_ms)
        total_ms.append(wall_ms)
        if overrides.get("rerank_enabled"):
            rerank_expected += 1
            rerank_applied += 1 if result.trace.rerank_status == "applied" else 0
        top_score = chunks[0].score if chunks else 0.0
        (answerable_scores if case.answerable else unanswerable_scores).append(top_score)
        ids = [c.chunk_id for c in chunks]
        rel = relevant[case.id]
        flags = [i in rel for i in ids]
        row = {"id": case.id, "category": case.category, "answerable": case.answerable, "retrieved": len(ids), "top_score": round(top_score, 4)}
        if case.answerable:
            row.update(rm.ranking_metrics(ids, rel, k))
            row["evidence_recall"] = rm.evidence_recall([c.text for c in chunks], case.evidence)
            row["context_precision"] = rm.context_precision(flags)
            row["context_relevance"] = rm.context_relevance(flags)
            row["relevant_labelled"] = len(rel)
        row["diversity"] = rm.diversity([(c.filename, c.text) for c in chunks])
        row["duplicate_rate"] = rm.duplicate_rate([c.text for c in chunks])
        row["fallbacks"] = result.trace.fallbacks
        per_case.append(row)

    def avg(rows, key):
        return rm.mean([r.get(key) for r in rows])

    answerable = [r for r in per_case if r["answerable"] and r.get("relevant_labelled")]
    keys = [f"precision@{k}", f"recall@{k}", "ap", "rr", f"ndcg@{k}", f"hit@{k}", "evidence_recall", "context_precision", "context_relevance"]
    metrics = {key: avg(answerable, key) for key in keys}
    metrics["map"] = metrics.pop("ap")
    metrics["mrr"] = metrics.pop("rr")
    metrics["diversity"] = avg(per_case, "diversity")
    metrics["duplicate_rate"] = avg(per_case, "duplicate_rate")
    by_category = {}
    for cat in CATEGORIES:
        rows = [r for r in answerable if r["category"] == cat]
        if rows:
            by_category[cat] = {"cases": len(rows), "mrr": avg(rows, "rr"), f"ndcg@{k}": avg(rows, f"ndcg@{k}"), f"recall@{k}": avg(rows, f"recall@{k}"),
                                f"hit@{k}": avg(rows, f"hit@{k}")}
    # How well does the top score separate answerable from unanswerable questions? P(answerable top score > unanswerable top score).
    pairs = [(a, u) for a in answerable_scores for u in unanswerable_scores]
    separability = (sum(1.0 if a > u else 0.5 if a == u else 0.0 for a, u in pairs) / len(pairs)) if pairs else None
    return {
        "name": name, "label": LABELS[name], "settings": overrides, "metrics": metrics, "by_category": by_category,
        "abstention_signal": {"answerable_top_score": rm.mean(answerable_scores), "unanswerable_top_score": rm.mean(unanswerable_scores), "separability": separability},
        "latency_ms": {"retrieval_mean": rm.mean(retrieval_ms), "rerank_mean": rm.mean(rerank_ms), "total_mean": rm.mean(total_ms),
                       "total_p95": _percentile(total_ms, 0.95)},
        "reranker_applied": f"{rerank_applied}/{rerank_expected}" if rerank_expected else None,
        "per_case": per_case,
    }


def run_retrieval_evaluation(env: EvalEnvironment, cases: list[RetrievalCase] | None = None, k: int = 5, chunking_strategies=("fixed", "structure"),
                             configs: list[tuple[str, dict]] | None = None) -> dict:
    cases = cases or load_retrieval_cases()
    configs = configs or CONFIGS
    offline = env.mode == "offline"
    if offline:
        override_reranker(CrossEncoderReranker("lexical-stand-in", scorer=LexicalStandIn()))
    created: list = []
    out: dict = {"k": k, "cases": len(cases), "answerable": sum(c.answerable for c in cases), "documents": len(list(CORPUS_DIR.glob("*.md"))),
                 "categories": {cat: sum(1 for c in cases if c.category == cat) for cat in CATEGORIES}, "chunking": {}}
    try:
        for strategy in chunking_strategies:
            project_id, settings = ingest_retrieval_corpus(env, strategy)
            created.append(project_id)
            relevant = label_chunks(env, project_id, cases)
            n_chunks = env.db[CHUNKS].count_documents({"project_id": project_id})
            results = [run_config(env, project_id, settings, name, overrides, cases, relevant, k) for name, overrides in configs]
            out["chunking"][strategy] = {"chunks": n_chunks, "unlabelled_answerable_cases": [c.id for c in cases if c.answerable and not relevant[c.id]],
                                         "configs": results}
    finally:
        if offline:
            override_reranker(None)
        from app.services.projects import delete_project

        for pid in created:  # the throw-away projects (and their chunks) never outlive the run
            try:
                delete_project(env.db, env.user_id, str(pid))
            except Exception:  # noqa: BLE001 - cleanup must not hide the real result
                pass
    out["note"] = ("OFFLINE: dense = hashing bag-of-words, reranker = lexical stand-in. Verifies the harness and wiring; not evidence about real models."
                   if offline else "LIVE: real embedding model and cross-encoder (if installed); a config whose reranker_applied is below 100% fell back to the fused order.")
    return out


def render_retrieval_text(section: dict, strategy: str | None = None) -> str:
    k = section["k"]
    strategy = strategy or next(iter(section["chunking"]))
    data = section["chunking"][strategy]
    lines = [f"Retrieval evaluation ({section['cases']} cases, {section['answerable']} answerable, chunking={strategy}, {data['chunks']} chunks, K={k})",
             f"{'configuration':44} {'P@'+str(k):>6} {'R@'+str(k):>6} {'MAP':>6} {'MRR':>6} {'nDCG':>6} {'Hit':>6} {'ms':>7}"]
    f = lambda v: "  n/a " if v is None else f"{v:6.3f}"
    for c in data["configs"]:
        m = c["metrics"]
        lines.append(f"{c['label']:44} {f(m[f'precision@{k}'])} {f(m[f'recall@{k}'])} {f(m['map'])} {f(m['mrr'])} {f(m[f'ndcg@{k}'])} {f(m[f'hit@{k}'])} {c['latency_ms']['total_mean']:7.1f}")
    lines.append(section["note"])
    return "\n".join(lines)
