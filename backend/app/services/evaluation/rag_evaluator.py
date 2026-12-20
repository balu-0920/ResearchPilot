"""RAG evaluation: run each question through the existing pipeline and score retrieval and (when an LLM is configured) the answer.

Retrieval (needs only the embedder and the database):
  retrieval_precision  - retrieved chunks that come from an expected source file / all retrieved chunks
  source_recall        - expected source files that were retrieved at least once / expected source files
  context_relevance    - retrieved chunks that cover at least one expected answer point / all retrieved chunks
  context_recall       - expected answer points covered by the retrieved text / expected points
Answer (needs the LLM; skipped and reported as `null`, never guessed, when it is missing):
  faithfulness         - answer sentences supported by the retrieved text / answer sentences
  answer_relevance     - share of the question's content words the answer picks up
  answer_correctness   - expected answer points covered by the answer / expected points
  citation_accuracy    - [n] markers whose sentence is supported by the cited source / valid markers
  citation_completeness- factual sentences carrying a citation / factual sentences
  abstention_correct   - (unanswerable questions only) the pipeline did not claim an answer from the documents
"""
import logging
import time

from app.services.evaluation.citation_evaluator import evaluate_citations
from app.services.evaluation.datasets import RagCase
from app.services.evaluation.environment import EvalEnvironment
from app.services.evaluation.metrics import mean, points_covered, precision_at_k, ratio, summarize
from app.services.rag.pipeline import answer_question
from app.services.rag.retrieval import retrieve_chunks

logger = logging.getLogger("researchpilot.evaluation")


def evaluate_rag_case(env: EvalEnvironment, case: RagCase) -> dict:
    result: dict = {"id": case.id, "question": case.question, "answerable": case.answerable}
    t0 = time.perf_counter()
    chunks = retrieve_chunks(env.db, env.embedder, env.settings, env.project_id, case.question)
    result["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    result["retrieved_files"] = [c.filename for c in chunks]
    retrieved_text = "\n".join(c.text for c in chunks)

    if case.answerable:
        expected = set(case.expected_sources)
        result["retrieval_precision"] = precision_at_k([c.filename in expected for c in chunks])
        result["source_recall"] = ratio(len(expected & {c.filename for c in chunks}), len(expected))
        covered_chunks = [any(points_covered([p], c.text)[0] for p in case.expected_answer_points) for c in chunks]
        result["context_relevance"] = precision_at_k(covered_chunks)
        got, total = points_covered(case.expected_answer_points, retrieved_text)
        result["context_recall"] = ratio(got, total)

    if env.llm is None:
        result["answer_skipped"] = "no LLM configured"
        return result
    try:
        rag = answer_question(env.db, env.embedder, env.llm, env.settings, env.project_id, case.question, [])
    except Exception as exc:  # noqa: BLE001 - one failing case must not abort the run
        logger.warning("rag evaluation case %s failed: %s", case.id, type(exc).__name__)
        result["error"] = type(exc).__name__
        return result

    result["answered_from_documents"] = rag.answered_from_documents
    if not case.answerable:
        result["abstention_correct"] = not rag.answered_from_documents
        return result
    by_chunk = {d.metadata["chunk_id"]: d.page_content for d in rag.documents}
    evidence_by_index = {s.index: by_chunk.get(s.chunk_id, "") for s in rag.sources}
    from app.services.evaluation.metrics import faithfulness, question_term_coverage

    sup, n = faithfulness(rag.answer, list(by_chunk.values()))
    cit = evaluate_citations(rag.answer, set(evidence_by_index), evidence_by_index)
    got, total = points_covered(case.expected_answer_points, rag.answer)
    result |= {
        "faithfulness": ratio(sup, n), "answer_relevance": question_term_coverage(case.question, rag.answer),
        "answer_correctness": ratio(got, total), "citation_accuracy": cit.correctness, "citation_completeness": cit.completeness,
        "citation_validity": cit.validity, "sources_cited": len(rag.sources),
    }
    return result


METRICS = ["retrieval_precision", "source_recall", "context_relevance", "context_recall", "faithfulness", "answer_relevance",
           "answer_correctness", "citation_accuracy", "citation_completeness", "citation_validity"]


def run_rag_evaluation(env: EvalEnvironment, cases: list[RagCase]) -> dict:
    results = [evaluate_rag_case(env, c) for c in cases]
    abstain = [r["abstention_correct"] for r in results if "abstention_correct" in r]
    return {
        "questions": len(cases),
        "answerable": sum(c.answerable for c in cases),
        "unanswerable": sum(not c.answerable for c in cases),
        "top_k": env.settings.top_k,
        "metrics": {m: summarize(r.get(m) for r in results) for m in METRICS}
        | {"abstention_accuracy": {"mean": mean([1.0 if a else 0.0 for a in abstain]), "n": len(abstain)}},
        "avg_retrieval_ms": mean(r.get("retrieval_ms") for r in results),
        "errors": sum(1 for r in results if "error" in r),
        "cases": results,
    }
