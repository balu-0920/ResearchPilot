"""The graph's nodes. Each is a plain function: state in, a PARTIAL state update out.

Nodes reuse the Phase 2-4 services (MongoVectorRetriever, WebSearchRetriever / WebResearchService,
combine_context, build_generator, resolve_citations, scrub_unknown_urls). They are built per request by
`build_nodes(deps)`, so database handles, models and callbacks live in the closure and never in the state.
A node that cannot do its job records a user-safe error and lets the graph carry on with what remains.
"""
import logging
from dataclasses import asdict, dataclass
from typing import Callable

from bson import ObjectId
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from pydantic import BaseModel
from pymongo.database import Database

from app.core.config import Settings
from app.core.exceptions import DomainError, ServiceUnavailableError
from app.db.mongo import DOCUMENTS
from app.services.graph.config import GraphConfig
from app.services.graph.prompts import (
    ANALYZER_PROMPT, ANSWER_PROMPT, DEFAULT_CLARIFICATION, DIRECT_PROMPT, EVALUATOR_PROMPT,
    NO_INFO_BOTH, NO_INFO_DOCUMENTS, NO_INFO_WEB,
)
from app.services.graph.state import EvidenceAssessment, QueryPlan, ResearchState
from app.services.graph.utils import (
    clean_query, current_year, digest, document_to_evidence, error_entry, evidence_to_document, heuristic_plan,
    history_to_messages, step,
)
from app.services.llm.model import structured_runnable, translate_llm_error
from app.services.rag.embeddings import Embedder
from app.services.rag.errors import LLMError, LLMNotConfiguredError
from app.services.rag.pipeline import RagAnswer, build_generator, emit, resolve_citations
from app.services.rag.retriever import MongoVectorRetriever
from app.services.guardrails import check_claims, check_answer
from app.services.research.context_combiner import combine_context
from app.services.research.models import ResearchSource
from app.services.research.pipeline import scrub_unknown_urls
from app.services.web.rate_limit import RateLimiter
from app.services.web.retriever import WebSearchRetriever
from app.services.web.search import normalize_url
from app.services.web.service import WebResearchService

logger = logging.getLogger("researchpilot.graph")


@dataclass
class GraphDeps:
    """Everything the nodes need from the outside world. Built per request by the service."""

    db: Database
    embedder: Embedder
    model: BaseChatModel | None
    settings: Settings
    web_service: WebResearchService | None
    config: GraphConfig
    user_id: ObjectId
    limiter: RateLimiter | None = None
    on_event: Callable[[str], None] | None = None  # progress for the UI; only called for steps that really run
    today: str = ""


def _structured_call(model: BaseChatModel | None, prompt, schema: type[BaseModel], inputs: dict) -> BaseModel | None:
    """Ask the model for `schema`-shaped output. None on any failure: callers have a safe fallback."""
    if model is None:
        return None
    runnable = structured_runnable(model, schema)
    if runnable is None:
        return None
    try:
        out = (prompt | runnable).invoke(inputs)
        return out if isinstance(out, schema) else schema.model_validate(out)
    except Exception as exc:  # noqa: BLE001 - the heuristic fallback covers every failure mode
        logger.warning("%s call failed (%s); using fallback", schema.__name__, type(exc).__name__)
        return None


def _as_domain_error(exc: Exception, message: str) -> Exception:
    if isinstance(exc, DomainError):
        return exc
    logger.exception("Unexpected failure in a research step")
    return ServiceUnavailableError(message)


def build_nodes(d: GraphDeps) -> dict[str, Callable[[ResearchState], dict]]:
    cfg, settings = d.config, d.settings
    web_available = d.web_service is not None and d.web_service.configured

    def say(stage: str) -> None:
        emit(d.on_event, stage)

    # ------------------------------------------------------------------ 1. query analyzer ---
    def query_analysis(state: ResearchState) -> dict:
        say("understanding_question")
        question = state["question"]
        try:
            docs_available = d.db[DOCUMENTS].count_documents({"project_id": ObjectId(state["project_id"]), "status": "READY"}) > 0
        except Exception:  # noqa: BLE001 - let the retrieval step report a database problem properly
            docs_available = True
        out = _structured_call(
            d.model, ANALYZER_PROMPT, QueryPlan,
            {
                "history": history_to_messages(state.get("conversation_history", [])), "question": question,
                "docs_note": "yes" if docs_available else "no (the project has no ready documents)",
                "web_note": "yes" if web_available else "no", "today": d.today,
            },
        )
        plan = {**out.model_dump(), "source": "llm"} if out else heuristic_plan(question, docs_available, web_available)

        use_docs = bool(plan["use_documents"]) and docs_available
        use_web = bool(plan["use_web"]) and web_available
        warnings = []
        if plan["use_web"] and not web_available:
            warnings.append("Web search isn't configured on this server, so this answer can't use current web information.")
        if plan["use_documents"] and not docs_available:
            warnings.append("This project has no ready documents yet, so your uploads weren't searched.")
        if not use_docs and not use_web and (plan["use_documents"] or plan["use_web"]) and docs_available:
            use_docs = True  # the wanted source isn't available: the other one is the best remaining evidence
        clarify = bool(plan.get("needs_clarification")) and not (use_docs or use_web)
        query = clean_query(plan.get("standalone_question")) or question
        route = " + ".join([n for n, on in (("documents", use_docs), ("web", use_web)) if on]) or "no sources"
        return {
            "research_plan": {k: plan.get(k) for k in ("use_documents", "use_web", "time_sensitive", "needs_clarification", "source")}
            | {"clarification": plan.get("clarification") if clarify else None},
            "search_query": query, "use_documents": use_docs, "use_web": use_web,
            "time_sensitive": bool(plan.get("time_sensitive")), "docs_available": docs_available, "web_available": web_available,
            "warnings": warnings,
            "trace": [step("query_analysis", "completed", route)],
        }

    def clarify(state: ResearchState) -> dict:
        text = clean_query(state["research_plan"].get("clarification"), 300) or DEFAULT_CLARIFICATION
        return {"answer": text, "sources": [], "status": "completed", "trace": [step("clarification", "completed")]}

    # ------------------------------------------------------------- 2. document retrieval ---
    def document_retrieval(state: ResearchState) -> dict:
        say("searching_documents")
        query = state["search_query"]
        base = {"searched_documents": True, "search_log": [f"documents:{query.lower()}"]}
        try:
            retriever = MongoVectorRetriever(db=d.db, embedder=d.embedder, settings=settings, project_id=ObjectId(state["project_id"]))
            evidence = [document_to_evidence(x) for x in retriever.invoke(query)]
        except Exception as exc:  # noqa: BLE001
            err = _as_domain_error(exc, "Searching your documents failed. Please try again.")
            return {**base, "errors": [error_entry("documents", err)], "trace": [step("document_retrieval", "failed")]}
        return {**base, "document_results": evidence, "trace": [step("document_retrieval", "completed", f"{len(evidence)} passages")]}

    # ------------------------------------------------------------------- 3. web research ---
    def web_research(state: ResearchState) -> dict:
        say("searching_web")
        query = state["search_query"]
        base = {"searched_web": True, "search_log": [f"web:{query.lower()}"]}
        retriever = WebSearchRetriever(service=d.web_service, on_stage=say)
        try:
            if d.limiter is not None:
                d.limiter.check(str(d.user_id))  # every external search counts, including follow-up rounds
            evidence = [document_to_evidence(x) for x in retriever.invoke(query)]
        except Exception as exc:  # noqa: BLE001
            err = _as_domain_error(exc, "The web search failed. Please try again.")
            return {**base, "errors": [error_entry("web", err)], "trace": [step("web_research", "failed")]}
        return {**base, "web_results": evidence, "warnings": retriever.warnings, "trace": [step("web_research", "completed", f"{len(evidence)} pages")]}

    # ------------------------------------------------------------------ 4. context combiner ---
    def context_combiner(state: ResearchState) -> dict:
        docs = sorted(state.get("document_results", []), key=lambda e: -(e.get("score") or 0))
        web = list(state.get("web_results", []))
        if docs and web:
            say("combining")  # only when two kinds of source are really being merged
        return {"combined_context": [*docs, *web], "trace": [step("context_combiner", "completed", f"{len(docs)} passages, {len(web)} web pages")]}

    # ------------------------------------------------------------- 5. evidence evaluator ---
    def evidence_evaluator(state: ResearchState) -> dict:
        say("checking_evidence")
        evidence = state.get("combined_context", [])
        has_web = any(e["source_type"] == "web" for e in evidence)
        needs, suggested, missing, quality = "none", None, "", "GOOD"
        if not evidence:
            quality, missing = "INSUFFICIENT", "nothing was retrieved"
        elif state.get("time_sensitive") and state.get("web_available") and not has_web and not state.get("searched_web"):
            quality, needs, missing = "INSUFFICIENT", "web", "current information"  # old uploads alone can't answer "latest"
        else:
            a = _structured_call(
                d.model, EVALUATOR_PROMPT, EvidenceAssessment,
                {"question": state["question"], "queries": "; ".join(state.get("search_log", [])) or "none", "today": d.today,
                 "docs_note": "yes" if state.get("docs_available") else "no", "web_note": "yes" if state.get("web_available") else "no",
                 "digest": digest(evidence)},
            )
            if a is not None:
                quality, needs, suggested, missing = a.quality, a.needs, a.suggested_query, a.missing

        update: dict = {"evidence_quality": quality, "evaluation": {}, "limit_reached": False}
        if quality == "INSUFFICIENT":
            query, targets = _plan_next_round(state, needs, suggested)
            update["evaluation"] = {"missing": missing, "next_query": query, "next_documents": "documents" in targets, "next_web": "web" in targets}
            if state.get("retry_count", 0) >= cfg.max_research_iterations:
                update["limit_reached"] = True
                update["warnings"] = [f"Research stopped after {cfg.max_research_iterations} additional round(s); the available evidence may be incomplete."]
            elif not targets:
                update["warnings"] = ["No further sources were available to try; the available evidence may be incomplete."]
        update["trace"] = [step("evidence_evaluation", "completed", quality)]
        return update

    def _plan_next_round(state: ResearchState, needs: str, suggested: str | None) -> tuple[str, list[str]]:
        """Which sources to try next and with which query, never repeating a (source, query) already run."""
        tried = set(state.get("search_log", []))
        want: list[str] = []
        if needs in ("documents", "both") and state.get("docs_available"):
            want.append("documents")
        if needs in ("web", "both") and state.get("web_available"):
            want.append("web")
        if not want:  # no usable advice: try a source that hasn't been searched yet
            if state.get("web_available") and not state.get("searched_web"):
                want.append("web")
            if state.get("docs_available") and not state.get("searched_documents"):
                want.append("documents")
        current = state["search_query"]
        query = clean_query(suggested) or current
        if state.get("time_sensitive") and "web" in want and current_year() not in query:
            query = f"{query} {current_year()}"  # e.g. "RAG" -> "latest RAG developments 2026" style refinement
        fresh = [t for t in want if f"{t}:{query.lower()}" not in tried]
        return query, fresh

    def additional_research(state: ResearchState) -> dict:
        ev = state["evaluation"]
        rounds = state.get("retry_count", 0) + 1
        return {
            "retry_count": rounds, "search_query": ev["next_query"], "use_documents": ev["next_documents"], "use_web": ev["next_web"],
            "trace": [step("additional_research", "completed", f"round {rounds}")],
        }

    # ------------------------------------------------------------- 7. answer generator ---
    def answer_generator(state: ResearchState) -> dict:
        evidence = state.get("combined_context", [])
        attempts = state.get("llm_attempts", 0)
        errors = state.get("errors", [])
        searched = [s for s, on in (("documents", state.get("searched_documents")), ("web", state.get("searched_web"))) if on]
        if not evidence and searched and set(searched) <= {e["source"] for e in errors}:
            # every source that was tried failed: there is nothing honest to answer from
            return {"failure": errors[0], "status": "failed", "trace": [step("answer_generation", "skipped", "all sources failed")]}

        docs = [evidence_to_document(e) for e in evidence if e["source_type"] == "document"]
        web = [evidence_to_document(e) for e in evidence if e["source_type"] == "web"]
        context, sources = combine_context(docs, web, settings.max_context_chars)
        plan = state.get("research_plan") or {}
        if not searched:  # a wanted source wasn't available (no ready documents / no web search): say so, don't improvise
            searched = [s for s, k in (("documents", "use_documents"), ("web", "use_web")) if plan.get(k)]
        if not sources and searched:  # searched (or wanted) but nothing to use: fixed answer, no model call
            text = NO_INFO_BOTH if len(searched) == 2 else NO_INFO_DOCUMENTS if searched == ["documents"] else NO_INFO_WEB
            return {"raw_answer": {"answer": text, "source_ids": []}, "context_text": "", "candidate_sources": [], "retry_generation": False,
                    "validation_errors": [], "trace": [step("answer_generation", "completed", "no evidence")]}
        if d.model is None:
            raise LLMNotConfiguredError("The AI assistant isn't configured on this server yet.")

        say("generating")
        history = history_to_messages(state.get("conversation_history", []))
        if sources:
            runnable: Runnable = build_generator(d.model, ANSWER_PROMPT)
            inputs = {"question": state["question"], "history": history, "context": context, "today": d.today, "notes": _notes(state)}
        else:  # no sources needed for this message (greeting, thanks, how-to)
            runnable = DIRECT_PROMPT | d.model | StrOutputParser() | (lambda t: RagAnswer(answer=t.strip()))
            inputs = {"question": state["question"], "history": history}
        out = None
        while out is None:
            attempts += 1
            try:
                result = runnable.invoke(inputs)
                if not result.answer.strip():
                    raise ValueError("empty answer")
                out = result
            except DomainError:
                raise
            except Exception as exc:  # noqa: BLE001
                if attempts >= 1 + cfg.max_llm_retries:
                    raise translate_llm_error(exc) from exc
                logger.info("answer generation failed (%s); retrying", type(exc).__name__)
        return {
            "raw_answer": {"answer": out.answer, "source_ids": list(out.source_ids)}, "context_text": context,
            "candidate_sources": [asdict(s) for s in sources], "llm_attempts": attempts, "validation_errors": [], "retry_generation": False,
            "trace": [step("answer_generation", "completed")],
        }

    def _notes(state: ResearchState) -> str:
        notes = []
        quality = state.get("evidence_quality")
        if quality == "CONFLICTING":
            notes.append("The evidence was assessed as conflicting: say where the sources disagree.")
        if quality == "INSUFFICIENT" or state.get("limit_reached"):
            notes.append("The evidence may be incomplete: say what is missing instead of guessing.")
        if state.get("time_sensitive") and not any(e["source_type"] == "web" for e in state.get("combined_context", [])):
            notes.append("No current web evidence was retrieved: do not describe anything as current, latest or recent.")
        for e in state.get("errors", []):
            notes.append(f"Searching {e['source']} failed, so no evidence from {e['source']} is available.")
        if state.get("validation_errors"):
            notes.append("Your previous answer was rejected (" + "; ".join(state["validation_errors"]) + "). Cite only the numbered sources shown.")
        notes.extend(state.get("agent_notes") or [])  # Phase 6: claim status, research actually performed, limits
        return "\n".join(f"- {n}" for n in notes) or "- None."

    # ------------------------------------------------------------------ 8. citation builder ---
    def citation_builder(state: ResearchState) -> dict:
        say("verifying")
        raw = state["raw_answer"]
        candidates = [ResearchSource(**c) for c in state.get("candidate_sources", [])]
        text, cited = resolve_citations(raw["answer"], candidates, raw.get("source_ids", []))
        text = scrub_unknown_urls(text or raw["answer"], state.get("context_text", ""))
        return {"answer": text, "sources": [s.to_dict() for s in cited], "trace": [step("citation_building", "completed", f"{len(cited)} sources")]}

    # ------------------------------------------------------------------ 9. final validator ---
    def final_validator(state: ResearchState) -> dict:
        problems: list[str] = []
        warnings: list[str] = []
        answer = (state.get("answer") or "").strip()
        sources = list(state.get("sources", []))
        evidence = state.get("combined_context", [])
        by_chunk = {e["chunk_id"]: e for e in evidence if e["source_type"] == "document"}
        by_url = {e["url"]: e for e in evidence if e["source_type"] == "web"}

        if not answer:
            problems.append("empty answer")
        else:  # guardrail: no leaked secrets / prompt / internal errors, no URL that isn't a retrieved source
            secrets = [d.settings.jwt_secret, *(k.get_secret_value() for k in (d.settings.llm_api_key, d.settings.web_search_api_key) if k)]
            check = check_answer(answer, {e["url"] for e in evidence if e.get("url")}, secrets)
            if check.problems:
                logger.warning("output_guardrail", extra={"problems": ",".join(check.problems), "replaced": check.replaced})
            if check.replaced:
                warnings.append("The answer couldn't be validated, so a safe response was returned instead.")
                return {"answer": check.answer, "sources": [], "validation_errors": [], "retry_generation": False, "status": "completed",
                        "warnings": warnings, "trace": [step("final_validation", "completed", "answer replaced by a safe response")]}
            answer = check.answer
            if check.repaired:
                warnings.append("Part of the answer was removed because it couldn't be validated.")
        valid: list[dict] = []
        for s in sources:
            if s.get("type") == "web":
                e = by_url.get(s.get("url"))
                ok = e is not None and normalize_url(s["url"]) == s["url"] and s.get("domain") == e.get("domain") and s.get("title") == e.get("title")
            else:
                e = by_chunk.get(s.get("chunk_id"))
                ok = e is not None and s.get("document_id") == e["document_id"] and s.get("filename") == e["filename"] and s.get("page") == e["page"]
                if ok:
                    try:  # the document must really belong to THIS project
                        ok = d.db[DOCUMENTS].count_documents({"_id": ObjectId(s["document_id"]), "project_id": ObjectId(state["project_id"])}) == 1
                    except Exception:  # noqa: BLE001
                        ok = False
                        warnings.append("Some sources couldn't be verified and were left out.")
            if ok:
                valid.append(s)
            else:
                problems.append(f"invalid source [{s.get('index')}]")
        used_evidence = bool(state.get("candidate_sources"))
        if used_evidence and not valid:
            problems.append("no valid citations")
        claim_note = ""
        if d.settings.claim_check_enabled and answer and valid:  # claim-level association: re-point wrong citations, qualify unsupported statements
            texts = {s["index"]: ((by_url.get(s.get("url")) if s.get("type") == "web" else by_chunk.get(s.get("chunk_id"))) or {}).get("content", "") for s in valid}
            claims = check_claims(answer, {i: t for i, t in texts.items() if t})
            if claims.changed:
                answer = claims.answer
                claim_note = f"{claims.repointed} citation(s) corrected, {claims.qualified} statement(s) marked unverified"
                if claims.qualified:
                    warnings.append("Some statements couldn't be verified against the sources and are marked as such.")
                logger.info("claim_check", extra={"claims": claims.claims, "repointed": claims.repointed, "qualified": claims.qualified, "weak": claims.weak})

        update: dict = {"sources": valid, "validation_errors": problems, "warnings": warnings}
        if answer != (state.get("answer") or "").strip():
            update["answer"] = answer  # the repaired text
        can_retry = bool(problems) and state.get("llm_attempts", 0) < 1 + cfg.max_llm_retries and d.model is not None and bool(state.get("candidate_sources") or answer == "")
        if not problems:
            update |= {"status": "completed", "retry_generation": False, "trace": [step("final_validation", "completed", claim_note or None)]}
        elif can_retry:
            update |= {"retry_generation": True, "trace": [step("final_validation", "retrying", f"{len(problems)} issue(s)")]}
        elif not answer:
            update |= {"status": "failed", "retry_generation": False, "failure": {"source": "answer", "message": "The AI service returned an empty answer. Please try again.", "kind": "upstream"},
                       "trace": [step("final_validation", "failed")]}
        else:  # keep the answer with only the sources that check out, and say so
            if used_evidence and not valid:
                warnings.append("This answer couldn't be linked to specific sources.")
            update |= {"status": "completed", "retry_generation": False, "warnings": warnings, "trace": [step("final_validation", "completed", "sources filtered")]}
        return update

    return {
        "query_analysis": query_analysis, "clarify": clarify, "document_retrieval": document_retrieval, "web_research": web_research,
        "context_combiner": context_combiner, "evidence_evaluator": evidence_evaluator, "additional_research": additional_research,
        "answer_generator": answer_generator, "citation_builder": citation_builder, "final_validator": final_validator,
    }
