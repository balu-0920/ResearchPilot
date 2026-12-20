"""Run the evaluation:  python -m app.services.evaluation.cli --mode offline|live [--only rag|agent|retrieval|all] [--output PATH] [--keep]

live     the real configuration from .env (Atlas, embedding model, LLM, search provider). Creates a throw-away project
         for `--user-email` (or a dedicated evaluation user), ingests backend/sample_data, evaluates, then deletes the project.
offline  deterministic test doubles (mongomock + vector emulator, hashing embedder, scripted LLM and web). Needs a development
         checkout (the doubles live in backend/tests) and no keys. It proves the harness and the wiring, not model quality.
"""
import argparse
import logging
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.core.security import hash_password
from app.db.mongo import USERS
from app.services.evaluation.environment import EvalEnvironment, ingest_corpus
from app.services.evaluation.evaluation_service import render_text, run_evaluation, save_report
from app.services.graph import ResearchCheckpoints
from app.services.graph.service import GraphRuntime


def _runtime(settings: Settings) -> GraphRuntime:
    return GraphRuntime(ResearchCheckpoints(settings.research_checkpoint_max_sessions), None)


def build_offline_env() -> tuple[EvalEnvironment, callable]:
    """Returns (environment, cleanup). Imports the test doubles lazily so the production image doesn't need them."""
    try:
        import mongomock
        from _pytest.monkeypatch import MonkeyPatch

        from tests.fakes import FakeEmbedder, FakeLLM
        from tests.vector_emulator import VectorEmulator
        from tests.web_fakes import PAGES, RAG_RESULTS, FakeSearchProvider, PageServer, article, make_web_service
    except ImportError as exc:  # pragma: no cover - only in a production image
        raise SystemExit(f"Offline mode needs the development checkout (backend/tests, pytest, mongomock): {exc}")
    from app.services.web.errors import WebSearchError
    from app.services.web.models import WebResult

    settings = Settings(mongodb_uri="mongodb://offline", mongodb_database="offline_eval", jwt_secret="offline-" + "x" * 32,
                        rate_limit_enabled=False, cache_enabled=False)
    db = mongomock.MongoClient(tz_aware=True)["offline_eval"]
    patch = MonkeyPatch()
    VectorEmulator().install(patch)
    user_id = db[USERS].insert_one({"name": "Evaluation", "email": "evaluation@researchpilot.local", "hashed_password": "!", "created_at": datetime.now(timezone.utc)}).inserted_id
    service, provider, server = make_web_service(settings)

    overlap = WebResult("Chunk overlap study", "https://example.org/overlap",
                        "Recent benchmarks show chunk overlap does not help retrieval and fails to improve recall for neighbouring chunks.", "Example News", "2026-03-01")
    overlap_page = article("Chunk overlap study", "Recent benchmarks show that chunk overlap does not help retrieval and fails to improve recall of neighbouring chunks.")

    def scenario(name: str) -> None:  # re-script the web doubles for a case
        provider.error, provider.results, server.pages = None, list(RAG_RESULTS), dict(PAGES)
        if name == "conflict":
            provider.results, server.pages = [overlap, *RAG_RESULTS], {**PAGES, overlap.url: overlap_page}
        elif name == "web_down":
            provider.error = WebSearchError("The web search service is unavailable.")

    env = EvalEnvironment(
        db=db, embedder=FakeEmbedder(), llm=FakeLLM(), settings=settings, web_service=service, runtime=_runtime(settings), user_id=user_id, mode="offline",
        description={"embedder": "hashing bag-of-words (test double)", "llm": "scripted stand-in (test double)", "web": "scripted fixtures (test double)",
                     "vector_search": "mongomock + Atlas emulator"},
        scenario_hook=scenario,
    )
    return env, patch.undo


def build_live_env(user_email: str | None) -> tuple[EvalEnvironment, callable]:
    from app.core.config import get_settings
    from app.db.mongo import create_client
    from app.main import _build_llm
    from app.services.rag.embeddings import EmbeddingService
    from app.services.web import WebResearchService, build_provider

    settings = get_settings()
    client = create_client(settings)
    db = client[settings.mongodb_database]
    embedder = EmbeddingService(settings.embedding_model, settings.embedding_dimension, settings.embedding_query_prefix)
    embedder.load()
    llm = _build_llm(settings)
    web = WebResearchService(settings, build_provider(settings))
    email = (user_email or "evaluation@researchpilot.local").lower()
    user = db[USERS].find_one({"email": email})
    if user is None:
        user = {"name": "Evaluation", "email": email, "hashed_password": hash_password(secrets.token_urlsafe(32)), "created_at": datetime.now(timezone.utc)}
        user["_id"] = db[USERS].insert_one(user).inserted_id
    env = EvalEnvironment(
        db=db, embedder=embedder, llm=llm, settings=settings, web_service=web if web.configured else None, runtime=_runtime(settings), user_id=user["_id"], mode="live",
        description={"embedder": settings.embedding_model, "llm": f"{settings.llm_provider}:{settings.llm_model}" if llm else "not configured",
                     "web": settings.web_search_provider or "not configured", "vector_search": "MongoDB Atlas Vector Search"},
    )
    return env, client.close


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--only", choices=["rag", "agent", "retrieval", "both", "all"], default="both")
    parser.add_argument("--output", type=Path, default=None, help="where to write the JSON report (default: EVALUATION_REPORT_PATH)")
    parser.add_argument("--user-email", default=None, help="live mode: the account that owns the throw-away project")
    parser.add_argument("--keep", action="store_true", help="live mode: keep the evaluation project afterwards")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    env, cleanup = build_offline_env() if args.mode == "offline" else build_live_env(args.user_email)
    try:
        if args.only != "retrieval":
            ingest_corpus(env)
        report = run_evaluation(env, {"both": ("rag", "agent"), "all": ("rag", "agent", "retrieval")}.get(args.only, (args.only,)))
    finally:
        if args.mode == "live" and not args.keep and env.project_id is not None:
            from app.services.projects import delete_project

            delete_project(env.db, env.user_id, str(env.project_id))
        cleanup()
    print(render_text(report))
    out = args.output or Path(env.settings.evaluation_report_path)
    print(f"\nReport written to {save_report(report, out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
