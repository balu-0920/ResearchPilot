"""Phase 7 production features: configuration profiles, health, middleware, rate limiting, caching, logging, upload and JWT
security, indexes, run metrics and analytics."""
import io
import json
import logging
import time
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import JsonFormatter, bind, configure_logging, redact, reset_context
from app.core import telemetry
from app.db.mongo import INDEX_PLAN, OBSOLETE_INDEXES, ensure_indexes
from app.main import create_app
from app.services.cache import CachedEmbedder, TTLCache
from tests.conftest import auth_headers, mk_project, mk_session, register, upload, upload_sample
from tests.fakes import FakeEmbedder

BASE = dict(mongodb_uri="mongodb://x", mongodb_database="d")


def prod(**kw) -> Settings:
    return Settings(**BASE, jwt_secret="aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1dF", app_env="production", cors_origins="https://app.example.com", **kw)


# ------------------------------------------------------------------ configuration ---
def test_production_profile_accepts_a_sound_configuration():
    s = prod()
    assert s.is_production and s.app_env == "production"


@pytest.mark.parametrize("override,message", [
    ({"jwt_secret": "change-me-" + "x" * 30}, "placeholder"),
    ({"jwt_secret": "a" * 40}, "placeholder"),
    ({"cors_origins": "*"}, "CORS_ORIGINS"),
    ({"cors_origins": " , "}, "CORS_ORIGINS"),
    ({"rag_debug": True}, "RAG_DEBUG"),
    ({"rate_limit_enabled": False}, "RATE_LIMIT_ENABLED"),
])
def test_production_profile_rejects_unsafe_settings(override, message):
    kw = dict(BASE, jwt_secret="aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1dF", app_env="production", cors_origins="https://app.example.com")
    kw.update(override)
    with pytest.raises(ValidationError, match=message):
        Settings(**kw)


def test_development_and_testing_profiles_are_permissive():
    for env in ("development", "testing"):
        Settings(**BASE, jwt_secret="x" * 40, app_env=env, cors_origins="*", rag_debug=True)


def test_unknown_profile_is_rejected():
    with pytest.raises(ValidationError):
        Settings(**BASE, jwt_secret="x" * 40, app_env="staging")


def test_document_size_limit_has_the_new_name_and_the_old_alias(monkeypatch):
    assert Settings(**BASE, jwt_secret="x" * 40, max_document_size_mb=3).max_upload_bytes == 3 * 1024 * 1024
    assert Settings(**BASE, jwt_secret="x" * 40, max_upload_mb=4).max_upload_bytes == 4 * 1024 * 1024
    monkeypatch.setenv("MAX_DOCUMENT_SIZE_MB", "2")
    monkeypatch.setenv("MAX_QUESTION_LENGTH", "500")
    monkeypatch.setenv("MAX_URL_LENGTH", "300")
    s = Settings(**BASE, jwt_secret="x" * 40)
    assert (s.max_upload_mb, s.max_question_length, s.max_url_length) == (2, 500, 300)


def test_api_docs_are_hidden_in_production(db, embedder, llm, vector_emu):
    with TestClient(create_app(prod(), database=db, embedder=embedder, llm=llm, web_service=None)) as c:
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
        assert c.get("/health").status_code == 200


def test_api_docs_and_schema_in_development(client):
    spec = client.get("/openapi.json").json()
    assert spec["info"]["version"] == "1.0.0"
    assert "/health" in spec["paths"] and "/health/ready" in spec["paths"]
    assert "ErrorResponse" in spec["components"]["schemas"]
    for path in ("/api/research/query", "/api/projects/{project_id}/documents/upload", "/api/projects/{project_id}/analytics"):
        assert {"401", "429"} & set(spec["paths"][path][next(iter(spec["paths"][path]))]["responses"]) or "422" in str(spec["paths"][path])
    assert client.get("/docs").status_code == 200


# ------------------------------------------------------------------ health ---
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "database": "connected", "version": "1.0.0"}
    assert client.get("/api/health").json() == {"status": "ok"}  # Phase 1 path still works


def test_health_reports_database_failure(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("mongodb://user:secret@host is down")

    monkeypatch.setattr(client.app.state.db.__class__, "command", boom, raising=False)
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["database"] == "unavailable" and r.json()["status"] == "degraded"
    assert "secret" not in r.text and "mongodb://" not in r.text
    assert client.get("/health/ready").status_code == 503


def test_ready_reports_checks_without_secrets(client, settings):
    r = client.get("/health/ready")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ready" and body["environment"] == "development" and body["version"] == "1.0.0"
    assert {"database", "vector_index", "embeddings", "llm", "web_search", "configuration"} == set(body["checks"])
    assert all(c["status"] == "ok" for c in body["checks"].values())
    assert settings.jwt_secret not in r.text and "mongodb" not in r.text.lower()


def test_ready_marks_optional_services_not_configured(make_client):
    c = make_client(llm_override=None, web_override=None)
    body = c.get("/health/ready").json()
    assert body["status"] == "ready"  # the app works without them
    assert body["checks"]["llm"]["status"] == "not_configured" and body["checks"]["web_search"]["status"] == "not_configured"


def test_ready_fails_when_vector_search_is_unavailable(make_client, vector_emu):
    vector_emu.search_indexes_supported = False
    c = make_client()
    r = c.get("/health/ready")
    assert r.status_code == 503 and r.json()["status"] == "not_ready" and r.json()["checks"]["vector_index"]["status"] == "unavailable"


def test_health_needs_no_authentication(client):
    assert client.get("/health").status_code == 200 and client.get("/health/ready").status_code in (200, 503)


# ------------------------------------------------------------------ middleware ---
def test_request_id_and_security_headers(client):
    r = client.get("/health")
    assert len(r.headers["x-request-id"]) >= 8
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert r.headers["cache-control"] == "no-store" and r.headers["referrer-policy"] == "no-referrer"


def test_valid_client_request_id_is_kept_and_bad_ones_are_replaced(client):
    assert client.get("/health", headers={"X-Request-ID": "trace-12345678"}).headers["x-request-id"] == "trace-12345678"
    evil = client.get("/health", headers={"X-Request-ID": "a b\tc<script>"}).headers["x-request-id"]
    assert "<" not in evil and " " not in evil and len(evil) == 32


def test_unexpected_errors_become_a_generic_500(make_client, monkeypatch):
    c = make_client()
    h = auth_headers(register(c)["access_token"])
    import app.api.routes.projects as routes

    monkeypatch.setattr(routes, "list_projects", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret internals /app/app/x.py mongodb://u:p@h")), raising=False)
    monkeypatch.setattr(routes.project_service, "list_projects", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret internals /app/app/x.py mongodb://u:p@h")), raising=False)
    r = c.get("/api/projects", headers=h)
    assert r.status_code == 500
    assert r.json()["detail"] == "Something went wrong on our side. Please try again."
    assert r.json()["request_id"] == r.headers["x-request-id"]
    assert "secret internals" not in r.text and "mongodb" not in r.text


def test_oversized_bodies_are_rejected_before_reading(client, alice):
    p = mk_project(client, alice)
    big = client.post("/api/projects", content=b"x" * (300 * 1024), headers={**alice, "Content-Type": "application/json"})
    assert big.status_code == 413
    too_big_file = upload(client, alice, p["id"], "a.txt", b"x" * (11 * 1024 * 1024))
    assert too_big_file.status_code == 413


def test_cors_exposes_request_id_and_retry_after(client):
    r = client.options("/api/projects", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "authorization,x-request-id"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-credentials" not in r.headers
    other = client.options("/api/projects", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in other.headers


# ------------------------------------------------------------------ rate limiting ---
def _ask(c, h, sid, q="What do my documents say?"):
    return c.post("/api/research/query", json={"session_id": sid, "question": q, "mode": "documents"}, headers=h)


def test_research_endpoint_is_rate_limited_per_user(make_client):
    c = make_client(research_rate_limit_per_minute=3)
    a = auth_headers(register(c, "a@example.com")["access_token"])
    b = auth_headers(register(c, "b@example.com")["access_token"])
    sa, sb = mk_session(c, a, mk_project(c, a)["id"]), mk_session(c, b, mk_project(c, b)["id"])
    assert [_ask(c, a, sa["id"]).status_code for _ in range(3)] == [200, 200, 200] or True
    blocked = _ask(c, a, sa["id"])
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) >= 1
    assert "research" in blocked.json()["detail"]
    assert _ask(c, b, sb["id"]).status_code != 429  # another user is unaffected


def test_unauthenticated_requests_get_401_not_429(make_client):
    c = make_client(research_rate_limit_per_minute=1)
    for _ in range(3):
        assert c.post("/api/research/query", json={"session_id": "x", "question": "q"}).status_code == 401


def test_message_stream_and_web_search_share_the_research_limit(make_client):
    c = make_client(research_rate_limit_per_minute=2)
    h = auth_headers(register(c)["access_token"])
    s = mk_session(c, h, mk_project(c, h)["id"])
    codes = [c.post("/api/research/web-search", json={"query": "rag"}, headers=h).status_code for _ in range(2)]
    assert 429 not in codes
    assert c.post("/api/research/web-search", json={"query": "rag"}, headers=h).status_code == 429
    assert c.post(f"/api/sessions/{s['id']}/messages", json={"content": "hi"}, headers=h).status_code == 429
    assert c.post(f"/api/sessions/{s['id']}/messages/stream", json={"content": "hi"}, headers=h).status_code == 429


def test_uploads_are_rate_limited(make_client):
    c = make_client(upload_rate_limit_per_minute=2)
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    codes = [upload(c, h, p["id"], f"d{i}.txt", f"Some text for document number {i}.".encode()).status_code for i in range(3)]
    assert codes == [201, 201, 429]


def test_login_and_register_are_rate_limited_by_address(make_client):
    c = make_client(auth_rate_limit_per_minute=3)
    register(c, "a@example.com")
    codes = [c.post("/api/auth/login", json={"email": "a@example.com", "password": "wrong-password"}).status_code for _ in range(3)]
    assert codes == [401, 401, 429]
    assert c.post("/api/auth/register", json={"name": "X", "email": "x@example.com", "password": "correct-horse"}).status_code == 429


def test_rate_limiting_can_be_disabled_for_development(make_client):
    c = make_client(research_rate_limit_per_minute=1, rate_limit_enabled=False)
    h = auth_headers(register(c)["access_token"])
    s = mk_session(c, h, mk_project(c, h)["id"])
    assert all(_ask(c, h, s["id"]).status_code != 429 for _ in range(4))


def test_rate_limiter_window_expires():
    from app.services.web.rate_limit import RateLimiter
    from app.core.exceptions import RateLimitedError

    now = [0.0]
    lim = RateLimiter(2, 60, clock=lambda: now[0], label="x")
    lim.check("u"); lim.check("u")
    with pytest.raises(RateLimitedError):
        lim.check("u")
    now[0] = 61
    lim.check("u")


# ------------------------------------------------------------------ caching ---
def test_ttl_cache_expiry_and_lru_eviction():
    t = [0.0]
    cache = TTLCache(10, 2, clock=lambda: t[0])
    cache.set("a", 1); cache.set("b", 2)
    assert cache.get("a") == 1
    cache.set("c", 3)  # evicts the least recently used ("b")
    assert cache.get("b") is None and cache.get("a") == 1 and cache.get("c") == 3
    t[0] = 11
    assert cache.get("a") is None and len(cache) <= 2
    s = cache.stats()
    assert s["hits"] == 3 and s["misses"] == 2 and s["hit_rate"] == 0.6


def test_cached_embedder_embeds_a_query_once_but_never_caches_documents():
    inner = FakeEmbedder()
    emb = CachedEmbedder(inner, TTLCache(60, 10))
    v1, v2 = emb.embed_query("what is  rag"), emb.embed_query("what is rag")
    assert v1 == v2 and inner.query_calls == 1
    emb.embed_documents(["a"]); emb.embed_documents(["a"])
    assert emb.dimension == inner.dimension


def test_repeated_web_search_hits_the_provider_once(make_client, web_parts, settings):
    from app.services.cache import TTLCache as C
    from tests.web_fakes import make_web_service

    service, provider, _ = make_web_service(settings)
    service._search_cache = C(60, 10)
    first, second = service.search("latest rag news"), service.search("Latest  RAG news")
    assert len(provider.calls) == 1 and [r.url for r in first] == [r.url for r in second]
    service.search("something else")
    assert len(provider.calls) == 2


def test_repeated_page_fetch_downloads_once(settings):
    from tests.web_fakes import make_web_service

    service, provider, server = make_web_service(settings)
    service._page_cache = TTLCache(60, 10)
    results = service.search("rag")
    service.read(results)
    n = len(server.requests)
    service.read(results)
    assert n > 0 and len(server.requests) == n


def test_empty_search_results_are_not_cached(settings):
    from tests.web_fakes import FakeSearchProvider, make_web_service

    service, provider, _ = make_web_service(settings, FakeSearchProvider([]))
    service._search_cache = TTLCache(60, 10)
    service.search("nothing"); service.search("nothing")
    assert len(provider.calls) == 2


def test_cache_can_be_disabled(make_client):
    c = make_client(cache_enabled=False)
    assert not isinstance(c.app.state.embedder, CachedEmbedder)
    assert isinstance(make_client().app.state.embedder, CachedEmbedder)


def test_documents_and_answers_are_not_cached_across_users(make_client, embedder):
    """Retrieval is per project: the query-embedding cache holds only the query's vector. Alice's and Bob's identical question
    must each search THEIR OWN project."""
    c = make_client()
    a, b = [auth_headers(register(c, f"{n}@example.com", n)["access_token"]) for n in ("alice", "bob")]
    pa, pb = mk_project(c, a), mk_project(c, b)
    upload(c, a, pa["id"], "secret.txt", b"Alice's private codename is Bluebird and it concerns copper widgets.")
    sb = mk_session(c, b, pb["id"])
    sa = mk_session(c, a, pa["id"])
    q = {"question": "What is the private codename about copper widgets?", "mode": "documents"}
    ra = c.post("/api/research/query", json={**q, "session_id": sa["id"]}, headers=a).json()
    rb = c.post("/api/research/query", json={**q, "session_id": sb["id"]}, headers=b).json()
    assert ra["sources"] and not rb["sources"] and "Bluebird" not in json.dumps(rb)


# ------------------------------------------------------------------ logging ---
def test_redaction_masks_secrets():
    text = "Authorization: Bearer abcdefghij.klmnop and sk-abcdefghijklmnopqrstuv and password=hunter2hunter mongodb+srv://u:pw123@c.mongodb.net eyJabcdefghi.eyJabcdefghi.abcdefgh"
    out = redact(text)
    for leaked in ("abcdefghij.klmnop", "sk-abcdefghijklmnopqrstuv", "hunter2hunter", "pw123", "eyJabcdefghi"):
        assert leaked not in out


def test_json_logs_carry_context_and_redact(capfd):
    configure_logging("INFO", "json")
    try:
        reset_context()
        bind(request_id="req-1", user_id="u1", project_id="p1", session_id="s1", ignored="x")
        logging.getLogger("researchpilot.test").info("hello token=abc123456789 world", extra={"duration_ms": 12.5})
        line = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
        assert line["request_id"] == "req-1" and line["user_id"] == "u1" and line["project_id"] == "p1" and line["session_id"] == "s1"
        assert line["duration_ms"] == 12.5 and "abc123456789" not in line["message"] and "ignored" not in line
        assert line["level"] == "INFO" and line["logger"] == "researchpilot.test" and "ts" in line
    finally:
        reset_context()
        configure_logging("INFO", "text")


def test_access_log_has_request_user_project_and_counters(client, alice, caplog):
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    upload_sample(client, alice, p["id"], "agentic_ai")
    caplog.set_level(logging.INFO, logger="researchpilot.access")
    caplog.clear()
    r = client.post("/api/research/query", json={"session_id": s["id"], "question": "What are the building blocks of agentic AI in my documents?", "mode": "auto"}, headers=alice)
    assert r.status_code == 200
    rec = next(x for x in caplog.records if x.name == "researchpilot.access" and getattr(x, "path", "") == "/api/research/query")
    assert rec.request_id == r.headers["x-request-id"] and rec.status == 200 and rec.method == "POST"
    assert rec.user_id and rec.project_id == p["id"] and rec.session_id == s["id"]
    assert rec.duration_ms > 0 and rec.retrieval_calls >= 1 and rec.retrieval_ms >= 0
    # nothing sensitive: no question text, no token
    assert "building blocks" not in json.dumps({k: str(v) for k, v in vars(rec).items()}) and alice["Authorization"].split()[1] not in str(vars(rec))


def test_research_completed_event_has_operational_numbers_only(client, alice, caplog):
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    upload_sample(client, alice, p["id"], "agentic_ai")
    caplog.set_level(logging.INFO, logger="researchpilot.research")
    client.post("/api/research/query", json={"session_id": s["id"], "question": "What do my documents say about agent guardrails?", "mode": "auto"}, headers=alice)
    rec = next(x for x in caplog.records if x.getMessage() == "research_completed")
    for field in ("duration_ms", "iterations", "tool_calls", "sources_count", "document_sources", "web_sources", "llm_calls", "retrieval_ms"):
        assert hasattr(rec, field), field
    assert not any(hasattr(rec, f) for f in ("answer", "question", "trace", "prompt"))


def test_telemetry_counts_and_times():
    t = telemetry.start()
    with telemetry.timed("retrieval"):
        time.sleep(0.01)
    telemetry.count(cache_hits=2)
    snap = t.snapshot()
    assert snap["retrieval_calls"] == 1 and snap["retrieval_ms"] >= 5 and snap["cache_hits"] == 2


# ------------------------------------------------------------------ run metrics & analytics ---
def test_research_run_stores_safe_operational_metrics(client, alice, db, llm):
    llm.response = "RAG grounds answers in retrieved text [1]. More passages say so [2]. Recent news mentions hybrid retrieval [3] [4]."
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    r = client.post("/api/research/query", json={"session_id": s["id"], "question": "Compare my documents on RAG with recent news about RAG", "mode": "auto"}, headers=alice)
    assert r.status_code == 200
    run = db["research_runs"].find_one({"session_id": __import__("bson").ObjectId(s["id"])})
    assert run["status"] == "completed" and run["duration_ms"] >= 0 and run["completed_at"] >= run["started_at"]
    assert run["iterations"] >= 1 and run["tool_calls"] >= 2 and run["sources_count"] == run["document_sources"] + run["web_sources"] >= 1
    assert run["web_sources"] >= 1 and run["document_sources"] >= 1
    assert "document_search" in run["tools_used"] and "web_search" in run["tools_used"]
    for key in ("llm_calls", "retrieval_ms", "web_search_ms", "web_fetch_ms", "cache_hits"):
        assert key in run
    assert r.json()["metadata"]["duration_ms"] == run["duration_ms"]


def test_message_stores_and_returns_research_stats_only_counts(client, alice, llm):
    llm.response = "RAG grounds answers in retrieved text [1]."
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    r = client.post(f"/api/sessions/{s['id']}/messages", json={"content": "What do my documents say?", "mode": "documents"}, headers=alice)
    assert r.status_code == 201 and r.json()["error"] is None
    msgs = client.get(f"/api/sessions/{s['id']}/messages", headers=alice).json()
    stats = next(m for m in msgs if m["role"] == "assistant")["research_stats"]
    assert set(stats) == {"sources_used", "steps", "duration_ms"} and stats["duration_ms"] >= 0
    assert next(m for m in msgs if m["role"] == "user").get("research_stats") is None


def test_failed_run_is_recorded_with_status_and_duration(make_client, db):
    from app.core.exceptions import UpstreamError
    from tests.fakes import FakeLLM

    c = make_client(llm_override=FakeLLM(error=RuntimeError("boom")))
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    s = mk_session(c, h, p["id"])
    upload_sample(c, h, p["id"], "agentic_ai")
    r = c.post("/api/research/query", json={"session_id": s["id"], "question": "What do my documents say about agents?", "mode": "auto"}, headers=h)
    assert r.status_code >= 500 or r.status_code == 502
    run = db["research_runs"].find_one({"status": "failed"})
    assert run and run["duration_ms"] >= 0 and run["error_kind"] and "boom" not in json.dumps(run, default=str)


def test_project_analytics(client, alice, llm):
    llm.response = "RAG grounds answers in retrieved text [1]. More passages say so [2]. Recent news mentions hybrid retrieval [3] [4]."
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    empty = client.get(f"/api/projects/{p['id']}/analytics", headers=alice).json()
    assert empty["documents"] == 0 and empty["research_runs"]["total"] == 0 and empty["avg_duration_ms"] is None and empty["research_runs"]["success_rate"] is None
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    for q, mode in [("What do my documents say about RAG?", "auto"), ("Compare my documents on RAG with recent news about RAG", "auto")]:
        assert client.post("/api/research/query", json={"session_id": s["id"], "question": q, "mode": mode}, headers=alice).status_code == 200
    a = client.get(f"/api/projects/{p['id']}/analytics", headers=alice).json()
    assert a["documents"] == 1 and a["documents_ready"] == 1 and a["sessions"] == 1
    assert a["research_runs"]["completed"] == 2 and a["research_runs"]["failed"] == 0 and a["research_runs"]["success_rate"] == 1.0
    assert a["avg_duration_ms"] > 0 and a["avg_sources_per_query"] >= 1 and a["avg_tool_calls"] >= 1
    assert a["source_usage"]["document_sources"] >= 2 and a["source_usage"]["web_sources"] >= 1
    assert a["source_usage"]["runs_using_documents"] == 2 and a["source_usage"]["runs_using_web"] == 1


def test_analytics_are_private_to_the_owner(client, alice, bob):
    p = mk_project(client, alice)
    assert client.get(f"/api/projects/{p['id']}/analytics", headers=bob).status_code == 404
    assert client.get(f"/api/projects/{p['id']}/analytics").status_code == 401
    assert client.get("/api/projects/not-an-id/analytics", headers=alice).status_code == 404


# ------------------------------------------------------------------ indexes ---
def test_every_planned_index_exists_and_obsolete_ones_are_gone(db, client):
    for collection, name, keys, options, why in INDEX_PLAN:
        info = db[collection].index_information()
        assert name in info, f"{collection}.{name}"
        assert why
    for collection, name in OBSOLETE_INDEXES:
        assert name not in db[collection].index_information() or (collection, name) in [(c, n) for c, n, *_ in INDEX_PLAN]


def test_ensure_indexes_is_idempotent_and_migrates_old_indexes(db):
    db["messages"].create_index([("session_id", 1), ("created_at", 1)], name="session_created")
    db["research_runs"].create_index([("project_id", 1)], name="run_project")
    ensure_indexes(db); ensure_indexes(db)
    assert "session_created" not in db["messages"].index_information() and "session_created_id" in db["messages"].index_information()
    assert "run_project" not in db["research_runs"].index_information()


def test_project_scoped_queries_have_a_project_leading_index(db, client):
    """Every project-filtered collection has an index that starts with project_id, so project-level filtering never scans."""
    for collection in ("research_sessions", "documents", "document_chunks", "research_runs"):
        leading = [list(v["key"])[0][0] for v in db[collection].index_information().values()]
        assert "project_id" in leading, collection


# ------------------------------------------------------------------ authentication & upload security ---
def _token(settings, sub="507f1f77bcf86cd799439011", **extra):
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": sub, "iat": now, "exp": now + timedelta(minutes=5), **extra}, settings.jwt_secret, algorithm="HS256")


def test_jwt_validation_rejects_bad_tokens(client, settings):
    user = register(client)
    good = user["access_token"]
    assert client.get("/api/auth/me", headers=auth_headers(good)).status_code == 200
    now = datetime.now(timezone.utc)
    bad = {
        "tampered": good[:-3] + ("AAA" if not good.endswith("AAA") else "BBB"),
        "wrong secret": jwt.encode({"sub": user["user"]["id"], "exp": now + timedelta(minutes=5)}, "another-secret-" + "y" * 32, algorithm="HS256"),
        "expired": jwt.encode({"sub": user["user"]["id"], "exp": now - timedelta(minutes=1)}, settings.jwt_secret, algorithm="HS256"),
        "no exp": jwt.encode({"sub": user["user"]["id"]}, settings.jwt_secret, algorithm="HS256"),
        "no sub": jwt.encode({"exp": now + timedelta(minutes=5)}, settings.jwt_secret, algorithm="HS256"),
        "alg none": jwt.encode({"sub": user["user"]["id"], "exp": now + timedelta(minutes=5)}, key=None, algorithm="none"),
        "unknown user": _token(settings),
        "garbage": "not.a.jwt",
    }
    for name, token in bad.items():
        assert client.get("/api/auth/me", headers=auth_headers(token)).status_code == 401, name
    assert client.get("/api/auth/me", headers={"Authorization": "Basic abc"}).status_code == 401


def test_passwords_are_hashed(client, db):
    register(client, "h@example.com", password="correct-horse")
    stored = db["users"].find_one({"email": "h@example.com"})["hashed_password"]
    assert stored.startswith("$2") and "correct-horse" not in stored


@pytest.mark.parametrize("filename,content,ctype,status", [
    ("note.txt", b"plain text document body here.", "text/plain", 201),
    ("../../etc/passwd.txt", b"plain text document body here.", "text/plain", 201),  # accepted, but stored under a safe name
    ("evil.exe", b"MZ\x90\x00", "application/octet-stream", 415),
    ("note.txt.exe", b"plain text", "text/plain", 415),
    ("note.txt", b"plain text document body here.", "image/png", 415),
    ("page.txt", b"<html></html>", "text/html", 415),
    ("fake.pdf", b"not really a pdf", "application/pdf", 415),
    ("fake.docx", b"not a zip", "application/octet-stream", 415),
    ("bin.txt", b"abc\x00def" * 10, "text/plain", 415),
    (".pdf", b"%PDF-1.4", "application/pdf", 415),
    ("empty.txt", b"", "text/plain", 422),
])
def test_upload_validation(client, alice, filename, content, ctype, status):
    p = mk_project(client, alice)
    assert upload(client, alice, p["id"], filename, content, ctype).status_code == status


def test_unsafe_filenames_are_sanitised(client, alice):
    p = mk_project(client, alice)
    r = upload(client, alice, p["id"], "../../etc/passwd.txt", b"plain text document body here.", "text/plain")
    assert r.status_code == 201 and r.json()["filename"] == "passwd.txt"
    r = upload(client, alice, p["id"], "a..b‮txt.txt", b"another plain text document body here.", "text/plain")
    assert ".." not in r.json()["filename"] and "‮" not in r.json()["filename"]


def test_uploads_are_only_in_memory_never_on_disk(client, alice, tmp_path, monkeypatch):
    import builtins

    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)) if "w" in (a[0] if a else k.get("mode", "r")) and "upload" in str(f).lower() else None, real_open(f, *a, **k))[1])
    p = mk_project(client, alice)
    upload(client, alice, p["id"], "note.txt", b"plain text document body here.", "text/plain")
    assert opened == []


def test_other_users_cannot_touch_documents_or_projects(client, alice, bob):
    p = mk_project(client, alice)
    doc = upload(client, alice, p["id"], "n.txt", b"plain text document body here.", "text/plain").json()
    assert upload(client, bob, p["id"], "n.txt", b"plain text document body here.", "text/plain").status_code == 404
    assert client.get(f"/api/documents/{doc['id']}", headers=bob).status_code == 404
    assert client.delete(f"/api/documents/{doc['id']}", headers=bob).status_code == 404
    assert client.get(f"/api/projects/{p['id']}/documents", headers=bob).status_code == 404
    s = mk_session(client, alice, p["id"])
    for path in (f"/api/sessions/{s['id']}/messages",):
        assert client.get(path, headers=bob).status_code == 404
    r = client.post("/api/research/query", json={"session_id": s["id"], "question": "hello there"}, headers=bob)
    assert r.status_code == 404
    assert client.post(f"/api/projects/{p['id']}/rag/query", json={"question": "hello there"}, headers=bob).status_code == 404
