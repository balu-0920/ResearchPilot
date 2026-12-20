from bson import ObjectId
from pymongo.errors import OperationFailure

from app.services.rag import vector_store
from app.services.rag.errors import LLMError
from app.services.rag.prompts import NO_INFO_ANSWER
from app.services.rag.retrieval import retrieve_chunks as retrieve
from tests.conftest import auth_headers, mk_project, mk_session, register, upload_sample

RAG_Q = "How does retrieval augmented generation reduce hallucination with chunks?"
ALL = ["artificial_intelligence", "retrieval_augmented_generation", "large_language_models", "agentic_ai"]


def ask(client, headers, pid, question=RAG_Q, **extra):
    return client.post(f"/api/projects/{pid}/rag/query", json={"question": question, **extra}, headers=headers)


# ---------------------------------------------------------------- retrieval ---
def test_retrieval_returns_relevant_chunks_with_metadata_only(client, alice, db, embedder, settings):
    p = mk_project(client, alice)
    for name in ALL:
        upload_sample(client, alice, p["id"], name)

    results = retrieve(db, embedder, settings, ObjectId(p["id"]), RAG_Q)
    assert 1 <= len(results) <= settings.top_k == 5
    assert results[0].filename == "retrieval_augmented_generation.txt"
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)
    assert all(0.5 <= r.score <= 1.0 for r in results)  # Atlas cosine scores are (1+cos)/2
    top = results[0]
    assert top.text and top.document_id and top.chunk_id and top.page is None
    assert not hasattr(top, "embedding")

    for q, expected in [
        ("What is an agent that plans and calls tools in a loop?", "agentic_ai.txt"),
        ("transformer attention context window tokens", "large_language_models.txt"),
        ("Dartmouth workshop history of artificial intelligence", "artificial_intelligence.txt"),
    ]:
        assert retrieve(db, embedder, settings, ObjectId(p["id"]), q)[0].filename == expected


def test_top_k_is_configurable_and_query_uses_vector_search_filter(client, alice, db, embedder, settings, vector_emu):
    p = mk_project(client, alice)
    for name in ALL:
        upload_sample(client, alice, p["id"], name)
    assert len(retrieve(db, embedder, settings, ObjectId(p["id"]), RAG_Q, top_k=2)) == 2
    assert len(retrieve(db, embedder, settings.model_copy(update={"top_k": 3}), ObjectId(p["id"]), RAG_Q)) == 3

    spec = vector_emu.vector_search_calls[-1]
    assert spec["index"] == "chunk_embedding_index" and spec["path"] == "embedding"
    assert spec["filter"] == {"project_id": ObjectId(p["id"])} and spec["limit"] == 3 * settings.retrieval_candidate_factor
    assert len(spec["queryVector"]) == 384 and spec["numCandidates"] >= spec["limit"]


# ---------------------------------------------------------------- isolation ---
def test_project_a_cannot_retrieve_chunks_from_project_b(client, alice, db, embedder, settings):
    pa, pb = mk_project(client, alice, "A"), mk_project(client, alice, "B")  # same user, two projects
    doc_a = upload_sample(client, alice, pa["id"], "retrieval_augmented_generation")
    doc_b = upload_sample(client, alice, pb["id"], "agentic_ai")

    in_b = retrieve(db, embedder, settings, ObjectId(pb["id"]), RAG_Q)  # a RAG question asked inside project B
    assert in_b and {r.document_id for r in in_b} == {doc_b["id"]}
    in_a = retrieve(db, embedder, settings, ObjectId(pa["id"]), "agent planning tool loop")
    assert in_a and {r.document_id for r in in_a} == {doc_a["id"]}

    r = ask(client, alice, pb["id"])  # end-to-end over HTTP
    assert r.status_code == 200 and all(s["document_id"] == doc_b["id"] for s in r.json()["sources"])
    assert doc_a["id"] not in r.text


def test_isolation_holds_even_if_the_search_filter_were_ignored(client, alice, db, embedder, settings, vector_emu):
    """Defence in depth: simulate a vector search that forgets its filter; the retriever must still drop foreign chunks."""
    pa, pb = mk_project(client, alice, "A"), mk_project(client, alice, "B")
    upload_sample(client, alice, pa["id"], "retrieval_augmented_generation")
    upload_sample(client, alice, pb["id"], "agentic_ai")
    vector_emu.leaky = True
    leaked = vector_store.search(db, settings, ObjectId(pb["id"]), embedder.embed_query(RAG_Q), 5)
    assert any(c["project_id"] == ObjectId(pa["id"]) for c in leaked)  # the raw search leaks...
    results = retrieve(db, embedder, settings, ObjectId(pb["id"]), RAG_Q)
    assert results  # project B still has its own chunks
    assert not any(db["document_chunks"].find_one({"_id": ObjectId(r.chunk_id)})["project_id"] == ObjectId(pa["id"]) for r in results)  # ...the retriever doesn't


def test_other_users_cannot_query_or_chat_in_my_project(client, alice, bob):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")
    s = mk_session(client, alice, p["id"])
    assert ask(client, bob, p["id"]).status_code == 404
    assert ask(client, {}, p["id"]).status_code == 401
    assert client.post(f"/api/sessions/{s['id']}/messages", json={"content": "agents?"}, headers=bob).status_code == 404

    pb = mk_project(client, bob, "bob's")
    r = ask(client, bob, pb["id"], "agent planning tool loop")  # Bob's own empty project must not see Alice's documents
    assert r.json()["answered_from_documents"] is False and r.json()["sources"] == []


# ---------------------------------------------------------------- rag query ---
def test_rag_query_answers_with_backend_derived_sources(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    r = ask(client, alice, p["id"])
    assert r.status_code == 200
    body = r.json()
    assert body["answered_from_documents"] is True and "[1]" in body["answer"] and body["debug"] is None
    assert body["sources"][0]["index"] == 1 and body["sources"][0]["filename"] == "retrieval_augmented_generation.txt"
    assert body["sources"][0]["document_id"] and body["sources"][0]["chunk_id"]
    assert "embedding" not in r.text

    system, user = llm.calls[0]  # what the LLM was actually sent
    assert "Use only information supported by the provided context" in system and "Do not invent citations" in system
    assert "Question:\n" + RAG_Q in user and "[Source 1] (retrieval_augmented_generation.txt)" in user


def test_llm_cannot_invent_sources(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    llm.response = "RAG helps [1]. Invented by invented-paper.pdf page 99 [7][12]. Also [Source 2, 40]."
    body = ask(client, alice, p["id"]).json()
    assert "[7]" not in body["answer"] and "[12]" not in body["answer"] and "[40]" not in body["answer"]
    assert all(s["filename"] == "retrieval_augmented_generation.txt" for s in body["sources"])  # filename comes from the DB
    assert all(s["index"] <= 5 for s in body["sources"])


def test_answer_without_citations_has_no_sources(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")
    llm.response = "Some uncited statement."
    assert ask(client, alice, p["id"], "agent planning tool loop").json()["sources"] == []


def test_no_documents_returns_clear_message_without_calling_llm(client, alice, llm):
    p = mk_project(client, alice)
    body = ask(client, alice, p["id"]).json()
    assert body["answer"] == NO_INFO_ANSWER and body["sources"] == [] and body["answered_from_documents"] is False
    assert llm.calls == []


def test_similarity_threshold_yields_no_info(make_client, llm):
    c = make_client(min_similarity=0.99)
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    upload_sample(c, h, p["id"], "agentic_ai")
    assert ask(c, h, p["id"], "completely different topic about volcanoes").json()["answer"] == NO_INFO_ANSWER
    assert llm.calls == []


def test_question_validation(client, alice):
    p = mk_project(client, alice)
    for q in ["", "   ", "x" * 4001]:
        assert ask(client, alice, p["id"], q).status_code == 422


# ------------------------------------------------------------------- errors ---
def test_llm_failure_is_reported_safely(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")
    llm.error = LLMError("The AI service took too long to respond. Please try again.")
    r = ask(client, alice, p["id"], "agent planning tool loop")
    assert r.status_code == 502 and r.json()["detail"].startswith("The AI service took too long")


def test_llm_not_configured(make_client):
    c = make_client(llm_override=None)
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    upload_sample(c, h, p["id"], "agentic_ai")
    r = ask(c, h, p["id"], "agent planning tool loop")
    assert r.status_code == 503 and "isn't configured" in r.json()["detail"]
    assert ask(c, h, mk_project(c, h, "empty")["id"]).json()["answer"] == NO_INFO_ANSWER  # no docs: no LLM needed


def test_vector_search_failure_is_reported_safely(client, alice, vector_emu):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")
    vector_emu.fail_with = OperationFailure("PlanExecutor error: mongot at 10.0.0.5:27028 index 'chunk_embedding_index' not found")
    r = ask(client, alice, p["id"], "agent planning tool loop")
    assert r.status_code == 503 and "10.0.0.5" not in r.text and "mongot" not in r.text


def test_embedding_failure_at_query_time(client, alice, embedder):
    from app.services.rag.errors import EmbeddingError

    p = mk_project(client, alice)
    embedder.embed_query = lambda q: (_ for _ in ()).throw(EmbeddingError("The embedding model is not available."))
    assert ask(client, alice, p["id"]).status_code == 503


# --------------------------------------------------------------------- chat ---
def test_chat_stores_question_and_cited_answer(client, alice):
    p = mk_project(client, alice)
    doc = upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    s = mk_session(client, alice, p["id"])
    r = client.post(f"/api/sessions/{s['id']}/messages", json={"content": RAG_Q}, headers=alice)
    assert r.status_code == 201
    body = r.json()
    assert body["error"] is None and body["user_message"]["content"] == RAG_Q
    answer = body["assistant_message"]
    assert answer["role"] == "assistant" and "[1]" in answer["content"]
    assert answer["sources"][0]["document_id"] == doc["id"] and answer["sources"][0]["filename"] == "retrieval_augmented_generation.txt"

    history = client.get(f"/api/sessions/{s['id']}/messages", headers=alice).json()  # conversation is saved
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[1]["sources"] == answer["sources"] and history[0]["sources"] == []


def test_chat_keeps_the_question_when_answering_fails(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")
    s = mk_session(client, alice, p["id"])
    llm.error = LLMError("The AI service is busy. Please try again in a moment.")
    body = client.post(f"/api/sessions/{s['id']}/messages", json={"content": "agent planning tool loop"}, headers=alice).json()
    assert body["assistant_message"] is None and "busy" in body["error"] and body["user_message"]["id"]
    assert [m["role"] for m in client.get(f"/api/sessions/{s['id']}/messages", headers=alice).json()] == ["user"]


def test_chat_with_no_documents(client, alice, llm):
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    body = client.post(f"/api/sessions/{s['id']}/messages", json={"content": "anything?"}, headers=alice).json()
    assert body["assistant_message"]["content"] == NO_INFO_ANSWER and body["assistant_message"]["sources"] == [] and llm.calls == []


# -------------------------------------------------------------------- debug ---
def test_debug_mode_is_off_by_default_and_opt_in(make_client):
    default = make_client()
    h = auth_headers(register(default)["access_token"])
    p = mk_project(default, h)
    upload_sample(default, h, p["id"], "agentic_ai")
    assert ask(default, h, p["id"], "agent planning tool loop", debug=True).json()["debug"] is None  # requested but disabled

    dev = make_client(rag_debug=True)
    assert ask(dev, h, p["id"], "agent planning tool loop").json()["debug"] is None  # enabled but not requested
    d = ask(dev, h, p["id"], "agent planning tool loop", debug=True).json()["debug"]
    assert d["query"] == "agent planning tool loop"
    chunk = d["retrieved_chunks"][0]
    assert set(chunk) == {"chunk_id", "document_id", "filename", "page", "score"} and chunk["filename"] == "agentic_ai.txt"


# ------------------------------------------------------------- vector index ---
def test_vector_index_definition_and_idempotence(db, settings, vector_emu):
    assert vector_store.ensure_vector_index(db, settings) == "created"
    index = vector_emu.search_indexes["chunk_embedding_index"]
    assert index["type"] == "vectorSearch"
    vec, flt = index["definition"]["fields"]
    assert vec == {"type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine"}
    assert flt == {"type": "filter", "path": "project_id"}  # required for per-project retrieval
    assert vector_store.ensure_vector_index(db, settings) == "exists"


def test_app_starts_without_atlas_search(make_client, vector_emu):
    vector_emu.search_indexes_supported = False  # e.g. a plain `mongo` image
    c = make_client()
    assert c.app.state.vector_index_status == "unavailable"
    assert c.get("/api/health").json() == {"status": "ok"}  # Phase 1 features keep working
    h = auth_headers(register(c)["access_token"])
    assert mk_project(c, h)["id"]
