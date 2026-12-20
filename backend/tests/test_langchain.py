"""Phase 3: the LangChain layer (prompts, retriever, chain, history, citations, LLM errors)."""
import json
from pathlib import Path

import httpx
import pytest
from bson import ObjectId
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage

from app.core.config import Settings
from app.services.chat import load_history
from app.services.llm import LLMConfig, build_chat_model, translate_llm_error
from app.services.rag.errors import LLMError
from app.services.rag.pipeline import RagAnswer, answer_question, build_rag_chain
from app.services.rag.prompts import ANSWER_PROMPT, CONDENSE_PROMPT, NO_INFO_ANSWER
from app.services.rag.retriever import MongoVectorRetriever
from tests.conftest import auth_headers, mk_project, mk_session, register, upload_sample
from tests.fakes import FakeLLM

RAG_Q = "How does retrieval augmented generation reduce hallucination with chunks?"
BASE = dict(mongodb_uri="mongodb://x", mongodb_database="d", jwt_secret="s" * 32)


def ask(client, headers, pid, question=RAG_Q, **extra):
    return client.post(f"/api/projects/{pid}/rag/query", json={"question": question, **extra}, headers=headers)


def chat(client, headers, sid, content):
    r = client.post(f"/api/sessions/{sid}/messages", json={"content": content}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


# ------------------------------------------------------------------ prompts ---
def test_answer_prompt_has_system_history_and_question_slots():
    msgs = ANSWER_PROMPT.format_messages(
        history=[HumanMessage("What is RAG?"), AIMessage("A technique.")], question="Why?", context="[Source 1] (a.pdf)\ntext\n[End of Source 1]"
    )
    assert [m.type for m in msgs] == ["system", "human", "ai", "human"]
    assert "Do not invent citations" in msgs[0].content
    assert "Question:\nWhy?" in msgs[-1].content and "[Source 1] (a.pdf)" in msgs[-1].content
    assert ANSWER_PROMPT.format_messages(history=[], question="q", context="c")[1].type == "human"  # empty history is fine


def test_condense_prompt_and_routes_hold_no_prompt_text():
    msgs = CONDENSE_PROMPT.format_messages(history=[HumanMessage("a")], question="b")
    assert [m.type for m in msgs] == ["system", "human", "human"]
    routes = Path(__file__).parent.parent / "app" / "api" / "routes"
    for f in routes.glob("*.py"):
        assert "ChatPromptTemplate" not in f.read_text() and "You are ResearchPilot" not in f.read_text()


# ---------------------------------------------------------------- retriever ---
def _retriever(db, embedder, settings, project_id, **kw):
    return MongoVectorRetriever(db=db, embedder=embedder, settings=settings, project_id=ObjectId(project_id), **kw)


def test_retriever_returns_langchain_documents_with_full_metadata(client, alice, db, embedder, settings):
    p = mk_project(client, alice)
    doc = upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    docs = _retriever(db, embedder, settings, p["id"]).invoke(RAG_Q)
    assert docs and all(isinstance(d, Document) for d in docs)
    top = docs[0]
    assert top.page_content
    assert set(top.metadata) == {"document_id", "project_id", "filename", "page", "chunk_id", "chunk_index", "score", "section", "title"}
    assert top.metadata["document_id"] == doc["id"] and top.metadata["project_id"] == p["id"]
    assert top.metadata["filename"] == "retrieval_augmented_generation.txt" and 0.5 <= top.metadata["score"] <= 1.0


def test_retriever_top_k_default_and_override(client, alice, db, embedder, settings, vector_emu):
    p = mk_project(client, alice)
    for n in ["artificial_intelligence", "retrieval_augmented_generation", "large_language_models", "agentic_ai"]:
        upload_sample(client, alice, p["id"], n)
    assert len(_retriever(db, embedder, settings, p["id"]).invoke(RAG_Q)) == settings.top_k == 5
    assert len(_retriever(db, embedder, settings, p["id"], top_k=2).invoke(RAG_Q)) == 2
    assert vector_emu.vector_search_calls[-1]["limit"] == 2 * settings.retrieval_candidate_factor  # over-fetched, then trimmed to 2


def test_retriever_only_returns_its_own_projects_documents(client, alice, db, embedder, settings, vector_emu):
    pa, pb = mk_project(client, alice, "A"), mk_project(client, alice, "B")
    doc_a = upload_sample(client, alice, pa["id"], "retrieval_augmented_generation")
    doc_b = upload_sample(client, alice, pb["id"], "agentic_ai")
    docs_a = _retriever(db, embedder, settings, pa["id"]).invoke(RAG_Q)
    docs_b = _retriever(db, embedder, settings, pb["id"]).invoke(RAG_Q)
    assert {d.metadata["document_id"] for d in docs_a} == {doc_a["id"]}
    assert {d.metadata["document_id"] for d in docs_b} == {doc_b["id"]}
    assert vector_emu.vector_search_calls[-1]["filter"] == {"project_id": ObjectId(pb["id"])}


# --------------------------------------------------------------- the chain ---
def test_rag_chain_end_to_end_with_fake_model(client, alice, db, embedder, settings):
    p = mk_project(client, alice)
    doc = upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    llm = FakeLLM()
    chain = build_rag_chain(_retriever(db, embedder, settings, p["id"]), llm, settings)
    result = chain.invoke({"question": RAG_Q, "history": []})
    assert result.answered_from_documents and "[1]" in result.answer
    assert [s.document_id for s in result.sources] == [doc["id"]]
    assert result.sources[0].filename == "retrieval_augmented_generation.txt"
    assert len(result.documents) >= 1 and llm.condense_calls == []  # no history -> no rewrite call


def test_empty_retrieval_gives_fixed_answer_without_calling_the_model(client, alice, db, embedder, settings):
    p = mk_project(client, alice)  # no documents
    llm = FakeLLM()
    result = answer_question(db, embedder, llm, settings, ObjectId(p["id"]), RAG_Q)
    assert result.answer == NO_INFO_ANSWER and result.sources == [] and not result.answered_from_documents
    assert llm.calls == [] and llm.all_messages == []


def test_invalid_citations_are_removed_and_never_become_sources(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    llm.response = "RAG grounds answers [1]. Made up by fake.pdf, page 99 [42][7]."
    llm.source_ids = [1, 42, 7]  # structured output claims ids that were never retrieved
    body = ask(client, alice, p["id"]).json()
    assert "[42]" not in body["answer"] and "[7]" not in body["answer"] and "[1]" in body["answer"]
    assert [s["index"] for s in body["sources"]] == [1]
    assert all(s["filename"] == "retrieval_augmented_generation.txt" for s in body["sources"])  # "fake.pdf" can't appear
    assert "fake.pdf" not in json.dumps(body["sources"])


def test_sources_contain_only_retrieved_metadata_fields(client, alice):
    p = mk_project(client, alice)
    doc = upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    src = ask(client, alice, p["id"]).json()["sources"][0]
    assert src["document_id"] == doc["id"] and src["filename"] == doc["filename"] and src["chunk_id"]
    assert 0.5 <= src["score"] <= 1.0 and "page" in src


def test_model_without_structured_output_falls_back_to_text_citations(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    llm.structured = False
    llm.response = "Plain text answer [1][9]."
    body = ask(client, alice, p["id"]).json()
    assert body["answer"] == "Plain text answer [1]." and [s["index"] for s in body["sources"]] == [1]


def test_structured_parse_failure_falls_back_to_text(client, alice, llm, monkeypatch):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")

    def broken(schema, **kw):
        from langchain_core.runnables import RunnableLambda

        def fail(_):
            raise OutputParserException("model did not call the tool")

        return RunnableLambda(fail)

    monkeypatch.setattr(FakeLLM, "with_structured_output", lambda self, schema, **kw: broken(schema))
    llm.response = "Fallback answer [1]."
    body = ask(client, alice, p["id"]).json()
    assert body["answer"] == "Fallback answer [1]." and len(body["sources"]) == 1


# ----------------------------------------------------------- LLM failures ---
@pytest.mark.parametrize(
    "error,fragment",
    [
        (httpx.ReadTimeout("slow"), "too long"),
        (httpx.ConnectError("refused"), "Couldn't reach"),
        (OutputParserException("bad"), "unexpected format"),
        (RuntimeError("secret sk-123 in prompt text"), "AI service failed"),
    ],
)
def test_llm_exceptions_become_safe_messages(client, alice, llm, error, fragment):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")
    llm.error = error
    r = ask(client, alice, p["id"], "agent planning tool loop")
    assert r.status_code == 502 and fragment in r.json()["detail"] and "sk-123" not in r.text


def _real_openai(handler, **kw):
    cfg = LLMConfig.from_settings(Settings(**BASE, llm_provider="openai", llm_model="m", llm_api_key="sk-secret", llm_max_retries=0, **kw))
    return build_chat_model(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _tool_call_reply(answer, ids):
    msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "RagAnswer", "arguments": json.dumps({"answer": answer, "source_ids": ids})}}]}
    return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}]})


def test_real_langchain_openai_model_structured_answer(client, alice, db, embedder, settings):
    p = mk_project(client, alice)
    doc = upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    seen = {}

    def handler(request):
        seen["body"], seen["auth"] = json.loads(request.content), request.headers["authorization"]
        return _tool_call_reply("RAG retrieves chunks first [1].", [1, 5])

    result = answer_question(db, embedder, _real_openai(handler), settings, ObjectId(p["id"]), RAG_Q)
    assert result.answer == "RAG retrieves chunks first [1]." and [s.document_id for s in result.sources] == [doc["id"]]
    assert seen["auth"] == "Bearer sk-secret" and seen["body"]["tools"][0]["function"]["name"] == "RagAnswer"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"] and "[Source 1]" in seen["body"]["messages"][1]["content"]


@pytest.mark.parametrize("status,fragment", [(401, "credentials"), (404, "wasn't found"), (429, "busy"), (500, "returned an error")])
def test_real_provider_http_errors_are_translated(client, alice, db, embedder, settings, status, fragment):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")
    model = _real_openai(lambda r: httpx.Response(status, json={"error": {"message": "LEAK sk-secret + document text"}}))
    with pytest.raises(LLMError) as e:
        answer_question(db, embedder, model, settings, ObjectId(p["id"]), "agent planning tool loop")
    assert fragment in e.value.message and "LEAK" not in e.value.message and "sk-secret" not in e.value.message


def test_real_provider_timeout_is_translated(client, alice, db, embedder, settings):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "agentic_ai")

    def boom(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMError, match="too long"):
        answer_question(db, embedder, _real_openai(boom), settings, ObjectId(p["id"]), "agent planning tool loop")


def test_translate_llm_error_directly():
    class E(Exception):
        status_code = 403

    assert "credentials" in translate_llm_error(E()).message


def test_llm_config_and_provider_selection():
    assert LLMConfig.from_settings(Settings(**BASE)) is None
    cfg = LLMConfig.from_settings(Settings(**BASE, llm_provider="anthropic", llm_model="m", llm_api_key="k-1"))
    assert cfg.provider == "anthropic" and "k-1" not in repr(cfg)
    assert type(build_chat_model(cfg)).__name__ == "ChatAnthropic"
    assert type(_real_openai(lambda r: None)).__name__ == "ChatOpenAI"
    with pytest.raises(ValueError):
        build_chat_model(LLMConfig("nope", "m", None, None, 10, 0, 1, 0))


def test_invalid_model_configuration_stops_startup_validation():
    for kw in [dict(llm_provider="anthropic", llm_api_key="k"), dict(llm_provider="made-up", llm_model="m", llm_api_key="k")]:
        with pytest.raises(ValueError):
            Settings(**BASE, **kw)


# ------------------------------------------------------------------ history ---
def test_history_is_session_scoped_ordered_and_limited(client, alice, db):
    p = mk_project(client, alice)
    s1, s2 = mk_session(client, alice, p["id"], "one"), mk_session(client, alice, p["id"], "two")
    for i in range(3):
        chat(client, alice, s1["id"], f"question {i} about agents")
    chat(client, alice, s2["id"], "only in session two")
    hist = load_history(db, ObjectId(s1["id"]), 4)
    assert [m.type for m in hist] == ["human", "ai", "human", "ai"]  # last 4 messages, oldest first
    assert hist[-2].content == "question 2 about agents"
    assert all("session two" not in m.content for m in hist)
    assert load_history(db, ObjectId(s1["id"]), 0) == []
    assert len(load_history(db, ObjectId(s1["id"]), 100)) == 6


def test_follow_up_question_uses_history(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    upload_sample(client, alice, p["id"], "agentic_ai")
    s = mk_session(client, alice, p["id"])
    chat(client, alice, s["id"], "What is retrieval augmented generation?")
    assert llm.condense_calls == []  # first question: nothing to resolve

    follow = chat(client, alice, s["id"], "How does it reduce hallucination?")
    assert len(llm.condense_calls) == 1
    history_text, q = llm.condense_calls[0]
    assert q == "How does it reduce hallucination?" and "What is retrieval augmented generation?" in history_text
    assert follow["assistant_message"]["sources"][0]["filename"] == "retrieval_augmented_generation.txt"
    answer_msgs = llm.all_messages[-1]  # the answer prompt got the earlier turns too
    assert [m.type for m in answer_msgs] == ["system", "human", "ai", "human"]
    assert "What is retrieval augmented generation?" in answer_msgs[1].content


def test_max_history_messages_is_respected(make_client):
    c = make_client(max_history_messages=2)
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    upload_sample(c, h, p["id"], "agentic_ai")
    s = mk_session(c, h, p["id"])
    for q in ["first agent question", "second agent question", "third agent question"]:
        chat(c, h, s["id"], q)
    llm = c.app.state.llm
    assert [m.type for m in llm.all_messages[-1]][1:-1] == ["human", "ai"]  # only the last 2 messages


def test_history_disabled_means_no_rewrite_step(make_client):
    c = make_client(max_history_messages=0)
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    upload_sample(c, h, p["id"], "agentic_ai")
    s = mk_session(c, h, p["id"])
    chat(c, h, s["id"], "agent planning loop")
    chat(c, h, s["id"], "and its tools?")
    assert c.app.state.llm.condense_calls == []


def test_rag_query_with_session_id_resolves_follow_ups_and_stores_nothing(client, alice, llm):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    s = mk_session(client, alice, p["id"])
    chat(client, alice, s["id"], "What is retrieval augmented generation?")
    before = len(client.get(f"/api/sessions/{s['id']}/messages", headers=alice).json())
    r = ask(client, alice, p["id"], "How does it reduce hallucination?", session_id=s["id"])
    body = r.json()
    assert r.status_code == 200 and body["session_id"] == s["id"] and body["sources"]
    assert set(body["sources"][0]) >= {"document_id", "filename", "page", "score"}
    assert len(llm.condense_calls) == 1
    assert len(client.get(f"/api/sessions/{s['id']}/messages", headers=alice).json()) == before


def test_debug_output_shows_rewritten_query(make_client):
    c = make_client(rag_debug=True)
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    upload_sample(c, h, p["id"], "retrieval_augmented_generation")
    s = mk_session(c, h, p["id"])
    chat(c, h, s["id"], "What is retrieval augmented generation?")
    dbg = ask(c, h, p["id"], "How does it work?", session_id=s["id"], debug=True).json()["debug"]
    assert dbg["search_query"] == "What is retrieval augmented generation? How does it work?"
    assert dbg["retrieved_chunks"] and "text" not in dbg["retrieved_chunks"][0]


# ------------------------------------------------------------ access control ---
def test_rag_query_session_must_belong_to_the_user_and_project(client, alice, bob):
    pa, pa2 = mk_project(client, alice, "A"), mk_project(client, alice, "A2")
    s = mk_session(client, alice, pa["id"])
    assert ask(client, bob, pa["id"], session_id=s["id"]).status_code == 404  # not Bob's project
    assert ask(client, alice, pa2["id"], session_id=s["id"]).status_code == 404  # session of another project
    assert ask(client, alice, pa["id"], session_id="64b7f0c2a1b2c3d4e5f60718").status_code == 404  # unknown session
    assert ask(client, alice, pa["id"], session_id="not-an-id").status_code in (404, 422)
    assert ask(client, alice, "64b7f0c2a1b2c3d4e5f60718").status_code == 404  # unknown project


def test_history_of_one_session_never_reaches_another_users_chat(client, alice, bob, llm):
    pa, pb = mk_project(client, alice), mk_project(client, bob)
    sa, sb = mk_session(client, alice, pa["id"]), mk_session(client, bob, pb["id"])
    upload_sample(client, alice, pa["id"], "agentic_ai")
    upload_sample(client, bob, pb["id"], "agentic_ai")
    chat(client, alice, sa["id"], "alice secret agent planning question")
    chat(client, bob, sb["id"], "agent tool loop")
    assert "alice secret" not in json.dumps([[m.content for m in msgs] for msgs in llm.all_messages[1:]])
