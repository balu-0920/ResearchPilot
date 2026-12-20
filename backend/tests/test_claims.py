"""Claim-level evidence association (deterministic, no LLM)."""
from app.services.guardrails.claims import QUALIFIER, check_claims

EV = {
    1: "Retrieval augmented generation grounds model answers in retrieved passages, which reduces hallucination in question answering.",
    2: "Agentic systems plan tasks, choose tools, and verify results before answering. The agent stopped after 8 iterations.",
}


def test_supported_citation_is_kept_untouched():
    a = "Retrieval augmented generation grounds model answers in retrieved passages [1]."
    r = check_claims(a, EV)
    assert r.answer == a and not r.changed and r.supported == 1


def test_wrong_citation_is_repointed_to_the_source_that_supports_it():
    a = "Retrieval augmented generation grounds model answers in retrieved passages [2]."
    r = check_claims(a, EV)
    assert r.answer.endswith("[1].") and "[2]" not in r.answer and r.repointed == 1


def test_unsupported_statement_loses_its_citation_and_is_qualified():
    a = "The system was benchmarked on twelve million customer transactions in Antarctica [1]."
    r = check_claims(a, EV)
    assert r.qualified == 1 and "[1]" not in r.answer and QUALIFIER.strip() in r.answer and r.answer.endswith(").") and "  " not in r.answer and " )" not in r.answer


def test_number_not_in_evidence_makes_a_claim_unsupported():
    a = "The agent stopped after 99 iterations [2]."
    r = check_claims(a, EV)
    assert r.qualified == 1 and "[2]" not in r.answer


def test_matching_number_is_fine():
    a = "The agent stopped after 8 iterations [2]."
    assert not check_claims(a, EV).changed


def test_headings_and_short_fragments_are_not_checked():
    a = "Summary:\nIn short [1]."
    r = check_claims(a, EV)
    assert r.claims == 0 and r.answer == a


def test_no_evidence_or_empty_answer_is_a_no_op():
    assert not check_claims("Anything at all goes here for testing purposes [1].", {}).changed
    assert check_claims("", EV).answer == ""


def test_weak_support_is_left_alone_but_counted():
    a = "Retrieval grounds model answers while bicycle stories inventing unusual tales [1]."
    r = check_claims(a, EV)
    assert not r.changed and r.claims == 1 and r.weak + r.supported == 1


def test_multiline_answer_keeps_its_structure():
    a = "Retrieval augmented generation grounds model answers in retrieved passages [1].\n\n- Agentic systems plan tasks, choose tools, and verify results before answering [2]."
    r = check_claims(a, EV)
    assert r.answer == a


# ---- through the real final validator (graph, mode=auto) ------------------------------------------------------------
from tests.conftest import mk_project, mk_session, register  # noqa: E402
from tests.test_production import upload_sample  # noqa: E402


def test_final_validator_qualifies_an_unsupported_statement(client, alice, llm):
    llm.response = "Retrieval augmented generation grounds answers in retrieved passages [1]. The platform processed twelve million Antarctic penguin invoices [1]."
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    r = client.post("/api/research/query", json={"session_id": s["id"], "question": "What is RAG?", "mode": "auto"}, headers=alice)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "penguin invoices (not verified against the sources)" in body["answer"]
    assert any("couldn't be verified" in w for w in body["warnings"])
    assert "[1]" in body["answer"]  # the supported sentence keeps its citation


def test_claim_check_can_be_disabled(make_client, llm):
    c = make_client(claim_check_enabled=False)
    h = {"Authorization": "Bearer " + register(c, "off@example.com", "Off")["access_token"]}
    llm.response = "Retrieval augmented generation grounds answers in retrieved passages [1]. The platform processed twelve million Antarctic penguin invoices [1]."
    p = mk_project(c, h)
    s = mk_session(c, h, p["id"])
    upload_sample(c, h, p["id"], "retrieval_augmented_generation")
    body = c.post("/api/research/query", json={"session_id": s["id"], "question": "What is RAG?", "mode": "auto"}, headers=h).json()
    assert "not verified against the sources" not in body["answer"]


def test_document_sources_carry_a_short_preview_snippet(client, alice, llm):
    llm.response = "Retrieval augmented generation grounds answers in retrieved passages [1]."
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    body = client.post("/api/research/query", json={"session_id": s["id"], "question": "What is RAG?", "mode": "auto"}, headers=alice).json()
    snip = body["sources"][0]["snippet"]
    assert snip and len(snip) <= 245 and "[Source" not in snip
