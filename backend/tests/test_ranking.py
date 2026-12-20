"""Retrieval candidate post-processing: query normalisation, near-duplicate removal, BM25/RRF fusion, and project isolation."""
from dataclasses import dataclass

from app.services.rag.ranking import drop_near_duplicates, normalize_query
from tests.conftest import mk_project, upload_sample


@dataclass
class C:
    text: str


def test_normalize_query_only_cleans_whitespace_and_control_characters():
    assert normalize_query("  what \n is\t RAG\x00 ?  ") == "what is RAG ?"
    assert normalize_query("Keep CASE and Punctuation, please") == "Keep CASE and Punctuation, please"


def test_near_duplicates_keep_the_best_ranked_copy():
    a = C("Retrieval augmented generation grounds answers in retrieved passages.")
    dup = C("Retrieval augmented generation grounds answers in retrieved passages!")
    other = C("Agents choose tools and verify results before answering questions.")
    assert drop_near_duplicates([a, other, dup]) == [a, other]


def test_distinct_chunks_are_not_dropped():
    items = [C("alpha beta gamma delta epsilon"), C("alpha beta gamma zeta eta theta")]
    assert drop_near_duplicates(items) == items


def test_the_same_passage_in_two_files_does_not_fill_top_k_with_copies(client, alice, db):
    """Two differently-named files containing the same text (so the upload-level duplicate check does not apply)."""
    from app.services.rag.retrieval import retrieve_chunks
    from bson import ObjectId
    from tests.conftest import upload_text

    p = mk_project(client, alice)
    body = "Retrieval augmented generation grounds answers in retrieved passages. It reduces hallucination in question answering."
    upload_text(client, alice, p["id"], "a.txt", body)
    upload_text(client, alice, p["id"], "b.txt", body + " ")  # different bytes, same content
    s = client.app.state
    chunks = retrieve_chunks(db, s.embedder, s.settings, ObjectId(p["id"]), "What is retrieval augmented generation?", 5)
    assert len(chunks) == 1


def test_hybrid_mode_returns_only_the_projects_own_chunks(make_client, db):
    from app.services.rag.retrieval import retrieve_chunks
    from bson import ObjectId
    from tests.conftest import register
    c = make_client(retrieval_mode="hybrid")
    a = {"Authorization": "Bearer " + register(c, "a1@example.com", "A")["access_token"]}
    b = {"Authorization": "Bearer " + register(c, "b1@example.com", "B")["access_token"]}
    pa, pb = mk_project(c, a), mk_project(c, b)
    upload_sample(c, a, pa["id"], "retrieval_augmented_generation")
    upload_sample(c, b, pb["id"], "agentic_ai")
    st = c.app.state
    got = retrieve_chunks(db, st.embedder, st.settings, ObjectId(pa["id"]), "agents tools planning", 5)
    assert got and all(x.project_id == pa["id"] for x in got)
    assert all(x.filename == "retrieval_augmented_generation.txt" for x in got)
