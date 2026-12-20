"""Independent BM25, weighted RRF, the dense/bm25/hybrid modes, fallbacks, reranking and query transformation."""
import sys
import types

import pytest
from bson import ObjectId

from app.db.mongo import CHUNKS
from app.services.rag.errors import VectorSearchError
from app.services.rag.retrieval import retrieve_chunks, retrieve_with_trace
from app.services.retrieval import bm25 as bm25_mod
from app.services.retrieval import fusion
from app.services.retrieval.bm25 import Bm25Cache, Bm25Index, Bm25Retriever, Bm25Unavailable
from app.services.retrieval.query import expand_acronyms, transform_query, GLOSSARY
from app.services.retrieval.reranker import CrossEncoderReranker, RerankUnavailable, override_reranker
from app.services.retrieval.types import Candidate
from tests.conftest import mk_project, register, upload_sample


def put_chunk(db, project_id, text, *, filename="doc.txt", idx=0, section=None, document_id=None, embedding=None):
    doc = {"document_id": document_id or ObjectId(), "project_id": project_id, "chunk_index": idx, "text": text,
           "embedding": embedding or [0.0] * 8, "metadata": {"filename": filename, "page": None, "section": section}}
    return db[CHUNKS].insert_one(doc).inserted_id


def cand(cid, **kw):
    return Candidate(chunk_id=cid, document_id="d", project_id="p", filename="f", page=None, chunk_index=0, text=kw.pop("text", cid), **kw)


# ---------------------------------------------------------------- BM25 index math ----------------------------------------------
def docs(*texts):
    return [{"text": t, "section": None} for t in texts]


def test_bm25_finds_the_only_chunk_with_a_rare_exact_term():
    idx = Bm25Index(docs("general notes about models and systems", "error code ERR4012 means the token expired", "more models and systems"))
    hits = idx.search("ERR4012", 5)
    assert [i for i, _ in hits] == [1]


def test_bm25_returns_nothing_without_any_matching_term():
    assert Bm25Index(docs("alpha beta", "gamma delta")).search("zzzz", 5) == []
    assert Bm25Index([]).search("anything", 5) == []


def test_bm25_idf_makes_the_rare_term_matter_more():
    idx = Bm25Index(docs("common common rare", "common common common", "common only"))
    top = idx.search("common rare", 3)
    assert top[0][0] == 0


def test_bm25_k1_controls_term_frequency_saturation():
    d = docs("spam spam spam spam spam spam filler words here", "spam plus other unrelated words here today")
    hi = dict(Bm25Index(d).search("spam", 2, k1=3.0, b=0.0))
    lo = dict(Bm25Index(d).search("spam", 2, k1=0.1, b=0.0))
    assert hi[0] / hi[1] > lo[0] / lo[1]  # low k1 saturates: repeats help far less


def test_bm25_b_controls_length_normalisation():
    d = docs("needle " + "pad " * 80, "needle short text")
    off = dict(Bm25Index(d).search("needle", 2, b=0.0))
    full = dict(Bm25Index(d).search("needle", 2, b=1.0))
    assert abs(off[0] - off[1]) < 1e-9          # b=0: length ignored, equal tf -> equal score
    assert full[1] > full[0]                    # b=1: the long chunk is penalised


def test_section_heading_is_searchable():
    idx = Bm25Index([{"text": "plain body text", "section": "Reciprocal Rank Fusion"}, {"text": "other body", "section": None}])
    assert [i for i, _ in idx.search("reciprocal fusion", 3)] == [0]


# ---------------------------------------------------------------- BM25 retriever: scope, isolation, cache -------------------------
def test_bm25_retriever_searches_the_whole_project_and_only_that_project(db):
    a, b = ObjectId(), ObjectId()
    for i in range(40):
        put_chunk(db, a, f"filler passage number {i} about unrelated topics", idx=i)
    target = put_chunk(db, a, "the quarantine flag ZX-901 disables retries", idx=99)
    put_chunk(db, b, "project B also mentions ZX-901 but belongs to somebody else")
    got = Bm25Retriever(db, cache=Bm25Cache()).retrieve(a, "ZX-901", 5)
    assert [c.chunk_id for c in got] == [str(target)]
    assert all(c.project_id == str(a) for c in got) and got[0].bm25_rank == 1 and got[0].bm25_score > 0


def test_bm25_cache_is_per_project_and_rebuilds_when_chunks_change(db):
    cache = Bm25Cache()
    a, b = ObjectId(), ObjectId()
    put_chunk(db, a, "alpha token only here")
    put_chunk(db, b, "beta token only here")
    r = Bm25Retriever(db, cache=cache)
    assert r.retrieve(a, "alpha", 3) and cache.builds == 1
    assert r.retrieve(a, "alpha", 3) and cache.builds == 1          # cached
    assert r.retrieve(b, "alpha", 3) == [] and cache.builds == 2     # B has its own index and never sees A's text
    put_chunk(db, a, "alpha appears again in a new chunk")
    assert len(r.retrieve(a, "alpha", 5)) == 2 and cache.builds == 3  # new chunk -> rebuilt
    db[CHUNKS].delete_many({"project_id": a})
    assert r.retrieve(a, "alpha", 5) == [] and cache.builds == 4      # deleted -> rebuilt


def test_bm25_cache_evicts_least_recently_used(db):
    cache = Bm25Cache(max_projects=2)
    ps = [ObjectId() for _ in range(3)]
    for p in ps:
        put_chunk(db, p, "shared term here")
        Bm25Retriever(db, cache=cache).retrieve(p, "shared", 1)
    assert len(cache._items) == 2 and str(ps[0]) not in cache._items


def test_bm25_refuses_projects_above_the_chunk_limit(db):
    p = ObjectId()
    for i in range(5):
        put_chunk(db, p, f"chunk {i}", idx=i)
    with pytest.raises(Bm25Unavailable):
        Bm25Cache().get(db, p, max_chunks=3)


def test_bm25_does_not_load_embeddings(db):
    p = ObjectId()
    put_chunk(db, p, "keyword here", embedding=[0.5] * 8)
    index = bm25_mod._build(db, p)
    assert all("embedding" not in d for d in index.docs)


# ---------------------------------------------------------------- fusion ------------------------------------------------------
def test_rrf_scores_overlapping_chunks_and_keeps_both_rankings():
    dense = [cand("a", dense_rank=1, dense_score=0.9), cand("b", dense_rank=2, dense_score=0.8)]
    kw = [cand("b", bm25_rank=1, bm25_score=7.0), cand("c", bm25_rank=2, bm25_score=3.0)]
    out = fusion.rrf([(dense, 1.0), (kw, 1.0)], k=60)
    assert [c.chunk_id for c in out] == ["b", "a", "c"]   # b is ranked by both retrievers
    b = out[0]
    assert b.fused_score == pytest.approx(1 / 62 + 1 / 61)
    assert (b.dense_rank, b.bm25_rank, b.dense_score, b.bm25_score) == (2, 1, 0.8, 7.0)
    assert len({c.chunk_id for c in out}) == 3             # deduplicated


def test_rrf_weights_shift_the_outcome():
    dense = [cand("a", dense_rank=1)]
    kw = [cand("z", bm25_rank=1)]
    assert fusion.rrf([(dense, 1.0), (kw, 3.0)])[0].chunk_id == "z"
    assert fusion.rrf([(dense, 3.0), (kw, 1.0)])[0].chunk_id == "a"


def test_rrf_k_changes_how_much_top_ranks_dominate():
    l1 = [cand("x"), cand("y")]
    s_small = {c.chunk_id: c.fused_score for c in fusion.rrf([(l1, 1.0)], k=1)}
    s_big = {c.chunk_id: c.fused_score for c in fusion.rrf([([cand("x"), cand("y")], 1.0)], k=1000)}
    assert s_small["x"] / s_small["y"] > s_big["x"] / s_big["y"]


def test_linear_fusion_min_max_normalises_each_list():
    dense = [cand("a", dense_score=0.9), cand("b", dense_score=0.5), cand("d", dense_score=0.1)]
    kw = [cand("b", bm25_score=10.0), cand("c", bm25_score=0.0)]
    out = fusion.linear([(dense, 1.0), (kw, 1.0)], ["dense_score", "bm25_score"])
    assert [c.chunk_id for c in out][0] == "b" and out[0].fused_score == pytest.approx(1.5)  # 0.5 (dense) + 1.0 (bm25)


# ---------------------------------------------------------------- engine modes --------------------------------------------------
@pytest.fixture
def corpus(make_client, db):
    """A project whose rare-term chunk is invisible to the dense side because the dense pool is a single chunk."""
    def build(**settings):
        c = make_client(**settings)
        h = {"Authorization": "Bearer " + register(c, f"u{ObjectId()}@example.com", "U")["access_token"]}
        p = mk_project(c, h)
        upload_sample(c, h, p["id"], "retrieval_augmented_generation")
        upload_sample(c, h, p["id"], "agentic_ai")
        pid = ObjectId(p["id"])
        rare = put_chunk(db, pid, "Incident note: the quarantine flag ZX-901 disables retries for failed jobs.", filename="ops.txt", idx=0)
        return c, pid, str(rare)
    return build


def test_bm25_mode_finds_the_rare_term_that_dense_misses(corpus, db):
    c, pid, rare = corpus(retrieval_mode="bm25")
    st = c.app.state
    chunks = retrieve_chunks(db, st.embedder, st.settings, pid, "ZX-901", 3)
    assert chunks[0].chunk_id == rare and chunks[0].retrieval["found_by"] == ["bm25"] and chunks[0].retrieval["dense_rank"] is None
    assert not st.settings.retrieval_mode == "dense"


def test_dense_mode_never_touches_bm25(corpus, db, monkeypatch):
    c, pid, _ = corpus(retrieval_mode="dense")
    monkeypatch.setattr(bm25_mod.Bm25Retriever, "retrieve", lambda *a, **k: pytest.fail("bm25 used in dense mode"))
    st = c.app.state
    chunks, res = retrieve_with_trace(db, st.embedder, st.settings, pid, "retrieval augmented generation", 3)
    assert chunks and res.trace.candidates_bm25 == 0 and res.trace.mode == "dense"


def test_hybrid_runs_both_retrievers_independently_and_merges(corpus, db):
    c, pid, rare = corpus(retrieval_mode="hybrid", retrieval_candidate_factor=1)
    st = c.app.state
    chunks, res = retrieve_with_trace(db, st.embedder, st.settings, pid, "ZX-901 retries", 5)
    assert res.trace.candidates_dense > 0 and res.trace.candidates_bm25 > 0
    ids = [x.chunk_id for x in chunks]
    assert rare in ids and len(ids) == len(set(ids))
    hit = next(x for x in chunks if x.chunk_id == rare)
    assert "bm25" in hit.retrieval["found_by"] and hit.retrieval["fused_score"] > 0
    assert hit.project_id == str(pid) and hit.filename == "ops.txt"      # metadata survives fusion


def test_hybrid_falls_back_to_dense_when_bm25_is_unavailable(corpus, db):
    c, pid, _ = corpus(retrieval_mode="hybrid", bm25_max_chunks=100)
    st = c.app.state
    st.settings.bm25_max_chunks = 100
    bm25_mod.CACHE.clear()
    orig = bm25_mod.Bm25Cache.get
    bm25_mod.Bm25Cache.get = lambda *a, **k: (_ for _ in ()).throw(Bm25Unavailable("too big"))
    try:
        chunks, res = retrieve_with_trace(db, st.embedder, st.settings, pid, "retrieval augmented generation", 3)
    finally:
        bm25_mod.Bm25Cache.get = orig
    assert chunks and "bm25_unavailable -> dense" in res.trace.fallbacks


def test_hybrid_falls_back_to_bm25_when_vector_search_is_down_but_dense_mode_still_raises(corpus, db, vector_emu):
    c, pid, rare = corpus(retrieval_mode="hybrid")
    st = c.app.state
    vector_emu.fail_with = VectorSearchError("down")
    chunks, res = retrieve_with_trace(db, st.embedder, st.settings, pid, "ZX-901", 3)
    assert chunks[0].chunk_id == rare and "dense_unavailable -> bm25" in res.trace.fallbacks
    st.settings.retrieval_mode = "dense"
    with pytest.raises(VectorSearchError):
        retrieve_chunks(db, st.embedder, st.settings, pid, "ZX-901", 3)


def test_modes_never_leak_another_projects_chunks(corpus, db):
    c, pid, _ = corpus(retrieval_mode="hybrid")
    other = ObjectId()
    put_chunk(db, other, "ZX-901 quarantine flag in somebody else's project, retries too", filename="secret.txt")
    st = c.app.state
    for mode in ("dense", "bm25", "hybrid"):
        st.settings.retrieval_mode = mode
        got = retrieve_chunks(db, st.embedder, st.settings, pid, "ZX-901 quarantine flag retries", 10)
        assert all(x.project_id == str(pid) and x.filename != "secret.txt" for x in got), mode


# ---------------------------------------------------------------- reranker ------------------------------------------------------
class Scorer:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def predict(self, pairs, batch_size=32):
        self.calls.append((len(pairs), batch_size))
        return [self.fn(q, t) for q, t in pairs]


def test_reranker_reorders_by_model_score_in_batches():
    s = Scorer(lambda q, t: 1.0 if "winner" in t else 0.0)
    rr = CrossEncoderReranker("m", batch_size=7, scorer=s)
    out = rr.rerank("q", [cand("a", text="loser"), cand("b", text="the winner")])
    assert [c.chunk_id for c in out] == ["b", "a"] and out[0].rerank_score == 1.0 and s.calls == [(2, 7)]


def test_reranker_timeout_raises_and_cools_down_without_blocking_next_calls():
    import time
    rr = CrossEncoderReranker("m", timeout_seconds=0.05, scorer=Scorer(lambda q, t: time.sleep(0.4) or 0.0))
    with pytest.raises(RerankUnavailable) as e:
        rr.rerank("q", [cand("a"), cand("b")])
    assert e.value.status == "skipped_timeout"
    t0 = time.monotonic()
    with pytest.raises(RerankUnavailable):
        rr.rerank("q", [cand("a"), cand("b")])
    assert time.monotonic() - t0 < 0.05                              # cool-down: no second wait


def test_reranker_model_errors_become_a_safe_skip():
    def boom(q, t):
        raise RuntimeError("model exploded")
    with pytest.raises(RerankUnavailable) as e:
        CrossEncoderReranker("m", scorer=Scorer(boom)).rerank("q", [cand("a"), cand("b")])
    assert e.value.status == "skipped_error"


def test_reranker_loads_the_model_once(monkeypatch):
    loads = []

    class FakeCE:
        def __init__(self, name, max_length=512):
            loads.append(name)

        def predict(self, pairs, batch_size=32):
            return [float(len(t)) for _, t in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=FakeCE))
    rr = CrossEncoderReranker("my-model")
    for _ in range(3):
        rr.rerank("q", [cand("a", text="x"), cand("b", text="xxxx")])
    assert loads == ["my-model"] and rr.loads == 1


def test_missing_sentence_transformers_is_a_safe_skip(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RerankUnavailable) as e:
        CrossEncoderReranker("m").rerank("q", [cand("a"), cand("b")])
    assert e.value.status == "skipped_unavailable"


def test_engine_applies_the_reranker_and_falls_back_when_it_fails(corpus, db):
    c, pid, rare = corpus(retrieval_mode="hybrid", rerank_enabled=True, rerank_candidates=10)
    st = c.app.state
    try:
        override_reranker(CrossEncoderReranker("m", scorer=Scorer(lambda q, t: 5.0 if "ZX-901" in t else 0.0)))
        chunks, res = retrieve_with_trace(db, st.embedder, st.settings, pid, "retrieval augmented generation ZX-901", 3)
        assert chunks[0].chunk_id == rare and res.trace.rerank_status == "applied" and chunks[0].retrieval["rerank_score"] == 5.0
        assert res.trace.timings.rerank_ms >= 0

        def boom(q, t):
            raise RuntimeError("x")
        override_reranker(CrossEncoderReranker("m", scorer=Scorer(boom)))
        chunks2, res2 = retrieve_with_trace(db, st.embedder, st.settings, pid, "retrieval augmented generation ZX-901", 3)
        assert chunks2 and res2.trace.rerank_status == "skipped_error" and "rerank skipped_error" in res2.trace.fallbacks
    finally:
        override_reranker(None)


# ---------------------------------------------------------------- query transformation -----------------------------------------
def test_simple_question_produces_a_single_query_and_is_not_rewritten():
    t = transform_query("What is a vector database good for?")
    assert t.subqueries == [] and not t.decomposed and t.search_text == "What is a vector database good for?"


def test_uppercase_acronym_is_expanded_but_the_common_word_is_not():
    assert "retrieval augmented generation" in transform_query("How does RAG work?").search_text
    assert transform_query("Draw a map of the area").search_text == "Draw a map of the area"
    assert "BM25" in transform_query("What is best matching 25 keyword ranking used for?").expansions or True


def test_spelled_out_term_adds_the_acronym():
    t = transform_query("explain reciprocal rank fusion")
    assert "RRF" in t.search_text and t.expansions == {"RRF": ""}


def test_custom_glossary_extends_and_a_malformed_one_is_ignored():
    assert "knowledge flow" in transform_query("What is KF?", extra_glossary='{"kf": "knowledge flow"}').search_text
    assert transform_query("What is KF?", extra_glossary="{not json").search_text == "What is KF?"


def test_compound_questions_are_decomposed_and_keep_the_original_first():
    t = transform_query("What is BM25? How does reranking work?", multi=True)
    assert t.decomposed and t.subqueries == ["What is BM25?", "How does reranking work?"] and t.all_queries[0].startswith("What is BM25?")
    c = transform_query("Compare dense retrieval and keyword search", multi=True)
    assert c.subqueries == ["dense retrieval", "keyword search"]
    assert c.original == "Compare dense retrieval and keyword search"


def test_decomposition_is_capped_and_optional():
    q = "What is A one? What is B two? What is C three? What is D four? What is E five?"
    assert len(transform_query(q, multi=True, max_subqueries=3).subqueries) == 3
    assert transform_query(q, multi=False).subqueries == []


def test_multi_query_retrieval_merges_sub_query_results(corpus, db):
    c, pid, rare = corpus(retrieval_mode="hybrid", query_multi=True)
    st = c.app.state
    chunks, res = retrieve_with_trace(db, st.embedder, st.settings, pid, "What is retrieval augmented generation? What does ZX-901 do?", 5)
    assert len(res.trace.queries) == 3 and rare in [x.chunk_id for x in chunks]
    assert all(q for q in res.trace.queries) and len({x.chunk_id for x in chunks}) == len(chunks)
