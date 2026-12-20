import sys
import types

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import InvalidInputError, UnsupportedMediaError
from app.services.rag.chunker import chunk_pages
from app.services.rag.context import SourceInfo, format_context
from app.services.rag.retriever import chunk_to_document
from app.services.rag.document_loader import PageText, detect_file_type, extract_text, sanitize_filename
from app.services.rag.embeddings import EmbeddingService
from app.services.rag.errors import EmbeddingError, EmptyDocumentError, IngestionError, LLMError
from app.services.rag.pipeline import resolve_citations
from app.services.rag.retrieval import RetrievedChunk
from app.services.rag.text_cleaner import clean_text
from tests.conftest import SAMPLE_DIR
from tests.fakes import DIM, FakeEmbedder, make_docx, make_pdf

BASE = dict(mongodb_uri="mongodb://x", mongodb_database="d", jwt_secret="s" * 32)


# ---------------------------------------------------------------- extraction ---
def test_pdf_extraction_preserves_page_numbers():
    pdf = make_pdf(["First page about retrieval.", "Second page about embeddings.", "Third page about citations."])
    pages = extract_text(pdf, "pdf")
    assert [p.page for p in pages] == [1, 2, 3]
    assert "embeddings" in pages[1].text and "retrieval" not in pages[1].text


def test_pdf_without_text_and_corrupt_pdf_fail_safely():
    with pytest.raises(EmptyDocumentError) as e:
        extract_text(make_pdf(["", ""]), "pdf")
    assert "OCR" in e.value.message
    with pytest.raises(IngestionError) as e:
        extract_text(b"%PDF-1.4 this is not really a pdf", "pdf")
    assert "Traceback" not in e.value.message and "/" not in e.value.message


def test_pdf_page_limit():
    with pytest.raises(IngestionError):
        extract_text(make_pdf(["a", "b", "c"]), "pdf", max_pdf_pages=2)


def test_txt_extraction_utf8_bom_and_invalid_bytes():
    pages = extract_text("\ufeffCafé résumé naïve".encode("utf-8"), "txt")
    assert pages == [PageText(page=None, text="Café résumé naïve")]
    with pytest.raises(IngestionError):
        extract_text(b"\xff\xfe\x00bad", "txt")
    with pytest.raises(EmptyDocumentError):
        extract_text(b"   \n\n  ", "txt")


def test_docx_extraction_includes_paragraphs_and_tables():
    docx_bytes = make_docx(["Intro paragraph about RAG.", "Second paragraph."], table=[["Term", "Meaning"], ["Chunk", "A piece of text"]])
    (page,) = extract_text(docx_bytes, "docx")
    assert page.page is None
    assert "Intro paragraph about RAG." in page.text and "Chunk | A piece of text" in page.text


def test_file_validation_checks_extension_and_content():
    assert detect_file_type("a.PDF", make_pdf(["x"])) == "pdf"
    assert detect_file_type("a.docx", make_docx(["x"])) == "docx"
    assert detect_file_type("a.txt", b"hello") == "txt"
    for name, content in [("a.exe", b"MZ"), ("a.pdf", b"not a pdf"), ("a.docx", b"PK\x03\x04junk"), ("a.txt", b"\x00\x01\x02bin"), ("noext", b"hi")]:
        with pytest.raises(UnsupportedMediaError):
            detect_file_type(name, content)
    with pytest.raises(InvalidInputError):
        detect_file_type("a.txt", b"")


def test_sanitize_filename_blocks_path_traversal():
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("C:\\Users\\bob\\notes.txt") == "notes.txt"
    assert sanitize_filename("a\x00b\nc<>.txt") == "abc.txt"
    assert sanitize_filename("...") == "untitled" and sanitize_filename(None) == "untitled"
    assert len(sanitize_filename("x" * 400 + ".pdf")) <= 150 and sanitize_filename("x" * 400 + ".pdf").endswith(".pdf")


# ------------------------------------------------------------------ cleaning ---
def test_cleaner_fixes_extraction_artifacts_but_keeps_paragraphs():
    raw = "Intro line one\nstill the same para.\n\n\n\nSecond  para\twith   gaps.\n12\ninforma-\ntion retrieval \ufb01nds \ufb02ow.\u00ad\n\u200b"
    out = clean_text(raw)
    assert out == "Intro line one still the same para.\n\nSecond para with gaps. information retrieval finds flow."


def test_cleaner_keeps_list_items_and_real_numbers():
    out = clean_text("Steps:\n- first thing\n- second thing\nThe year 1956 mattered.\nPage 3 of 9")
    assert "- first thing" in out and "1956" in out and "Page 3" not in out


# ------------------------------------------------------------------ chunking ---
def test_chunker_respects_size_overlap_boundaries_and_pages():
    para = " ".join(f"Sentence number {i} explains retrieval and embeddings in detail." for i in range(40))
    chunks = chunk_pages([PageText(1, para), PageText(2, "Short second page.")], 300, 60)
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].page == 2 and chunks[-1].text == "Short second page."
    page1 = [c for c in chunks if c.page == 1]
    assert len(page1) > 2
    assert all(c.text.endswith("detail.") for c in page1)  # chunks end on sentence boundaries
    for prev, nxt in zip(page1, page1[1:]):  # overlap: the end of one chunk reappears at the start of the next
        shared = " ".join(prev.text.split()[-3:])
        assert shared in nxt.text[:120], (prev.text[-70:], nxt.text[:120])


def test_chunker_overlap_carries_whole_sentences_when_they_fit():
    sentences = [f"Short sentence {i} here." for i in range(30)]  # ~22 chars each
    chunks = chunk_pages([PageText(None, " ".join(sentences))], 200, 60)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.text.startswith("Short sentence") and prev.text.split(". ")[-1][:20] in nxt.text[:70]
        assert len(prev.text) <= 200


def test_chunker_prefers_paragraph_boundaries():
    paras = ["Alpha " * 20, "Beta " * 20, "Gamma " * 20]  # each ~120 chars
    chunks = chunk_pages([PageText(None, "\n\n".join(p.strip() for p in paras))], 260, 0)
    assert len(chunks) == 2 and "Gamma" not in chunks[0].text and chunks[1].text.startswith("Gamma")


def test_chunker_handles_giant_sentences_and_tokens():
    chunks = chunk_pages([PageText(None, " ".join(f"word{i}" for i in range(500)))], 200, 20)
    assert chunks and all(len(c.text) <= 200 for c in chunks)
    blob = chunk_pages([PageText(None, "".join(chr(97 + (i * 7 + i // 26) % 26) for i in range(1000)))], 300, 30)  # one 1000-char token, no repeats
    assert all(len(c.text) <= 300 for c in blob) and sum(len(c.text) for c in blob) >= 1000


def test_chunker_skips_blank_input_and_validates_config():
    assert chunk_pages([PageText(1, "  \n\n "), PageText(2, "- - -")], 100, 10) == []
    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "x")], 100, 100)


def test_sample_documents_chunk_cleanly():
    for f in SAMPLE_DIR.glob("*.txt"):
        chunks = chunk_pages(extract_text(f.read_bytes(), "txt"), 800, 150)
        assert 1 <= len(chunks) <= 6 and all(len(c.text) <= 800 for c in chunks), f.name


# ---------------------------------------------------------------- embeddings ---
def test_fake_embedder_contract():
    e = FakeEmbedder()
    v = e.embed_query("retrieval augmented generation")
    assert len(v) == DIM == 384 and abs(sum(x * x for x in v) - 1) < 1e-9
    assert e.embed_documents([]) == []


def _stub_sentence_transformers(monkeypatch, dim=384, fail=False):
    calls = {"init": 0, "encode": []}

    class FakeST:
        def __init__(self, name):
            if fail:
                raise OSError("no network /secret/path")
            calls["init"] += 1

        def get_sentence_embedding_dimension(self):
            return dim

        def encode(self, texts, **kw):
            calls["encode"].append((list(texts), kw))
            return [[0.5] * dim for _ in texts]

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    return calls


def test_embedding_service_wrapper_logic(monkeypatch):
    """Tests OUR wrapper (load-once, normalisation flag, query prefix, dimension check) with a stubbed
    sentence-transformers. It does not run the real BAAI/bge-small model."""
    calls = _stub_sentence_transformers(monkeypatch)
    svc = EmbeddingService("BAAI/bge-small-en-v1.5", 384, query_prefix="PREFIX: ")
    svc.load(); svc.load()
    svc.embed_documents(["doc one", "doc two"]); svc.embed_query("question")
    assert calls["init"] == 1  # model constructed once, not per call
    (docs, dkw), (query, qkw) = calls["encode"]
    assert docs == ["doc one", "doc two"] and query == ["PREFIX: question"]  # prefix on queries only
    assert dkw["normalize_embeddings"] is True and qkw["normalize_embeddings"] is True


def test_embedding_service_errors_are_safe(monkeypatch):
    _stub_sentence_transformers(monkeypatch, dim=768)
    with pytest.raises(EmbeddingError) as e:
        EmbeddingService("m", 384).load()
    assert "768" in e.value.message
    _stub_sentence_transformers(monkeypatch, fail=True)
    with pytest.raises(EmbeddingError) as e:
        EmbeddingService("m", 384).load()
    assert "secret" not in e.value.message


# ------------------------------------------------------------------ settings ---
def test_settings_validation():
    assert Settings(**BASE).chunk_size == 800 and Settings(**BASE).top_k == 5 and Settings(**BASE).embedding_dimension == 384
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(**BASE, chunk_size=200, chunk_overlap=200)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        Settings(**BASE, llm_provider="anthropic", llm_api_key="k")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Settings(**BASE, llm_provider="anthropic", llm_model="m")
    with pytest.raises(ValueError):
        Settings(**BASE, llm_provider="made-up", llm_model="m", llm_api_key="k")
    assert Settings(**BASE, llm_provider="", llm_model="", llm_api_key="").llm_provider is None
    assert Settings(**BASE, llm_provider="openai", llm_model="llama", llm_base_url="http://localhost:11434/v1").llm_provider == "openai"
    assert "k-secret" not in repr(Settings(**BASE, llm_provider="openai", llm_model="m", llm_api_key="k-secret"))


# ----------------------------------------------------------------- citations ---
def _src(i, name="f.pdf", page=1):
    return SourceInfo(i, f"c{i}", f"d{i}", name, page, 0.9)


def test_resolve_citations_strips_invented_sources():
    answer = "RAG retrieves first [1]. It cites [2, 7] and [Source 3]. Fake [9] ."
    text, cited = resolve_citations(answer, [_src(1), _src(2), _src(3)])
    assert text == "RAG retrieves first [1]. It cites [2] and [3]. Fake."
    assert [s.index for s in cited] == [1, 2, 3]


def test_resolve_citations_without_markers_cites_nothing():
    text, cited = resolve_citations("No markers here.", [_src(1)])
    assert text == "No markers here." and cited == []




def test_resolve_citations_keeps_valid_sources_from_text_and_source_ids():
    _, cited = resolve_citations("Only this [2].", [_src(1), _src(2), _src(3)], source_ids=[3, 99])
    assert [s.index for s in cited] == [2, 3]  # 99 was never retrieved


# ------------------------------------------------------- context / documents ---
def _chunk(i):
    return RetrievedChunk(f"c{i}", f"d{i}", "proj", f"file{i}.pdf", i + 1 if i else None, i, "x" * 400, 0.9 - i / 10)


def test_chunk_to_document_keeps_all_metadata():
    doc = chunk_to_document(_chunk(1))
    assert doc.page_content == "x" * 400
    assert doc.metadata == {
        "document_id": "d1", "project_id": "proj", "filename": "file1.pdf", "page": 2,
        "chunk_id": "c1", "chunk_index": 1, "score": 0.8, "section": None, "title": None,
    }


def test_format_context_numbers_sources_and_caps_size():
    docs = [chunk_to_document(_chunk(i)) for i in range(4)]
    ctx, sources = format_context(docs, max_chars=1000)
    assert "[Source 1] (file0.pdf)" in ctx and "[Source 2] (file1.pdf, page 2)" in ctx
    assert len(sources) == 2 and [s.filename for s in sources] == ["file0.pdf", "file1.pdf"]
    assert format_context([], 1000) == ("", [])
