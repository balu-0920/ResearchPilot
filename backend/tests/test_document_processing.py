"""Heading-aware chunking, extraction (PDF/DOCX/Markdown), OCR, duplicate detection, embeddings and re-embedding."""
import io
import sys
import types

import pytest
from bson import ObjectId

from app.core.config import Settings
from app.db.mongo import CHUNKS, DOCUMENTS
from app.services.rag.chunker import Chunk, chunk_pages, document_title, embedding_input
from app.services.rag.document_loader import OcrOptions, PageText, detect_file_type, extract_text, ocr_available
from app.services.rag.embeddings import EmbeddingService
from app.services.rag.errors import EmbeddingError, EmptyDocumentError
from app.services.rag.reembed import count_stale, reembed
from app.services.rag.structure import split_sections
from app.services.rag.vector_store import ensure_vector_index
from tests.conftest import mk_project, register, upload, upload_text

MD = """# Retrieval Guide

Intro paragraph about the guide and what it covers in this short document.

## Dense Retrieval
Dense retrieval embeds the question and finds the nearest chunks by cosine similarity. It handles paraphrases well but can miss exact identifiers such as error codes. """ + "More dense detail. " * 30 + """

## Keyword Retrieval
BM25 ranks chunks by weighted term overlap. It is strong for exact terms.

### Parameters
k1 controls term frequency saturation and b controls length normalisation. """ + "Parameter detail. " * 30 + """

## Reranking
A cross-encoder rescored the final candidates.
"""


# ---------------------------------------------------------------- structure + chunking -----------------------------------------
def test_sections_follow_headings_and_keep_the_trail():
    secs = split_sections(MD)
    paths = [s.path for s in secs]
    assert ["Retrieval Guide", "Dense Retrieval"] in paths
    assert ["Retrieval Guide", "Keyword Retrieval", "Parameters"] in paths
    assert paths[0] == ["Retrieval Guide"]


def test_headings_inside_code_fences_are_not_headings():
    secs = split_sections("# Title\n\n```\n# not a heading\n```\n\nbody after")
    assert [s.path for s in secs] == [["Title"]]


def test_fixed_strategy_is_unchanged_and_has_no_sections():
    chunks = chunk_pages([PageText(None, MD)], 400, 40, strategy="fixed")
    assert chunks and all(c.section is None for c in chunks)
    assert not any(c.text.startswith("#") for c in chunks)  # heading markers are not left in the text


def test_structure_strategy_labels_chunks_and_never_mixes_sections():
    chunks = chunk_pages([PageText(None, MD)], 400, 40, strategy="structure", min_chars=100)
    by = {c.section for c in chunks}
    assert "Retrieval Guide > Dense Retrieval" in by and "Retrieval Guide > Keyword Retrieval > Parameters" in by
    dense = [c for c in chunks if c.section == "Retrieval Guide > Dense Retrieval"]
    assert all("BM25" not in c.text and "cross-encoder" not in c.text for c in dense)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_tiny_sections_are_folded_into_the_next_one_without_losing_text():
    chunks = chunk_pages([PageText(None, MD)], 400, 40, strategy="structure", min_chars=100)
    text = " ".join(c.text for c in chunks)
    assert "cross-encoder rescored" in text and "BM25 ranks chunks" in text  # short sections survive


def test_section_trail_carries_over_to_the_next_page_and_pages_stay_exact():
    pages = [PageText(1, "## Methods\n\n" + "First page body text. " * 20), PageText(2, "Continuation on the second page of the same section. " * 10)]
    chunks = chunk_pages(pages, 300, 30, strategy="structure", min_chars=50)
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.section == "Methods" for c in chunks)


def test_identical_chunks_inside_a_document_are_stored_once():
    boiler = "Confidential. Do not distribute this internal document outside the company."
    chunks = chunk_pages([PageText(1, boiler), PageText(2, boiler), PageText(3, "Something else entirely with enough words to be a chunk.")], 400, 0)
    assert len(chunks) == 2


def test_title_comes_from_the_first_top_heading_else_the_filename():
    assert document_title([PageText(None, MD)], "x.md") == "Retrieval Guide"
    assert document_title([PageText(None, "no headings in this text at all, just prose.")], "notes_v2.txt") == "notes_v2"


def test_embedding_input_prefixes_title_and_section_but_not_the_stored_text():
    c = Chunk(0, "We use 800 characters.", 1, "Chunking > Size")
    assert embedding_input(c, "Guide") == "Guide > Chunking > Size\nWe use 800 characters."
    assert embedding_input(Chunk(0, "plain", None), None) == "plain" and c.text == "We use 800 characters."


# ---------------------------------------------------------------- extraction ---------------------------------------------------
def make_pdf(pages: list[list[tuple[str, int]]]) -> bytes:
    import pymupdf
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for text, size in lines:
            page.insert_text((72, y), text, fontsize=size)
            y += size * 2
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_headings_are_detected_from_font_size_and_pages_are_kept():
    body = [("Body text sentence number %d continues here." % i, 11) for i in range(12)]
    pdf = make_pdf([[("Annual Report", 22), *body[:6], ("Results", 16), *body[6:]]])
    pages = extract_text(pdf, "pdf")
    assert pages[0].page == 1 and "# Annual Report" in pages[0].text and "## Results" in pages[0].text
    chunks = chunk_pages(pages, 800, 100, strategy="structure", min_chars=20)
    assert any(c.section and c.section.endswith("Results") for c in chunks)


def test_docx_heading_styles_become_sections():
    import docx
    d = docx.Document()
    d.add_heading("Quarterly Plan", level=1)
    d.add_paragraph("Introduction text for the plan, long enough to count as a body paragraph.")
    d.add_heading("Risks", level=2)
    d.add_paragraph("The main risk is slipping dates, which we track weekly in the planning review.")
    buf = io.BytesIO(); d.save(buf)
    pages = extract_text(buf.getvalue(), "docx")
    chunks = chunk_pages(pages, 800, 100, strategy="structure", min_chars=20)
    assert {c.section for c in chunks} >= {"Quarterly Plan", "Quarterly Plan > Risks"}


def test_markdown_and_markdown_alias_are_accepted_and_bad_ones_rejected():
    assert detect_file_type("n.md", b"# Title\ntext", "text/markdown") == "md"
    assert detect_file_type("n.markdown", b"# Title\ntext", None) == "md"
    with pytest.raises(Exception):
        detect_file_type("n.md", b"\x00\x01binary", "text/markdown")


def test_malformed_documents_fail_with_a_safe_message():
    from app.services.rag.errors import IngestionError
    with pytest.raises(IngestionError):
        extract_text(b"%PDF-1.4 not really a pdf", "pdf")
    with pytest.raises(IngestionError):
        extract_text(b"PK\x03\x04 broken", "docx")
    with pytest.raises(IngestionError):
        extract_text(b"\xff\xfe\x00bad", "txt")


def test_large_document_is_processed_in_bounded_chunks():
    text = "\n\n".join(f"## Section {i}\n" + (f"Paragraph {i} " * 60) for i in range(300))
    chunks = chunk_pages([PageText(None, text)], 800, 150, strategy="structure")
    assert len(chunks) >= 300 and all(len(c.text) <= 800 + 150 for c in chunks)


@pytest.mark.skipif(not ocr_available(), reason="Tesseract is not installed")
def test_ocr_reads_a_scanned_pdf_only_when_enabled():
    import pymupdf
    src = pymupdf.open(); pg = src.new_page(); pg.insert_text((72, 120), "SCANNED INVOICE TOTAL 4812", fontsize=28)
    pix = pg.get_pixmap(dpi=150); img_pdf = pymupdf.open(); ip = img_pdf.new_page(width=pg.rect.width, height=pg.rect.height)
    ip.insert_image(ip.rect, pixmap=pix)
    scanned = img_pdf.tobytes()                      # a PDF page that contains only a picture
    with pytest.raises(EmptyDocumentError) as e:
        extract_text(scanned, "pdf")
    assert "OCR" in str(e.value)
    pages = extract_text(scanned, "pdf", ocr=OcrOptions(dpi=150))
    assert "4812" in pages[0].text.replace(" ", "")


def test_ocr_is_capped_per_document(monkeypatch):
    import pymupdf
    from app.services.rag import document_loader as dl
    calls = []
    monkeypatch.setattr(dl, "ocr_available", lambda: True)
    monkeypatch.setattr(dl, "_ocr_page", lambda page, lang, dpi: calls.append(1) or "recovered text from a scan")
    d = pymupdf.open()
    for _ in range(5):
        d.new_page()
    pages = extract_text(d.tobytes(), "pdf", ocr=OcrOptions(max_pages=2))
    assert len(calls) == 2 and sum("recovered" in p.text for p in pages) == 2


# ---------------------------------------------------------------- upload flow --------------------------------------------------
def test_markdown_upload_stores_section_title_and_embedding_version(client, alice, db, settings):
    p = mk_project(client, alice)
    upload_text(client, alice, p["id"], "guide.md", MD, "text/markdown")
    chunks = list(db[CHUNKS].find({"project_id": ObjectId(p["id"])}))
    assert chunks and all(c["metadata"]["title"] == "Retrieval Guide" for c in chunks)
    assert all(c["embedding_model"] == settings.embedding_model and c["embedding_dim"] == settings.embedding_dimension for c in chunks)


def test_identical_file_in_the_same_project_is_rejected_but_other_projects_and_users_are_fine(client, alice):
    p1, p2 = mk_project(client, alice), mk_project(client, alice)
    assert upload(client, alice, p1["id"], "a.txt", b"The very same bytes in a file.", "text/plain").status_code == 201
    dup = upload(client, alice, p1["id"], "renamed.txt", b"The very same bytes in a file.", "text/plain")
    assert dup.status_code == 409 and "a.txt" in dup.text
    assert upload(client, alice, p2["id"], "a.txt", b"The very same bytes in a file.", "text/plain").status_code == 201


def test_duplicate_policy_allow_keeps_the_old_behaviour(make_client):
    c = make_client(duplicate_document_policy="allow")
    h = {"Authorization": "Bearer " + register(c, "dup@example.com", "D")["access_token"]}
    p = mk_project(c, h)
    assert [upload(c, h, p["id"], f"{i}.txt", b"Same content for both.", "text/plain").status_code for i in range(2)] == [201, 201]


def test_a_failed_document_does_not_block_re_uploading_the_same_file(client, alice, db):
    p = mk_project(client, alice)
    r = upload(client, alice, p["id"], "x.txt", b"Re-uploadable content here.", "text/plain")
    db[DOCUMENTS].update_one({"_id": ObjectId(r.json()["id"])}, {"$set": {"status": "FAILED"}})
    assert upload(client, alice, p["id"], "x2.txt", b"Re-uploadable content here.", "text/plain").status_code == 201


# ---------------------------------------------------------------- embeddings ---------------------------------------------------
class FakeST:
    loaded_with = []
    dim = 4

    def __init__(self, name):
        FakeST.loaded_with.append(name)
        self.seen = []

    def get_sentence_embedding_dimension(self):
        return FakeST.dim

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        self.seen.append((list(texts), batch_size, normalize_embeddings))
        import math
        out = []
        for t in texts:
            v = [float(len(t) % 7 + 1), float(len(t) % 5 + 1), float(len(t) % 3 + 1), 1.0]
            n = math.sqrt(sum(x * x for x in v)) if normalize_embeddings else 1.0
            out.append([x / n for x in v])
        return out


@pytest.fixture
def fake_st(monkeypatch):
    FakeST.loaded_with, FakeST.dim = [], 4
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    return FakeST


def test_embedding_dimension_and_unit_norm_and_determinism(fake_st):
    e = EmbeddingService("m", 4, "Q: ", batch_size=8)
    a, b = e.embed_documents(["same text"]), e.embed_documents(["same text"])
    assert a == b and len(a[0]) == 4 and abs(sum(x * x for x in a[0]) - 1) < 1e-9


def test_query_prefix_applies_to_queries_only_and_batch_size_is_passed(fake_st):
    e = EmbeddingService("m", 4, "Represent: ", batch_size=8)
    e.embed_documents(["doc one", "doc two"]); e.embed_query("question")
    seen = e._model.seen
    assert seen[0][0] == ["doc one", "doc two"] and seen[0][1] == 8 and seen[0][2] is True
    assert seen[1][0] == ["Represent: question"]


def test_model_is_loaded_once_and_a_dimension_mismatch_is_an_error(fake_st):
    e = EmbeddingService("m", 4)
    for _ in range(3):
        e.embed_query("x")
    assert fake_st.loaded_with == ["m"]
    fake_st.dim = 8
    with pytest.raises(EmbeddingError):
        EmbeddingService("m2", 4).load()


# ---------------------------------------------------------------- re-embedding + index dimension -----------------------------------
def test_reembed_updates_only_stale_chunks_in_place(client, alice, db, settings):
    p = mk_project(client, alice)
    upload_text(client, alice, p["id"], "g.md", MD, "text/markdown")
    pid = ObjectId(p["id"])
    first = db[CHUNKS].find_one({"project_id": pid})
    db[CHUNKS].update_one({"_id": first["_id"]}, {"$set": {"embedding_model": "old-model"}})
    assert count_stale(db, settings, pid) == 1
    emb = client.app.state.embedder
    res = reembed(db, emb, settings, project_id=pid)
    assert res == {"stale": 1, "updated": 1} and count_stale(db, settings, pid) == 0
    after = db[CHUNKS].find_one({"_id": first["_id"]})
    assert after["embedding_model"] == settings.embedding_model and after["text"] == first["text"] and len(after["embedding"]) == settings.embedding_dimension


def test_legacy_chunks_without_a_model_field_are_current_only_if_the_vector_size_matches(client, alice, db, settings):
    p = mk_project(client, alice)
    upload_text(client, alice, p["id"], "g.md", MD, "text/markdown")
    pid = ObjectId(p["id"])
    db[CHUNKS].update_many({"project_id": pid}, {"$unset": {"embedding_model": "", "embedding_dim": ""}})
    assert count_stale(db, settings, pid) == 0
    one = db[CHUNKS].find_one({"project_id": pid})
    db[CHUNKS].update_one({"_id": one["_id"]}, {"$set": {"embedding": [0.1, 0.2]}})
    assert count_stale(db, settings, pid) == 1
    assert reembed(db, client.app.state.embedder, settings, project_id=pid, dry_run=True) == {"stale": 1, "updated": 0}


def test_vector_index_dimension_mismatch_is_reported_not_ignored(db, settings, vector_emu):
    assert ensure_vector_index(db, settings) == "created"
    assert ensure_vector_index(db, settings) == "exists"
    other = Settings(**{**settings.model_dump(), "embedding_dimension": settings.embedding_dimension * 2})
    assert ensure_vector_index(db, other) == "dimension_mismatch"
