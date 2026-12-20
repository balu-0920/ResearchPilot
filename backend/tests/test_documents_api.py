from bson import ObjectId

from app.services.rag.errors import EmbeddingError
from tests.conftest import auth_headers, mk_project, register, upload, upload_sample
from tests.fakes import DIM, make_docx, make_pdf


def docs(client, headers, pid):
    return client.get(f"/api/projects/{pid}/documents", headers=headers).json()


def test_upload_txt_processes_to_ready_with_chunks(client, alice, db):
    p = mk_project(client, alice)
    r = upload(client, alice, p["id"], "notes.txt", b"RAG retrieves passages. " * 80)
    assert r.status_code == 201
    created = r.json()
    assert created["status"] == "UPLOADED" and created["file_type"] == "txt" and created["filename"] == "notes.txt"

    (doc,) = docs(client, alice, p["id"])  # background task finished
    assert doc["status"] == "READY" and doc["chunk_count"] > 1 and doc["error"] is None
    assert client.get(f"/api/documents/{doc['id']}", headers=alice).json()["chunk_count"] == doc["chunk_count"]

    chunks = list(db["document_chunks"].find({}))
    assert len(chunks) == doc["chunk_count"]
    for c in chunks:  # stored shape, per spec
        assert c["project_id"] == ObjectId(p["id"]) and c["document_id"] == ObjectId(doc["id"])
        assert len(c["embedding"]) == DIM and c["text"] and "chunk_index" in c and "created_at" in c
        assert c["metadata"] == {"filename": "notes.txt", "page": None, "section": None, "title": "notes"}
        assert c["embedding_model"] and c["embedding_dim"] == DIM
    assert sorted(c["chunk_index"] for c in chunks) == list(range(len(chunks)))


def test_upload_pdf_stores_page_numbers(client, alice, db):
    p = mk_project(client, alice)
    pdf = make_pdf(["Alpha page one about retrieval.", "Beta page two about embeddings.", "Gamma page three about citations."])
    assert upload(client, alice, p["id"], "paper.pdf", pdf).status_code == 201
    (doc,) = docs(client, alice, p["id"])
    assert doc["status"] == "READY" and doc["file_type"] == "pdf"
    pages = {c["metadata"]["page"]: c["text"] for c in db["document_chunks"].find({})}
    assert sorted(pages) == [1, 2, 3] and "embeddings" in pages[2]


def test_upload_docx(client, alice, db):
    p = mk_project(client, alice)
    assert upload(client, alice, p["id"], "report.docx", make_docx(["Findings about retrieval quality."], [["Metric", "Value"]])).status_code == 201
    (doc,) = docs(client, alice, p["id"])
    assert doc["status"] == "READY" and doc["file_type"] == "docx"
    assert db["document_chunks"].find_one({})["metadata"]["page"] is None


def test_invalid_uploads_are_rejected(client, alice):
    p = mk_project(client, alice)
    cases = [
        ("evil.exe", b"MZ\x90\x00", 415),
        ("fake.pdf", b"just text pretending", 415),
        ("fake.docx", b"PK\x03\x04junk", 415),
        ("binary.txt", b"\x00\x01\x02\x03", 415),
        ("empty.txt", b"", 422),
        ("noextension", b"hello", 415),
    ]
    for name, content, code in cases:
        r = upload(client, alice, p["id"], name, content)
        assert r.status_code == code, (name, r.status_code, r.text)
        assert "detail" in r.json() and "Traceback" not in r.text
    assert docs(client, alice, p["id"]) == []  # nothing recorded for rejected files
    assert client.post(f"/api/projects/{p['id']}/documents/upload", headers=alice).status_code == 422  # no file at all


def test_file_too_large(make_client):
    c = make_client(max_upload_mb=1)
    h = auth_headers(register(c)["access_token"])
    p = mk_project(c, h)
    r = upload(c, h, p["id"], "big.txt", b"a" * (1024 * 1024 + 1))
    assert r.status_code == 413 and "1 MB" in r.json()["detail"]
    assert upload(c, h, p["id"], "ok.txt", b"a" * 1024).status_code == 201


def test_filename_is_sanitized(client, alice):
    p = mk_project(client, alice)
    r = upload(client, alice, p["id"], "../../etc/passwd.txt", b"hello world content")
    assert r.status_code == 201 and r.json()["filename"] == "passwd.txt"
    assert "/" not in r.text and "\\" not in r.text


def test_corrupt_pdf_marks_failed_with_safe_message(client, alice, db):
    p = mk_project(client, alice)
    assert upload(client, alice, p["id"], "broken.pdf", b"%PDF-1.4\nthis is garbage, not a pdf").status_code == 201
    (doc,) = docs(client, alice, p["id"])
    assert doc["status"] == "FAILED" and doc["chunk_count"] == 0
    assert doc["error"] and "Traceback" not in doc["error"] and "/" not in doc["error"]
    assert db["document_chunks"].count_documents({}) == 0


def test_document_without_text_fails(client, alice):
    p = mk_project(client, alice)
    upload(client, alice, p["id"], "blank.pdf", make_pdf(["", ""]))
    (doc,) = docs(client, alice, p["id"])
    assert doc["status"] == "FAILED" and "No readable text" in doc["error"]
    upload(client, alice, p["id"], "spaces.txt", b"   \n  \n ")
    assert {d["status"] for d in docs(client, alice, p["id"])} == {"FAILED"}


def test_embedding_failure_marks_failed(client, alice, embedder, db):
    p = mk_project(client, alice)

    def boom(texts):
        raise EmbeddingError("Couldn't generate embeddings.")

    embedder.embed_documents = boom
    upload(client, alice, p["id"], "a.txt", b"some real text to embed " * 10)
    (doc,) = docs(client, alice, p["id"])
    assert doc["status"] == "FAILED" and doc["error"] == "Couldn't generate embeddings."
    assert db["document_chunks"].count_documents({}) == 0


def test_unexpected_failure_does_not_leak_details(client, alice, embedder):
    p = mk_project(client, alice)
    embedder.embed_documents = lambda texts: (_ for _ in ()).throw(RuntimeError("/srv/secret/path boom"))
    upload(client, alice, p["id"], "a.txt", b"some real text to embed " * 10)
    (doc,) = docs(client, alice, p["id"])
    assert doc["status"] == "FAILED" and "secret" not in doc["error"] and "boom" not in doc["error"]


def test_delete_document_removes_chunks_and_retrieval(client, alice, db):
    p = mk_project(client, alice)
    doc = upload_sample(client, alice, p["id"], "retrieval_augmented_generation")
    other = upload_sample(client, alice, p["id"], "agentic_ai")
    assert db["document_chunks"].count_documents({"document_id": ObjectId(doc["id"])}) == doc["chunk_count"] > 0

    assert client.delete(f"/api/documents/{doc['id']}", headers=alice).status_code == 204
    assert db["document_chunks"].count_documents({"document_id": ObjectId(doc["id"])}) == 0  # no orphans
    assert db["document_chunks"].count_documents({"document_id": ObjectId(other["id"])}) == other["chunk_count"]
    assert client.get(f"/api/documents/{doc['id']}", headers=alice).status_code == 404
    assert [d["id"] for d in docs(client, alice, p["id"])] == [other["id"]]

    r = client.post(f"/api/projects/{p['id']}/rag/query", json={"question": "retrieval augmented generation chunks"}, headers=alice)
    assert all(s["document_id"] != doc["id"] for s in r.json()["sources"])


def test_deleting_document_during_processing_leaves_no_orphans(client, alice, embedder, db):
    p = mk_project(client, alice)
    original = embedder.embed_documents

    def embed_then_user_deletes(texts):
        vectors = original(texts)
        doc = db["documents"].find_one({})
        client.delete(f"/api/documents/{doc['_id']}", headers=alice)  # user deletes mid-processing
        return vectors

    embedder.embed_documents = embed_then_user_deletes
    upload(client, alice, p["id"], "a.txt", b"text that takes a while to process " * 20)
    assert db["documents"].count_documents({}) == 0 and db["document_chunks"].count_documents({}) == 0


def test_project_delete_cascades_to_documents_and_chunks(client, alice, db):
    p = mk_project(client, alice)
    upload_sample(client, alice, p["id"], "large_language_models")
    keep = mk_project(client, alice, "keep")
    upload_sample(client, alice, keep["id"], "agentic_ai")
    client.delete(f"/api/projects/{p['id']}", headers=alice)
    assert db["documents"].count_documents({"project_id": ObjectId(p["id"])}) == 0
    assert db["document_chunks"].count_documents({"project_id": ObjectId(p["id"])}) == 0
    assert db["document_chunks"].count_documents({"project_id": ObjectId(keep["id"])}) > 0


def test_stale_processing_documents_are_expired(client, alice, db):
    from datetime import datetime, timedelta, timezone

    p = mk_project(client, alice)
    db["documents"].insert_one({
        "project_id": ObjectId(p["id"]), "filename": "stuck.pdf", "file_type": "pdf", "file_size": 1, "status": "PROCESSING",
        "chunk_count": 0, "error": None, "created_at": datetime.now(timezone.utc) - timedelta(hours=1),
        "updated_at": datetime.now(timezone.utc) - timedelta(hours=1),
    })
    (doc,) = docs(client, alice, p["id"])
    assert doc["status"] == "FAILED" and "interrupted" in doc["error"]


def test_document_endpoints_require_auth_and_enforce_ownership(client, alice, bob):
    p = mk_project(client, alice, "alice's")
    doc = upload_sample(client, alice, p["id"], "agentic_ai")
    pid, did = p["id"], doc["id"]

    assert client.get(f"/api/projects/{pid}/documents").status_code == 401
    assert client.get(f"/api/documents/{did}").status_code == 401
    assert client.delete(f"/api/documents/{did}").status_code == 401
    assert client.post(f"/api/projects/{pid}/documents/upload", files={"file": ("a.txt", b"hi there", "text/plain")}).status_code == 401

    assert client.get(f"/api/projects/{pid}/documents", headers=bob).status_code == 404
    assert client.get(f"/api/documents/{did}", headers=bob).status_code == 404
    assert client.delete(f"/api/documents/{did}", headers=bob).status_code == 404
    assert upload(client, bob, pid, "x.txt", b"bob uploads into alice's project").status_code == 404
    assert client.get("/api/documents/not-an-id", headers=alice).status_code == 404

    assert client.get(f"/api/documents/{did}", headers=alice).status_code == 200  # untouched
