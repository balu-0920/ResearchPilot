from pathlib import Path

import mongomock
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.fakes import FakeEmbedder, FakeLLM
from tests.vector_emulator import VectorEmulator
from tests.web_fakes import make_web_service

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        mongodb_uri="mongodb://unused",
        mongodb_database="researchpilot_test",
        jwt_secret="test-secret-" + "x" * 32,
        jwt_algorithm="HS256",
        access_token_expire_minutes=30,
        cors_origins="http://localhost:3000",
    )


@pytest.fixture
def db():
    return mongomock.MongoClient(tz_aware=True)["researchpilot_test"]


@pytest.fixture
def vector_emu(monkeypatch):
    return VectorEmulator().install(monkeypatch)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def web_parts(settings):
    """(service, provider, page_server): a working web research service on test doubles."""
    return make_web_service(settings)


@pytest.fixture
def web(web_parts):
    return web_parts[0]


@pytest.fixture
def search(web_parts):
    return web_parts[1]


@pytest.fixture
def pages(web_parts):
    return web_parts[2]


@pytest.fixture
def make_client(settings, db, embedder, llm, vector_emu, web):
    """Factory so a test can override settings or the LLM. Returns a started TestClient."""
    clients = []

    def _make(llm_override="default", web_override="default", **settings_overrides):
        s = settings.model_copy(update=settings_overrides) if settings_overrides else settings
        use_llm = llm if llm_override == "default" else llm_override
        use_web = web if web_override == "default" else web_override
        c = TestClient(create_app(settings=s, database=db, embedder=embedder, llm=use_llm, web_service=use_web))
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


def register(client, email="a@example.com", name="Alice", password="correct-horse"):
    r = client.post("/api/auth/register", json={"name": name, "email": email, "password": password})
    assert r.status_code == 201, r.text
    return r.json()


def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def alice(client):
    return auth_headers(register(client, "alice@example.com", "Alice")["access_token"])


@pytest.fixture
def bob(client):
    return auth_headers(register(client, "bob@example.com", "Bob")["access_token"])


def mk_project(client, headers, title="Project", description=""):
    r = client.post("/api/projects", json={"title": title, "description": description}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


def mk_session(client, headers, project_id, title="S"):
    r = client.post(f"/api/projects/{project_id}/sessions", json={"title": title}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


def upload(client, headers, project_id, filename, content: bytes, content_type="application/octet-stream"):
    return client.post(
        f"/api/projects/{project_id}/documents/upload",
        headers=headers,
        files={"file": (filename, content, content_type)},
    )


def upload_sample(client, headers, project_id, name):
    """Upload one of the dev sample documents (sample_data/) and return the READY document."""
    r = upload(client, headers, project_id, f"{name}.txt", (SAMPLE_DIR / f"{name}.txt").read_bytes())
    assert r.status_code == 201, r.text
    docs = client.get(f"/api/projects/{project_id}/documents", headers=headers).json()
    doc = next(d for d in docs if d["id"] == r.json()["id"])
    assert doc["status"] == "READY", doc
    return doc


def upload_text(client, headers, project_id, filename, text: str, content_type="text/plain"):
    """Upload an in-memory text/markdown document and return the READY document."""
    r = upload(client, headers, project_id, filename, text.encode(), content_type)
    assert r.status_code == 201, r.text
    docs = client.get(f"/api/projects/{project_id}/documents", headers=headers).json()
    doc = next(d for d in docs if d["id"] == r.json()["id"])
    assert doc["status"] == "READY", doc
    return doc
