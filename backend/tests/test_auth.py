import time

import jwt

from tests.conftest import auth_headers, register


def test_register_login_me(client, db):
    data = register(client, "Alice@Example.com", "  Alice  ")
    assert data["user"]["email"] == "alice@example.com"
    assert data["user"]["name"] == "Alice"
    assert "hashed_password" not in data["user"]

    stored = db["users"].find_one({"email": "alice@example.com"})
    assert stored["hashed_password"] != "correct-horse"
    assert stored["hashed_password"].startswith("$2")

    r = client.post("/api/auth/login", json={"email": "ALICE@example.com", "password": "correct-horse"})
    assert r.status_code == 200
    token = r.json()["access_token"]

    me = client.get("/api/auth/me", headers=auth_headers(token))
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"


def test_duplicate_email_conflict(client):
    register(client)
    r = client.post("/api/auth/register", json={"name": "X", "email": "a@example.com", "password": "another-pass"})
    assert r.status_code == 409


def test_wrong_password_and_unknown_user(client):
    register(client)
    assert client.post("/api/auth/login", json={"email": "a@example.com", "password": "nope-nope"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "z@example.com", "password": "nope-nope"}).status_code == 401


def test_register_validation(client):
    bad = [
        {"name": "A", "email": "not-an-email", "password": "longenough"},
        {"name": "A", "email": "a@example.com", "password": "short"},
        {"name": "   ", "email": "a@example.com", "password": "longenough"},
        {"name": "A", "email": "a@example.com", "password": "x" * 73},
    ]
    for body in bad:
        assert client.post("/api/auth/register", json=body).status_code == 422, body


def test_protected_routes_require_valid_token(client, settings):
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/projects").status_code == 401
    assert client.get("/api/auth/me", headers=auth_headers("garbage")).status_code == 401

    data = register(client)
    uid = data["user"]["id"]
    expired = jwt.encode({"sub": uid, "exp": int(time.time()) - 10}, settings.jwt_secret, algorithm="HS256")
    assert client.get("/api/auth/me", headers=auth_headers(expired)).status_code == 401
    forged = jwt.encode({"sub": uid, "exp": int(time.time()) + 600}, "wrong-secret-" + "y" * 32, algorithm="HS256")
    assert client.get("/api/auth/me", headers=auth_headers(forged)).status_code == 401
    unsigned = jwt.encode({"sub": uid, "exp": int(time.time()) + 600}, None, algorithm="none")
    assert client.get("/api/auth/me", headers=auth_headers(unsigned)).status_code == 401


def test_token_for_deleted_user_rejected(client, db):
    data = register(client)
    db["users"].delete_many({})
    assert client.get("/api/auth/me", headers=auth_headers(data["access_token"])).status_code == 401


def test_logout(client, alice):
    assert client.post("/api/auth/logout", headers=alice).status_code == 204
    assert client.post("/api/auth/logout").status_code == 401


def test_indexes_created(db, client):
    assert "uniq_email" in db["users"].index_information()
    assert "user_updated" in db["research_projects"].index_information()
    assert "project_updated" in db["research_sessions"].index_information()
    assert "session_created_id" in db["messages"].index_information()  # Phase 7 replaced "session_created" (see test_production.py)


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}
