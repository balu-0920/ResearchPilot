def mk_project(client, headers, title="Climate study", description="desc"):
    r = client.post("/api/projects", json={"title": title, "description": description}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


def mk_session(client, headers, project_id, title="First"):
    r = client.post(f"/api/projects/{project_id}/sessions", json={"title": title}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


def test_project_crud(client, alice):
    p = mk_project(client, alice)
    assert p["title"] == "Climate study"

    assert [x["id"] for x in client.get("/api/projects", headers=alice).json()] == [p["id"]]
    assert client.get(f"/api/projects/{p['id']}", headers=alice).json()["description"] == "desc"

    r = client.put(f"/api/projects/{p['id']}", json={"title": "Renamed"}, headers=alice)
    assert r.status_code == 200
    body = r.json()
    assert body["title"] == "Renamed" and body["description"] == "desc"
    assert body["updated_at"] >= p["updated_at"]

    assert client.put(f"/api/projects/{p['id']}", json={"title": "  "}, headers=alice).status_code == 422
    assert client.post("/api/projects", json={"title": ""}, headers=alice).status_code == 422

    assert client.delete(f"/api/projects/{p['id']}", headers=alice).status_code == 204
    assert client.get(f"/api/projects/{p['id']}", headers=alice).status_code == 404
    assert client.get("/api/projects", headers=alice).json() == []


def test_malformed_ids_are_404(client, alice):
    assert client.get("/api/projects/not-an-id", headers=alice).status_code == 404
    assert client.get("/api/sessions/not-an-id/messages", headers=alice).status_code == 404


def test_sessions_and_messages_roundtrip(client, alice):
    p = mk_project(client, alice)
    s1 = mk_session(client, alice, p["id"], "One")
    s2 = mk_session(client, alice, p["id"], "Two")
    ids = [s["id"] for s in client.get(f"/api/projects/{p['id']}/sessions", headers=alice).json()]
    assert set(ids) == {s1["id"], s2["id"]}

    for text in ["hello", "  second message  "]:
        r = client.post(f"/api/sessions/{s1['id']}/messages", json={"content": text}, headers=alice)
        assert r.status_code == 201
        assert r.json()["user_message"]["role"] == "user"

    # Each question is followed by the assistant's reply (no documents yet -> "couldn't find" reply)
    msgs = client.get(f"/api/sessions/{s1['id']}/messages", headers=alice).json()
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert [m["content"] for m in msgs if m["role"] == "user"] == ["hello", "second message"]
    assert client.get(f"/api/sessions/{s2['id']}/messages", headers=alice).json() == []

    # activity bumps session ordering
    first = client.get(f"/api/projects/{p['id']}/sessions", headers=alice).json()[0]["id"]
    assert first == s1["id"]


def test_message_validation_and_role_not_client_controlled(client, alice):
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    url = f"/api/sessions/{s['id']}/messages"
    assert client.post(url, json={"content": "   "}, headers=alice).status_code == 422
    assert client.post(url, json={"content": "x" * 4001}, headers=alice).status_code == 422
    r = client.post(url, json={"content": "hi", "role": "assistant"}, headers=alice)
    assert r.status_code == 201 and r.json()["user_message"]["role"] == "user"


def test_delete_project_cascades(client, alice, db):
    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    client.post(f"/api/sessions/{s['id']}/messages", json={"content": "hi"}, headers=alice)
    assert db["messages"].count_documents({}) == 2  # question + assistant reply
    client.delete(f"/api/projects/{p['id']}", headers=alice)
    assert db["research_sessions"].count_documents({}) == 0
    assert db["messages"].count_documents({}) == 0


def test_cross_user_isolation(client, alice, bob):
    p = mk_project(client, alice, "Alice private")
    s = mk_session(client, alice, p["id"])
    client.post(f"/api/sessions/{s['id']}/messages", json={"content": "secret"}, headers=alice)

    # Bob cannot see or touch anything of Alice's
    assert client.get("/api/projects", headers=bob).json() == []
    assert client.get(f"/api/projects/{p['id']}", headers=bob).status_code == 404
    assert client.put(f"/api/projects/{p['id']}", json={"title": "pwned"}, headers=bob).status_code == 404
    assert client.delete(f"/api/projects/{p['id']}", headers=bob).status_code == 404
    assert client.get(f"/api/projects/{p['id']}/sessions", headers=bob).status_code == 404
    assert client.post(f"/api/projects/{p['id']}/sessions", json={"title": "x"}, headers=bob).status_code == 404
    assert client.get(f"/api/sessions/{s['id']}/messages", headers=bob).status_code == 404
    assert client.post(f"/api/sessions/{s['id']}/messages", json={"content": "x"}, headers=bob).status_code == 404

    # ...and Alice's data is intact
    assert client.get(f"/api/projects/{p['id']}", headers=alice).json()["title"] == "Alice private"
    assert client.get(f"/api/sessions/{s['id']}/messages", headers=alice).json()[0]["content"] == "secret"
