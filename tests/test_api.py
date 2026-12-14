"""HTTP API."""
import pytest
from fastapi.testclient import TestClient

from app.brain import SecondBrain
from app.main import create_app
from tests.conftest import make_settings


@pytest.fixture
def client(settings, brain):
    with TestClient(create_app(settings, brain)) as c:
        yield c


def test_health_and_ui(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["vaults"] == 2 and health["llm_provider"] == "extractive"
    assert "MindVault" in client.get("/").text


def test_list_vaults_and_documents(client):
    vaults = {v["name"]: v for v in client.get("/api/vaults").json()}
    assert set(vaults) == {"product-team", "travel"}
    docs = client.get("/api/vaults/travel/documents").json()
    assert {d["name"] for d in docs} >= {"flight-confirmation.png", "hotel-booking.pdf"}


def test_ask_and_chat_history(client):
    r = client.post("/api/vaults/travel/ask", json={"question": "Which restaurant did Sofia recommend for dinner?"}).json()
    assert not r["refused"] and r["sources"]
    chat = client.get(f"/api/vaults/travel/chats/{r['chat_id']}").json()
    assert [t["role"] for t in chat["turns"]] == ["user", "assistant"]
    assert client.delete(f"/api/vaults/travel/chats/{r['chat_id']}").status_code == 200
    assert client.get(f"/api/vaults/travel/chats/{r['chat_id']}").status_code == 404


def test_memory_endpoints(client):
    note = client.post("/api/vaults/travel/memory", json={"text": "Alex prefers aisle seats"}).json()
    notes = client.get("/api/vaults/travel/memory").json()["notes"]
    assert any(n["id"] == note["id"] for n in notes)
    assert client.delete(f"/api/vaults/travel/memory/{note['id']}").status_code == 200
    assert client.delete(f"/api/vaults/travel/memory/{note['id']}").status_code == 404


def test_create_vault_and_upload(client):
    assert client.post("/api/vaults", json={"name": "Bad Name!"}).status_code == 400
    assert client.post("/api/vaults", json={"name": "recipes"}).status_code == 201
    body = b"# Pancakes\n\nUse 200 g flour, 2 eggs and 300 ml milk. Rest the batter for 20 minutes."
    up = client.post("/api/vaults/recipes/documents", files={"file": ("pancakes.md", body, "text/markdown")})
    assert up.status_code == 200 and up.json()["chunks"] >= 1
    r = client.post("/api/vaults/recipes/ask", json={"question": "How long should the batter rest?"}).json()
    assert not r["refused"] and "20 minutes" in r["answer"]


def test_upload_validation(client):
    bad = client.post("/api/vaults/travel/documents", files={"file": ("run.exe", b"MZ", "application/octet-stream")})
    assert bad.status_code == 400
    sneaky = client.post("/api/vaults/travel/documents", files={"file": ("../../evil.md", b"x", "text/markdown")})
    assert sneaky.status_code in (200, 400)
    assert not any(p.name == "evil.md" for p in client.app.state.brain.settings.data_dir.parent.iterdir())


def test_unknown_vault_and_bad_input(client):
    assert client.get("/api/vaults/nope/documents").status_code == 404
    assert client.post("/api/vaults/travel/ask", json={"question": "x"}).status_code == 422
    assert client.post("/api/vaults/travel/ask", json={"question": "hello there", "chat_id": "../x"}).status_code == 422
    assert client.get("/api/vaults/travel/files/..%2Fsecret.txt").status_code == 404


def test_file_download(client):
    r = client.get("/api/vaults/travel/files/flight-confirmation.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_api_token(data_dir):
    settings = make_settings(data_dir, api_token="s3cret")
    with TestClient(create_app(settings, SecondBrain(settings))) as c:
        assert c.get("/api/health").status_code == 200  # health stays open for load balancers
        assert c.get("/api/vaults").status_code == 401
        assert c.get("/api/vaults", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_uploads_can_be_turned_off(data_dir):
    settings = make_settings(data_dir, allow_uploads=False, allow_vault_create=False)
    with TestClient(create_app(settings, SecondBrain(settings))) as c:
        assert c.post("/api/vaults", json={"name": "x"}).status_code == 403
        files = {"file": ("a.md", b"# A\n\nhello world text", "text/markdown")}
        assert c.post("/api/vaults/travel/documents", files=files).status_code == 403
