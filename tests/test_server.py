"""FastAPI: gorevler, mindmap, RAG, chat, health."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    import server as srv

    monkeypatch.setattr(srv, "TASKS_FILE", tmp_path / "tasks.json")
    monkeypatch.setattr(srv, "MINDMAP_FILE", tmp_path / "mindmap.json")
    monkeypatch.setattr(srv, "UPLOADS_DIR", tmp_path / "uploads")
    srv.UPLOADS_DIR.mkdir(exist_ok=True)

    with TestClient(srv.app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_backends_status(client):
    r = client.get("/api/backends/status")
    assert r.status_code == 200
    j = r.json()
    assert "anthropic_configured" in j
    assert "ollama_reachable" in j
    assert "proto_ready" in j
    assert "ollama_model_count" in j


def test_tasks_crud(client):
    r = client.get("/api/tasks")
    assert r.status_code == 200
    assert r.json() == []

    r = client.post("/api/tasks", json={"title": "T1", "status": "todo"})
    assert r.status_code == 200
    tid = r.json()["id"]

    r = client.patch(f"/api/tasks/{tid}", json={"status": "done"})
    assert r.status_code == 200
    assert r.json()["status"] == "done"

    r = client.delete(f"/api/tasks/{tid}")
    assert r.status_code == 200


def test_mindmap_crud(client):
    n = client.post(
        "/api/mindmap/node",
        json={"label": "kok", "type": "idea", "x": 0, "y": 0, "z": 0},
    )
    assert n.status_code == 200
    nid = n.json()["id"]

    r = client.get("/api/mindmap")
    assert r.status_code == 200
    assert len(r.json().get("nodes", [])) == 1

    r = client.delete(f"/api/mindmap/node/{nid}")
    assert r.status_code == 200


def test_rag_ingest_query(client):
    r = client.post("/api/rag/ingest", json={"text": "Test belgesi RAG icin.", "source": "pytest"})
    assert r.status_code == 200
    data = r.json()
    assert "status" in data

    r = client.post("/api/rag/query", json={"question": "Test belgesi", "n_results": 3})
    assert r.status_code == 200
    assert "results" in r.json()


def test_list_tools(client):
    r = client.get("/api/tools")
    assert r.status_code == 200
    assert "tools" in r.json()
    names = [t["name"] for t in r.json()["tools"]]
    assert "hesapla" in names


def test_memory_endpoint(client):
    r = client.get("/api/memory")
    assert r.status_code == 200
    body = r.json()
    assert "total_messages" in body
    assert "preferences" in body
    assert "profile" in body


def test_rag_ingest_url_api_mock(client, monkeypatch):
    import server as srv

    def fake(_url, *_args, **_kwargs):
        return {"status": "ok", "chunks": 2}

    monkeypatch.setattr(srv.rag_engine, "ingest_url", fake)
    r = client.post("/api/rag/ingest-url", json={"url": "https://example.com/x"})
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_finetune_job_idle(client, tmp_path, monkeypatch):
    import server as srv

    monkeypatch.setattr(srv, "FINETUNE_JOB_FILE", tmp_path / "job.json")
    r = client.get("/api/finetune/job")
    assert r.status_code == 200
    assert r.json().get("status") == "idle"


def test_finetune_start_mock_worker(client, tmp_path, monkeypatch):
    import server as srv

    monkeypatch.setattr(srv, "FINETUNE_JOB_FILE", tmp_path / "job.json")

    def done_fast(m, e, lr, bs):
        srv._write_finetune_job({"status": "done", "returncode": 0, "finished_at": "t"})

    monkeypatch.setattr(srv, "_finetune_worker", done_fast)
    r = client.post(
        "/api/finetune/start",
        json={"model": "test-model", "epochs": 1, "lr": 1e-5, "batch_size": 1},
    )
    assert r.status_code == 200
    import time

    time.sleep(0.05)
    st = client.get("/api/finetune/job").json()
    assert st.get("status") in ("done", "running")


def test_parse_user_message():
    import server as srv
    t, b, c, pipe = srv._parse_user_message("/zincir merhaba dunya")
    assert c is True and t == "merhaba dunya" and pipe is None
    t2, b2, c2, _p2 = srv._parse_user_message("@claude ozetle")
    assert b2 == "claude" and t2 == "ozetle"


def test_chat_proto(client):
    r = client.post(
        "/api/chat",
        json={"brain": "proto", "message": "merhaba"},
    )
    assert r.status_code == 200
    body = r.json()
    assert "reply" in body
    assert body.get("brain") == "proto"
