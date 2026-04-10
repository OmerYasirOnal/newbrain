"""Agent zinciri (mock) ve RAG URL (mock)."""
import asyncio


def test_chain_pipeline_mock():
    from ai_brain import AgentRouter

    class FakeOllama:
        async def generate_for_agent(self, message: str, agent_extra: str = "") -> str:
            return f"cevap:{agent_extra[:8]}:{message[:12]}"

        async def _process_tool_calls(self, reply: str) -> str:
            return reply

    router = AgentRouter()
    trace, final = asyncio.run(router.chain_pipeline(FakeOllama(), "ornek istek", pipeline=["researcher", "coder"]))
    assert len(trace) >= 2
    assert any(x.get("type") == "chain_step" for x in trace)
    assert "cevap:" in final


def test_rag_ingest_url_mocked(tmp_path, monkeypatch):
    import rag_engine as re_mod

    class Resp:
        def read(self):
            return (
                b"<html><body><p>Python programlama rehberi. "
                b"Turkce dokuman metni burada uzun tutuldu.</p></body></html>"
            )

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(re_mod.urllib.request, "urlopen", lambda *a, **k: Resp())

    d = tmp_path / "rag"
    d.mkdir()
    monkeypatch.setattr(re_mod, "RAG_DIR", d)
    monkeypatch.setattr(re_mod, "COLLECTION_NAME", f"url_test_{id(tmp_path) & 0xFFFFFF}")

    engine = re_mod.RAGEngine()
    out = engine.ingest_url("https://example.com/doc")
    assert out.get("status") in ("ok", "duplicate", "empty")


def test_agent_memory_summary_flag(tmp_path):
    from ai_brain import AgentMemory

    m = AgentMemory(memory_file=tmp_path / "mem.json")
    for i in range(9):
        m.record_message("user", f"m{i}")
    assert not m.summary_pending()
    m.record_message("user", "onuncu")
    assert m.summary_pending()
