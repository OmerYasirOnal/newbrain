"""ai_brain: ToolRegistry, AgentRouter, AgentMemory."""
import json


def test_tool_calc_basic():
    from ai_brain import ToolRegistry
    t = ToolRegistry()
    assert "4" in t._tools["hesapla"]["func"]("2+2")
    assert "14" in t._tools["hesapla"]["func"]("2+3*4")


def test_tool_calc_rejects_injection():
    from ai_brain import ToolRegistry
    t = ToolRegistry()
    out = t._tools["hesapla"]["func"]("__import__('os')")
    assert "Gecersiz" in out or "Hesaplama" in out


def test_agent_router_keyword():
    from ai_brain import AgentRouter
    r = AgentRouter()
    assert r._keyword_detect("python fonksiyon yaz") == "coder"
    assert r._keyword_detect("bu veriyi analiz et") == "analyst"
    assert r._keyword_detect("merhaba dunya") == "researcher"


def test_agent_memory_persist(tmp_path):
    from ai_brain import AgentMemory
    f = tmp_path / "mem.json"
    m = AgentMemory(memory_file=f)
    m.record_message("user", "lutfen turkce cevap ver")
    m.save()
    m2 = AgentMemory(memory_file=f)
    assert m2.preferences.get("language") == "turkish"
    m2.add_fact("Test fact")
    data = json.loads(f.read_text(encoding="utf-8"))
    assert "Test fact" in data["facts"]
