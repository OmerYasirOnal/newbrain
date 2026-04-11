"""
Scribe Proto Trace - Backend Server
FastAPI + WebSocket + RAG + Multi-Agent
"""
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ai_brain import (
    AgentMemory,
    AgentRouter,
    ClaudeBrain,
    OllamaBrain,
    ProtoBrain,
    ProtoBrainV4,
    ToolRegistry,
    get_memory_for_project,
    get_model_stats,
)
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from image_brain import ImageBrain
from pydantic import BaseModel
from rag_engine import RAGEngine

app = FastAPI(title="Scribe Proto Trace")

logger = logging.getLogger("newbrain")


def _setup_logging():
    DATA_DIR.mkdir(exist_ok=True)
    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    fh = RotatingFileHandler(
        log_dir / "server.log",
        maxBytes=2_000_000,
        backupCount=5,
        encoding="utf-8",
    )
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        root.addHandler(fh)


def err_json(code: str, message: str, status: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.get("/api/health")
def health():
    """Docker / load balancer saglik kontrolu."""
    return {"status": "ok", "service": "newbrain"}


@app.get("/api/backends/status")
async def backends_status():
    """Arayuz: hangi motorlar hazir (API anahtari, Ollama, Proto checkpoint)."""
    out = {
        "anthropic_configured": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "ollama_reachable": False,
        "ollama_model_count": 0,
        "ollama_current": ollama_brain.model,
        "proto_ready": getattr(proto_brain, "model", None) is not None,
        "proto_v4_ready": getattr(proto_v4_brain, "model", None) is not None,
    }
    try:
        models = await ollama_brain.list_models()
        out["ollama_reachable"] = len(models) > 0
        out["ollama_model_count"] = len(models)
    except Exception:
        pass
    return out

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
_setup_logging()
TASKS_FILE = DATA_DIR / "tasks.json"
MINDMAP_FILE = DATA_DIR / "mindmap.json"
PROJECTS_FILE = DATA_DIR / "projects.json"
UPLOADS_DIR = DATA_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)
GENERATED_DIR = DATA_DIR / "generated"
GENERATED_DIR.mkdir(exist_ok=True)

rag_engine = RAGEngine()
tool_registry = ToolRegistry()
agent_memory = AgentMemory()
claude_brain = ClaudeBrain(rag_engine=rag_engine, memory=agent_memory)
proto_brain = ProtoBrain(memory=agent_memory)
proto_v4_brain = ProtoBrainV4(memory=agent_memory)
ollama_brain = OllamaBrain(rag_engine=rag_engine, tools=tool_registry, memory=agent_memory)
image_brain = ImageBrain()
agent_router = AgentRouter()
agent_router._detect_model = ollama_brain.model


async def claude_reply_with_optional_bridge(
    message: str,
    mem,
    agent_extra: str,
) -> str:
    """Claude API varsa Claude; yoksa Ollama+RAG ile tam yanit (Claude sekmesi bile olsa)."""
    if claude_brain.client is not None:
        return await claude_brain.chat(message, memory=mem)
    ollama_models = await ollama_brain.list_models()
    if ollama_models:
        bridge = (
            "\n\n[Kullanici Claude arayuzunu secti; Anthropic API anahtari yok. "
            "Sen Qwen (Ollama) olarak Turkce, dogrudan ve net cevap ver. "
            "Asagidaki RAG / hafiza baglamlarini kullan; belirsizsen belirt.]"
        )
        reply = await ollama_brain.chat(
            message,
            agent_extra=(agent_extra or "") + bridge,
            memory_override=mem,
        )
        if reply.startswith("Ollama baglanti hatasi"):
            return await claude_brain.chat(message, memory=mem)
        return (
            reply
            + "\n\n---\n*Not: Claude API yok; yanit yerel Qwen (Ollama) ile uretildi.*"
        )
    return await claude_brain.chat(message, memory=mem)


_file_lock = threading.Lock()
_finetune_job_lock = threading.RLock()
_train_v3_job_lock = threading.Lock()
FINETUNE_ROOT = Path(__file__).parent.parent / "finetune"
FINETUNE_JOB_FILE = FINETUNE_ROOT / "data" / ".job_state.json"
TRAIN_V3_JOB_FILE = DATA_DIR / "train_v3_job.json"

_rate_lock = threading.Lock()
_rate_buckets: dict[str, list[float]] = defaultdict(list)
RATE_LIMIT_PER_MIN = 60

CHAIN_ALIASES = {
    "arastir": "researcher",
    "arastr": "researcher",
    "researcher": "researcher",
    "kod": "coder",
    "kodla": "coder",
    "coder": "coder",
    "analiz": "analyst",
    "analist": "analyst",
    "analyst": "analyst",
    "yaratici": "creative",
    "creative": "creative",
    "plan": "planner",
    "planla": "planner",
    "planner": "planner",
}


def _parse_chain_token(tok: str) -> str | None:
    t = tok.strip().lower()
    aid = CHAIN_ALIASES.get(t, t)
    return aid if aid in AgentRouter.AGENT_TYPES else None


def _parse_user_message(raw: str) -> tuple[str, str | None, bool, list[str] | None]:
    """Mesajdan /zincir, @beyin on eki ve istege bagli ajan zinciri (a+b+c) ayikla."""
    text = (raw or "").strip()
    use_chain = False
    pipeline: list[str] | None = None
    low = text.lower()
    if low.startswith("/zincir ") or low.startswith("/chain "):
        use_chain = True
        rest = text.split(" ", 1)[1].strip()
        parts = rest.split(None, 1)
        head = parts[0] if parts else ""
        if "+" in head:
            pipeline = []
            for seg in head.split("+"):
                aid = _parse_chain_token(seg)
                if aid:
                    pipeline.append(aid)
            if not pipeline:
                pipeline = ["researcher", "coder"]
            text = parts[1].strip() if len(parts) > 1 else ""
        else:
            text = rest
    brain_override = None
    m = re.match(r"^@(claude|qwen|proto_v4|proto|ollama)\s+", text, re.I)
    if m:
        mp = {"claude": "claude", "qwen": "ollama", "ollama": "ollama", "proto": "proto", "proto_v4": "proto_v4"}
        brain_override = mp[m.group(1).lower()]
        text = text[m.end() :].strip()
    return text, brain_override, use_chain, pipeline


@app.middleware("http")
async def _security_and_rate_limit(request: Request, call_next):
    secret = os.environ.get("API_SECRET", "").strip()
    path = request.url.path
    if secret and path.startswith("/api/") and path not in ("/api/health",):
        key = request.headers.get("x-api-key") or ""
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
        if key != secret:
            return err_json("unauthorized", "Gecersiz veya eksik API anahtari", 401)

    if path.startswith("/api/"):
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        with _rate_lock:
            bucket = _rate_buckets[ip]
            cutoff = now - 60.0
            while bucket and bucket[0] < cutoff:
                bucket.pop(0)
            if len(bucket) >= RATE_LIMIT_PER_MIN:
                return err_json("rate_limited", "Cok fazla istek, bir dakika sonra deneyin", 429)
            bucket.append(now)

    return await call_next(request)


# ── Data helpers ──

def load_json(path: Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        pass
    return default

def save_json(path: Path, data):
    with _file_lock:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

def _sanitize_filename(name: str) -> str:
    """Remove path traversal characters from uploaded filenames."""
    return Path(name).name.replace("..", "").strip()


# ── Models ──

class ChatMessage(BaseModel):
    brain: str
    message: str
    chain: bool = False
    project_id: str | None = None

class TaskCreate(BaseModel):
    title: str
    status: str = "todo"
    color: str = "#4fc3f7"

class TaskUpdate(BaseModel):
    title: str | None = None
    status: str | None = None
    color: str | None = None

class NodeCreate(BaseModel):
    label: str
    type: str = "idea"
    x: float = 0
    y: float = 2
    z: float = 0

class EdgeCreate(BaseModel):
    source: str
    target: str
    label: str = ""

class RAGIngestText(BaseModel):
    text: str
    source: str = "manual"

class RAGQuery(BaseModel):
    question: str
    n_results: int = 5
    use_rerank: bool = True


class RAGIngestUrl(BaseModel):
    url: str
    depth: int = 1


class ProjectCreate(BaseModel):
    name: str = "Yeni proje"
    color: str = "#4fc3f7"


class ProjectUpdate(BaseModel):
    name: str | None = None
    color: str | None = None


class MemoryProfileBody(BaseModel):
    profile: dict
    project_id: str | None = None


# ── Chat API ──

class OllamaModelSwitch(BaseModel):
    model: str

@app.post("/api/chat")
async def chat(msg: ChatMessage):
    try:
        text, brain_ov, chain_from_msg, chain_pipeline = _parse_user_message(msg.message)
        if not text:
            raise HTTPException(status_code=400, detail="Bos mesaj")
        brain = brain_ov or msg.brain
        use_chain = bool(msg.chain or chain_from_msg)
        mem = get_memory_for_project(msg.project_id)

        agent_id = await agent_router.detect_agent_smart(text)
        agent_name = agent_router.get_agent_name(agent_id)
        agent_extra = agent_router.get_system_extra(agent_id)

        if brain == "claude":
            reply = await claude_reply_with_optional_bridge(text, mem, agent_extra)
        elif brain == "ollama":
            if use_chain:
                trace, reply = await agent_router.chain_pipeline(
                    ollama_brain, text, pipeline=chain_pipeline
                )
                return {
                    "reply": reply,
                    "brain": brain,
                    "agent": agent_id,
                    "agent_name": agent_name,
                    "chain_trace": trace,
                }
            reply = await ollama_brain.chat(text, agent_extra=agent_extra, memory_override=mem)
        elif brain == "proto_v4":
            reply = await proto_v4_brain.chat(text, memory=mem)
        else:
            reply = await proto_brain.chat(text, memory=mem)

        return {"reply": reply, "brain": brain, "agent": agent_id, "agent_name": agent_name}
    except Exception as e:
        logger.exception("chat")
        raise HTTPException(status_code=500, detail=f"Chat hatasi: {str(e)}")

@app.get("/api/ollama/models")
async def ollama_models():
    try:
        models = await ollama_brain.list_models()
        return {"models": models, "current": ollama_brain.model}
    except Exception as e:
        return JSONResponse(status_code=503, content={"error": f"Ollama erisilemedi: {str(e)}"})

@app.post("/api/ollama/switch")
async def ollama_switch(data: OllamaModelSwitch):
    ollama_brain.set_model(data.model)
    agent_router._detect_model = ollama_brain.model
    return {"ok": True, "model": ollama_brain.model}

@app.post("/api/ollama/code")
async def ollama_code(msg: ChatMessage):
    try:
        language = msg.brain or "python"
        result = await ollama_brain.generate_code(msg.message, language)
        return {"code": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Kod uretim hatasi: {str(e)}")


# ── RAG API ──

@app.post("/api/rag/ingest")
async def rag_ingest_text(data: RAGIngestText):
    try:
        result = await asyncio.to_thread(rag_engine.ingest_text, data.text, data.source)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG ingest hatasi: {str(e)}")


@app.post("/api/rag/ingest-url")
async def rag_ingest_url(data: RAGIngestUrl):
    try:
        result = await asyncio.to_thread(rag_engine.ingest_url, data.url, 25, data.depth)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"URL ingest hatasi: {str(e)}")

@app.post("/api/rag/upload")
async def rag_upload_file(file: UploadFile = File(...)):
    try:
        safe_name = _sanitize_filename(file.filename or "upload.txt")
        if not safe_name:
            raise HTTPException(status_code=400, detail="Gecersiz dosya adi")
        content = await file.read()
        filepath = UPLOADS_DIR / safe_name
        filepath.write_bytes(content)
        result = await asyncio.to_thread(rag_engine.ingest_file, str(filepath))
        result["filename"] = safe_name
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dosya yukleme hatasi: {str(e)}")

@app.post("/api/rag/query")
async def rag_query(data: RAGQuery):
    try:
        results = await asyncio.to_thread(
            rag_engine.hybrid_query,
            data.question,
            data.n_results,
            0.7,
            data.use_rerank,
        )
        return {
            "results": results,
            "count": len(results),
            "query_mode": "hybrid",
            "use_rerank": data.use_rerank,
        }
    except Exception as e:
        logger.exception("rag_query")
        raise HTTPException(status_code=500, detail=f"RAG sorgu hatasi: {str(e)}")


@app.get("/api/rag/sources")
async def rag_sources():
    try:
        sources = await asyncio.to_thread(rag_engine.list_sources)
        return {"sources": sources}
    except Exception as e:
        logger.exception("rag_sources")
        return err_json("rag_sources_failed", str(e), 500)


@app.delete("/api/rag/source/{source_name:path}")
async def rag_delete_source(source_name: str):
    try:
        from urllib.parse import unquote

        name = unquote(source_name)
        result = await asyncio.to_thread(rag_engine.delete_source, name)
        if result.get("status") != "ok":
            return err_json("delete_failed", result.get("message", "silinemedi"), 400)
        return result
    except Exception as e:
        logger.exception("rag_delete_source")
        return err_json("rag_delete_failed", str(e), 500)


@app.get("/api/rag/stats")
async def rag_stats():
    try:
        stats = await asyncio.to_thread(rag_engine.get_stats)
        return stats
    except Exception as e:
        logger.exception("rag_stats")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/rag/auto-ingest")
async def rag_auto_ingest():
    try:
        result = await asyncio.to_thread(rag_engine.auto_ingest_project)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Auto-ingest hatasi: {str(e)}")

@app.delete("/api/rag/clear")
async def rag_clear():
    await asyncio.to_thread(rag_engine.clear)
    return {"ok": True}


# ── Task API ──

@app.get("/api/tasks")
def get_tasks():
    return load_json(TASKS_FILE, [])

@app.post("/api/tasks")
def create_task(task: TaskCreate):
    with _file_lock:
        tasks = load_json(TASKS_FILE, [])
        new_task = {
            "id": str(uuid.uuid4())[:8],
            "title": task.title,
            "status": task.status,
            "color": task.color,
            "created": datetime.now().isoformat(),
        }
        tasks.append(new_task)
        TASKS_FILE.write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
    return new_task

@app.patch("/api/tasks/{task_id}")
def update_task(task_id: str, update: TaskUpdate):
    with _file_lock:
        tasks = load_json(TASKS_FILE, [])
        for t in tasks:
            if t["id"] == task_id:
                if update.title is not None: t["title"] = update.title
                if update.status is not None: t["status"] = update.status
                if update.color is not None: t["color"] = update.color
                TASKS_FILE.write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
                return t
    raise HTTPException(status_code=404, detail="Gorev bulunamadi")

@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str):
    with _file_lock:
        tasks = load_json(TASKS_FILE, [])
        original_len = len(tasks)
        tasks = [t for t in tasks if t["id"] != task_id]
        if len(tasks) == original_len:
            raise HTTPException(status_code=404, detail="Gorev bulunamadi")
        TASKS_FILE.write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
    return {"ok": True}


# ── Projects API ──

@app.get("/api/projects")
def get_projects():
    return load_json(PROJECTS_FILE, [])


@app.post("/api/projects")
def create_project(p: ProjectCreate):
    with _file_lock:
        projects = load_json(PROJECTS_FILE, [])
        new_p = {
            "id": str(uuid.uuid4())[:8],
            "name": p.name.strip() or "Yeni proje",
            "color": p.color,
            "created": datetime.now().isoformat(),
        }
        projects.append(new_p)
        PROJECTS_FILE.write_text(json.dumps(projects, ensure_ascii=False, indent=2))
    return new_p


@app.patch("/api/projects/{project_id}")
def update_project(project_id: str, body: ProjectUpdate):
    with _file_lock:
        projects = load_json(PROJECTS_FILE, [])
        for pr in projects:
            if pr["id"] == project_id:
                if body.name is not None:
                    pr["name"] = body.name
                if body.color is not None:
                    pr["color"] = body.color
                PROJECTS_FILE.write_text(json.dumps(projects, ensure_ascii=False, indent=2))
                return pr
    raise HTTPException(status_code=404, detail="Proje bulunamadi")


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    with _file_lock:
        projects = load_json(PROJECTS_FILE, [])
        n = len(projects)
        projects = [p for p in projects if p["id"] != project_id]
        if len(projects) == n:
            raise HTTPException(status_code=404, detail="Proje bulunamadi")
        PROJECTS_FILE.write_text(json.dumps(projects, ensure_ascii=False, indent=2))
    return {"ok": True}


# ── MindMap API ──

@app.get("/api/mindmap")
def get_mindmap():
    return load_json(MINDMAP_FILE, {"nodes": [], "edges": []})

@app.post("/api/mindmap/node")
def create_node(node: NodeCreate):
    with _file_lock:
        mm = load_json(MINDMAP_FILE, {"nodes": [], "edges": []})
        new_node = {
            "id": str(uuid.uuid4())[:8],
            "label": node.label,
            "type": node.type,
            "x": node.x, "y": node.y, "z": node.z,
        }
        mm["nodes"].append(new_node)
        MINDMAP_FILE.write_text(json.dumps(mm, ensure_ascii=False, indent=2))
    return new_node

@app.post("/api/mindmap/edge")
def create_edge(edge: EdgeCreate):
    with _file_lock:
        mm = load_json(MINDMAP_FILE, {"nodes": [], "edges": []})
        node_ids = {n["id"] for n in mm["nodes"]}
        if edge.source not in node_ids or edge.target not in node_ids:
            raise HTTPException(status_code=400, detail="Kaynak veya hedef dugum bulunamadi")
        new_edge = {"id": str(uuid.uuid4())[:8], "source": edge.source, "target": edge.target, "label": edge.label}
        mm["edges"].append(new_edge)
        MINDMAP_FILE.write_text(json.dumps(mm, ensure_ascii=False, indent=2))
    return new_edge

@app.delete("/api/mindmap/node/{node_id}")
def delete_node(node_id: str):
    with _file_lock:
        mm = load_json(MINDMAP_FILE, {"nodes": [], "edges": []})
        original_len = len(mm["nodes"])
        mm["nodes"] = [n for n in mm["nodes"] if n["id"] != node_id]
        if len(mm["nodes"]) == original_len:
            raise HTTPException(status_code=404, detail="Dugum bulunamadi")
        mm["edges"] = [e for e in mm["edges"] if e["source"] != node_id and e["target"] != node_id]
        MINDMAP_FILE.write_text(json.dumps(mm, ensure_ascii=False, indent=2))
    return {"ok": True}

@app.get("/api/model-stats")
def model_stats():
    try:
        return get_model_stats()
    except Exception:
        return {"version": "?", "params": "?", "loss": "?", "device": "?"}

@app.get("/api/agents")
def list_agents():
    return {
        agent_id: {"name": a["name"], "triggers": a["triggers"]}
        for agent_id, a in agent_router.AGENT_TYPES.items()
    }


# ── Image Generation API ──

class ImageRequest(BaseModel):
    prompt: str
    width: int = 512
    height: int = 512
    steps: int = 4

@app.post("/api/generate-image")
async def generate_image(req: ImageRequest):
    try:
        result = await image_brain.generate(req.prompt, req.width, req.height, req.steps)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gorsel uretim hatasi: {str(e)}")

@app.get("/api/image-status")
def image_status():
    return image_brain.get_status()

@app.get("/api/generated/{filename}")
def serve_generated_image(filename: str):
    safe_name = _sanitize_filename(filename)
    filepath = GENERATED_DIR / safe_name
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Gorsel bulunamadi")
    return FileResponse(str(filepath), media_type="image/png")


# ── Tools / Memory ──

@app.get("/api/tools")
def list_tools():
    return {"tools": tool_registry.list_tools()}

@app.get("/api/memory")
def get_memory(project_id: str | None = None):
    mem = get_memory_for_project(project_id)
    prof = mem.get_profile()
    return {
        "total_messages": mem.total_messages,
        "preferences": mem.preferences,
        "profile": prof,
        "context": mem.get_context(),
        "project_id": project_id or "default",
    }


@app.post("/api/memory/fact")
async def add_fact(data: RAGIngestText, project_id: str | None = None):
    mem = get_memory_for_project(project_id)
    mem.add_fact(data.text)
    return {"ok": True}


@app.delete("/api/memory/facts/{fact_index}")
def delete_memory_fact(fact_index: int, project_id: str | None = None):
    mem = get_memory_for_project(project_id)
    if not mem.delete_fact_at(fact_index):
        raise HTTPException(status_code=404, detail="Gecersiz indeks")
    return {"ok": True}


@app.put("/api/memory/profile")
def put_memory_profile(body: MemoryProfileBody):
    mem = get_memory_for_project(body.project_id)
    mem.update_profile(body.profile)
    return {"ok": True}


# ── Fine-tuning API ──

class FinetuneRequest(BaseModel):
    model: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    epochs: int = 3
    lr: float = 1e-5
    batch_size: int = 4


class FinetunePrepareBody(BaseModel):
    """prepare_data.py icin opsiyonel HF ornek sayisi (0 = HF atla)."""
    hf_max: int | None = None


def _read_finetune_job() -> dict:
    with _finetune_job_lock:
        if not FINETUNE_JOB_FILE.exists():
            return {"status": "idle"}
        try:
            return json.loads(FINETUNE_JOB_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {"status": "unknown"}


def _write_finetune_job(data: dict):
    FINETUNE_JOB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _finetune_job_lock:
        FINETUNE_JOB_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _finetune_worker(model: str, epochs: int, lr: float, batch_size: int):
    """Arka planda mlx_lm.lora (Apple Silicon / mlx gerekir)."""
    root = Path(__file__).parent.parent
    script = root / "finetune" / "run_finetune.py"
    _write_finetune_job({
        "status": "running",
        "model": model,
        "started_at": datetime.now().isoformat(),
        "message": "LoRA egitimi basladi",
    })
    cmd = [
        sys.executable, str(script),
        "--model", model,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--batch-size", str(batch_size),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=86400,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        tail = (proc.stderr or "")[-4000:] + (proc.stdout or "")[-4000:]
        _write_finetune_job({
            "status": "done" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "finished_at": datetime.now().isoformat(),
            "log_tail": tail[-3500:],
        })
    except subprocess.TimeoutExpired:
        _write_finetune_job({
            "status": "failed",
            "error": "Zaman asimi",
            "finished_at": datetime.now().isoformat(),
        })
    except Exception as e:
        _write_finetune_job({
            "status": "failed",
            "error": str(e),
            "finished_at": datetime.now().isoformat(),
        })


@app.post("/api/finetune/prepare")
async def finetune_prepare(body: FinetunePrepareBody = FinetunePrepareBody()):
    finetune_script = str(FINETUNE_ROOT / "prepare_data.py")
    if not Path(finetune_script).exists():
        raise HTTPException(status_code=404, detail="Fine-tune scripti bulunamadi")
    cmd = [sys.executable, finetune_script]
    skip_hf = os.environ.get("NEWBRAIN_SKIP_HF_DATA", "").lower() in ("1", "true", "yes")
    if skip_hf:
        cmd.extend(["--hf-max", "0"])
    elif body.hf_max is not None:
        cmd.extend(["--hf-max", str(body.hf_max)])
    result = await asyncio.to_thread(
        subprocess.run,
        cmd,
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).parent.parent),
        timeout=600,
    )
    return {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode}


@app.get("/api/finetune/status")
def finetune_status():
    adapters_dir = FINETUNE_ROOT / "adapters"
    data_dir = FINETUNE_ROOT / "data"
    has_data = (data_dir / "train.jsonl").exists()
    adapters = []
    if adapters_dir.exists():
        adapters = [d.name for d in adapters_dir.iterdir() if d.is_dir()]
    job = _read_finetune_job()
    return {
        "has_training_data": has_data,
        "adapters": adapters,
        "job": job,
    }


@app.get("/api/finetune/job")
def finetune_job():
    return _read_finetune_job()


@app.post("/api/finetune/start")
def finetune_start(req: FinetuneRequest):
    """LoRA egitimini arka planda baslat (tek is; mlx gerekir)."""
    run_script = FINETUNE_ROOT / "run_finetune.py"
    if not run_script.exists():
        raise HTTPException(status_code=404, detail="run_finetune.py bulunamadi")

    with _finetune_job_lock:
        cur = _read_finetune_job()
        if cur.get("status") == "running":
            raise HTTPException(status_code=409, detail="Fine-tune zaten calisiyor")
        _write_finetune_job({
            "status": "running",
            "model": req.model,
            "started_at": datetime.now().isoformat(),
            "message": "Kuyruk: islem basliyor",
        })

    def _run():
        _finetune_worker(req.model, req.epochs, req.lr, req.batch_size)

    t = threading.Thread(target=_run, daemon=True, name="finetune-worker")
    t.start()
    return {"ok": True, "message": "Fine-tune arka planda baslatildi"}


def _read_train_v3_job() -> dict:
    if not TRAIN_V3_JOB_FILE.exists():
        return {"status": "idle"}
    try:
        return json.loads(TRAIN_V3_JOB_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "unknown"}


def _write_train_v3_job(data: dict):
    TRAIN_V3_JOB_FILE.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_V3_JOB_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _train_v3_worker():
    root = Path(__file__).parent.parent
    script = root / "train_v3.py"
    if not script.exists():
        _write_train_v3_job({
            "status": "failed",
            "error": "train_v3.py bulunamadi",
            "finished_at": datetime.now().isoformat(),
        })
        return
    _write_train_v3_job({
        "status": "running",
        "started_at": datetime.now().isoformat(),
        "message": "V3 veri hazirligi ve egitim basladi (uzun surebilir)",
    })
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=86400 * 14,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        tail = (proc.stdout or "")[-4000:] + (proc.stderr or "")[-4000:]
        _write_train_v3_job({
            "status": "done" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "finished_at": datetime.now().isoformat(),
            "log_tail": tail[-3500:],
        })
    except Exception as e:
        logger.exception("train_v3")
        _write_train_v3_job({
            "status": "failed",
            "error": str(e),
            "finished_at": datetime.now().isoformat(),
        })


@app.get("/api/train/proto-v3/job")
def api_train_v3_job():
    return _read_train_v3_job()


@app.post("/api/train/proto-v3/start")
def api_train_v3_start():
    script = Path(__file__).parent.parent / "train_v3.py"
    if not script.exists():
        raise HTTPException(status_code=404, detail="train_v3.py bulunamadi")
    with _train_v3_job_lock:
        cur = _read_train_v3_job()
        if cur.get("status") == "running":
            raise HTTPException(status_code=409, detail="V3 egitimi zaten calisiyor")
    t = threading.Thread(target=_train_v3_worker, daemon=True, name="train-v3")
    t.start()
    return {"ok": True, "message": "Proto V3 egitimi arka planda baslatildi"}


# ── WebSocket Chat ──

@app.websocket("/ws/chat")
async def websocket_chat(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            try:
                data = await ws.receive_json()
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "text": "Gecersiz mesaj formati"})
                continue

            brain_name = data.get("brain", "claude")
            raw_msg = data.get("message", "").strip()
            message, brain_ov, chain_from_msg, chain_pipeline = _parse_user_message(raw_msg)
            brain_name = brain_ov or data.get("brain", "claude")
            use_chain = (bool(data.get("chain")) or chain_from_msg) and brain_name == "ollama"
            project_id = data.get("project_id")
            mem = get_memory_for_project(project_id)
            stream_proto = bool(data.get("stream")) and brain_name == "proto"
            stream_proto_v4 = bool(data.get("stream")) and brain_name == "proto_v4"

            if not message:
                await ws.send_json({"type": "error", "text": "Bos mesaj gonderilemez"})
                continue

            try:
                agent_id = await agent_router.detect_agent_smart(message)
                agent_name = agent_router.get_agent_name(agent_id)
                agent_extra = agent_router.get_system_extra(agent_id)

                if brain_name == "claude":
                    brain = claude_brain
                elif brain_name == "ollama":
                    brain = ollama_brain
                elif brain_name == "proto_v4":
                    brain = proto_v4_brain
                else:
                    brain = proto_brain

                await ws.send_json({
                    "type": "thinking", "brain": brain_name,
                    "agent": agent_id, "agent_name": agent_name,
                })

                if use_chain:
                    trace, reply = await agent_router.chain_pipeline(
                        ollama_brain, message, pipeline=chain_pipeline
                    )
                    for ev in trace:
                        await ws.send_json({**ev, "brain": brain_name})
                    await ws.send_json({
                        "type": "reply", "brain": brain_name, "text": reply,
                        "agent": agent_id, "agent_name": agent_name,
                    })
                    if mem:
                        mem.record_message("user", message)
                        mem.record_message("assistant", reply)
                elif brain_name == "proto" and stream_proto and getattr(proto_brain, "model", None):
                    from inference.generate import generate_text_stream

                    def _collect_stream():
                        return list(
                            generate_text_stream(
                                proto_brain.model,
                                proto_brain.tokenizer,
                                message,
                                max_tokens=proto_brain._estimate_max_tokens(message),
                                temperature=0.7,
                                top_k=40,
                                top_p=0.92,
                                device=proto_brain.device,
                            )
                        )

                    parts = await asyncio.to_thread(_collect_stream)
                    prev = ""
                    for p in parts:
                        if p != prev:
                            await ws.send_json({"type": "token", "brain": brain_name, "text": p})
                            prev = p
                    reply = prev or ""
                    if mem:
                        mem.record_message("user", message)
                        mem.record_message("assistant", reply)
                    await ws.send_json({
                        "type": "reply", "brain": brain_name, "text": reply,
                        "agent": agent_id, "agent_name": agent_name,
                    })
                elif brain_name == "proto_v4" and stream_proto_v4 and getattr(proto_v4_brain, "model", None):
                    from inference.generate import generate_text_stream_v4

                    def _collect_stream_v4():
                        return list(
                            generate_text_stream_v4(
                                proto_v4_brain.model,
                                proto_v4_brain.tokenizer,
                                message,
                                max_tokens=proto_v4_brain._estimate_max_tokens(message),
                                temperature=0.7,
                                top_k=40,
                                top_p=0.92,
                                device=proto_v4_brain.device,
                            )
                        )

                    parts = await asyncio.to_thread(_collect_stream_v4)
                    prev = ""
                    for p in parts:
                        if p != prev:
                            await ws.send_json({"type": "token", "brain": brain_name, "text": p})
                            prev = p
                    reply = prev or ""
                    if mem:
                        mem.record_message("user", message)
                        mem.record_message("assistant", reply)
                    await ws.send_json({
                        "type": "reply", "brain": brain_name, "text": reply,
                        "agent": agent_id, "agent_name": agent_name,
                    })
                elif brain_name == "proto_v4":
                    reply = await proto_v4_brain.chat(message, memory=mem)
                    await ws.send_json({
                        "type": "reply", "brain": brain_name, "text": reply,
                        "agent": agent_id, "agent_name": agent_name,
                    })
                elif hasattr(brain, "chat") and brain_name == "ollama":
                    reply = await brain.chat(message, agent_extra=agent_extra, memory_override=mem)
                    await ws.send_json({
                        "type": "reply", "brain": brain_name, "text": reply,
                        "agent": agent_id, "agent_name": agent_name,
                    })
                elif brain_name == "claude":
                    reply = await claude_reply_with_optional_bridge(
                        message, mem, agent_extra
                    )
                    await ws.send_json({
                        "type": "reply", "brain": brain_name, "text": reply,
                        "agent": agent_id, "agent_name": agent_name,
                    })
                else:
                    reply = await proto_brain.chat(message, memory=mem)
                    await ws.send_json({
                        "type": "reply", "brain": brain_name, "text": reply,
                        "agent": agent_id, "agent_name": agent_name,
                    })
            except Exception as e:
                logger.exception("websocket_chat")
                await ws.send_json({"type": "error", "text": f"Islem hatasi: {str(e)}"})

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("websocket")


# ── Static files ──

app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

@app.get("/")
def index():
    return FileResponse(str(Path(__file__).parent / "static" / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
