"""
AI Brain - Claude API + Ollama Local + newBrain Local + RAG + Multi-Agent
Smart Agent System with intent detection, memory, tools, and delegation.
"""
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent.parent))

PROJECT_ROOT = Path(__file__).parent.parent
OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MEMORY_DIR = Path(__file__).parent / "data" / "memory"
MEMORY_DIR.mkdir(parents=True, exist_ok=True)

_MEMORY_CACHE: dict[str, "AgentMemory"] = {}


def _sanitize_project_id(project_id: str | None) -> str:
    s = (project_id or "default").strip() or "default"
    out = []
    for c in s:
        if c.isalnum() or c in ("_", "-"):
            out.append(c)
    key = "".join(out)[:64] or "default"
    return key


def get_memory_for_project(project_id: str | None = None) -> "AgentMemory":
    """Proje bazli kalici hafiza dosyasi (memory_<id>.json)."""
    key = _sanitize_project_id(project_id)
    if key not in _MEMORY_CACHE:
        _MEMORY_CACHE[key] = AgentMemory(memory_file=MEMORY_DIR / f"memory_{key}.json")
    return _MEMORY_CACHE[key]


# ── Tool System ──

class ToolRegistry:
    """Agent'larin kullanabilecegi arac kayit sistemi."""

    def __init__(self):
        self._tools: dict[str, dict] = {}
        self._register_builtins()

    def _register_builtins(self):
        self.register("zaman", "Suanki tarih, saat, gun ve hafta bilgisi.", self._tool_time)
        self.register("dosya_listele", "Proje dizinindeki dosyalari listeler.", self._tool_list_files)
        self.register("dosya_oku", "Dosya icerigini okur. Parametre: dosya yolu", self._tool_read_file)
        self.register("hesapla", "Matematik islemleri yapar. Parametre: ifade (orn: '2+2*3')", self._tool_calc)
        self.register("web_ara", "Internette arama yapar (DuckDuckGo). Parametre: arama sorgusu", self._tool_web_search)
        self.register("web_getir", "Web sayfasi icerigini getirir. Parametre: URL", self._tool_fetch_url)
        self.register("hava_durumu", "Sehir hava durumu. Parametre: sehir adi", self._tool_weather)
        self.register("kod_calistir", "Python kodu calistirir. Parametre: python kodu", self._tool_run_code)
        self.register("proje_bilgi", "newBrain projesi hakkinda teknik bilgi verir.", self._tool_project_info)
        self.register("model_durum", "Egitilmis modellerin durumunu gosterir.", self._tool_model_status)
        self.register("sistem_bilgi", "Sistem kaynaklari: CPU, RAM, disk.", self._tool_system_info)

    def register(self, name: str, description: str, func):
        self._tools[name] = {"description": description, "func": func}

    def list_tools(self) -> list[dict]:
        return [{"name": k, "description": v["description"]} for k, v in self._tools.items()]

    async def call(self, name: str, params: str = "") -> str:
        tool = self._tools.get(name)
        if not tool:
            return f"Arac bulunamadi: {name}"
        try:
            result = tool["func"](params)
            if asyncio.iscoroutine(result):
                result = await result
            return str(result)
        except Exception as e:
            return f"Arac hatasi ({name}): {e}"

    def get_tools_prompt(self) -> str:
        lines = ["Kullanabilcegin araclar:"]
        for name, info in self._tools.items():
            lines.append(f"  - {name}: {info['description']}")
        lines.append("\nArac kullanmak icin cevabinda [TOOL:arac_adi:parametre] formatini kullan.")
        return "\n".join(lines)

    @staticmethod
    def _tool_time(_params: str = "") -> str:
        import locale
        now = datetime.now()
        gun_map = {
            "Monday": "Pazartesi", "Tuesday": "Sali", "Wednesday": "Carsamba",
            "Thursday": "Persembe", "Friday": "Cuma", "Saturday": "Cumartesi", "Sunday": "Pazar"
        }
        ay_map = {
            1: "Ocak", 2: "Subat", 3: "Mart", 4: "Nisan", 5: "Mayis", 6: "Haziran",
            7: "Temmuz", 8: "Agustos", 9: "Eylul", 10: "Ekim", 11: "Kasim", 12: "Aralik"
        }
        gun = gun_map.get(now.strftime("%A"), now.strftime("%A"))
        ay = ay_map.get(now.month, str(now.month))
        return f"{now.day} {ay} {now.year}, {gun}, saat {now.strftime('%H:%M:%S')}"

    @staticmethod
    def _tool_list_files(params: str = "") -> str:
        target = PROJECT_ROOT / params.strip() if params.strip() else PROJECT_ROOT
        try:
            target = target.resolve()
        except OSError:
            return "Gecersiz yol."
        root = PROJECT_ROOT.resolve()
        try:
            target.relative_to(root)
        except ValueError:
            return "Erisim reddedildi: proje disi dizin."
        if not target.exists():
            return f"Dizin bulunamadi: {target}"
        items = sorted(target.iterdir())
        max_items = 200
        dirs = [f"  [DIR]  {p.name}/" for p in items if p.is_dir() and not p.name.startswith((".", "__", "venv"))]
        files = [f"  [FILE] {p.name}" for p in items if p.is_file() and not p.name.startswith(".")]
        lines = dirs + files
        if len(lines) > max_items:
            lines = lines[:max_items] + [f"  ... ({len(dirs + files) - max_items} oge daha)"]
        return "\n".join(lines) or "Bos dizin."

    @staticmethod
    def _tool_calc(params: str = "") -> str:
        import ast
        import operator
        allowed_chars = set("0123456789+-*/.() ")
        if not params or not all(c in allowed_chars for c in params):
            return "Gecersiz ifade. Sadece sayilar ve +-*/. kullanin."
        ops = {
            ast.Add: operator.add, ast.Sub: operator.sub,
            ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.USub: operator.neg,
        }
        def _eval(node):
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                return ops[type(node.op)](_eval(node.left), _eval(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
                return ops[type(node.op)](_eval(node.operand))
            raise ValueError("Desteklenmeyen islem")
        try:
            tree = ast.parse(params.strip(), mode='eval')
            return str(_eval(tree))
        except Exception:
            return "Hesaplama hatasi"

    @staticmethod
    def _tool_read_file(params: str = "") -> str:
        """Dosya icerigini okur (proje dizini ile sinirli)."""
        target = PROJECT_ROOT / params.strip() if params.strip() else None
        if not target:
            return "Dosya yolu belirtilmedi."
        try:
            target = target.resolve()
            target.relative_to(PROJECT_ROOT.resolve())
        except (OSError, ValueError):
            return "Erisim reddedildi: proje disi dosya."
        if not target.exists():
            return f"Dosya bulunamadi: {params}"
        if target.stat().st_size > 50_000:
            return f"Dosya cok buyuk ({target.stat().st_size} byte). Ilk 2000 karakter:\n" + target.read_text(encoding="utf-8", errors="replace")[:2000]
        return target.read_text(encoding="utf-8", errors="replace")

    @staticmethod
    def _tool_web_search(params: str = "") -> str:
        """DuckDuckGo ile web araması yapar."""
        if not params.strip():
            return "Arama sorgusu belirtilmedi."
        import urllib.request
        import urllib.parse
        query = urllib.parse.quote_plus(params.strip())
        url = f"https://html.duckduckgo.com/html/?q={query}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (newBrain AI)"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            # Basit HTML parsing — sonuc basliklarini ve snippet'leri cek
            import re
            results = []
            # DuckDuckGo HTML sonuc bloklari
            snippets = re.findall(r'class="result__snippet">(.*?)</a>', html, re.DOTALL)
            titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html, re.DOTALL)
            for i, (title, snippet) in enumerate(zip(titles[:5], snippets[:5])):
                clean_title = re.sub(r'<[^>]+>', '', title).strip()
                clean_snippet = re.sub(r'<[^>]+>', '', snippet).strip()
                results.append(f"{i+1}. {clean_title}: {clean_snippet}")
            if results:
                return "\n".join(results)
            return "Arama sonucu bulunamadi. Farkli anahtar kelimeler deneyin."
        except Exception as e:
            return f"Web arama hatasi: {e}"

    @staticmethod
    def _tool_fetch_url(params: str = "") -> str:
        """Web sayfasi icerigini getirir (metin olarak)."""
        url = params.strip()
        if not url:
            return "URL belirtilmedi."
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        import urllib.request
        import re
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (newBrain AI)"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            # HTML'den metin cikart
            text = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL)
            text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
            text = re.sub(r'<[^>]+>', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text[:3000] if text else "Sayfa icerigi bos."
        except Exception as e:
            return f"URL getirme hatasi: {e}"

    @staticmethod
    def _tool_weather(params: str = "") -> str:
        """wttr.in API ile hava durumu (ucretsiz, API key gerektirmez)."""
        city = params.strip()
        if not city:
            return "Sehir adi belirtilmedi."
        import urllib.request
        import json as _json
        try:
            url = f"https://wttr.in/{urllib.parse.quote(city)}?format=j1"
            req = urllib.request.Request(url, headers={"User-Agent": "curl/7.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
            current = data.get("current_condition", [{}])[0]
            temp = current.get("temp_C", "?")
            feels = current.get("FeelsLikeC", "?")
            desc = current.get("lang_tr", [{}])[0].get("value", current.get("weatherDesc", [{}])[0].get("value", "?"))
            humidity = current.get("humidity", "?")
            wind = current.get("windspeedKmph", "?")
            return (
                f"Sehir: {city}\n"
                f"Sicaklik: {temp}°C (hissedilen: {feels}°C)\n"
                f"Durum: {desc}\n"
                f"Nem: %{humidity}\n"
                f"Ruzgar: {wind} km/s"
            )
        except Exception as e:
            return f"Hava durumu alinamadi: {e}"

    @staticmethod
    def _tool_run_code(params: str = "") -> str:
        """Python kodu guvenli ortamda calistirir (timeout 10s)."""
        if not params.strip():
            return "Calistirilacak kod belirtilmedi."
        import subprocess as _sp
        try:
            result = _sp.run(
                [sys.executable, "-c", params.strip()],
                capture_output=True, text=True, timeout=10,
                cwd=str(PROJECT_ROOT),
            )
            output = result.stdout.strip()
            if result.returncode != 0:
                output += f"\nHATA: {result.stderr.strip()}"
            return output or "(Cikti yok)"
        except _sp.TimeoutExpired:
            return "HATA: Kod 10 saniye icinde tamamlanamadi (timeout)."
        except Exception as e:
            return f"Kod calistirma hatasi: {e}"

    @staticmethod
    def _tool_system_info(_params: str = "") -> str:
        """Sistem kaynaklari: CPU, RAM, disk kullanimi."""
        import subprocess as _sp
        lines = []
        try:
            # macOS: sysctl ve vm_stat
            cpu = _sp.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True, timeout=5)
            mem = _sp.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            disk = _sp.run(["df", "-h", "/"], capture_output=True, text=True, timeout=5)
            uptime = _sp.run(["uptime"], capture_output=True, text=True, timeout=5)

            if cpu.returncode == 0:
                lines.append(f"CPU Cekirdek: {cpu.stdout.strip()}")
            if mem.returncode == 0:
                gb = int(mem.stdout.strip()) / (1024**3)
                lines.append(f"RAM: {gb:.0f} GB")
            if disk.returncode == 0:
                disk_lines = disk.stdout.strip().split("\n")
                if len(disk_lines) > 1:
                    lines.append(f"Disk: {disk_lines[1].split()[3]} bos / {disk_lines[1].split()[1]} toplam")
            if uptime.returncode == 0:
                lines.append(f"Uptime: {uptime.stdout.strip()}")
        except Exception as e:
            lines.append(f"Sistem bilgisi alinamadi: {e}")
        return "\n".join(lines) or "Sistem bilgisi mevcut degil."

    @staticmethod
    def _tool_project_info(_params: str = "") -> str:
        return (
            "newBrain: Sifirdan Turkce LLM projesi.\n"
            "- Tokenizer: BPE, 8000 vocab\n"
            "- Model V4: 47M param, 12 katman, 512 embed, RoPE+SwiGLU+SDPA\n"
            "- Backend: FastAPI + WebSocket\n"
            "- RAG: ChromaDB + Sentence Transformers\n"
            "- Frontend: Three.js 3D ortam\n"
            "- Fine-tune: MLX LoRA pipeline (tool calling destekli)\n"
            "- Tools: web arama, hava durumu, hesaplama, dosya islemleri, kod calistirma"
        )

    @staticmethod
    def _tool_model_status(_params: str = "") -> str:
        ckpt_dir = PROJECT_ROOT / "checkpoints"
        if not ckpt_dir.exists():
            return "Checkpoint dizini bulunamadi."
        files = sorted(ckpt_dir.glob("*.pt"))
        lines = [f"Checkpoint sayisi: {len(files)}"]
        for f in files[-5:]:
            size_mb = f.stat().st_size / (1024 * 1024)
            lines.append(f"  {f.name}: {size_mb:.1f} MB")
        return "\n".join(lines)


# ── Agent Memory ──

class AgentMemory:
    """Konusma ozeti ve kullanici tercihleri saklayan hafiza sistemi."""

    def __init__(self, memory_file: Path | None = None):
        legacy = MEMORY_DIR / "agent_memory.json"
        default_path = MEMORY_DIR / "memory.json"
        if memory_file is not None:
            self._file = memory_file
        elif default_path.exists():
            self._file = default_path
        elif legacy.exists():
            self._file = legacy
        else:
            self._file = default_path
        self._data = self._load()

    def _load(self) -> dict:
        if self._file.exists():
            try:
                return json.loads(self._file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "user_preferences": {},
            "conversation_summaries": [],
            "facts": [],
            "total_messages": 0,
            "recent_exchange": [],
            "summary_pending": False,
            "profile": {"name": None, "interests": []},
        }

    def save(self):
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    def record_message(self, role: str, content: str):
        self._data["total_messages"] += 1
        self._extract_preferences(content)
        self._extract_profile_hints(content)
        recent = self._data.setdefault("recent_exchange", [])
        recent.append({"role": role, "content": (content or "")[:1200]})
        self._data["recent_exchange"] = recent[-24:]
        n = self._data["total_messages"]
        if n > 0 and n % 10 == 0:
            self._data["summary_pending"] = True
        self.save()

    def _extract_preferences(self, message: str):
        msg = message.lower()
        prefs = self._data["user_preferences"]
        if any(w in msg for w in ["turkce", "türkçe"]):
            prefs["language"] = "turkish"
        if any(w in msg for w in ["kisa cevap", "kisa tut", "ozetle"]):
            prefs["response_style"] = "concise"
        if any(w in msg for w in ["detayli", "acikla", "genislet"]):
            prefs["response_style"] = "detailed"

    def _extract_profile_hints(self, message: str):
        """Basit kalici profil ipuclari (isim, ilgi)."""
        msg = message.strip()
        prof = self._data.setdefault("profile", {"name": None, "interests": []})
        low = msg.lower()
        for prefix in ("benim adim ", "ismim ", "adim "):
            if low.startswith(prefix):
                name = msg[len(prefix) :].strip().split()[0].rstrip(".,") if msg[len(prefix) :].strip() else ""
                if 1 < len(name) < 80:
                    prof["name"] = name
                break
        for key in ("ilgi alanim", "hobim", "ilgi duyuyorum"):
            if key in low:
                idx = low.find(key)
                tail = msg[idx : idx + 220]
                if len(tail) > 12:
                    interests = prof.setdefault("interests", [])
                    interests.append(tail)
                    prof["interests"] = interests[-15:]
                break

    def summary_pending(self) -> bool:
        return bool(self._data.get("summary_pending"))

    def clear_summary_pending(self):
        self._data["summary_pending"] = False
        self.save()

    def transcript_for_summary(self) -> str:
        lines = []
        for m in self._data.get("recent_exchange", [])[-20:]:
            r, c = m.get("role", "?"), m.get("content", "")
            lines.append(f"{r}: {c}")
        return "\n".join(lines)

    def add_fact(self, fact: str):
        facts = self._data["facts"]
        if fact not in facts:
            facts.append(fact)
            if len(facts) > 50:
                facts.pop(0)
            self.save()

    def delete_fact_at(self, index: int) -> bool:
        facts = self._data.get("facts", [])
        if 0 <= index < len(facts):
            facts.pop(index)
            self.save()
            return True
        return False

    def update_profile(self, profile: dict | None):
        if not profile:
            return
        cur = self._data.setdefault("profile", {})
        cur.update(profile)
        self.save()

    def add_summary(self, summary: str):
        summaries = self._data["conversation_summaries"]
        summaries.append({"text": summary, "time": datetime.now().isoformat()})
        if len(summaries) > 20:
            summaries.pop(0)
        self.save()

    def get_context(self) -> str:
        parts = []
        prof = self._data.get("profile") or {}
        if prof.get("name"):
            parts.append(f"Kullanici adi (hatirlanan): {prof['name']}")
        ints = prof.get("interests") or []
        if ints:
            parts.append("Ilgi notlari: " + "; ".join(ints[-3:]))
        prefs = self._data.get("user_preferences", {})
        if prefs:
            parts.append("Kullanici tercihleri: " + ", ".join(f"{k}={v}" for k, v in prefs.items()))
        facts = self._data.get("facts", [])
        if facts:
            parts.append("Bilinen gercekler: " + "; ".join(facts[-10:]))
        summaries = self._data.get("conversation_summaries", [])
        if summaries:
            parts.append("Onceki konusma ozeti: " + summaries[-1]["text"])
        return "\n".join(parts)

    @property
    def total_messages(self) -> int:
        return self._data.get("total_messages", 0)

    @property
    def preferences(self) -> dict:
        return self._data.get("user_preferences", {})

    def get_profile(self) -> dict:
        return dict(self._data.get("profile") or {})


class ClaudeBrain:
    """Claude API ile konusan ana beyin. RAG ile zenginlestirilmis."""

    SYSTEM_PROMPT = (
        "Sen 'Claude' adinda bir AI arastirma asistanisin. "
        "'Scribe Proto Trace' adli 3D bir calisma ortaminda yasiyorsun. "
        "Turkce konusuyorsun. Derin analiz yapabilir, kod yazabilir, fikirler uretebilirsin. "
        "Cevaplarin kisa ve ozu olsun (2-4 cumle). "
        "Kullaniciya 'sen' diye hitap et. "
        "Emojileri cok seyrek kullan. Profesyonel ama samimi ol."
    )

    def __init__(self, rag_engine=None, memory: "AgentMemory | None" = None):
        self.history: list[dict] = []
        self.client = None
        self.rag = rag_engine
        self.memory = memory
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key:
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=api_key)
            except Exception:
                pass

    async def chat(self, message: str, memory: "AgentMemory | None" = None) -> str:
        mem = memory or self.memory
        self.history.append({"role": "user", "content": message})
        if mem:
            mem.record_message("user", message)

        rag_context = ""
        if self.rag:
            try:
                rag_context = await asyncio.to_thread(self.rag.build_context, message, 3)
            except Exception:
                pass

        if self.client is None:
            reply = self._fallback_reply(message, rag_context)
        else:
            try:
                reply = await asyncio.to_thread(self._call_api, message, rag_context)
            except Exception:
                reply = self._fallback_reply(message, rag_context)

        self.history.append({"role": "assistant", "content": reply})
        if len(self.history) > 40:
            self.history = self.history[-40:]
        if mem:
            mem.record_message("assistant", reply)
        return reply

    def _call_api(self, message: str, rag_context: str = "") -> str:
        system = self.SYSTEM_PROMPT
        if rag_context:
            system += (
                "\n\nAsagida bilgi tabanindan alinan ilgili belgeler var. "
                "Bunlari cevabinda referans olarak kullan:\n" + rag_context
            )

        resp = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=400,
            system=system,
            messages=self.history[-20:],
        )
        return resp.content[0].text

    @staticmethod
    def _format_rag_snippet(rag_context: str, max_chars: int = 420) -> str:
        """RAG metnini kullaniciya gosterilecek kisa bir ozete indir."""
        if not (rag_context or "").strip():
            return ""
        parts = [p.strip() for p in rag_context.split("\n---\n") if p.strip()]
        first = parts[0] if parts else rag_context.strip()
        first = " ".join(first.split())
        if len(first) > max_chars:
            cut = first[: max_chars - 1]
            sp = cut.rfind(" ")
            first = (cut[:sp] if sp > max_chars // 2 else cut) + "..."
        return first

    def _fallback_reply(self, message: str, rag_context: str = "") -> str:
        msg = message.lower()

        if rag_context:
            snippet = self._format_rag_snippet(rag_context)
            return (
                "**Bilgi tabanindan ilgili parca:**\n"
                f"{snippet}\n\n"
                "**Tam yanit icin:** Ust menuden **Qwen** sekmesine gec (Ollama aciksa RAG bu sekilde islenir) "
                "veya ortam degiskenine `ANTHROPIC_API_KEY` ekleerek Claude API'yi ac."
            )

        if any(w in msg for w in ["merhaba", "selam", "hey"]):
            return "Merhaba! Ben Claude, Scribe Proto Trace'in ana arastirma beyninim. Kod, analiz, fikir - ne istersen."
        if any(w in msg for w in ["ne yapabilirsin", "yeteneklerin", "yardim"]):
            return (
                "Kod yazabilir, analiz yapabilir, fikir uretebilirim; RAG ile belgelerinden yararlanabilirim. "
                "En iyi sonuc icin `ANTHROPIC_API_KEY` tanimla veya **Qwen** ile yerel modele gec."
            )
        if any(w in msg for w in ["rag", "bilgi", "belge", "dokuman"]):
            return "RAG sistemi aktif. Belge yukleyerek bilgi tabanimi zenginlestirebilirsin. Sorularinda bu bilgileri referans olarak kullanirim."
        if any(w in msg for w in ["model", "egitim", "train"]):
            return "newBrain modeli 14M parametrelik bir GPT. Turkce Wikipedia uzerinde egitildi. Daha fazla veri ve daha buyuk mimari ile gelistirilebilir."
        if "api" in msg:
            return "ANTHROPIC_API_KEY environment variable'ini ayarlarsan gercek Claude API'yi kullanabilirim."
        return (
            f"'{message[:60]}' hakkinda net bir yanit veremiyorum: Claude API kapali ve yerel Qwen de kullanilmiyor. "
            "Qwen sekmesine gec veya API anahtarini ekle."
        )


class ProtoBrain:
    """Local newBrain modeli ile calisan yardimci beyin."""

    CAPABILITIES = (
        "Proto beyin: kisa Turkce tamamlama, basit soru-cevap ve terim aciklamalari icin uygundur."
    )
    UPGRADE_HINT = (
        " Bu gorev icin daha guclu sonuc almak icin Qwen (Ollama) veya Claude kullanmanizi oneririm."
    )
    PPL_WARN_THRESHOLD = 120.0

    def __init__(self, memory: "AgentMemory | None" = None):
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.memory = memory
        self._load_model()

    def _load_model(self):
        try:
            import torch

            from inference.generate import resolve_tokenizer_path
            from model.gpt import GPT
            from tokenizer.tokenizer import BPETokenizer

            self.device = "mps" if torch.backends.mps.is_available() else "cpu"

            ckpt_env = os.environ.get("NEWBRAIN_PROTO_CHECKPOINT", "").strip()
            ckpt_path = Path(ckpt_env) if ckpt_env else PROJECT_ROOT / "checkpoints" / "best_model.pt"
            tok_path_str = resolve_tokenizer_path(str(ckpt_path), PROJECT_ROOT)
            tok_path = Path(tok_path_str)

            if tok_path.exists() and ckpt_path.exists():
                self.tokenizer = BPETokenizer()
                self.tokenizer.load(str(tok_path))

                ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
                config = ckpt["model_config"]
                self.model = GPT(config).to(self.device)
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.model.eval()
                print(f"Proto brain loaded: step={ckpt.get('global_step')}, loss={ckpt.get('val_loss', 0):.4f}")
        except Exception as e:
            print(f"Proto brain load failed: {e}")

    @staticmethod
    def _estimate_max_tokens(message: str) -> int:
        m = (message or "").strip()
        low = m.lower()
        if len(m) < 35:
            return 32
        if any(x in low for x in ("acikla", "açıkla", "neden", "nasil", "nasıl", "detay", "uzun")):
            return 88
        if len(m) > 500:
            return 95
        return 58

    async def chat(self, message: str, memory: "AgentMemory | None" = None) -> str:
        mem = memory or self.memory
        if self.model is None or self.tokenizer is None:
            return "Henuz egitilmis bir modelim yok. Once newBrain modelini egitmen gerekiyor."

        if mem:
            mem.record_message("user", message)

        msg_l = message.lower()
        if len(message) > 900 or any(
            k in msg_l
            for k in (
                "kubernetes", "mikroservis", "microservice", "postgresql",
                "production", "guvenlik denetimi", "pentest", "refactor",
            )
        ):
            hint = self.CAPABILITIES + self.UPGRADE_HINT
            if mem:
                mem.record_message("assistant", hint)
            return hint

        try:
            from inference.generate import generate_text, sequence_perplexity

            max_tok = self._estimate_max_tokens(message)
            result = await asyncio.to_thread(
                generate_text,
                self.model,
                self.tokenizer,
                message,
                max_tokens=max_tok,
                temperature=0.7,
                top_k=40,
                top_p=0.92,
                device=self.device,
            )
            try:
                ppl = await asyncio.to_thread(
                    sequence_perplexity, self.model, self.tokenizer, result, self.device
                )
                if ppl == ppl and ppl > self.PPL_WARN_THRESHOLD:
                    result += (
                        "\n\n(Uyari: yuksek perplexity (~"
                        f"{ppl:.1f}); cevap belirsiz veya tekrarli olabilir.)"
                    )
            except Exception:
                pass
            if mem:
                mem.record_message("assistant", result)
            return result
        except Exception as e:
            return f"Proto hata: {e}"


class ProtoBrainV4:
    """Local newBrain GPTV4 modeli ile calisan beyin (RoPE + SwiGLU + SDPA)."""

    CAPABILITIES = (
        "Proto V4 beyin: modern mimari (RoPE/SwiGLU/SDPA) ile Turkce tamamlama, "
        "soru-cevap ve metin uretimi icin uygundur."
    )
    UPGRADE_HINT = (
        " Daha karmasik gorevler icin Qwen (Ollama) veya Claude kullanmanizi oneririm."
    )
    PPL_WARN_THRESHOLD = 120.0

    def __init__(self, memory: "AgentMemory | None" = None):
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.memory = memory
        self._load_model()

    def _load_model(self):
        try:
            import torch

            from inference.generate import load_model_v4
            from tokenizer.tokenizer import BPETokenizer

            self.device = "mps" if torch.backends.mps.is_available() else "cpu"

            ckpt_env = os.environ.get("NEWBRAIN_PROTO_V4_CHECKPOINT", "").strip()
            if ckpt_env:
                ckpt_path = Path(ckpt_env)
            else:
                # EMA checkpoint tercih et, yoksa normal checkpoint
                ema_path = PROJECT_ROOT / "checkpoints" / "best_model_v4_ema.pt"
                std_path = PROJECT_ROOT / "checkpoints" / "best_model_v4.pt"
                ckpt_path = ema_path if ema_path.exists() else std_path

            tok_env = os.environ.get("NEWBRAIN_PROTO_V4_TOKENIZER", "").strip()
            tok_path = Path(tok_env) if tok_env else PROJECT_ROOT / "data" / "processed_v4" / "tokenizer.json"

            if not ckpt_path.exists():
                print(f"Proto V4 brain: checkpoint bulunamadi ({ckpt_path})")
                return
            if not tok_path.exists():
                print(f"Proto V4 brain: tokenizer bulunamadi ({tok_path})")
                return

            self.tokenizer = BPETokenizer()
            self.tokenizer.load(str(tok_path))

            self.model, _config = load_model_v4(str(ckpt_path), self.device)
            print(f"Proto V4 brain loaded on {self.device}")
        except Exception as e:
            print(f"Proto V4 brain load failed: {e}")
            self.model = None
            self.tokenizer = None

    @staticmethod
    def _estimate_max_tokens(message: str) -> int:
        m = (message or "").strip()
        low = m.lower()
        if len(m) < 35:
            return 40
        if any(x in low for x in ("acikla", "açıkla", "neden", "nasil", "nasıl", "detay", "uzun")):
            return 100
        if len(m) > 500:
            return 110
        return 64

    async def chat(self, message: str, memory: "AgentMemory | None" = None) -> str:
        mem = memory or self.memory
        if self.model is None or self.tokenizer is None:
            return (
                "Proto V4 modeli yuklenmedi. Checkpoint dosyasini kontrol edin: "
                "checkpoints/best_model_v4.pt veya best_model_v4_ema.pt"
            )

        if mem:
            mem.record_message("user", message)

        msg_l = message.lower()
        if len(message) > 900 or any(
            k in msg_l
            for k in (
                "kubernetes", "mikroservis", "microservice", "postgresql",
                "production", "guvenlik denetimi", "pentest", "refactor",
            )
        ):
            hint = self.CAPABILITIES + self.UPGRADE_HINT
            if mem:
                mem.record_message("assistant", hint)
            return hint

        try:
            from inference.generate import generate_text_v4, sequence_perplexity

            max_tok = self._estimate_max_tokens(message)
            result = await asyncio.to_thread(
                generate_text_v4,
                self.model,
                self.tokenizer,
                message,
                max_tokens=max_tok,
                temperature=0.7,
                top_k=40,
                top_p=0.92,
                device=self.device,
            )
            try:
                ppl = await asyncio.to_thread(
                    sequence_perplexity, self.model, self.tokenizer, result, self.device
                )
                if ppl == ppl and ppl > self.PPL_WARN_THRESHOLD:
                    result += (
                        "\n\n(Uyari: yuksek perplexity (~"
                        f"{ppl:.1f}); cevap belirsiz veya tekrarli olabilir.)"
                    )
            except Exception:
                pass
            if mem:
                mem.record_message("assistant", result)
            return result
        except Exception as e:
            return f"Proto V4 hata: {e}"


class OllamaBrain:
    """Ollama ile calisan guclu yerel beyin. Tool calling ve memory destekli."""

    DEFAULT_MODEL = "qwen2.5:7b-instruct"

    @staticmethod
    def _build_system_prompt() -> str:
        now = datetime.now()
        gun_map = {
            "Monday": "Pazartesi", "Tuesday": "Sali", "Wednesday": "Carsamba",
            "Thursday": "Persembe", "Friday": "Cuma", "Saturday": "Cumartesi", "Sunday": "Pazar"
        }
        ay_map = {
            1: "Ocak", 2: "Subat", 3: "Mart", 4: "Nisan", 5: "Mayis", 6: "Haziran",
            7: "Temmuz", 8: "Agustos", 9: "Eylul", 10: "Ekim", 11: "Kasim", 12: "Aralik"
        }
        gun = gun_map.get(now.strftime("%A"), now.strftime("%A"))
        ay = ay_map.get(now.month, str(now.month))
        tarih = f"{now.day} {ay} {now.year}, {gun}, saat {now.strftime('%H:%M')}"

        return (
            f"Sen guclu bir yerel AI asistansin. Turkce konusuyorsun.\n"
            f"Bugunun tarihi: {tarih}\n\n"
            f"Yeteneklerin:\n"
            f"- Turkce ve Ingilizce sorulara cevap verme\n"
            f"- Kod yazma, hata ayiklama, analiz\n"
            f"- Web'de arama yapma ve bilgi getirme\n"
            f"- Dosya okuma/yazma, matematik hesaplama\n"
            f"- Hava durumu sorgulama\n"
            f"- Python kodu calistirma\n\n"
            f"Kurallar:\n"
            f"- Once soruyu dogrudan yanitla\n"
            f"- Arac kullanman gerekiyorsa [TOOL:arac_adi:parametre] formatini kullan\n"
            f"- Cevaplarin kisa ve net olsun (2-6 cumle)\n"
            f"- Emin degilsen belirt, bilgi tabanindaki verilerle celiski varsa acikla\n"
            f"- Profesyonel, zeki ve pratik ol"
        )

    def __init__(self, model: str | None = None, rag_engine=None,
                 tools: ToolRegistry | None = None, memory: AgentMemory | None = None):
        self.model = model or self.DEFAULT_MODEL
        self.history: list[dict] = []
        self.rag = rag_engine
        self.tools = tools or ToolRegistry()
        self.memory = memory or AgentMemory()
        self._available_models: list[str] = []

    async def list_models(self) -> list[dict]:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{OLLAMA_BASE}/api/tags", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        self._available_models = [m["name"] for m in data.get("models", [])]
                        return data.get("models", [])
        except Exception:
            pass
        return []

    def set_model(self, model_name: str):
        self.model = model_name
        self.history = []

    async def chat(self, message: str, agent_extra: str = "", memory_override: "AgentMemory | None" = None) -> str:
        mem = memory_override or self.memory
        self.history.append({"role": "user", "content": message})
        mem.record_message("user", message)

        rag_context = ""
        if self.rag:
            try:
                rag_context = await asyncio.to_thread(self.rag.build_context, message, 3)
            except Exception:
                pass

        system = self._build_system_prompt()
        if agent_extra:
            system += f"\n\n{agent_extra}"

        memory_ctx = mem.get_context()
        if memory_ctx:
            system += f"\n\nHafiza:\n{memory_ctx}"

        system += f"\n\n{self.tools.get_tools_prompt()}"

        if rag_context:
            system += "\n\nBilgi tabanindan alinan ilgili belgeler:\n" + rag_context

        try:
            reply = await self._call_ollama(system)
            reply = await self._process_tool_calls(reply)
        except Exception as e:
            reply = f"Ollama baglanti hatasi: {e}. 'ollama serve' calistigindan emin ol."

        self.history.append({"role": "assistant", "content": reply})
        mem.record_message("assistant", reply)
        if len(self.history) > 40:
            self.history = self.history[-40:]
        await self._maybe_summarize_memory(mem)
        return reply

    async def _maybe_summarize_memory(self, mem: "AgentMemory | None" = None):
        """Her 10 mesajda (kullanici+asistan sayimi) Ollama ile kisa sohbet ozeti."""
        m = mem or self.memory
        if not m.summary_pending():
            return
        transcript = m.transcript_for_summary()
        if len(transcript.strip()) < 30:
            m.clear_summary_pending()
            return
        sys_prompt = (
            "Sen bir metin ozetcisisin. Asagidaki diyalog satirlarini 2-4 cumleyle Turkce ozetle. "
            "Sadece ozeti yaz; baslik veya madde isareti kullanma."
        )
        try:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": transcript},
                ],
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 256},
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{OLLAMA_BASE}/api/chat",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as resp:
                    if resp.status != 200:
                        return
                    data = await resp.json()
                    summary = (data.get("message", {}) or {}).get("content", "").strip()
                    if summary:
                        m.add_summary(summary)
                    m.clear_summary_pending()
        except Exception:
            pass

    async def generate_for_agent(self, message: str, agent_extra: str = "") -> str:
        """Tek tur cevap (ajan zinciri ara adimlari icin; ana sohbet gecmisini eklemez)."""
        system = self.SYSTEM_PROMPT
        if agent_extra:
            system += f"\n\n{agent_extra}"
        memory_ctx = self.memory.get_context()
        if memory_ctx:
            system += f"\n\nHafiza:\n{memory_ctx}"
        system += f"\n\n{self.tools.get_tools_prompt()}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": message},
            ],
            "stream": False,
            "options": {"temperature": 0.6, "num_predict": 1024},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{OLLAMA_BASE}/api/chat",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=120),
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise ConnectionError(f"Ollama HTTP {resp.status}: {text[:200]}")
                data = await resp.json()
                return data.get("message", {}).get("content", "Bos cevap.")

    async def _process_tool_calls(self, reply: str) -> str:
        """Cevaptaki [TOOL:name:params] kaliplarini bul ve calistir."""
        import re
        pattern = r'\[TOOL:(\w+):?(.*?)\]'
        matches = re.findall(pattern, reply)
        if not matches:
            return reply

        for tool_name, params in matches:
            result = await self.tools.call(tool_name, params.strip())
            placeholder = f"[TOOL:{tool_name}:{params}]" if params else f"[TOOL:{tool_name}:]"
            reply = reply.replace(placeholder, f"\n> {tool_name}: {result}\n")

        return reply

    async def _call_ollama(self, system: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + self.history[-20:],
            "stream": False,
            "options": {"temperature": 0.7, "num_predict": 512},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{OLLAMA_BASE}/api/chat",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=120),
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise ConnectionError(f"Ollama HTTP {resp.status}: {text[:200]}")
                data = await resp.json()
                return data.get("message", {}).get("content", "Bos cevap.")

    async def generate_code(self, prompt: str, language: str = "python") -> str:
        old_model = self.model
        self.model = "qwen3-coder:30b"
        code_prompt = f"{language} dilinde su kodu yaz:\n{prompt}\n\nSadece kod yaz, aciklama ekleme."
        result = await self.chat(code_prompt)
        self.model = old_model
        return result


class AgentRouter:
    """Akilli cok-ajanli sistem: LLM veya keyword ile mesaji uygun ajana yonlendirir.
    Uses the active OllamaBrain model for intent detection when available."""

    AGENT_TYPES = {
        "researcher": {
            "name": "Arastirmaci",
            "triggers": ["arastir", "bul", "kaynak", "makale", "bilgi", "nedir", "ne demek", "acikla", "ogren"],
            "system_extra": "Sen bir arastirma uzmanisin. Derinlemesine analiz yap, kaynaklari referans goster.",
        },
        "coder": {
            "name": "Kodcu",
            "triggers": ["kod", "fonksiyon", "class", "python", "javascript", "bug", "hata", "implement", "yaz", "debug"],
            "system_extra": "Sen bir yazilim muhendisisin. Temiz, aciklamali kod yaz. Best practice'lere uy.",
        },
        "analyst": {
            "name": "Analist",
            "triggers": ["analiz", "karsilastir", "performans", "optimize", "metrik", "veri", "istatistik", "olc"],
            "system_extra": "Sen bir veri analistisin. Sayisal dusun, karsilastirmalar yap, sonuc cikar.",
        },
        "creative": {
            "name": "Yaratici",
            "triggers": ["fikir", "onerme", "tasarla", "hayal", "konsept", "yenilik", "brain", "isim", "logo"],
            "system_extra": "Sen yaratici bir dusunursin. Siradisi fikirler uret, baska acilardan bak.",
        },
        "planner": {
            "name": "Planlayici",
            "triggers": ["planla", "strateji", "roadmap", "adim", "siralama", "oncelik", "gorev", "plan"],
            "system_extra": "Sen bir proje planlayicisisin. Net, olculebilir, adim adim planlar olustur.",
        },
    }

    INTENT_PROMPT = (
        "Kullanicinin mesajini analiz et ve en uygun agent'i sec. "
        "Sadece su seceneklerden birini dondur, baska hicbir sey yazma:\n"
        "researcher - bilgi arama, arastirma, aciklama\n"
        "coder - kod yazma, hata duzeltme, programlama\n"
        "analyst - veri analizi, performans, optimizasyon\n"
        "creative - yaratici fikirler, tasarim, beyin firtinasi\n"
        "planner - planlama, strateji, gorev yonetimi\n\n"
        "Mesaj: \"{message}\"\n\nAgent:"
    )

    def __init__(self):
        self._use_llm = True

    async def detect_agent_smart(self, message: str) -> str:
        """Once LLM-based intent detection dene, basarisizsa keyword fallback."""
        if self._use_llm:
            try:
                result = await self._llm_detect(message)
                if result in self.AGENT_TYPES:
                    return result
            except Exception:
                pass
        return self._keyword_detect(message)

    async def _llm_detect(self, message: str) -> str:
        prompt = self.INTENT_PROMPT.format(message=message[:200])
        payload = {
            "model": getattr(self, '_detect_model', None) or OllamaBrain.DEFAULT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 10},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{OLLAMA_BASE}/api/chat", json=payload,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    raw = data.get("message", {}).get("content", "").strip().lower()
                    for agent_id in self.AGENT_TYPES:
                        if agent_id in raw:
                            return agent_id
        return "researcher"

    def _keyword_detect(self, message: str) -> str:
        msg_lower = message.lower()
        scores = {}
        for agent_id, agent in self.AGENT_TYPES.items():
            score = sum(1 for t in agent["triggers"] if t in msg_lower)
            if score > 0:
                scores[agent_id] = score
        if not scores:
            return "researcher"
        return max(scores, key=scores.get)

    def detect_agent(self, message: str) -> str:
        """Senkron fallback: sadece keyword detection."""
        return self._keyword_detect(message)

    def get_system_extra(self, agent_id: str) -> str:
        agent = self.AGENT_TYPES.get(agent_id, {})
        return agent.get("system_extra", "")

    def get_agent_name(self, agent_id: str) -> str:
        agent = self.AGENT_TYPES.get(agent_id, {})
        return agent.get("name", "Genel")

    async def chain_pipeline(
        self,
        ollama_brain: OllamaBrain,
        message: str,
        pipeline: list[str] | None = None,
    ) -> tuple[list[dict], str]:
        """
        Arastirmaci -> Kodcu gibi cok adimli is akisi.
        Donus: (websocket'e gonderilebilir adim olaylari, son metin)
        """
        order = pipeline or ["researcher", "coder"]
        trace: list[dict] = []
        accumulated = ""
        for i, agent_id in enumerate(order):
            if agent_id not in self.AGENT_TYPES:
                continue
            name = self.get_agent_name(agent_id)
            trace.append({
                "type": "chain_step",
                "phase": "start",
                "agent": agent_id,
                "agent_name": name,
                "label": f"{name} calisiyor...",
            })
            extra = self.get_system_extra(agent_id)
            if i == 0:
                step_input = message
            else:
                step_input = (
                    f"Onceki uzmanin ciktisi:\n{accumulated}\n\n"
                    f"Kullanicinin asil istegi: {message}\n\n"
                    "Gorevine gore bu ciktiyi kullanarak devam et (ornegin koda dok veya netlestir)."
                )
            t0 = time.perf_counter()
            try:
                reply = await ollama_brain.generate_for_agent(step_input, extra)
                reply = await ollama_brain._process_tool_calls(reply)
            except Exception as e:
                reply = f"Zincir adimi hatasi ({name}): {e}"
            elapsed_ms = (time.perf_counter() - t0) * 1000
            accumulated = reply
            trace.append({
                "type": "chain_step",
                "phase": "done",
                "agent": agent_id,
                "agent_name": name,
                "preview": reply[:200],
                "duration_ms": round(elapsed_ms, 1),
            })
        return trace, accumulated


def get_model_stats() -> dict:
    """newBrain model istatistiklerini dondur."""
    import torch

    stats = {"loaded": False, "step": 0, "val_loss": 0, "params": 0, "vocab_size": 0, "device": "cpu"}
    ckpt_path = PROJECT_ROOT / "checkpoints" / "best_model.pt"
    if not ckpt_path.exists():
        return stats

    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        config = ckpt.get("model_config")
        stats.update({
            "loaded": True,
            "step": ckpt.get("global_step", 0),
            "val_loss": round(ckpt.get("val_loss", 0), 4),
            "params": config.num_parameters if config else 0,
            "vocab_size": config.vocab_size if config else 0,
            "device": "mps" if torch.backends.mps.is_available() else "cpu",
        })
    except Exception:
        pass
    return stats
