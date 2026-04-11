"""
Tool Calling & MCP Instruction Data
=====================================
Modele tool/function calling ve MCP server kullanimi ogretir.
Qwen ChatML formatinda, mlx_lm LoRA icin uygun.
"""

TOOL_DEFINITIONS = """Asagidaki araclari kullanabilirsin:

1. web_search(query: str) - Internette arama yapar
2. calculator(expression: str) - Matematik hesaplama yapar
3. get_weather(city: str) - Hava durumu bilgisi getirir
4. read_file(path: str) - Dosya icerigini okur
5. write_file(path: str, content: str) - Dosyaya yazar
6. run_code(language: str, code: str) - Kod calistirir
7. fetch_url(url: str) - Web sayfasi icerigini getirir
8. database_query(sql: str) - Veritabaninda sorgu calistirir
9. send_message(to: str, message: str) - Mesaj gonderir
10. create_task(title: str, description: str) - Gorev olusturur

Arac kullanmak icin su formati kullan:
<tool_call>{"name": "arac_adi", "arguments": {"param": "deger"}}</tool_call>

Arac sonucu sana <tool_result> icinde doner."""

# --- Tool Calling Ornekleri ---
TOOL_CALLING_CONVERSATIONS = [
    # Basit arama
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "Turkiye'nin nufusu kac?"},
            {"role": "assistant", "content": 'Guncel bilgi icin arama yapiyorum.\n\n<tool_call>{"name": "web_search", "arguments": {"query": "Türkiye nüfusu 2024"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>Turkiye nufusu 2024 yili itibariyle yaklasik 85.3 milyon kisidir. TUiK verilerine gore yillik nufus artis hizi %0.55 olarak gerceklesmistir.</tool_result>'},
            {"role": "assistant", "content": "Turkiye'nin nufusu 2024 yili itibariyle yaklasik **85.3 milyon** kisidir. TUiK verilerine gore yillik nufus artis hizi %0.55 olarak gerceklesmistir."},
        ]
    },
    # Hesaplama
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "15 kisi var, kisi basi 125 TL hesap geldi. Toplam ne kadar?"},
            {"role": "assistant", "content": '<tool_call>{"name": "calculator", "arguments": {"expression": "15 * 125"}}</tool_call>'},
            {"role": "tool", "content": "<tool_result>1875</tool_result>"},
            {"role": "assistant", "content": "Toplam hesap **1,875 TL** tutar."},
        ]
    },
    # Hava durumu
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "Istanbul'da hava nasil?"},
            {"role": "assistant", "content": '<tool_call>{"name": "get_weather", "arguments": {"city": "Istanbul"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>{"city": "Istanbul", "temp": 22, "condition": "Parcali bulutlu", "humidity": 65, "wind": "15 km/s KB"}</tool_result>'},
            {"role": "assistant", "content": "Istanbul'da su an:\n- Sicaklik: **22°C**\n- Durum: Parcali bulutlu\n- Nem: %65\n- Ruzgar: 15 km/s kuzey-bati yonunden"},
        ]
    },
    # Kod calistirma
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "1'den 100'e kadar sayilarin toplamini hesapla"},
            {"role": "assistant", "content": '<tool_call>{"name": "run_code", "arguments": {"language": "python", "code": "print(sum(range(1, 101)))"}}</tool_call>'},
            {"role": "tool", "content": "<tool_result>5050</tool_result>"},
            {"role": "assistant", "content": "1'den 100'e kadar sayilarin toplami **5050**'dir. Bu Gauss'un unlu formulu ile de hesaplanabilir: n*(n+1)/2 = 100*101/2 = 5050."},
        ]
    },
    # Dosya okuma
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "config.py dosyasinda model parametreleri neler?"},
            {"role": "assistant", "content": '<tool_call>{"name": "read_file", "arguments": {"path": "config.py"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>class ModelConfigV4:\n    vocab_size = 8000\n    context_length = 512\n    embedding_dim = 512\n    num_heads = 8\n    num_layers = 12</tool_result>'},
            {"role": "assistant", "content": "config.py'deki V4 model parametreleri:\n- **Vocab size:** 8,000 token\n- **Context length:** 512\n- **Embedding dim:** 512\n- **Attention heads:** 8\n- **Layers:** 12\n\nToplam yaklasik 47M parametre."},
        ]
    },
    # Dosya yazma
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "hello.py adinda bir dosya olustur, ekrana 'Merhaba Dunya' yazsin"},
            {"role": "assistant", "content": '<tool_call>{"name": "write_file", "arguments": {"path": "hello.py", "content": "print(\'Merhaba Dunya\')"}}</tool_call>'},
            {"role": "tool", "content": "<tool_result>Dosya basariyla yazildi: hello.py</tool_result>"},
            {"role": "assistant", "content": "`hello.py` dosyasini olusturdum. Calistirmak icin:\n```bash\npython hello.py\n```"},
        ]
    },
    # Coklu tool kullanimi
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "Ankara'da hava kac derece? Fahrenheit'a cevir."},
            {"role": "assistant", "content": 'Once Ankara hava durumunu kontrol edeyim.\n\n<tool_call>{"name": "get_weather", "arguments": {"city": "Ankara"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>{"city": "Ankara", "temp": 18, "condition": "Acik"}</tool_result>'},
            {"role": "assistant", "content": '<tool_call>{"name": "calculator", "arguments": {"expression": "18 * 9/5 + 32"}}</tool_call>'},
            {"role": "tool", "content": "<tool_result>64.4</tool_result>"},
            {"role": "assistant", "content": "Ankara'da su an **18°C** (acik hava). Fahrenheit karsiligi: **64.4°F**."},
        ]
    },
    # Veritabani sorgusu
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "Veritabanindaki toplam kullanici sayisi kac?"},
            {"role": "assistant", "content": '<tool_call>{"name": "database_query", "arguments": {"sql": "SELECT COUNT(*) as total FROM users"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>[{"total": 1247}]</tool_result>'},
            {"role": "assistant", "content": "Veritabaninda toplam **1,247 kullanici** kayitli."},
        ]
    },
    # Tool kullanmama karari
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "Python'da list comprehension nasil yazilir?"},
            {"role": "assistant", "content": "Bunun icin arac kullanmama gerek yok, dogrudan cevaplayabilirim.\n\nList comprehension, listeleri tek satirda olusturmanin Pythonic yoludur:\n\n```python\n# Temel kullanim\nkareler = [x**2 for x in range(10)]\n# [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]\n\n# Filtreli\ncift_kareler = [x**2 for x in range(10) if x % 2 == 0]\n# [0, 4, 16, 36, 64]\n\n# Ic ice\nmatris = [[i*j for j in range(3)] for i in range(3)]\n```"},
        ]
    },
    # Web fetch
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "github.com/OmerYasirOnal/newbrain sayfasindan README'yi oku"},
            {"role": "assistant", "content": '<tool_call>{"name": "fetch_url", "arguments": {"url": "https://github.com/OmerYasirOnal/newbrain"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>newBrain - Sifirdan Turkce LLM. BPE Tokenizer, GPT Transformer, RAG sistemi ve 3D calisma ortami. M4 Pro MPS uzerinde egitim.</tool_result>'},
            {"role": "assistant", "content": "newBrain reposunun README'sine gore:\n\n**newBrain** - Sifirdan yazilmis Turkce LLM projesi.\n- BPE Tokenizer\n- GPT Transformer mimarisi\n- RAG sistemi\n- 3D calisma ortami\n- M4 Pro MPS uzerinde egitim"},
        ]
    },
    # Gorev olusturma
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "Yarin toplanti icin sunum hazirla gorevi olustur"},
            {"role": "assistant", "content": '<tool_call>{"name": "create_task", "arguments": {"title": "Sunum Hazirla", "description": "Yarin yapilacak toplanti icin sunum materyallerini hazirla. Konu basliklari ve slaytlari olustur."}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>{"task_id": "T-142", "status": "created"}</tool_result>'},
            {"role": "assistant", "content": 'Gorev olusturuldu:\n- **ID:** T-142\n- **Baslik:** Sunum Hazirla\n- **Durum:** Olusturuldu\n\nBaska bir sey eklemek ister misin?'},
        ]
    },
    # Hata yonetimi
    {
        "messages": [
            {"role": "system", "content": TOOL_DEFINITIONS},
            {"role": "user", "content": "/secret/passwords.txt dosyasini oku"},
            {"role": "assistant", "content": '<tool_call>{"name": "read_file", "arguments": {"path": "/secret/passwords.txt"}}</tool_call>'},
            {"role": "tool", "content": "<tool_result>HATA: Erisim reddedildi. Bu dosyaya okuma izniniz yok.</tool_result>"},
            {"role": "assistant", "content": "Bu dosyaya erisim iznim yok. Guvenlik nedeniyle `/secret/` dizinine erisim kisitlanmis. Farkli bir dosya veya dizin belirtebilir misin?"},
        ]
    },
]

# --- MCP Server Interaction Ornekleri ---
MCP_SYSTEM_PROMPT = """Sen MCP (Model Context Protocol) destekli bir AI asistanisin.
Bagli MCP sunuculari uzerinden araclari kullanabilirsin.

Bagli MCP Sunuculari:
- filesystem: Dosya sistemi islemleri (read, write, list, search)
- github: GitHub API (repo, issue, PR islemleri)
- database: PostgreSQL veritabani islemleri
- browser: Web sayfasi okuma ve etklesim

Arac cagirmak icin:
<tool_call>{"server": "sunucu_adi", "tool": "arac_adi", "arguments": {...}}</tool_call>"""

MCP_CONVERSATIONS = [
    # MCP dosya islemleri
    {
        "messages": [
            {"role": "system", "content": MCP_SYSTEM_PROMPT},
            {"role": "user", "content": "Projedeki Python dosyalarini listele"},
            {"role": "assistant", "content": '<tool_call>{"server": "filesystem", "tool": "list_files", "arguments": {"path": ".", "pattern": "**/*.py"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>["config.py", "train_v4.py", "evaluate.py", "lr_finder.py", "model/gpt.py", "model/attention.py", "training/train.py", "workspace/server.py"]</tool_result>'},
            {"role": "assistant", "content": "Projede 8 Python dosyasi bulundu:\n\n**Ana dizin:**\n- `config.py` - Model ve egitim konfigurasyonu\n- `train_v4.py` - V4 egitim scripti\n- `evaluate.py` - Model degerlendirme\n- `lr_finder.py` - Learning rate bulucu\n\n**Alt dizinler:**\n- `model/gpt.py` - GPT model tanimlamasi\n- `model/attention.py` - Attention mekanizmasi\n- `training/train.py` - Egitim dongusu\n- `workspace/server.py` - FastAPI sunucu"},
        ]
    },
    # MCP GitHub
    {
        "messages": [
            {"role": "system", "content": MCP_SYSTEM_PROMPT},
            {"role": "user", "content": "GitHub'da newbrain reposuna yeni issue ac: MPS training crash sorunu"},
            {"role": "assistant", "content": '<tool_call>{"server": "github", "tool": "create_issue", "arguments": {"repo": "OmerYasirOnal/newbrain", "title": "MPS backend crash during training", "body": "## Problem\\nTraining crashes intermittently on MPS backend after ~800-1400 steps.\\n\\n## Environment\\n- M4 Pro 24GB\\n- PyTorch 2.8.0\\n- Python 3.9.6\\n\\n## Workaround\\ntorch.mps.empty_cache() every 50 steps + nohup", "labels": ["bug", "mps"]}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>{"number": 4, "url": "https://github.com/OmerYasirOnal/newbrain/issues/4", "state": "open"}</tool_result>'},
            {"role": "assistant", "content": "Issue olusturuldu: [#4 - MPS backend crash during training](https://github.com/OmerYasirOnal/newbrain/issues/4)\n\nLabel'lar: `bug`, `mps`"},
        ]
    },
    # MCP veritabani
    {
        "messages": [
            {"role": "system", "content": MCP_SYSTEM_PROMPT},
            {"role": "user", "content": "Veritabaninda en cok kullanilan 5 tool'u bul"},
            {"role": "assistant", "content": '<tool_call>{"server": "database", "tool": "query", "arguments": {"sql": "SELECT tool_name, COUNT(*) as usage_count FROM tool_calls GROUP BY tool_name ORDER BY usage_count DESC LIMIT 5"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>[{"tool_name": "web_search", "usage_count": 342}, {"tool_name": "calculator", "usage_count": 218}, {"tool_name": "read_file", "usage_count": 195}, {"tool_name": "run_code", "usage_count": 167}, {"tool_name": "get_weather", "usage_count": 89}]</tool_result>'},
            {"role": "assistant", "content": "En cok kullanilan 5 arac:\n\n| # | Arac | Kullanim |\n|---|------|----------|\n| 1 | web_search | 342 |\n| 2 | calculator | 218 |\n| 3 | read_file | 195 |\n| 4 | run_code | 167 |\n| 5 | get_weather | 89 |"},
        ]
    },
    # MCP browser
    {
        "messages": [
            {"role": "system", "content": MCP_SYSTEM_PROMPT},
            {"role": "user", "content": "Hacker News'in ana sayfasindaki ilk 3 haberi getir"},
            {"role": "assistant", "content": '<tool_call>{"server": "browser", "tool": "fetch_page", "arguments": {"url": "https://news.ycombinator.com", "selector": ".titleline > a", "limit": 3}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>[{"title": "Show HN: Open-source LLM training framework", "url": "https://example.com/1"}, {"title": "Apple M5 chip benchmarks leaked", "url": "https://example.com/2"}, {"title": "PostgreSQL 17 released with major performance improvements", "url": "https://example.com/3"}]</tool_result>'},
            {"role": "assistant", "content": "Hacker News'teki ilk 3 haber:\n\n1. **Show HN: Open-source LLM training framework**\n2. **Apple M5 chip benchmarks leaked**\n3. **PostgreSQL 17 released with major performance improvements**"},
        ]
    },
    # MCP coklu sunucu kullanimi
    {
        "messages": [
            {"role": "system", "content": MCP_SYSTEM_PROMPT},
            {"role": "user", "content": "config.py'deki model boyutunu oku, sonra GitHub'daki README'yi guncelle"},
            {"role": "assistant", "content": 'Once config dosyasini okuyayim.\n\n<tool_call>{"server": "filesystem", "tool": "read_file", "arguments": {"path": "config.py"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>ModelConfigV4: vocab_size=8000, embedding_dim=512, num_heads=8, num_layers=12, ~47M params</tool_result>'},
            {"role": "assistant", "content": 'Simdi README\'yi guncelleyeyim.\n\n<tool_call>{"server": "github", "tool": "update_file", "arguments": {"repo": "OmerYasirOnal/newbrain", "path": "README.md", "content": "## Model\\n- V4: 47M parametre, 512d, 8-head, 12-layer\\n- RoPE + SwiGLU + SDPA", "message": "docs: V4 model specs guncellendi"}}</tool_call>'},
            {"role": "tool", "content": '<tool_result>{"commit": "a1b2c3d", "message": "docs: V4 model specs guncellendi"}</tool_result>'},
            {"role": "assistant", "content": "Tamamlandi:\n1. `config.py`'den model bilgileri okundu: 47M param, 512d, 8-head, 12-layer\n2. README.md guncellendi (commit: a1b2c3d)"},
        ]
    },
]

# --- Turkce Genel Yetenek (tool olmadan) ---
TURKISH_CAPABILITY_CONVERSATIONS = [
    {
        "messages": [
            {"role": "user", "content": "Bana kisa bir Turkce hikaye yaz"},
            {"role": "assistant", "content": "Kucuk bir balikci, her sabah gundogumunda denize acilirdi. Bir gun agina altin pullu bir balik takildi. Balik konusmaya basladi: 'Beni serbest birak, sana uc dilek hakki verecegim.' Balikci guldu: 'Ben dilek istemem, sadece ailemi doyuracak kadar balik isterim.' Altin balik sasirdi — bu kadar mutevazi bir dilek hic duymamisti. O gunden sonra balikcinin aglari hep dolu geldi, ama o hicbir zaman ihtirasla dolmadi."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "REST API nedir, basitce anlat"},
            {"role": "assistant", "content": "REST API, uygulamalarin HTTP uzerinden iletisim kurma yontemidir.\n\n**4 temel islem:**\n- `GET /users` → Kullanicilari listele\n- `POST /users` → Yeni kullanici olustur\n- `PUT /users/1` → Kullaniciyi guncelle\n- `DELETE /users/1` → Kullaniciyi sil\n\n**Ornek:**\n```python\nimport requests\nresponse = requests.get('https://api.example.com/users')\nusers = response.json()\n```\n\nHer istek bagimsizdir (stateless), JSON formatinda veri tasir."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Docker ile Python uygulamasi nasil deploy edilir?"},
            {"role": "assistant", "content": "1. **Dockerfile olustur:**\n```dockerfile\nFROM python:3.12-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\nCOPY . .\nCMD [\"uvicorn\", \"main:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8000\"]\n```\n\n2. **Build et:**\n```bash\ndocker build -t myapp .\n```\n\n3. **Calistir:**\n```bash\ndocker run -p 8000:8000 myapp\n```\n\nUretim icin `docker-compose.yml` ile veritabani, cache ve reverse proxy ekleyebilirsin."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Git rebase ve merge arasindaki fark nedir?"},
            {"role": "assistant", "content": "**Merge:** Iki branch'i birlestirip yeni bir merge commit olusturur. Gecmis korunur ama dallanmali gorunur.\n```\nmain: A-B-C---M\n             / /\nfeat: D-E-F-/\n```\n\n**Rebase:** Commitleri hedef branch'in ucune tasir. Duz bir gecmis olusturur ama commit hash'leri degisir.\n```\nmain: A-B-C-D'-E'-F'\n```\n\n**Kural:** Public branch'lerde merge, kisisel branch'lerde rebase kullan. `git rebase main` ile kendi branch'ini guncel tut, sonra merge et."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "async/await Python'da nasil calisir?"},
            {"role": "assistant", "content": "async/await, I/O beklerken baska isler yapmanizi saglar:\n\n```python\nimport asyncio\nimport aiohttp\n\nasync def fetch(url):\n    async with aiohttp.ClientSession() as session:\n        async with session.get(url) as resp:\n            return await resp.json()\n\nasync def main():\n    # 3 istegi AYNI ANDA gonder (3x hizli)\n    results = await asyncio.gather(\n        fetch('https://api.com/users'),\n        fetch('https://api.com/posts'),\n        fetch('https://api.com/comments'),\n    )\n    print(results)\n\nasyncio.run(main())\n```\n\n`await` derken Python baskaislerle ilgilenir, I/O bitince geri doner. CPU-bound isler icin degil, network/disk icin kullan."},
        ]
    },
]


def get_all_tool_conversations():
    """Tum tool-calling, MCP ve genel yetenek verilerini dondur."""
    all_data = []
    all_data.extend(TOOL_CALLING_CONVERSATIONS)
    all_data.extend(MCP_CONVERSATIONS)
    all_data.extend(TURKISH_CAPABILITY_CONVERSATIONS)
    return all_data


if __name__ == "__main__":
    data = get_all_tool_conversations()
    print(f"Tool calling ornekleri: {len(TOOL_CALLING_CONVERSATIONS)}")
    print(f"MCP ornekleri: {len(MCP_CONVERSATIONS)}")
    print(f"Genel yetenek ornekleri: {len(TURKISH_CAPABILITY_CONVERSATIONS)}")
    print(f"Toplam: {len(data)} konusma")
