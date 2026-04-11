"""
Fine-Tuning Veri Hazirlama
===========================
Proje dokumanlari, ornek konusmalar, HuggingFace Turkce instruct verisi
ve domain bilgisini JSONL formatina cevirir.
"""
import argparse
import json
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("NEWBRAIN_FINETUNE_DATA", str(Path(__file__).parent / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)


SEED_CONVERSATIONS = [
    {
        "messages": [
            {"role": "user", "content": "newBrain projesi nedir?"},
            {"role": "assistant", "content": "newBrain, sifirdan yazilmis bir Turkce LLM projesidir. BPE tokenizer, GPT Transformer mimarisi ve M4 Pro MPS GPU uzerinde egitim iceren kapsamli bir AI arastirma platformudur."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "BPE tokenizer nasil calisir?"},
            {"role": "assistant", "content": "Byte Pair Encoding (BPE), en sik gorulen karakter ciftlerini iteratif olarak birlestirerek alt-kelime (subword) birimlerini olusturur. Turkce gibi aglutine diller icin etkilidir cunku ekleri ve kokleri ayri tokenlar olarak ogrenebilir."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "RAG sistemi ne ise yarar?"},
            {"role": "assistant", "content": "Retrieval Augmented Generation (RAG), LLM'in bilgi tabanindan ilgili dokumanlari bulup cevaplarini zenginlestirmesini saglar. ChromaDB vektor veritabani ve Sentence Transformers embedding modeli kullaniyoruz."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Transformer mimarisi nasil calisir?"},
            {"role": "assistant", "content": "Transformer, self-attention mekanizmasi ile her tokenin diger tum tokenlara bakmasini saglar. Multi-head attention paralel dikkat katmanlari, FFN ise dogrusal olmayan donusumler saglar. Decoder-only GPT mimarisinde causal masking ile sadece onceki tokenlar gorulur."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "M4 Pro uzerinde model egitmek icin ne yapmaliyim?"},
            {"role": "assistant", "content": "Metal Performance Shaders (MPS) backend'i kullan. PyTorch'ta device='mps' ayarla. pin_memory=False kullan, batch_size'i bellek durumuna gore ayarla. 24GB RAM ile 50M parametreye kadar modeller rahatca egitilir."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "AKIS platformu nedir?"},
            {"role": "assistant", "content": "AKIS (Akilli Kisiye-ozel Insan-makine Simbiyozu), cok-ajanli bir AI platformudur. Her ajan farkli uzmanliklara sahiptir: Arastirmaci, Kodcu, Analist, Yaratici. Knowledge graph, task yonetimi ve 3D calisma ortami ile butunlesiktir."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Python'da bir fonksiyon yaz: iki sayi topla"},
            {"role": "assistant", "content": "```python\ndef topla(a: int, b: int) -> int:\n    return a + b\n```\nBu fonksiyon iki sayi alir ve toplamlarini dondurur. Type hint'ler ile parametre ve donus tiplerini belirttik."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Ollama ile yerel model nasil calistirilir?"},
            {"role": "assistant", "content": "Ollama kurulduktan sonra 'ollama serve' ile sunucu baslatilir. 'ollama pull qwen2.5:7b-instruct' ile model indirilir. REST API (localhost:11434) uzerinden /api/chat endpoint'i ile sohbet edilir. M4 Pro 24GB ile 7B-14B modeller rahatca calisir."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Cosine annealing learning rate schedule nedir?"},
            {"role": "assistant", "content": "Cosine annealing, ogrenme oranini warmup fazindan sonra kosinus egrisi ile dusuren bir schedule'dir. Baslangicta yuksek lr ile hizli ogrenme, sonra dusuk lr ile ince ayar saglar. Formul: lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Weight tying nedir ve neden kullanilir?"},
            {"role": "assistant", "content": "Weight tying, token embedding matrisi ile LM head (cikis katmani) agirliklarini paylastirmaktir. Parametre sayisini azaltir ve her iki katmanin ayni semantik uzayda calismasini saglar. GPT-2 ve sonrasi modern LLM'lerde standart bir tekniktir."},
        ]
    },
]

def load_hf_turkish_alpaca(max_samples: int = 5000) -> list[dict]:
    """
    HuggingFace'den Turkce Alpaca formatinda ornekler yukler.
    Varsayilan: TFLai/Turkish-Alpaca (instruction, input, output).
    Ag cevrimi yoksa veya hata olursa bos liste doner.
    """
    if max_samples <= 0:
        return []
    if os.environ.get("NEWBRAIN_SKIP_HF_DATA", "").lower() in ("1", "true", "yes"):
        print("NEWBRAIN_SKIP_HF_DATA=1: HuggingFace veri cekme atlandi.")
        return []
    try:
        from datasets import load_dataset
    except ImportError:
        print("datasets kutuphanesi yok; HF verisi atlaniyor. pip install datasets")
        return []

    out: list[dict] = []
    specs = [
        ("TFLai/Turkish-Alpaca", "train"),
        ("cenfis/alpaca-turkish-combined", "train"),
    ]

    for name, split in specs:
        if len(out) >= max_samples:
            break
        try:
            ds = load_dataset(name, split=split, trust_remote_code=True)
        except Exception as e:
            print(f"HF {name} yuklenemedi: {e}")
            continue

        need = max_samples - len(out)
        for i, row in enumerate(ds):
            if i >= need:
                break
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out_text = (row.get("output") or "").strip()
            if not instr or not out_text:
                continue
            user = instr if not inp else f"{instr}\n\n{inp}"
            out.append({
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": out_text},
                ]
            })

        if out:
            print(f"HuggingFace'den {len(out)} ornek alindi ({name}).")
            break

    return out


TURKISH_QA = [
    ("Istanbul nerededir?", "Istanbul, Turkiye'nin en buyuk sehridir. Avrupa ve Asya kitalari arasinda, Bogazici'nin iki yakasinda yer alir. Marmara Bolgesi'nde bulunur."),
    ("Yapay zeka nedir?", "Yapay zeka (AI), makinelerin insan benzeri zeka davranislari sergilemesini saglayan bilgisayar bilimi dalıdır. Makine ogrenmesi, derin ogrenme ve dogal dil isleme temel alt alanlardir."),
    ("Python nedir?", "Python, Guido van Rossum tarafindan gelistirilen yuksek seviyeli bir programlama dilidir. Okunabilirligi, genis kutuphane ekosistemi ve cok yonlulugu ile popülerdir. AI, web ve veri bilimi alanlarinda yaygin kullanilir."),
    ("Gradient descent nasil calisir?", "Gradient descent, kayip fonksiyonunu minimize etmek icin parametreleri gradyan yonunde guncelleyen bir optimizasyon algoritmasidir. Her adimda: w = w - lr * dL/dw. Learning rate (lr) adim buyuklugunu belirler."),
    ("Attention mekanizmasi nedir?", "Attention, bir dizideki her elemanin diger elemanlara ne kadar 'dikkat etmesi' gerektigini hesaplar. Q (query), K (key), V (value) matrisleri kullanilir: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V."),
    ("LoRA nedir?", "Low-Rank Adaptation (LoRA), buyuk dil modellerini verimli fine-tune etme tekngidir. Orijinal agirlik matrisine kucuk rank-r matris ciftleri (A ve B) eklenir. Boylece tum modeli egitmek yerine sadece bu kucuk adaptorler egitilir, %99+ parametre tasarrufu saglanir."),
    ("ChromaDB ne ise yarar?", "ChromaDB, vektor veritabanıdır. Metin parcalarini embedding vektorleri olarak saklar ve kosinüs benzerlik ile semantic arama yapar. RAG sistemlerinde bilgi getirme icin kullanilir."),
    ("Multi-agent sistem nedir?", "Multi-agent sistem, birden fazla uzmanlasmis AI ajanın birlikte calismasi. Her agent farkli gorevlerde uzmandir (arastirma, kodlama, analiz, yaraticilik). AgentRouter mesaji en uygun ajana yonlendirir."),
    ("Tokenizer egitimi nasil yapilir?", "BPE tokenizer egitimi: 1) Metni UTF-8 byte'larina cevir (256 temel token). 2) En sik yan yana gelen byte ciftlerini say. 3) En sik cifti yeni token olarak birlestir (merge). 4) Istenen vocab boyutuna ulasana kadar tekrarla."),
    ("MPS nedir?", "Metal Performance Shaders (MPS), Apple Silicon GPU'larinda makine ogrenmesi hesaplamalari icin kullanilan framework. PyTorch'ta device='mps' ile Apple M-serisi ciplerin GPU gucunden yararlanilir. CPU'dan 3-5x hiz artisi saglar."),
    ("Fine-tuning ile pre-training farki nedir?", "Pre-training: sifirdan buyuk veri ile genel dil ogrenme. Fine-tuning: onceden egitilmis modeli ozel bir goreve uyarlama. Fine-tuning cok daha az veri ve sure gerektirir, orijinal bilgiyi koruyarak yeni yetenek kazandirir."),
    ("FastAPI nedir?", "FastAPI, Python ile yuksek performansli web API'ler olusturmak icin kullanilan modern bir framework. Otomatik OpenAPI dokumantasyonu, async/await destegi ve tip guvenligi saglar. Uvicorn ASGI sunucusu ile calisir."),
    ("Embeddings ne ise yarar?", "Embeddings, kelime veya cumleleri sabit boyutlu sayisal vektorlere cevirir. Benzer anlamli metinler yakın vektorlere sahip olur. Bu sayede bilgisayar 'anlam' uzerinden arama ve karsilastirma yapabilir."),
    ("Overfitting nedir?", "Overfitting, modelin egitim verisini ezberleyip yeni verilere genelleyememesidir. Belirtisi: train loss duser ama val loss artar. Onleme: weight decay, dropout, erken durdurma, daha fazla veri."),
    ("Residual connection ne yapar?", "Residual connection (x + f(x)), derin aglarda gradyan kaybolmasi problemini cozer. Gradyanin dogrudan akmasini saglar. 100+ katmanli modeller ancak residual baglanti sayesinde egitilebilir."),
]


def generate_training_data(hf_max_samples: int = 5000):
    """Egitim verisi olustur."""
    all_data = list(SEED_CONVERSATIONS)

    # Tool calling & MCP instruction data
    try:
        from finetune.tool_calling_data import get_all_tool_conversations
        tool_data = get_all_tool_conversations()
        all_data.extend(tool_data)
        print(f"Tool calling verisi eklendi: {len(tool_data)} ornek")
    except ImportError:
        try:
            from tool_calling_data import get_all_tool_conversations
            tool_data = get_all_tool_conversations()
            all_data.extend(tool_data)
            print(f"Tool calling verisi eklendi: {len(tool_data)} ornek")
        except ImportError:
            print("tool_calling_data.py bulunamadi, tool calling verisi atlanıyor.")

    hf_rows = load_hf_turkish_alpaca(max_samples=hf_max_samples)
    all_data.extend(hf_rows)

    for q, a in TURKISH_QA:
        all_data.append({
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
        })

    project_root = Path(__file__).parent.parent
    for py_file in list(project_root.glob("**/*.py"))[:20]:
        try:
            code = py_file.read_text()[:500]
            if len(code) < 50:
                continue
            rel_path = py_file.relative_to(project_root)
            all_data.append({
                "messages": [
                    {"role": "user", "content": f"{rel_path} dosyasi ne yapiyor?"},
                    {"role": "assistant", "content": f"Bu dosya newBrain projesinin bir parcasidir. Iceriginden bir kesit:\n```python\n{code}\n```"},
                ]
            })
        except Exception:
            continue

    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "valid.jsonl"
    test_path = DATA_DIR / "test.jsonl"

    split = int(len(all_data) * 0.8)
    train_data = all_data[:split]
    val_data = all_data[split:]

    for path, data in [(train_path, train_data), (val_path, val_data), (test_path, val_data[:3])]:
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Fine-tuning verisi hazir:")
    print(f"  Train: {len(train_data)} ornek -> {train_path}")
    print(f"  Valid: {len(val_data)} ornek -> {val_path}")
    print(f"  Test:  {min(3, len(val_data))} ornek -> {test_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fine-tune JSONL verisi uret")
    ap.add_argument(
        "--hf-max",
        type=int,
        default=5000,
        help="HuggingFace Turkce instruct'ten en fazla kac ornek (0=HF atla)",
    )
    args = ap.parse_args()
    generate_training_data(hf_max_samples=args.hf_max)
