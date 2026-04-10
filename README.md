# newBrain

Sıfırdan Türkçe dil modeli (BPE tokenizer + GPT Transformer), PyTorch eğitimi, MLX LoRA fine-tuning ve **3D web çalışma alanı** (FastAPI, RAG, çoklu ajan) içeren araştırma projesi.

## Mimari

```mermaid
flowchart TB
  subgraph train [Eğitim]
    Tok[tokenizer/BPE]
    Data[dataprep]
    Model[model/GPT]
    Train[training + train_v2]
  end
  subgraph ft [Fine-tune]
    Prep[finetune/prepare_data]
    MLX[mlx_lm LoRA]
  end
  subgraph ws [Workspace]
    API[server.py FastAPI]
    RAG[rag_engine ChromaDB]
    Brains[ai_brain Claude Ollama Proto]
    UI[static Three.js + chat]
  end
  Tok --> Data --> Train --> Model
  Prep --> MLX
  Model --> Brains
  RAG --> Brains
  API --> Brains
  API --> RAG
  API --> UI
```

## Modüller

| Modül | Açıklama |
|--------|-----------|
| **tokenizer/** | Saf Python BPE tokenizer; `train`, `encode`, `decode`, JSON kayıt. |
| **model/** | Causal GPT: attention, transformer blokları, `generate`. |
| **dataprep/** | Türkçe Wikipedia indirme, token dizileri, DataLoader. |
| **training/** + **run.py** / **train_v2.py** | AdamW, warmup+cosine LR, checkpoint (`checkpoints/*.pt`). |
| **inference/** | Checkpoint yükleme, metin üretimi. |
| **finetune/** | JSONL veri hazırlama; MLX LoRA (`run_finetune.py`). |
| **workspace/** | Üretim uygulaması: REST + WebSocket sohbet, RAG, görevler, mind map, görsel üretim. |
| **ui.py** | Gradio kontrol paneli (isteğe bağlı). |

## Gereksinimler

- Python 3.11+
- Apple Silicon önerilir (MPS) veya CUDA
- Yerel sohbet için [Ollama](https://ollama.com) (`ollama serve`)
- İsteğe bağlı: `ANTHROPIC_API_KEY` (Claude)

## Kurulum

```bash
cd newBrain
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Ortam değişkenleri için [.env.example](.env.example) dosyasını `.env` olarak kopyalayın.

## Hızlı başlangıç (web arayüzü)

```bash
cd workspace
python server.py
# Tarayıcı: http://localhost:8000
```

## Docker

```bash
docker compose up --build
```

`newbrain` servisi 8000, `ollama` 11434. Checkpoint ve veri için `docker-compose.yml` içindeki volume’lar kullanılır.

## Model eğitimi (özet)

```bash
# Veri + tokenizer (dataprep README’sine bakın)
python run.py          # veya train_v2.py için V2 config
```

## Fine-tuning (MLX)

```bash
python finetune/prepare_data.py   # train.jsonl / valid.jsonl
python finetune/run_finetune.py --model mlx-community/Qwen2.5-7B-Instruct-4bit
```

## Testler

```bash
pytest tests/ -q
```

## Sağlık kontrolü

`GET /api/health` — API ve opsiyonel Ollama durumu.

## GitHub’dan klonlama

Bu depoda **checkpoint (`.pt`)** ve **ham Wikipedia metni** `.gitignore` ile dışarıda bırakılmıştır (boyut ve yeniden üretilebilirlik).

```bash
git clone https://github.com/OmerYasirOnal/newbrain.git
cd newbrain
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python dataprep/prepare_data.py    # turkish_wiki.txt + tokenlar
# İsteğe bağlı: checkpoints/ altına eğitilmiş modeli yerel olarak kopyalayın
```

## Lisans / notlar

Araştırma ve eğitim amaçlıdır. Üretimde API anahtarlarını ve veri gizliliğini kendi politikalarınıza göre yönetin.
