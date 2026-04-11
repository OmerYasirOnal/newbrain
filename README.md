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
| **training/** + **run.py** / **train_v2/v3/v4** | AdamW, warmup+cosine LR, checkpoint (`checkpoints/*.pt`). V4: AMP, grad accum, EMA, TensorBoard. |
| **inference/** | Checkpoint yükleme, metin üretimi (V1 + V4 destekli). |
| **benchmark.py** | V3 vs V4 performans karsilastirmasi. |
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

## Model egitimi

### V4 (guncel — RoPE + SwiGLU + SDPA)

```bash
# Tam pipeline: veri hazirla + tokenizer egit + model egit
python train_v4.py

# Hizli baslangic: mevcut tokenizer ile (tokenizer egitimini atlar)
python train_v4_fast.py

# Gelismis veri pipeline: coklu kaynak (Wiki + OSCAR + CulturaX)
python dataprep/prepare_data_v4.py --sources wiki oscar --max-chars 20000000
```

**V4 Mimari:** RoPE pozisyon kodlama, SwiGLU aktivasyon, PyTorch SDPA, ~42M parametre.

**V4 Egitim:** Gradient accumulation (32 efektif batch), AMP (float16), EMA, GradScaler (MPS+CUDA), early stopping, TensorBoard, checkpoint’ten devam.

```bash
# Izleme araclari
tensorboard --logdir data/logs/v4    # web tabanli grafikler
python dashboard.py                   # terminal tabanli canli izleme
python dashboard.py --summary         # egitim sonrasi ozet

# Degerlendirme
python evaluate.py --checkpoint checkpoints/best_model_v4.pt
python benchmark.py                   # V3 vs V4 karsilastirma
python lr_finder.py                   # optimal learning rate bul

# Model export (deploy-ready, optimizer state olmadan)
python export_model.py --checkpoint checkpoints/best_model_v4.pt
```

### Metin uretimi (inference)

```bash
python inference/generate.py --version v4 --prompt "Turkiye"
python inference/generate.py --version v4 --interactive
```

### V1/V2/V3 (eski surumler)

```bash
python run.py          # V1
python train_v2.py     # V2
python train_v3.py     # V3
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
