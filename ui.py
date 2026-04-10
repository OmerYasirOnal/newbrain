"""
newBrain - Kontrol Paneli (Dashboard)
======================================

Model ayarları, eğitim kontrolü, metin üretme ve
tokenizer test arayüzü - hepsi tek bir modern UI'da.

Çalıştırma: python ui.py
Tarayıcıda: http://localhost:7860
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import time
import threading
import numpy as np
import torch
import gradio as gr
from pathlib import Path
from dataclasses import asdict

from config import ModelConfig, TrainingConfig, TokenizerConfig


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Global state
training_state = {
    "is_training": False,
    "should_stop": False,
    "current_epoch": 0,
    "current_step": 0,
    "train_losses": [],
    "val_losses": [],
    "steps": [],
    "lr_history": [],
    "best_val_loss": float("inf"),
    "tokens_per_sec": 0,
    "status": "Hazır",
    "log": [],
}

loaded_model = {"model": None, "tokenizer": None, "config": None}


# ─────────────────────────────────────────────
#  YARDIMCI FONKSİYONLAR
# ─────────────────────────────────────────────

def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    training_state["log"].append(f"[{ts}] {msg}")
    if len(training_state["log"]) > 200:
        training_state["log"] = training_state["log"][-200:]


def get_system_info():
    info = []
    info.append(f"PyTorch: {torch.__version__}")
    info.append(f"MPS: {'Aktif' if torch.backends.mps.is_available() else 'Yok'}")
    if torch.backends.mps.is_available():
        info.append("GPU: Apple M4 Pro (Metal)")

    tok_path = PROCESSED_DIR / "tokenizer.json"
    train_path = PROCESSED_DIR / "train_tokens.npy"
    val_path = PROCESSED_DIR / "val_tokens.npy"

    if tok_path.exists():
        with open(tok_path) as f:
            tok_data = json.load(f)
        info.append(f"Tokenizer: {len(tok_data['merge_rules']) + 256} token")
    else:
        info.append("Tokenizer: Henüz eğitilmedi")

    if train_path.exists():
        train_tok = np.load(str(train_path))
        val_tok = np.load(str(val_path))
        info.append(f"Eğitim verisi: {len(train_tok):,} token")
        info.append(f"Doğrulama verisi: {len(val_tok):,} token")
    else:
        info.append("Veri: Henüz hazırlanmadı")

    checkpoints = list(CHECKPOINTS_DIR.glob("*.pt")) if CHECKPOINTS_DIR.exists() else []
    if checkpoints:
        info.append(f"Checkpoint: {len(checkpoints)} adet")
    else:
        info.append("Checkpoint: Yok")

    return "\n".join(info)


def ensure_tokenizer():
    if loaded_model["tokenizer"] is None:
        tok_path = PROCESSED_DIR / "tokenizer.json"
        if tok_path.exists():
            from tokenizer.tokenizer import BPETokenizer
            tok = BPETokenizer()
            tok.load(str(tok_path))
            loaded_model["tokenizer"] = tok
    return loaded_model["tokenizer"]


def ensure_model(device="mps"):
    if loaded_model["model"] is None:
        best_path = CHECKPOINTS_DIR / "best_model.pt"
        final_path = CHECKPOINTS_DIR / "final_model.pt"
        ckpt_path = best_path if best_path.exists() else final_path

        if not ckpt_path.exists():
            return None

        checkpoint = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        config = checkpoint["model_config"]
        from model.gpt import GPT
        model = GPT(config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        loaded_model["model"] = model
        loaded_model["config"] = config
    return loaded_model["model"]


# ─────────────────────────────────────────────
#  VERİ HAZIRLAMA
# ─────────────────────────────────────────────

def prepare_data_fn(max_samples, vocab_size, progress=gr.Progress()):
    try:
        progress(0, desc="Veri indiriliyor...")
        log(f"Veri hazırlama başladı (max_samples={max_samples}, vocab={vocab_size})")

        from dataprep.prepare_data import download_turkish_data, train_tokenizer, tokenize_data

        text_path = str(DATA_DIR / "raw" / "turkish_wiki.txt")
        if not Path(text_path).exists():
            progress(0.1, desc="Wikipedia indiriliyor...")
            text_path = download_turkish_data(max_samples=int(max_samples))
        else:
            log("Veri dosyası zaten mevcut, atlanıyor")

        progress(0.5, desc="Tokenizer eğitiliyor...")
        log("Tokenizer eğitimi başladı")
        tok = train_tokenizer(text_path, vocab_size=int(vocab_size))
        loaded_model["tokenizer"] = tok

        progress(0.8, desc="Veri token'lanıyor...")
        log("Veri token'lanıyor")
        tokenize_data(text_path, tok)

        progress(1.0, desc="Tamamlandı!")
        log("Veri hazırlama tamamlandı!")
        return "Veri hazırlama tamamlandı!", get_system_info()
    except Exception as e:
        log(f"HATA: {e}")
        return f"Hata: {e}", get_system_info()


# ─────────────────────────────────────────────
#  EĞİTİM
# ─────────────────────────────────────────────

def start_training_fn(
    vocab_size, context_length, embedding_dim, num_heads, num_layers, dropout,
    batch_size, learning_rate, max_epochs, warmup_steps, weight_decay, grad_clip,
    eval_interval,
):
    if training_state["is_training"]:
        return "Eğitim zaten devam ediyor!", None, None

    # Reset state
    training_state.update({
        "is_training": True,
        "should_stop": False,
        "current_epoch": 0,
        "current_step": 0,
        "train_losses": [],
        "val_losses": [],
        "steps": [],
        "lr_history": [],
        "best_val_loss": float("inf"),
        "status": "Başlatılıyor...",
    })
    loaded_model["model"] = None

    model_config = ModelConfig(
        vocab_size=int(vocab_size),
        context_length=int(context_length),
        embedding_dim=int(embedding_dim),
        num_heads=int(num_heads),
        num_layers=int(num_layers),
        dropout=float(dropout),
    )
    train_config = TrainingConfig(
        batch_size=int(batch_size),
        learning_rate=float(learning_rate),
        max_epochs=int(max_epochs),
        warmup_steps=int(warmup_steps),
        weight_decay=float(weight_decay),
        grad_clip=float(grad_clip),
        eval_interval=int(eval_interval),
    )

    log(f"Eğitim başlıyor: {model_config.num_parameters:,} parametre, {train_config.device}")

    def train_thread():
        import math
        import torch.nn as nn
        from model.gpt import GPT
        from dataprep.dataset import create_dataloaders
        from training.train import get_lr, evaluate

        device = train_config.device
        try:
            train_path = str(PROCESSED_DIR / "train_tokens.npy")
            val_path = str(PROCESSED_DIR / "val_tokens.npy")

            train_loader, val_loader = create_dataloaders(
                train_path, val_path,
                context_length=model_config.context_length,
                batch_size=train_config.batch_size,
            )

            model = GPT(model_config).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=train_config.learning_rate,
                betas=(0.9, 0.95),
                weight_decay=train_config.weight_decay,
            )

            max_steps = train_config.max_epochs * len(train_loader)
            training_state["status"] = f"Eğitim: {model.count_parameters():,} parametre"
            log(f"Toplam adım: {max_steps:,}")

            CHECKPOINTS_DIR.mkdir(exist_ok=True)
            global_step = 0

            for epoch in range(train_config.max_epochs):
                if training_state["should_stop"]:
                    break

                model.train()
                epoch_loss = 0.0
                epoch_start = time.time()
                training_state["current_epoch"] = epoch + 1

                for batch_idx, (x, y) in enumerate(train_loader):
                    if training_state["should_stop"]:
                        break

                    x, y = x.to(device), y.to(device)

                    lr = get_lr(global_step, train_config.warmup_steps, max_steps,
                               train_config.learning_rate)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr

                    _, loss = model(x, y)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
                    optimizer.step()

                    epoch_loss += loss.item()
                    global_step += 1
                    training_state["current_step"] = global_step

                    if global_step % train_config.eval_interval == 0:
                        val_loss = evaluate(model, val_loader, device, max_batches=30)
                        avg_loss = epoch_loss / (batch_idx + 1)
                        tps = (
                            (batch_idx + 1) * train_config.batch_size * model_config.context_length
                            / (time.time() - epoch_start)
                        )

                        training_state["train_losses"].append(avg_loss)
                        training_state["val_losses"].append(val_loss)
                        training_state["steps"].append(global_step)
                        training_state["lr_history"].append(lr)
                        training_state["tokens_per_sec"] = tps

                        log_msg = (
                            f"Step {global_step} | Train: {avg_loss:.4f} | "
                            f"Val: {val_loss:.4f} | LR: {lr:.2e} | {tps:,.0f} tok/s"
                        )
                        log(log_msg)

                        if val_loss < training_state["best_val_loss"]:
                            training_state["best_val_loss"] = val_loss
                            ckpt = {
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "model_config": model_config,
                                "global_step": global_step,
                                "val_loss": val_loss,
                            }
                            torch.save(ckpt, CHECKPOINTS_DIR / "best_model.pt")
                            log(f"En iyi model kaydedildi (val_loss={val_loss:.4f})")

                log(f"Epoch {epoch+1} tamamlandı")

            # Final save
            ckpt = {
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "global_step": global_step,
                "val_loss": training_state["val_losses"][-1] if training_state["val_losses"] else 0,
            }
            torch.save(ckpt, CHECKPOINTS_DIR / "final_model.pt")

            training_state["is_training"] = False
            training_state["status"] = "Eğitim tamamlandı!"
            log("Eğitim tamamlandı!")

        except Exception as e:
            training_state["is_training"] = False
            training_state["status"] = f"Hata: {e}"
            log(f"HATA: {e}")

    thread = threading.Thread(target=train_thread, daemon=True)
    thread.start()

    return "Eğitim başlatıldı! Grafikler otomatik güncellenecek.", None, None


def stop_training_fn():
    if training_state["is_training"]:
        training_state["should_stop"] = True
        log("Durdurma sinyali gönderildi...")
        return "Durdurma sinyali gönderildi. Mevcut batch bittikten sonra duracak."
    return "Eğitim zaten çalışmıyor."


def get_training_status():
    s = training_state
    lines = [
        f"Durum: {s['status']}",
        f"Epoch: {s['current_epoch']}",
        f"Step: {s['current_step']:,}",
        f"Hız: {s['tokens_per_sec']:,.0f} token/s",
        f"En İyi Val Loss: {s['best_val_loss']:.4f}" if s['best_val_loss'] < float('inf') else "En İyi Val Loss: -",
    ]
    return "\n".join(lines)


def get_loss_plot():
    import plotly.graph_objects as go

    if not training_state["steps"]:
        fig = go.Figure()
        fig.update_layout(
            title="Loss Grafiği (eğitim başladıktan sonra görünecek)",
            template="plotly_dark",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
        )
        return fig

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=training_state["steps"], y=training_state["train_losses"],
        name="Train Loss", line=dict(color="#00d2ff", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=training_state["steps"], y=training_state["val_losses"],
        name="Val Loss", line=dict(color="#ff6b6b", width=2),
    ))
    fig.update_layout(
        title="Eğitim Loss Grafiği",
        xaxis_title="Step",
        yaxis_title="Loss",
        template="plotly_dark",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font=dict(color="#e0e0e0"),
        legend=dict(bgcolor="rgba(0,0,0,0.5)"),
    )
    return fig


def get_lr_plot():
    import plotly.graph_objects as go

    if not training_state["steps"]:
        fig = go.Figure()
        fig.update_layout(
            title="Learning Rate (eğitim başladıktan sonra görünecek)",
            template="plotly_dark",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
        )
        return fig

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=training_state["steps"], y=training_state["lr_history"],
        name="Learning Rate", line=dict(color="#7bed9f", width=2),
    ))
    fig.update_layout(
        title="Learning Rate Schedule",
        xaxis_title="Step",
        yaxis_title="LR",
        template="plotly_dark",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font=dict(color="#e0e0e0"),
    )
    return fig


def refresh_plots():
    return get_loss_plot(), get_lr_plot(), get_training_status(), "\n".join(training_state["log"][-30:])


# ─────────────────────────────────────────────
#  METİN ÜRETME
# ─────────────────────────────────────────────

def generate_fn(prompt, max_tokens, temperature, top_k):
    if not prompt.strip():
        return "Bir prompt girin."

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tok = ensure_tokenizer()
    if tok is None:
        return "Tokenizer bulunamadı. Önce veri hazırlayın."

    model = ensure_model(device)
    if model is None:
        return "Model bulunamadı. Önce eğitim yapın."

    from inference.generate import generate_text

    try:
        text = generate_text(
            model, tok, prompt,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            device=device,
        )
        return text
    except Exception as e:
        return f"Hata: {e}"


# ─────────────────────────────────────────────
#  TOKENIZER TEST
# ─────────────────────────────────────────────

def tokenizer_test_fn(text):
    tok = ensure_tokenizer()
    if tok is None:
        return "Tokenizer yüklü değil.", "", ""

    ids = tok.encode(text)
    decoded = tok.decode(ids)

    tokens_display = []
    for tid in ids:
        if tid in tok.vocab:
            token_str = tok.vocab[tid].decode("utf-8", errors="replace")
            tokens_display.append(f"'{token_str}'({tid})")

    info = (
        f"Token sayısı: {len(ids)}\n"
        f"Karakter sayısı: {len(text)}\n"
        f"Sıkıştırma: {len(text.encode('utf-8')) / max(len(ids)*2, 1):.2f}x\n"
        f"Doğrulama: {'Başarılı' if decoded == text else 'BAŞARISIZ'}"
    )

    return info, " | ".join(tokens_display), str(ids)


# ─────────────────────────────────────────────
#  MODEL MİMARİSİ GÖRÜNTÜLE
# ─────────────────────────────────────────────

def show_architecture(vocab_size, context_length, embedding_dim, num_heads, num_layers):
    config = ModelConfig(
        vocab_size=int(vocab_size),
        context_length=int(context_length),
        embedding_dim=int(embedding_dim),
        num_heads=int(num_heads),
        num_layers=int(num_layers),
    )
    head_dim = config.embedding_dim // config.num_heads
    total_params = config.num_parameters

    emb_params = config.vocab_size * config.embedding_dim
    pos_params = config.context_length * config.embedding_dim
    attn_params = 4 * config.embedding_dim ** 2 * config.num_layers
    ffn_params = 8 * config.embedding_dim ** 2 * config.num_layers
    head_params = config.vocab_size * config.embedding_dim

    diagram = f"""
╔══════════════════════════════════════════════╗
║         newBrain Model Mimarisi              ║
╠══════════════════════════════════════════════╣
║                                              ║
║  Input Token IDs                             ║
║       │                                      ║
║  ┌────▼────────────────────────────────┐     ║
║  │ Token Embedding                     │     ║
║  │ {config.vocab_size:,} × {config.embedding_dim} = {emb_params:>12,} param  │     ║
║  └────┬────────────────────────────────┘     ║
║       │ +                                    ║
║  ┌────▼────────────────────────────────┐     ║
║  │ Position Embedding                  │     ║
║  │ {config.context_length} × {config.embedding_dim} = {pos_params:>14,} param  │     ║
║  └────┬────────────────────────────────┘     ║
║       │                                      ║
║  ┌────▼────────────────────────────────┐     ║
║  │ Dropout ({config.dropout})                        │     ║
║  └────┬────────────────────────────────┘     ║
║       │                                      ║"""

    for i in range(min(config.num_layers, 3)):
        diagram += f"""
║  ┌────▼────────────────────────────────┐     ║
║  │ Transformer Block {i+1}                  │     ║
║  │  ├─ RMSNorm({config.embedding_dim})                   │     ║
║  │  ├─ Attention({config.num_heads} heads × {head_dim}d)        │     ║
║  │  ├─ RMSNorm({config.embedding_dim})                   │     ║
║  │  └─ FFN({config.embedding_dim} → {4*config.embedding_dim} → {config.embedding_dim})         │     ║
║  └────┬────────────────────────────────┘     ║
║       │                                      ║"""

    if config.num_layers > 3:
        diagram += f"""
║       │  ... +{config.num_layers - 3} daha fazla block ...         ║
║       │                                      ║"""

    diagram += f"""
║  ┌────▼────────────────────────────────┐     ║
║  │ Final RMSNorm({config.embedding_dim})                 │     ║
║  └────┬────────────────────────────────┘     ║
║       │                                      ║
║  ┌────▼────────────────────────────────┐     ║
║  │ LM Head (weight tied)               │     ║
║  │ {config.embedding_dim} → {config.vocab_size:,} = {head_params:>12,} param  │     ║
║  └────┬────────────────────────────────┘     ║
║       │                                      ║
║  Output: Logits ({config.vocab_size:,} olasılık)           ║
║                                              ║
╠══════════════════════════════════════════════╣
║  Toplam Parametre: {total_params:>22,}      ║
║  Attention Param:  {attn_params:>22,}      ║
║  FFN Param:        {ffn_params:>22,}      ║
║  Embedding Param:  {emb_params:>22,}      ║
║  Head Dim:         {head_dim:>22}      ║
╚══════════════════════════════════════════════╝"""

    return diagram


# ─────────────────────────────────────────────
#  ANA UI
# ─────────────────────────────────────────────

CUSTOM_CSS = """
.gradio-container {
    max-width: 1400px !important;
    background: linear-gradient(135deg, #0f0c29, #1a1a2e, #16213e) !important;
}
.tab-nav button {
    font-size: 16px !important;
    font-weight: 600 !important;
}
.status-box textarea {
    font-family: 'SF Mono', 'Fira Code', monospace !important;
    font-size: 13px !important;
}
footer {
    display: none !important;
}
"""

def build_ui():
    with gr.Blocks(
        title="newBrain - LLM Kontrol Paneli",
    ) as app:

        gr.Markdown("""
        # newBrain - Sıfırdan LLM Kontrol Paneli
        *Türkçe dil modeli geliştirme arayüzü | M4 Pro + MPS*
        """)

        with gr.Tab("Sistem Durumu"):
            with gr.Row():
                sys_info = gr.Textbox(
                    label="Sistem Bilgisi",
                    value=get_system_info,
                    lines=8,
                    interactive=False,
                    elem_classes=["status-box"],
                )
            refresh_btn = gr.Button("Yenile", variant="secondary")
            refresh_btn.click(get_system_info, outputs=sys_info)

        # ─── VERİ HAZIRLAMA ───
        with gr.Tab("Veri Hazırlama"):
            gr.Markdown("### Türkçe Wikipedia verisini indir ve tokenizer'ı eğit")
            with gr.Row():
                with gr.Column(scale=1):
                    data_samples = gr.Slider(
                        1000, 100000, value=20000, step=1000,
                        label="Makale sayısı",
                        info="Daha fazla = daha iyi model ama daha uzun sürer",
                    )
                    data_vocab = gr.Slider(
                        1000, 32000, value=4000, step=500,
                        label="Vocab boyutu (tokenizer)",
                        info="Türkçe için 2000-8000 arası ideal",
                    )
                    data_btn = gr.Button("Veri Hazırla", variant="primary", size="lg")
                with gr.Column(scale=1):
                    data_status = gr.Textbox(label="Durum", lines=3, interactive=False)
                    data_info = gr.Textbox(label="Sistem", lines=6, interactive=False, elem_classes=["status-box"])

            data_btn.click(prepare_data_fn, [data_samples, data_vocab], [data_status, data_info])

        # ─── TOKENIZER TEST ───
        with gr.Tab("Tokenizer"):
            gr.Markdown("### Tokenizer'ı test et - metni token'lara ayır")
            with gr.Row():
                with gr.Column():
                    tok_input = gr.Textbox(
                        label="Metin Girin",
                        value="Merhaba dünya! Türkiye'nin başkenti Ankara'dır.",
                        lines=3,
                    )
                    tok_btn = gr.Button("Token'la", variant="primary")
                with gr.Column():
                    tok_info = gr.Textbox(label="İstatistikler", lines=4, interactive=False)

            tok_tokens = gr.Textbox(label="Token'lar (metin)", lines=3, interactive=False)
            tok_ids = gr.Textbox(label="Token ID'leri", lines=2, interactive=False)

            tok_btn.click(tokenizer_test_fn, [tok_input], [tok_info, tok_tokens, tok_ids])

        # ─── MODEL MİMARİSİ ───
        with gr.Tab("Model Mimarisi"):
            gr.Markdown("### Model yapısını görüntüle ve ayarla")
            with gr.Row():
                with gr.Column(scale=1):
                    arch_vocab = gr.Slider(1000, 32000, value=4000, step=500, label="Vocab Boyutu")
                    arch_ctx = gr.Slider(64, 1024, value=256, step=64, label="Context Uzunluğu")
                    arch_emb = gr.Slider(64, 1024, value=384, step=64, label="Embedding Boyutu")
                    arch_heads = gr.Slider(1, 16, value=6, step=1, label="Attention Head Sayısı")
                    arch_layers = gr.Slider(1, 24, value=6, step=1, label="Transformer Katman Sayısı")
                    arch_btn = gr.Button("Mimariyi Göster", variant="primary")
                with gr.Column(scale=2):
                    arch_display = gr.Code(
                        label="Model Mimarisi",
                        language=None,
                        value=show_architecture(4000, 256, 384, 6, 6),
                        lines=40,
                    )

            arch_btn.click(
                show_architecture,
                [arch_vocab, arch_ctx, arch_emb, arch_heads, arch_layers],
                arch_display,
            )

        # ─── EĞİTİM ───
        with gr.Tab("Eğitim"):
            gr.Markdown("### Modeli eğit ve izle")
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("**Model Ayarları**")
                    t_vocab = gr.Slider(1000, 32000, value=4000, step=500, label="Vocab Boyutu")
                    t_ctx = gr.Slider(64, 1024, value=256, step=64, label="Context Uzunluğu")
                    t_emb = gr.Slider(64, 1024, value=384, step=64, label="Embedding Boyutu")
                    t_heads = gr.Slider(1, 16, value=6, step=1, label="Attention Heads")
                    t_layers = gr.Slider(1, 24, value=6, step=1, label="Katman Sayısı")
                    t_dropout = gr.Slider(0.0, 0.5, value=0.1, step=0.05, label="Dropout")

                    gr.Markdown("**Eğitim Ayarları**")
                    t_batch = gr.Slider(8, 256, value=64, step=8, label="Batch Boyutu")
                    t_lr = gr.Number(value=3e-4, label="Learning Rate")
                    t_epochs = gr.Slider(1, 50, value=10, step=1, label="Epoch Sayısı")
                    t_warmup = gr.Slider(0, 500, value=100, step=10, label="Warmup Adımı")
                    t_wd = gr.Slider(0.0, 0.5, value=0.1, step=0.01, label="Weight Decay")
                    t_gc = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Gradient Clip")
                    t_eval = gr.Slider(10, 500, value=50, step=10, label="Eval Aralığı")

                    with gr.Row():
                        train_btn = gr.Button("Eğitimi Başlat", variant="primary", size="lg")
                        stop_btn = gr.Button("Durdur", variant="stop", size="lg")

                with gr.Column(scale=2):
                    train_status_text = gr.Textbox(label="Durum", lines=5, interactive=False, elem_classes=["status-box"])
                    loss_plot = gr.Plot(label="Loss Grafiği")
                    lr_plot = gr.Plot(label="Learning Rate")
                    train_log = gr.Textbox(label="Eğitim Logu", lines=10, interactive=False, elem_classes=["status-box"])
                    plot_refresh_btn = gr.Button("Grafikleri Yenile", variant="secondary")

            train_btn.click(
                start_training_fn,
                [t_vocab, t_ctx, t_emb, t_heads, t_layers, t_dropout,
                 t_batch, t_lr, t_epochs, t_warmup, t_wd, t_gc, t_eval],
                [train_status_text, loss_plot, lr_plot],
            )
            stop_btn.click(stop_training_fn, outputs=train_status_text)
            plot_refresh_btn.click(refresh_plots, outputs=[loss_plot, lr_plot, train_status_text, train_log])

            # Auto-refresh every 5 seconds
            timer = gr.Timer(5, active=True)
            timer.tick(refresh_plots, outputs=[loss_plot, lr_plot, train_status_text, train_log])

        # ─── METİN ÜRETME ───
        with gr.Tab("Metin Üretme"):
            gr.Markdown("### Eğitilmiş modelden Türkçe metin üret")
            with gr.Row():
                with gr.Column(scale=1):
                    gen_prompt = gr.Textbox(
                        label="Prompt",
                        value="Türkiye",
                        lines=3,
                        placeholder="Metin başlangıcını yazın...",
                    )
                    gen_tokens = gr.Slider(10, 500, value=200, step=10, label="Üretilecek Token Sayısı")
                    gen_temp = gr.Slider(0.1, 2.0, value=0.8, step=0.1, label="Temperature",
                                        info="Düşük=güvenli, Yüksek=yaratıcı")
                    gen_topk = gr.Slider(1, 200, value=50, step=5, label="Top-K",
                                        info="Kaç token arasından seçilsin")
                    gen_btn = gr.Button("Üret", variant="primary", size="lg")
                with gr.Column(scale=2):
                    gen_output = gr.Textbox(label="Üretilen Metin", lines=15, interactive=False)

            gen_btn.click(generate_fn, [gen_prompt, gen_tokens, gen_temp, gen_topk], gen_output)

    return app


if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="cyan",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
        css=CUSTOM_CSS,
    )
