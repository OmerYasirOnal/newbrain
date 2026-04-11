from __future__ import annotations

"""
LLM Eğitim Pipeline
====================

Model eğitiminin ana döngüsü.

EĞİTİM NASIL ÇALIŞIR:

1. Batch al: (input_ids, targets)
2. Forward pass: model(input_ids) -> logits
3. Loss hesapla: cross_entropy(logits, targets)
4. Backward pass: loss.backward() -> gradyanları hesapla
5. Optimizer adımı: ağırlıkları güncelle
6. Tekrarla

OPTIMIZER (AdamW):
  Adam + Weight Decay. Modern LLM eğitiminin standardı.
  - Adam: Adaptive learning rate (her parametre için ayrı lr)
  - Weight Decay: L2 regularization (overfitting'i önler)
  - β1=0.9, β2=0.95: Momentum parametreleri (GPT-3 standardı)

LEARNING RATE SCHEDULE:
  Cosine annealing with warmup:
  1. Warmup: 0'dan max_lr'a lineer artış (ilk N adım)
  2. Cosine decay: max_lr'dan min_lr'a cosine eğrisi ile düşüş
  Bu, eğitimin başında agresif öğrenmeyi, sonunda ince ayarı sağlar.

GRADIENT CLIPPING:
  Gradyanlar çok büyük olursa eğitim patlayabilir (exploding gradients).
  Grad norm > max_norm ise, gradyanları ölçeklendirip sınırla.

MPS (Metal Performance Shaders):
  Apple Silicon GPU'su ile eğitim. CPU'dan 3-5x hızlı.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from config import (
    ModelConfig,
    ModelConfigV2,
    ModelConfigV3,
    ModelConfigV4,
    TrainingConfig,
    TrainingConfigV2,
    TrainingConfigV3,
    TrainingConfigV4,
)
from dataprep.dataset import create_dataloaders
from model.gpt import GPT, GPTV4


def get_lr(step: int, warmup_steps: int, max_steps: int,
           max_lr: float, min_lr: float = 1e-5) -> float:
    """
    Cosine annealing learning rate schedule with warmup.

    Grafik:
      lr
      ↑
      |    /‾‾‾‾‾‾‾‾╲
      |   /            ╲
      |  /              ╲
      | /                ╲___
      |/
      └──────────────────────→ step
       warmup    cosine decay
    """
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: GPT, val_loader, device: str, max_batches: int = 50) -> float:
    """Doğrulama loss'unu hesapla."""
    model.eval()
    total_loss = 0.0
    count = 0

    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        count += 1

    model.train()
    return total_loss / max(count, 1)


def train(
    model_config: ModelConfig | ModelConfigV2 | ModelConfigV3 | None = None,
    train_config: TrainingConfig | TrainingConfigV2 | TrainingConfigV3 | None = None,
    data_dir: str | None = None,
):
    """Ana eğitim fonksiyonu."""

    if model_config is None:
        model_config = ModelConfig()
    if train_config is None:
        train_config = TrainingConfig()
    if data_dir is None:
        data_dir = str(Path(__file__).parent.parent / "data" / "processed")

    device = train_config.device
    print("=" * 60)
    print("  newBrain - LLM Eğitimi")
    print("=" * 60)
    print(f"  Cihaz:      {device}")
    print(f"  Parametre:  ~{model_config.num_parameters:,}")
    print(f"  Batch:      {train_config.batch_size}")
    print(f"  Epochs:     {train_config.max_epochs}")
    print(f"  LR:         {train_config.learning_rate}")

    # DataLoader'lar
    train_path = os.path.join(data_dir, "train_tokens.npy")
    val_path = os.path.join(data_dir, "val_tokens.npy")

    if not os.path.exists(train_path):
        print(f"\n  HATA: Eğitim verisi bulunamadı: {train_path}")
        print("  Önce çalıştırın: python dataprep/prepare_data.py")
        return

    train_loader, val_loader = create_dataloaders(
        train_path, val_path,
        context_length=model_config.context_length,
        batch_size=train_config.batch_size,
    )

    # Model
    model = GPT(model_config).to(device)
    print(f"  Gerçek parametre: {model.count_parameters():,}")

    # Optimizer (AdamW)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=train_config.weight_decay,
    )

    # Eğitim döngüsü
    max_steps = train_config.max_epochs * len(train_loader)
    print(f"  Toplam adım: {max_steps:,}")
    print("=" * 60)

    save_dir = Path(__file__).parent.parent / "checkpoints"
    save_dir.mkdir(exist_ok=True)

    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(train_config.max_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            # Learning rate schedule
            lr = get_lr(global_step, train_config.warmup_steps, max_steps,
                       train_config.learning_rate)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            # Forward pass
            logits, loss = model(x, y)

            # Backward pass
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Gradient clipping
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(), train_config.grad_clip
            )

            # Optimizer step
            optimizer.step()

            epoch_loss += loss.item()
            global_step += 1

            # Periyodik loglama
            if global_step % train_config.eval_interval == 0:
                val_loss = evaluate(model, val_loader, device)
                avg_loss = epoch_loss / (batch_idx + 1)
                tokens_per_sec = (
                    (batch_idx + 1) * train_config.batch_size * model_config.context_length
                    / (time.time() - epoch_start)
                )
                print(
                    f"  Epoch {epoch+1}/{train_config.max_epochs} | "
                    f"Step {global_step:>6,} | "
                    f"Train Loss: {avg_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Grad: {grad_norm:.2f} | "
                    f"Tok/s: {tokens_per_sec:,.0f}"
                )

                # En iyi model kaydet
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    checkpoint = {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "model_config": model_config,
                        "global_step": global_step,
                        "val_loss": val_loss,
                    }
                    torch.save(checkpoint, save_dir / "best_model.pt")

            # Periyodik checkpoint
            if global_step % train_config.save_interval == 0:
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": model_config,
                    "global_step": global_step,
                    "epoch": epoch,
                }
                torch.save(checkpoint, save_dir / f"step_{global_step}.pt")

        # Epoch sonu
        epoch_time = time.time() - epoch_start
        avg_epoch_loss = epoch_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, device)
        print(f"\n  *** Epoch {epoch+1} tamamlandı ***")
        print(f"      Train Loss: {avg_epoch_loss:.4f}")
        print(f"      Val Loss:   {val_loss:.4f}")
        print(f"      Süre:       {epoch_time:.1f}s")
        print()

    # Final kaydet
    final_checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "global_step": global_step,
        "val_loss": val_loss,
    }
    torch.save(final_checkpoint, save_dir / "final_model.pt")
    print("  Eğitim tamamlandı!")
    print(f"  En iyi Val Loss: {best_val_loss:.4f}")
    print(f"  Checkpoint: {save_dir}")

    return model


class EMA:
    """Exponential Moving Average — egitim sirasinda model agirliklarinin hareketli ortalamasi."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


def _generate_sample(model, tokenizer, device, max_tokens=60, prompt_text="Türkiye"):
    """Egitim sirasinda ornek metin uret."""
    model.eval()
    tokens = tokenizer.encode(prompt_text)
    if not tokens:
        tokens = [0]
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=max_tokens, temperature=0.8, top_k=50)
    text = tokenizer.decode(output[0].tolist())
    model.train()
    return text


def train_v4(
    model_config: ModelConfigV4 | None = None,
    train_config: TrainingConfigV4 | None = None,
    data_dir: str | None = None,
    tokenizer_path: str | None = None,
):
    """
    V4 egitim: AMP, gradient accumulation, EMA, TensorBoard, resume, sample generation.
    """
    if model_config is None:
        model_config = ModelConfigV4()
    if train_config is None:
        train_config = TrainingConfigV4()
    if data_dir is None:
        data_dir = str(Path(__file__).parent.parent / "data" / "processed_v4")

    device = train_config.device
    amp_dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    use_amp = train_config.use_amp and device != "cpu"

    print("=" * 60)
    print("  newBrain V4 — Egitim")
    print("=" * 60)
    print(f"  Cihaz:       {device}")
    print(f"  Parametre:   ~{model_config.num_parameters:,}")
    print(f"  Mimari:      RoPE={model_config.use_rope} SwiGLU={model_config.use_swiglu} SDPA={model_config.use_sdpa}")
    print(f"  Batch:       {train_config.batch_size} x {train_config.gradient_accumulation_steps} = {train_config.batch_size * train_config.gradient_accumulation_steps} efektif")
    print(f"  Epochs:      {train_config.max_epochs}")
    print(f"  LR:          {train_config.learning_rate}")
    print(f"  AMP:         {use_amp} ({amp_dtype})")
    print(f"  EMA:         {train_config.use_ema}")

    # --- TensorBoard ---
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        log_dir = Path(train_config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(log_dir))
        print(f"  TensorBoard: {log_dir}")
    except ImportError:
        print("  TensorBoard: kurulamadi (pip install tensorboard)")

    # --- Tokenizer (sample generation icin) ---
    tokenizer = None
    if tokenizer_path:
        try:
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from tokenizer.tokenizer import BPETokenizer
            tokenizer = BPETokenizer()
            tokenizer.load(tokenizer_path)
            print(f"  Tokenizer:   {tokenizer_path}")
        except Exception as e:
            print(f"  Tokenizer:   yuklenemedi ({e})")

    # --- DataLoader ---
    train_path = os.path.join(data_dir, "train_tokens.npy")
    val_path = os.path.join(data_dir, "val_tokens.npy")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Egitim verisi bulunamadi: {train_path}")

    train_loader, val_loader = create_dataloaders(
        train_path, val_path,
        context_length=model_config.context_length,
        batch_size=train_config.batch_size,
    )

    # --- Model ---
    model = GPTV4(model_config).to(device)
    print(f"  Gercek parametre: {model.count_parameters():,}")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=train_config.weight_decay,
    )

    # --- GradScaler (AMP) ---
    scaler = None
    if use_amp and device in ("cuda", "mps"):
        scaler = torch.amp.GradScaler(device)

    # --- EMA ---
    ema = EMA(model, decay=train_config.ema_decay) if train_config.use_ema else None

    # --- Resume ---
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")

    if train_config.resume_from and os.path.exists(train_config.resume_from):
        print(f"\n  Checkpoint'ten devam: {train_config.resume_from}")
        try:
            ckpt = torch.load(train_config.resume_from, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            else:
                print("  UYARI: Checkpoint'te optimizer state yok, sifirdan basliyor")
            global_step = ckpt.get("global_step", 0)
            start_epoch = ckpt.get("epoch", 0)
            best_val_loss = ckpt.get("val_loss", float("inf"))
            print(f"  Devam: epoch={start_epoch}, step={global_step}, best_val={best_val_loss:.4f}")
        except Exception as e:
            print(f"  HATA: Checkpoint yuklenemedi: {e}")
            raise

    # --- Egitim dongusu ---
    max_steps = train_config.max_epochs * len(train_loader)
    accum_steps = train_config.gradient_accumulation_steps
    save_dir = Path(__file__).parent.parent / "checkpoints"
    save_dir.mkdir(exist_ok=True)
    patience = getattr(train_config, "early_stopping_patience", 0)
    patience_counter = 0
    stopped_early = False

    print(f"  Toplam adim: {max_steps:,}")
    if patience > 0:
        print(f"  Early stopping: {patience} eval sabir")
    print("=" * 60)

    for epoch in range(start_epoch, train_config.max_epochs):
        if stopped_early:
            break
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        epoch_start = time.time()
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            lr = get_lr(global_step, train_config.warmup_steps, max_steps,
                       train_config.learning_rate)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Forward (AMP)
            if use_amp:
                with torch.amp.autocast(device_type=device, dtype=amp_dtype):
                    _, loss = model(x, y)
                loss = loss / accum_steps
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            else:
                _, loss = model(x, y)
                loss = loss / accum_steps
                loss.backward()

            epoch_loss += loss.item() * accum_steps  # unscaled loss
            epoch_tokens += x.numel()
            micro_steps_done = batch_idx + 1

            # Gradient accumulation step
            if micro_steps_done % accum_steps == 0 or micro_steps_done == len(train_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                # MPS memory leak onlemi
                if device == "mps" and global_step % 50 == 0:
                    torch.mps.empty_cache()

                if ema is not None:
                    ema.update(model)

                # --- Loglama ---
                if global_step % train_config.eval_interval == 0:
                    val_loss = evaluate(model, val_loader, device)
                    avg_loss = epoch_loss / micro_steps_done
                    elapsed = time.time() - epoch_start
                    tok_sec = epoch_tokens / elapsed if elapsed > 0 else 0

                    print(
                        f"  E{epoch+1}/{train_config.max_epochs} | "
                        f"S{global_step:>6,} | "
                        f"TL: {avg_loss:.4f} | "
                        f"VL: {val_loss:.4f} | "
                        f"LR: {lr:.2e} | "
                        f"GN: {grad_norm:.2f} | "
                        f"T/s: {tok_sec:,.0f}"
                    )

                    if writer:
                        writer.add_scalar("train/loss", avg_loss, global_step)
                        writer.add_scalar("val/loss", val_loss, global_step)
                        writer.add_scalar("train/lr", lr, global_step)
                        writer.add_scalar("perf/grad_norm", grad_norm, global_step)
                        writer.add_scalar("perf/tokens_per_sec", tok_sec, global_step)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                        ckpt = {
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "model_config": model_config,
                            "global_step": global_step,
                            "epoch": epoch,
                            "val_loss": val_loss,
                        }
                        torch.save(ckpt, save_dir / "best_model_v4.pt")

                        if ema is not None:
                            ema.apply(model)
                            ema_ckpt = {
                                "model_state_dict": model.state_dict(),
                                "model_config": model_config,
                                "global_step": global_step,
                                "val_loss": val_loss,
                            }
                            torch.save(ema_ckpt, save_dir / "best_model_v4_ema.pt")
                            ema.restore(model)
                    else:
                        if patience > 0:
                            patience_counter += 1
                            if patience_counter >= patience:
                                print(f"\n  [Early Stop] Val loss {patience} eval boyunca iyilesmedi. Best: {best_val_loss:.4f}")
                                stopped_early = True

                # --- Checkpoint ---
                if global_step % train_config.save_interval == 0:
                    ckpt = {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "model_config": model_config,
                        "global_step": global_step,
                        "epoch": epoch,
                    }
                    torch.save(ckpt, save_dir / f"v4_step_{global_step}.pt")

                # --- Sample generation ---
                if tokenizer and global_step % train_config.sample_interval == 0:
                    sample = _generate_sample(model, tokenizer, device)
                    print(f"  [Sample] {sample[:120]}...")
                    if writer:
                        writer.add_text("samples/generated", sample, global_step)

        # Epoch sonu
        epoch_time = time.time() - epoch_start
        avg_epoch_loss = epoch_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, device)
        print(f"\n  *** Epoch {epoch+1} tamamlandi ***")
        print(f"      Train Loss: {avg_epoch_loss:.4f}")
        print(f"      Val Loss:   {val_loss:.4f}")
        print(f"      Sure:       {epoch_time:.1f}s")
        print()

    # Final kaydet
    final_ckpt = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "global_step": global_step,
        "val_loss": val_loss,
    }
    torch.save(final_ckpt, save_dir / "final_model_v4.pt")

    if ema is not None:
        ema.apply(model)
        ema_final = {
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "global_step": global_step,
            "val_loss": val_loss,
        }
        torch.save(ema_final, save_dir / "final_model_v4_ema.pt")
        ema.restore(model)

    if writer:
        writer.close()

    print("  Egitim tamamlandi!")
    print(f"  En iyi Val Loss: {best_val_loss:.4f}")
    print(f"  Checkpoint: {save_dir}")

    return model


if __name__ == "__main__":
    train()
