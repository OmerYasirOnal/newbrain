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
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import time
import torch
import torch.nn as nn
from pathlib import Path

from config import (
    ModelConfig,
    TrainingConfig,
    ModelConfigV2,
    TrainingConfigV2,
    ModelConfigV3,
    TrainingConfigV3,
)
from model.gpt import GPT
from dataprep.dataset import create_dataloaders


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
        print(f"  Önce çalıştırın: python dataprep/prepare_data.py")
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
    print(f"  Eğitim tamamlandı!")
    print(f"  En iyi Val Loss: {best_val_loss:.4f}")
    print(f"  Checkpoint: {save_dir}")

    return model


if __name__ == "__main__":
    train()
