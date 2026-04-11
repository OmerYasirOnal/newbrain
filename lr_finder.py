"""
Learning Rate Finder — En iyi LR'yi otomatik bul.
Leslie Smith'in LR Range Test yontemi.
Kucuk LR'den basla, her adimda artir, loss'u kaydet.
Loss patladiginda dur — en iyi LR, minimum loss'un biraz oncesindeki deger.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from copy import deepcopy

import torch
import torch.nn as nn

from config import ModelConfigV4, TrainingConfigV4
from dataprep.dataset import create_dataloaders
from model.gpt import GPTV4


def lr_find(
    data_dir: str = "data/processed_v4",
    min_lr: float = 1e-7,
    max_lr: float = 1e-1,
    num_steps: int = 200,
    smooth_factor: float = 0.05,
    diverge_threshold: float = 4.0,
):
    """
    LR Range Test: min_lr'den max_lr'a logaritmik artis ile loss'u kaydet.
    """
    model_config = ModelConfigV4()
    train_config = TrainingConfigV4()
    device = train_config.device

    train_path = os.path.join(data_dir, "train_tokens.npy")
    val_path = os.path.join(data_dir, "val_tokens.npy")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Veri bulunamadi: {train_path}")

    train_loader, _ = create_dataloaders(
        train_path, val_path,
        context_length=model_config.context_length,
        batch_size=train_config.batch_size,
    )

    model = GPTV4(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=min_lr, betas=(0.9, 0.95),
        weight_decay=train_config.weight_decay,
    )

    # LR logaritmik artis
    gamma = (max_lr / min_lr) ** (1.0 / num_steps)

    # Model state'i kaydet (sonra geri yukleyecegiz)
    init_state = deepcopy(model.state_dict())

    lrs = []
    losses = []
    smoothed_loss = None
    best_loss = float("inf")
    batch_iter = iter(train_loader)

    print(f"LR Finder: {min_lr:.1e} -> {max_lr:.1e}, {num_steps} adim")
    print(f"Device: {device}")
    print(f"{'Step':>6s} {'LR':>12s} {'Loss':>10s} {'Smooth':>10s}")
    print("-" * 42)

    model.train()
    for step in range(num_steps):
        # LR guncelle
        lr = min_lr * (gamma ** step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Batch al (dongusel)
        try:
            x, y = next(batch_iter)
        except StopIteration:
            batch_iter = iter(train_loader)
            x, y = next(batch_iter)

        x, y = x.to(device), y.to(device)

        # Forward + backward
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_val = loss.item()

        # Smoothing
        if smoothed_loss is None:
            smoothed_loss = loss_val
        else:
            smoothed_loss = smooth_factor * loss_val + (1 - smooth_factor) * smoothed_loss

        lrs.append(lr)
        losses.append(smoothed_loss)

        if smoothed_loss < best_loss:
            best_loss = smoothed_loss

        if step % 20 == 0 or step == num_steps - 1:
            print(f"{step:>6d} {lr:>12.2e} {loss_val:>10.4f} {smoothed_loss:>10.4f}")

        # Divergence check
        if smoothed_loss > diverge_threshold * best_loss:
            print(f"\nDivergence tespit edildi (step {step})")
            break

    # En iyi LR: minimum smooth loss'un biraz oncesi
    min_idx = losses.index(min(losses))
    suggested_lr = lrs[max(0, min_idx - 10)]

    # ASCII chart
    print(f"\n{'='*50}")
    print("  LR Range Test Sonucu")
    print(f"{'='*50}")
    print(f"  En iyi smooth loss: {min(losses):.4f} @ LR={lrs[min_idx]:.2e}")
    print(f"  Onerilen LR:       {suggested_lr:.2e}")
    print("  (Minimum loss'tan ~10 adim oncesi)")

    # ASCII plot
    chart_width = 50
    chart_height = 15
    step_range = len(losses)
    loss_min = min(losses)
    loss_max = max(losses)
    loss_range = loss_max - loss_min if loss_max > loss_min else 1.0

    print("\n  Loss vs LR:")
    for row in range(chart_height):
        threshold = loss_max - (row / (chart_height - 1)) * loss_range
        line = "  "
        if row == 0:
            line += f"{loss_max:>7.2f} |"
        elif row == chart_height - 1:
            line += f"{loss_min:>7.2f} |"
        else:
            line += "        |"
        for col in range(chart_width):
            idx = int(col / chart_width * step_range)
            if idx < len(losses):
                if abs(losses[idx] - threshold) < loss_range / chart_height:
                    if idx == min_idx:
                        line += "*"
                    else:
                        line += "."
                else:
                    line += " "
            else:
                line += " "
        print(line)
    print(f"          +{'─' * chart_width}")
    print(f"    LR:   {min_lr:.0e}{' ' * (chart_width - 20)}{max_lr:.0e}")

    # Model'i sifirla
    model.load_state_dict(init_state)

    return suggested_lr, lrs, losses


if __name__ == "__main__":
    suggested, _, _ = lr_find()
    print(f"\n  >>> Onerilen learning rate: {suggested:.2e}")
    print(f"  >>> Config'de kullan: learning_rate = {suggested:.2e}")
