#!/usr/bin/env python3
"""
Canli egitim izleme - checkpoint dosyalarindan metrikleri okur.
Mevcut egitimi BOZMAZ, sadece okuma yapar.

Kullanim: python monitor_training.py
"""
import os
import sys
import time
import torch
from pathlib import Path

CKPT_DIR = Path("checkpoints")
TOTAL_STEPS_PER_EPOCH = 6691 // 4  # batch_per_epoch / grad_accum ≈ 1672
MAX_EPOCHS = 10
TOTAL_STEPS = TOTAL_STEPS_PER_EPOCH * MAX_EPOCHS  # ~16,720

def load_checkpoint_info(path):
    """Checkpoint'ten metrik bilgilerini oku."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        info = {
            "step": ckpt.get("global_step", "?"),
            "epoch": ckpt.get("epoch", "?"),
            "val_loss": ckpt.get("val_loss", None),
            "train_loss": ckpt.get("train_loss", None),
            "lr": ckpt.get("learning_rate", None),
            "best_val_loss": ckpt.get("best_val_loss", None),
        }
        return info
    except Exception as e:
        return {"error": str(e)}

def get_step_checkpoints():
    """Step checkpoint'lerini bul ve sirala."""
    files = sorted(CKPT_DIR.glob("v4_step_*.pt"), key=lambda f: f.stat().st_mtime)
    return files

def main():
    print("=" * 60)
    print("  newBrain V4 Canli Egitim Monitoru")
    print("=" * 60)
    print(f"  Toplam hedef step: ~{TOTAL_STEPS}")
    print(f"  Checkpoint dizini: {CKPT_DIR}")
    print(f"  Ctrl+C ile cik")
    print("=" * 60)

    seen_steps = set()

    while True:
        # Best model kontrol
        best_path = CKPT_DIR / "best_model_v4.pt"
        if best_path.exists():
            mtime = time.strftime("%H:%M:%S", time.localtime(best_path.stat().st_mtime))
            info = load_checkpoint_info(best_path)
            step = info.get("step", "?")
            val_loss = info.get("val_loss")
            train_loss = info.get("train_loss")
            best_val = info.get("best_val_loss")
            lr = info.get("lr")
            epoch = info.get("epoch", "?")

            if isinstance(step, int):
                pct = min(100, step / TOTAL_STEPS * 100)
                bar_len = 30
                filled = int(bar_len * pct / 100)
                bar = "█" * filled + "░" * (bar_len - filled)

                print(f"\n[{time.strftime('%H:%M:%S')}] Step {step}/{TOTAL_STEPS} | Epoch {epoch}")
                print(f"  Ilerleme: [{bar}] {pct:.1f}%")
                if val_loss is not None:
                    print(f"  Val Loss:   {val_loss:.4f}")
                if train_loss is not None:
                    print(f"  Train Loss: {train_loss:.4f}")
                if best_val is not None:
                    print(f"  Best Val:   {best_val:.4f}")
                if lr is not None:
                    print(f"  LR:         {lr:.6f}")
                print(f"  Guncelleme: {mtime}")

        # Step checkpoint'leri
        step_files = get_step_checkpoints()
        new_files = [f for f in step_files if f.name not in seen_steps]

        for f in new_files:
            seen_steps.add(f.name)

        # Process kontrolu
        import subprocess
        result = subprocess.run(
            ["pgrep", "-f", "train_v4_fast"],
            capture_output=True, text=True
        )
        if not result.stdout.strip():
            print("\n" + "=" * 60)
            print("  EGITIM TAMAMLANDI!")
            print("=" * 60)
            # Final checkpoint oku
            if best_path.exists():
                info = load_checkpoint_info(best_path)
                print(f"  Final step:     {info.get('step', '?')}")
                print(f"  Final val loss: {info.get('val_loss', '?')}")
                print(f"  Best val loss:  {info.get('best_val_loss', '?')}")
            break

        time.sleep(30)

if __name__ == "__main__":
    main()
