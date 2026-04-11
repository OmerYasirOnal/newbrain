"""
Model Export — Checkpoint'ten temiz, deploy-ready model cikar.
Optimizer state'i kaldirir, boyutu %50 azaltir.
EMA modeli varsa onu tercih eder.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
from pathlib import Path

import torch


def export_model(checkpoint_path: str, output_path: str | None = None, prefer_ema: bool = True):
    """Checkpoint'ten temiz model export et."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        print(f"HATA: Checkpoint bulunamadi: {ckpt_path}")
        return False

    # EMA varsa onu tercih et
    if prefer_ema:
        ema_path = ckpt_path.parent / ckpt_path.name.replace(".pt", "_ema.pt")
        if ema_path.exists():
            print(f"EMA modeli bulundu: {ema_path}")
            ckpt_path = ema_path

    print(f"Yukleniyor: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    # Temiz export: sadece model_state + config + metadata
    export = {
        "model_state_dict": ckpt["model_state_dict"],
        "model_config": ckpt.get("model_config"),
        "global_step": ckpt.get("global_step", 0),
        "val_loss": ckpt.get("val_loss", None),
    }

    if output_path is None:
        output_path = str(ckpt_path.parent / f"{ckpt_path.stem}_export.pt")

    torch.save(export, output_path)

    orig_size = ckpt_path.stat().st_size / 1e6
    export_size = Path(output_path).stat().st_size / 1e6
    reduction = (1 - export_size / orig_size) * 100

    print(f"Export tamamlandi: {output_path}")
    print(f"  Orijinal:  {orig_size:.1f} MB")
    print(f"  Export:    {export_size:.1f} MB")
    print(f"  Azalma:   {reduction:.0f}%")
    print(f"  Step:     {export.get('global_step', '?')}")
    print(f"  Val Loss: {export.get('val_loss', '?')}")
    return True


def list_checkpoints(checkpoint_dir: str = "checkpoints"):
    """Mevcut checkpoint'leri listele."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        print("Checkpoint dizini bulunamadi")
        return

    print(f"\nCheckpoint'ler ({ckpt_dir}):")
    print(f"  {'Dosya':40s} {'Boyut':>10s} {'Step':>8s} {'Val Loss':>10s}")
    print(f"  {'-'*70}")

    for f in sorted(ckpt_dir.glob("*.pt")):
        size = f.stat().st_size / 1e6
        try:
            ckpt = torch.load(str(f), map_location="cpu", weights_only=False)
            step = ckpt.get("global_step", "?")
            val_loss = ckpt.get("val_loss", None)
            vl_str = f"{val_loss:.4f}" if val_loss is not None else "?"
        except Exception:
            step = "?"
            vl_str = "?"
        print(f"  {f.name:40s} {size:>8.1f}MB {str(step):>8s} {vl_str:>10s}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model export")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model_v4.pt")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no-ema", action="store_true", help="EMA yerine orijinal modeli kullan")
    parser.add_argument("--list", action="store_true", help="Checkpoint'leri listele")
    args = parser.parse_args()

    if args.list:
        list_checkpoints()
    else:
        export_model(args.checkpoint, args.output, prefer_ema=not args.no_ema)
