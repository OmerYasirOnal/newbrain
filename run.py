"""
newBrain - Ana Çalıştırma Scripti
===================================

Tüm pipeline'ı adım adım çalıştırır:
  1. Veri indir ve hazırla
  2. Tokenizer eğit
  3. Veriyi token'la
  4. Model eğit
  5. Metin üret

Kullanım:
  python run.py --step all      # Tüm pipeline
  python run.py --step data     # Sadece veri hazırla
  python run.py --step train    # Sadece eğitim
  python run.py --step generate # Sadece üretim
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
from pathlib import Path

from config import ModelConfig, TrainingConfig, TokenizerConfig, ModelConfigV2, TrainingConfigV2, print_config


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"


def step_data(max_samples: int = 50000, vocab_size: int = 8000):
    """Veri hazırlama: indir, tokenizer eğit, token'la."""
    from dataprep.prepare_data import download_turkish_data, train_tokenizer, tokenize_data

    text_path = str(DATA_DIR / "raw" / "turkish_wiki.txt")

    if not Path(text_path).exists():
        text_path = download_turkish_data(max_samples=max_samples)
    else:
        print(f"Veri zaten mevcut: {text_path}")

    tok = train_tokenizer(text_path, vocab_size=vocab_size)
    tokenize_data(text_path, tok)


def step_train(version: str = "v1"):
    """Model eğitimi."""
    from training.train import train
    if version == "v2":
        print("  V2 model egitimi baslatiliyor (50M param)...")
        train(model_config=ModelConfigV2(), train_config=TrainingConfigV2())
    else:
        train()


def step_generate(prompt: str = "Türkiye"):
    """Metin üretme."""
    from inference.generate import generate_text, load_model, interactive_mode
    from tokenizer.tokenizer import BPETokenizer
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tok = BPETokenizer()
    tok.load(str(DATA_DIR / "processed" / "tokenizer.json"))

    model, config = load_model(
        str(PROJECT_ROOT / "checkpoints" / "best_model.pt"), device
    )

    if prompt:
        text = generate_text(model, tok, prompt, device=device)
        print(f"\n{text}")
    else:
        interactive_mode(model, tok, device)


def main():
    parser = argparse.ArgumentParser(description="newBrain LLM Pipeline")
    parser.add_argument(
        "--step",
        choices=["all", "data", "train", "generate", "config"],
        default="config",
        help="Çalıştırılacak adım",
    )
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--prompt", type=str, default="Türkiye")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1",
                        help="Model versiyonu: v1 (14M) veya v2 (50M)")
    args = parser.parse_args()

    if args.step == "config":
        print_config()
        return

    if args.step in ("all", "data"):
        print("\n" + "=" * 60)
        print("  ADIM 1: Veri Hazırlama")
        print("=" * 60)
        step_data(args.max_samples, args.vocab_size)

    if args.step in ("all", "train"):
        print("\n" + "=" * 60)
        print(f"  ADIM 2: Model Eğitimi ({args.version.upper()})")
        print("=" * 60)
        step_train(args.version)

    if args.step in ("all", "generate"):
        print("\n" + "=" * 60)
        print("  ADIM 3: Metin Üretme")
        print("=" * 60)
        step_generate(args.prompt)


if __name__ == "__main__":
    main()
