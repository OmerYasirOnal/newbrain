"""
V4 Hizli Baslangic: Mevcut tokenizer'i kullanarak sadece tokenize + egitim.
Tokenizer egitimini atlar (~1 saat tasarruf).

Kullanim:
    # Varsayilan config ile:
    python train_v4_fast.py

    # Alternatif config ile:
    python train_v4_fast.py --config configs/v4_conservative.py
    python train_v4_fast.py --config configs/v4_aggressive.py
    python train_v4_fast.py --config configs/v4_tiny.py
"""
import argparse
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

import numpy as np

from config import ModelConfigV4, TrainingConfigV4
from tokenizer.tokenizer import BPETokenizer
from training.train import train_v4

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
V4_DIR = DATA_DIR / "processed_v4"


def load_config(config_path: str):
    """
    Python config dosyasindan model_config ve train_config yukle.
    Config dosyasi model_config ve train_config degiskenlerini export etmeli.
    """
    config_path = os.path.abspath(config_path)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config dosyasi bulunamadi: {config_path}")

    spec = importlib.util.spec_from_file_location("user_config", config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "model_config"):
        raise ValueError(f"Config dosyasinda 'model_config' bulunamadi: {config_path}")
    if not hasattr(module, "train_config"):
        raise ValueError(f"Config dosyasinda 'train_config' bulunamadi: {config_path}")

    return module.model_config, module.train_config


def tokenize_only(train_config: TrainingConfigV4):
    """Mevcut tokenizer ile karakter tokenize et."""
    text_path = RAW_DIR / "turkish_wiki.txt"
    tok_path = V4_DIR / "tokenizer.json"
    train_path = V4_DIR / "train_tokens.npy"

    if train_path.exists():
        print(f"Token dosyasi zaten mevcut: {train_path}")
        return True

    if not tok_path.exists():
        print(f"HATA: Tokenizer bulunamadi: {tok_path}")
        return False

    tok = BPETokenizer()
    tok.load(str(tok_path))
    print(f"Tokenizer yuklendi: vocab={tok.vocab_size}")

    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    encode_text = text[:train_config.max_train_chars]
    print(f"Tokenize edilecek: {len(encode_text)/1e6:.1f}M karakter")

    chunk_size = 100_000
    all_tokens = []
    for start in range(0, len(encode_text), chunk_size):
        chunk = encode_text[start:start + chunk_size]
        all_tokens.extend(tok.encode(chunk))
        done = min(start + chunk_size, len(encode_text))
        print(f"\r  Token'laniyor: {done/len(encode_text)*100:.0f}% ({len(all_tokens):,} token)", end="", flush=True)
    print()

    all_tokens = np.array(all_tokens, dtype=np.uint16)
    split_idx = int(len(all_tokens) * 0.9)
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]

    np.save(str(V4_DIR / "train_tokens.npy"), train_tokens)
    np.save(str(V4_DIR / "val_tokens.npy"), val_tokens)

    print(f"  Toplam token: {len(all_tokens):,}")
    print(f"  Egitim: {len(train_tokens):,}, Dogrulama: {len(val_tokens):,}")
    return True


def main():
    parser = argparse.ArgumentParser(description="newBrain V4 Hizli Egitim")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Alternatif config dosyasi (ornek: configs/v4_conservative.py)",
    )
    args = parser.parse_args()

    # Config yukle
    if args.config:
        print(f"Config yukleniyor: {args.config}")
        model_config, train_config = load_config(args.config)
    else:
        model_config = ModelConfigV4()
        train_config = TrainingConfigV4()

    # Tokenize
    if not tokenize_only(train_config):
        sys.exit(1)

    tok_path = str(V4_DIR / "tokenizer.json")

    print(f"\n{'='*60}")
    print("  V4 Egitim Basliyor")
    print(f"  {model_config.embedding_dim}d, {model_config.num_heads}h, {model_config.num_layers}L")
    print(f"  RoPE={model_config.use_rope} SwiGLU={model_config.use_swiglu} SDPA={model_config.use_sdpa}")
    if args.config:
        print(f"  Config: {args.config}")
    print(f"{'='*60}")

    train_v4(
        model_config=model_config,
        train_config=train_config,
        data_dir=str(V4_DIR),
        tokenizer_path=tok_path,
    )


if __name__ == "__main__":
    main()
