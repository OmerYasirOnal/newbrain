"""
newBrain V2 Training Script
============================
V2 model: 50M param, 8000 vocab, 512 dim, 8 layers
Daha fazla veri + daha buyuk model = daha akilli
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

import numpy as np

from config import ModelConfigV2, TokenizerConfig, TrainingConfigV2
from tokenizer.tokenizer import BPETokenizer
from training.train import train

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
V2_DIR = DATA_DIR / "processed_v2"

V2_VOCAB_SIZE = 8000
V2_TRAIN_CHARS = 2_000_000
V2_TOKENIZER_TRAIN_CHARS = 500_000


def prepare_v2_data():
    """V2 icin tokenizer egit ve veri tokenize et."""
    text_path = RAW_DIR / "turkish_wiki.txt"
    if not text_path.exists():
        print("HATA: turkish_wiki.txt bulunamadi. Once 'python run.py --step data' calistir.")
        return False

    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Ham veri: {len(text)/1e6:.1f}M karakter")

    # V2 Tokenizer egitimi (8000 vocab, 500K karakter)
    print(f"\n{'='*60}")
    print(f"  V2 Tokenizer Egitimi (vocab={V2_VOCAB_SIZE})")
    print(f"{'='*60}")

    tok_train_text = text[:V2_TOKENIZER_TRAIN_CHARS]
    tok = BPETokenizer(vocab_size=V2_VOCAB_SIZE)
    tok.train(tok_train_text, verbose=True)

    tok_config = TokenizerConfig()
    special = {}
    next_id = V2_VOCAB_SIZE
    for token_str in tok_config.special_tokens:
        special[token_str] = next_id
        next_id += 1
    tok._add_special_tokens(special)

    V2_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = V2_DIR / "tokenizer.json"
    tok.save(str(tok_path))
    print(f"V2 Tokenizer kaydedildi: {tok_path}")

    # Tokenize (2M karakter)
    print(f"\n{'='*60}")
    print(f"  V2 Tokenization ({V2_TRAIN_CHARS/1e6:.0f}M karakter)")
    print(f"{'='*60}")

    encode_text = text[:V2_TRAIN_CHARS]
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

    np.save(str(V2_DIR / "train_tokens.npy"), train_tokens)
    np.save(str(V2_DIR / "val_tokens.npy"), val_tokens)

    print(f"  Toplam token: {len(all_tokens):,}")
    print(f"  Egitim: {len(train_tokens):,}, Dogrulama: {len(val_tokens):,}")
    return True


def train_v2():
    """V2 model egitimi."""
    print(f"\n{'='*60}")
    print("  V2 Model Egitimi (50M param)")
    print(f"{'='*60}")

    model_config = ModelConfigV2()
    train_config = TrainingConfigV2()

    print(f"  Model: {model_config.embedding_dim}d, {model_config.num_heads}h, {model_config.num_layers}L")
    print(f"  ~Param: {model_config.num_parameters:,}")
    print(f"  Vocab: {model_config.vocab_size}")
    print(f"  Context: {model_config.context_length}")
    print(f"  Device: {train_config.device}")
    print(f"  Epochs: {train_config.max_epochs}")

    train(
        model_config=model_config,
        train_config=train_config,
        data_dir=str(V2_DIR),
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="newBrain V2 Training")
    parser.add_argument("--step", choices=["data", "train", "all"], default="all")
    args = parser.parse_args()

    if args.step in ("data", "all"):
        ok = prepare_v2_data()
        if not ok and args.step == "all":
            sys.exit(1)

    if args.step in ("train", "all"):
        train_v2()
