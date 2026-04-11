"""
newBrain V4 Training Script
===========================
ModelConfigV4: ~50M param, RoPE + SwiGLU + SDPA, 512 context, 12 katman.
AMP, gradient accumulation, EMA, TensorBoard.
Cikti: data/processed_v4/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

import numpy as np

from config import ModelConfigV4, TokenizerConfig, TrainingConfigV4
from tokenizer.tokenizer import BPETokenizer
from training.train import train_v4

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
V4_DIR = DATA_DIR / "processed_v4"

V4_VOCAB_SIZE = 8000


def prepare_v4_data():
    """V4 icin tokenizer + tokenize (10M train karakter)."""
    text_path = RAW_DIR / "turkish_wiki.txt"
    if not text_path.exists():
        print("HATA: turkish_wiki.txt bulunamadi. Once 'python dataprep/prepare_data.py' calistir.")
        return False

    train_cfg = TrainingConfigV4()
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Ham veri: {len(text)/1e6:.1f}M karakter")

    print(f"\n{'='*60}")
    print(f"  V4 Tokenizer Egitimi (vocab={V4_VOCAB_SIZE})")
    print(f"{'='*60}")

    tok_train_chars = min(len(text), train_cfg.max_tokenize_chars)
    tok_train_text = text[:tok_train_chars]
    tok = BPETokenizer(vocab_size=V4_VOCAB_SIZE)
    tok.train(tok_train_text, verbose=True)

    tok_config = TokenizerConfig()
    special = {}
    next_id = V4_VOCAB_SIZE
    for token_str in tok_config.special_tokens:
        special[token_str] = next_id
        next_id += 1
    tok._add_special_tokens(special)

    V4_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = V4_DIR / "tokenizer.json"
    tok.save(str(tok_path))
    print(f"V4 Tokenizer kaydedildi: {tok_path}")

    print(f"\n{'='*60}")
    print(f"  V4 Tokenization ({train_cfg.max_train_chars/1e6:.1f}M karakter)")
    print(f"{'='*60}")

    encode_text = text[: train_cfg.max_train_chars]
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


def train_v4_main():
    print(f"\n{'='*60}")
    print("  V4 Model Egitimi")
    print(f"{'='*60}")

    model_config = ModelConfigV4()
    train_config = TrainingConfigV4()

    print(f"  Model: {model_config.embedding_dim}d, {model_config.num_heads}h, {model_config.num_layers}L")
    print(f"  Context: {model_config.context_length}")
    print(f"  RoPE: {model_config.use_rope}, SwiGLU: {model_config.use_swiglu}, SDPA: {model_config.use_sdpa}")
    print(f"  ~Param: {model_config.num_parameters:,}")

    tok_path = str(V4_DIR / "tokenizer.json")

    train_v4(
        model_config=model_config,
        train_config=train_config,
        data_dir=str(V4_DIR),
        tokenizer_path=tok_path,
    )


if __name__ == "__main__":
    if not prepare_v4_data():
        sys.exit(1)
    train_v4_main()
