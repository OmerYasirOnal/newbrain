"""
Türkçe Veri Hazırlama
=====================

LLM eğitimi için kaliteli Türkçe metin verisi hazırlıyoruz.
Kaynak: HuggingFace'den Türkçe Wikipedia.

Süreç:
1. Veriyi indir (HuggingFace datasets)
2. Temizle (kısa/boş metinleri çıkar)
3. Tek bir metin dosyasına kaydet
4. Tokenizer'ı bu veri üzerinde eğit
5. Token'lanmış veriyi kaydet (eğitim için hazır)

M4 Pro 24GB: ~50-100MB ham metin rahatça işlenebilir.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

from config import TokenizerConfig
from tokenizer.tokenizer import BPETokenizer


DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def download_turkish_data(max_samples: int = 50000) -> str:
    """
    Türkçe Wikipedia verisini indir ve birleştir.
    Yaklaşık 50K makale -> ~30-50MB metin.
    """
    from datasets import load_dataset

    print("Türkçe Wikipedia indiriliyor...")
    print("(İlk seferde biraz zaman alabilir)\n")

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.tr",
        split="train",
    )

    print(f"Toplam makale: {len(dataset):,}")

    texts = []
    total_chars = 0

    for i, item in enumerate(tqdm(dataset, desc="İşleniyor", total=min(max_samples, len(dataset)))):
        if i >= max_samples:
            break

        text = item["text"].strip()

        # Çok kısa metinleri atla (anlamlı değil)
        if len(text) < 100:
            continue

        texts.append(text)
        total_chars += len(text)

    # Tek dosyaya kaydet
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RAW_DIR / "turkish_wiki.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts))

    print(f"\nVeri kaydedildi: {output_path}")
    print(f"  Makale sayısı: {len(texts):,}")
    print(f"  Toplam karakter: {total_chars:,}")
    print(f"  Dosya boyutu: {output_path.stat().st_size / 1024 / 1024:.1f} MB")

    return str(output_path)


def train_tokenizer(text_path: str, vocab_size: int = 8000) -> BPETokenizer:
    """Tokenizer'ı Türkçe veri üzerinde eğit."""
    print(f"\nTokenizer eğitimi başlıyor (vocab_size={vocab_size})...")

    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Pure Python BPE: 200K char istatistiksel olarak yeterli ve hızlı
    max_train_chars = 200_000
    if len(text) > max_train_chars:
        print(f"  Tokenizer eğitimi için ilk {max_train_chars/1e3:.0f}K karakter kullanılıyor")
        train_text = text[:max_train_chars]
    else:
        train_text = text

    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(train_text, verbose=True)

    # Özel token'ları ekle
    tok_config = TokenizerConfig()
    special = {}
    next_id = vocab_size
    for token_str in tok_config.special_tokens:
        special[token_str] = next_id
        next_id += 1
    tok._add_special_tokens(special)

    # Kaydet
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = PROCESSED_DIR / "tokenizer.json"
    tok.save(str(tok_path))

    return tok


def tokenize_data(
    text_path: str,
    tokenizer: BPETokenizer,
    context_length: int = 256,
    max_chars: int = 10_000_000,
):
    """
    Tüm metni token'la ve eğitim için hazır hale getir.

    LLM eğitiminde veri formatı:
    - Tüm metin token'lanır -> uzun bir ID listesi
    - Bu liste context_length + 1 boyutunda parçalara bölünür
    - Her parça: input = ilk context_length token, target = son context_length token
    - Yani input ve target 1 token kaydırılmış hali (next-token prediction)

    Örnek (context_length=4):
      tokens: [10, 20, 30, 40, 50, 60, 70]
      parça1: [10, 20, 30, 40, 50] -> input=[10,20,30,40], target=[20,30,40,50]
      parça2: [50, 60, 70, ...]    -> ...
    """
    print(f"\nVeri token'lanıyor...")

    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Büyük metinleri sınırla (pure Python encode yavaş)
    if len(text) > max_chars:
        print(f"  Metin {len(text)/1e6:.1f}MB -> {max_chars/1e6:.0f}MB ile sınırlandı")
        text = text[:max_chars]

    # Parça parça encode et (progress için)
    chunk_size = 100_000
    all_tokens = []
    for start in range(0, len(text), chunk_size):
        chunk = text[start:start + chunk_size]
        all_tokens.extend(tokenizer.encode(chunk))
        done = min(start + chunk_size, len(text))
        print(f"\r  Token'lanıyor: {done/len(text)*100:.0f}% ({len(all_tokens):,} token)", end="", flush=True)
    print()
    print(f"  Toplam token: {len(all_tokens):,}")

    # NumPy array'e çevir (uint16 yeterli, vocab < 65536)
    all_tokens = np.array(all_tokens, dtype=np.uint16)

    # Train/val split (%90/%10)
    split_idx = int(len(all_tokens) * 0.9)
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]

    print(f"  Eğitim token: {len(train_tokens):,}")
    print(f"  Doğrulama token: {len(val_tokens):,}")

    # Compression ratio
    text_bytes = len(text.encode("utf-8"))
    token_bytes = len(all_tokens) * 2  # uint16 = 2 byte
    print(f"  Sıkıştırma oranı: {text_bytes / token_bytes:.2f}x")

    # Kaydet
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(PROCESSED_DIR / "train_tokens.npy"), train_tokens)
    np.save(str(PROCESSED_DIR / "val_tokens.npy"), val_tokens)

    print(f"\n  Kaydedildi:")
    print(f"    {PROCESSED_DIR / 'train_tokens.npy'}")
    print(f"    {PROCESSED_DIR / 'val_tokens.npy'}")

    return train_tokens, val_tokens


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=10_000_000,
        help="Tokenization icin max karakter (V3 onerisi: 80_000_000)",
    )
    args = parser.parse_args()

    text_path = str(RAW_DIR / "turkish_wiki.txt")

    if not args.skip_download:
        text_path = download_turkish_data(max_samples=args.max_samples)

    tok = train_tokenizer(text_path, vocab_size=args.vocab_size)
    tokenize_data(text_path, tok, max_chars=args.max_chars)
