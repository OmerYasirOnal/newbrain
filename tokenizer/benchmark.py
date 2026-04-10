"""
Tokenizer hiz benchmark'i ve Turkce morfoloji kalite kontrolu.
Calistir: python -m tokenizer.benchmark
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tokenizer.tokenizer import BPETokenizer

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_TOK = PROJECT_ROOT / "data" / "processed" / "tokenizer.json"

TURKISH_SAMPLES = [
    "evlerimizden",
    "gitmeyeceklerdi",
    "Istanbulluların",
    "bilgisayarlarımızdaymış",
    "yenileştirilmiştik",
]


def benchmark_encode(tok: BPETokenizer, text: str, rounds: int = 50) -> float:
    t0 = time.perf_counter()
    for _ in range(rounds):
        tok.encode(text)
    return (time.perf_counter() - t0) / rounds


def morfologi_raporu(tok: BPETokenizer) -> None:
    print("\n--- Turkce morfoloji (token sayisi / ornek) ---")
    for s in TURKISH_SAMPLES:
        ids = tok.encode(s)
        dec = tok.decode(ids)
        ok = "OK" if dec.replace(" ", "") == s.replace(" ", "") else "fark"
        print(f"  {s!r} -> {len(ids)} token, decode={dec!r} [{ok}]")


def main():
    path = DEFAULT_TOK
    if not path.exists():
        path = PROJECT_ROOT / "data" / "processed_v2" / "tokenizer.json"
    if not path.exists():
        print("Tokenizer bulunamadi; once veri hazirlayin.")
        return 1

    tok = BPETokenizer()
    tok.load(str(path))

    blob = (PROJECT_ROOT / "data" / "raw" / "turkish_wiki.txt")
    sample = "Merhaba dunya. " * 200
    if blob.exists():
        sample = blob.read_text(encoding="utf-8", errors="ignore")[:200_000]

    sec = benchmark_encode(tok, sample)
    print(f"Tokenizer: {path}")
    print(f"BPETokenizer encode (~{len(sample)} char): {sec*1000:.2f} ms/iter (50 iter)")
    morfologi_raporu(tok)
    print("\nNot: sentencepiece/tiktoken karsilastirmasi icin opsiyonel paketler gerekir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
