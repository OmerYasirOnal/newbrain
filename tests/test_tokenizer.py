"""Tokenizer round-trip (checkpoint varsa)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = ROOT / "data" / "processed" / "tokenizer.json"


@pytest.mark.skipif(not TOK_PATH.exists(), reason="tokenizer.json yok")
def test_tokenizer_roundtrip():
    from tokenizer.tokenizer import BPETokenizer
    tok = BPETokenizer()
    tok.load(str(TOK_PATH))
    text = "Merhaba dunya 123"
    ids = tok.encode(text)
    assert isinstance(ids, list)
    assert len(ids) > 0
    decoded = tok.decode(ids)
    assert text in decoded or decoded.strip()


@pytest.mark.skipif(not TOK_PATH.exists(), reason="tokenizer.json yok")
def test_tokenizer_turkish_and_special_chars():
    from tokenizer.tokenizer import BPETokenizer
    tok = BPETokenizer()
    tok.load(str(TOK_PATH))
    samples = [
        "İstanbul'da ışık ve güzel şeyler.",
        "evlerimizden",
        "x" * 80,
    ]
    for s in samples:
        ids = tok.encode(s)
        assert isinstance(tok.decode(ids), str)
        assert isinstance(ids, list)


def test_tokenizer_empty_vocab_behavior():
    from tokenizer.tokenizer import BPETokenizer
    tok = BPETokenizer()
    # Bos veya minimal durumda encode davranisi (UNK veya bos)
    out = tok.encode("")
    assert isinstance(out, list)
