"""
BPE (Byte Pair Encoding) Tokenizer - Sıfırdan
==============================================

LLM'ler metni doğrudan işleyemez. Metni sayısal token'lara çevirmemiz gerekir.
Bu dosyada GPT-2'nin kullandığı BPE algoritmasını sıfırdan yazıyoruz.

BPE Algoritması:
1. Metni UTF-8 byte'larına çevir (256 temel token)
2. En sık yan yana gelen byte çiftini bul
3. Bu çifti yeni bir token olarak birleştir (merge)
4. İstenen vocab boyutuna ulaşana kadar tekrarla

Optimizasyon: Aynı kelimeler tekrar tekrar geçer. Bu yüzden
benzersiz kelimeleri frekanslarıyla birlikte tutarız.
"merhaba" 500 kez geçiyorsa, 1 kez işleyip 500 ile çarparız.
"""
import regex
import json
import time
from pathlib import Path
from collections import Counter


GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def merge_pair(token_ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Bir token listesinde belirli bir çifti yeni ID ile değiştir."""
    result = []
    i = 0
    while i < len(token_ids):
        if i < len(token_ids) - 1 and token_ids[i] == pair[0] and token_ids[i + 1] == pair[1]:
            result.append(new_id)
            i += 2
        else:
            result.append(token_ids[i])
            i += 1
    return result


class BPETokenizer:
    """
    Byte Pair Encoding Tokenizer.

    Optimizasyon: Frekans ağırlıklı eğitim.
    Benzersiz kelime sayısı toplam kelime sayısından çok daha az.
    500K metin -> ~300K kelime ama ~30K benzersiz kelime.
    10x hızlanma sağlar.
    """

    def __init__(self, vocab_size: int = 8000):
        assert vocab_size >= 256, "Vocab en az 256 olmalı (temel byte'lar)"
        self.vocab_size = vocab_size
        self.merge_rules: list[tuple[tuple[int, int], int]] = []
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.pattern = regex.compile(GPT2_SPLIT_PATTERN)

    def train(self, text: str, verbose: bool = True):
        """
        Frekans ağırlıklı BPE eğitimi.
        Benzersiz kelimeleri frekanslarıyla birlikte tutar -> 10x hızlı.
        """
        num_merges = self.vocab_size - 256
        start_time = time.time()

        chunks = self.pattern.findall(text)

        # Benzersiz chunk'ları ve frekanslarını say
        chunk_freq: dict[tuple[int, ...], int] = {}
        for chunk in chunks:
            key = tuple(chunk.encode("utf-8"))
            chunk_freq[key] = chunk_freq.get(key, 0) + 1

        # tuple -> list dönüşümü (merge için değiştirilebilir olmalı)
        word_freqs: list[tuple[list[int], int]] = [
            (list(word), freq) for word, freq in chunk_freq.items()
        ]

        if verbose:
            total_tokens = sum(len(w) * f for w, f in word_freqs)
            print(f"Eğitim başlıyor:")
            print(f"  Toplam chunk:    {len(chunks):,}")
            print(f"  Benzersiz chunk: {len(word_freqs):,}")
            print(f"  Toplam token:    {total_tokens:,}")
            print(f"  Yapılacak merge: {num_merges:,}")
            print()

        for i in range(num_merges):
            # Frekans ağırlıklı pair sayımı
            pair_counts: Counter = Counter()
            for word, freq in word_freqs:
                for j in range(len(word) - 1):
                    pair_counts[(word[j], word[j + 1])] += freq

            if not pair_counts:
                if verbose:
                    print(f"  Merge {i}: Daha fazla çift yok, durduruluyor.")
                break

            best_pair = pair_counts.most_common(1)[0][0]
            best_count = pair_counts[best_pair]

            if best_count < 2:
                if verbose:
                    print(f"  Merge {i}: Minimum frekansa ulaşıldı, durduruluyor.")
                break

            new_id = 256 + i
            self.merge_rules.append((best_pair, new_id))
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Sadece benzersiz kelimelerde merge yap
            new_word_freqs = []
            for word, freq in word_freqs:
                merged = merge_pair(word, best_pair, new_id)
                new_word_freqs.append((merged, freq))
            word_freqs = new_word_freqs

            if verbose and (i < 5 or i % 500 == 0 or i == num_merges - 1):
                token_str = self.vocab[new_id].decode("utf-8", errors="replace")
                elapsed = time.time() - start_time
                print(
                    f"  Merge {i:>5}/{num_merges}: "
                    f"'{token_str}' (frekans: {best_count:,}) "
                    f"[{elapsed:.1f}s]"
                )

        if verbose:
            elapsed = time.time() - start_time
            final_total = sum(len(w) * f for w, f in word_freqs)
            print(f"\nEğitim tamamlandı! ({elapsed:.1f}s)")
            print(f"  Vocab boyutu: {len(self.vocab):,}")
            print(f"  Merge sayısı: {len(self.merge_rules):,}")
            print(f"  Toplam token: {final_total:,}")

    def _add_special_tokens(self, tokens: dict[str, int]):
        for token_str, token_id in tokens.items():
            self.special_tokens[token_str] = token_id
            self.vocab[token_id] = token_str.encode("utf-8")

    def encode(self, text: str) -> list[int]:
        """
        Metni token ID listesine çevir.
        Optimized: merge kurallarını hash map'te tutar,
        sadece mevcut pair'leri uygular.
        """
        if not hasattr(self, "_merge_map"):
            self._merge_map = {pair: new_id for pair, new_id in self.merge_rules}

        chunks = self.pattern.findall(text)
        all_ids = []

        for chunk in chunks:
            ids = list(chunk.encode("utf-8"))
            while len(ids) >= 2:
                # Mevcut pair'ler arasında en düşük merge index'li olanı bul
                best_pair = None
                best_idx = float("inf")
                for j in range(len(ids) - 1):
                    pair = (ids[j], ids[j + 1])
                    if pair in self._merge_map:
                        # merge_rules sıralı, düşük index = öncelikli
                        rule_idx = self._merge_map[pair]
                        if rule_idx < best_idx:
                            best_idx = rule_idx
                            best_pair = pair
                if best_pair is None:
                    break
                ids = merge_pair(ids, best_pair, self._merge_map[best_pair])
            all_ids.extend(ids)

        return all_ids

    def decode(self, ids: list[int]) -> str:
        """Token ID listesini metne geri çevir."""
        byte_pieces = []
        for id in ids:
            if id in self.vocab:
                byte_pieces.append(self.vocab[id])
            else:
                for token_str, token_id in self.special_tokens.items():
                    if token_id == id:
                        byte_pieces.append(token_str.encode("utf-8"))
                        break
                else:
                    byte_pieces.append(b"<?>")
        return b"".join(byte_pieces).decode("utf-8", errors="replace")

    def save(self, path: str):
        data = {
            "vocab_size": self.vocab_size,
            "merge_rules": [
                {"pair": list(pair), "new_id": new_id}
                for pair, new_id in self.merge_rules
            ],
            "special_tokens": self.special_tokens,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Tokenizer kaydedildi: {path}")

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab_size = data["vocab_size"]
        self.merge_rules = [
            (tuple(rule["pair"]), rule["new_id"])
            for rule in data["merge_rules"]
        ]
        self.special_tokens = data.get("special_tokens", {})
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair, new_id in self.merge_rules:
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        for token_str, token_id in self.special_tokens.items():
            self.vocab[token_id] = token_str.encode("utf-8")
        print(f"Tokenizer yüklendi: {path} (vocab: {len(self.vocab):,})")


if __name__ == "__main__":
    print("=" * 60)
    print("  BPE Tokenizer Demo")
    print("=" * 60)

    test_text = """
    Türkiye'nin başkenti Ankara'dır. İstanbul ise en büyük şehridir.
    Türk dili, Ural-Altay dil ailesine aittir. Türkçe'de ş, ğ, ü, ö, ç, ı
    gibi özel karakterler bulunur. Bu karakterler UTF-8 kodlamasında birden
    fazla byte ile temsil edilir.

    Yapay zeka, bilgisayar biliminin en heyecan verici alanlarından biridir.
    Derin öğrenme ve büyük dil modelleri, son yıllarda muazzam gelişmeler
    göstermiştir. Transformer mimarisi, dikkat mekanizması sayesinde uzun
    metinlerdeki ilişkileri yakalayabilir.
    """

    tok = BPETokenizer(vocab_size=350)
    tok.train(test_text, verbose=True)

    print("\n" + "=" * 60)
    print("  Encode / Decode Testi")
    print("=" * 60)

    for sentence in ["Merhaba dünya!", "Yapay zeka çok güzel.", "İstanbul'da hava güneşli."]:
        ids = tok.encode(sentence)
        decoded = tok.decode(ids)
        print(f"\n  '{sentence}' -> {len(ids)} token")
        assert decoded == sentence, f"HATA: '{decoded}' != '{sentence}'"
        print(f"  Doğrulama OK")
