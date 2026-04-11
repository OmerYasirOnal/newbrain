"""
Turkce Veri Hazirlama - V4
==========================

Birden fazla Turkce metin kaynagini indirip, temizleyip, birlestiren
gelismis veri pipeline'i. V4 modeli (RoPE + SwiGLU + SDPA) icin.

Kaynaklar:
  1. Turkce Wikipedia (wikimedia/wikipedia 20231101.tr)
  2. Turkce OSCAR corpus (oscar-corpus/OSCAR-2301, tr)
  3. CulturaX Turkce (uonlp/CulturaX, tr)

Ozellikler:
  - Coklu kaynak destegi
  - Gelismis metin temizleme (duplicate, kisa paragraf, dil filtresi)
  - Belge sinir tokenlari (<BOS> ... <EOS>)
  - Istatistik kaydetme (JSON)
  - Artimsal veri ekleme (mevcut veriye yeni kaynak ekleme)

Cikti: data/raw/turkish_wiki.txt (geriye uyumlu)

Kullanim:
  python dataprep/prepare_data_v4.py
  python dataprep/prepare_data_v4.py --sources wiki oscar
  python dataprep/prepare_data_v4.py --sources wiki --append
  python dataprep/prepare_data_v4.py --max-chars-per-source 5000000
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Set

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
STATS_DIR = DATA_DIR / "stats"

# Geriye uyumlu cikti dosyasi
OUTPUT_FILE = RAW_DIR / "turkish_wiki.txt"
STATS_FILE = STATS_DIR / "data_stats_v4.json"

# Turkce'ye ozgu karakterler (dil tespiti icin)
TURKISH_CHARS = set("\u015f\u0131\u00e7\u011f\u00f6\u00fc\u015e\u0130\u00c7\u011e\u00d6\u00dc")

# Belge sinir tokenlari
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

# ============================================================
# Metin Temizleme
# ============================================================


def normalize_whitespace(text: str) -> str:
    """Fazla bosluklari ve satir sonlarini duzenle."""
    # Birden fazla boslugu teke indir
    text = re.sub(r"[^\S\n]+", " ", text)
    # 3+ satir sonunu 2'ye indir (paragraf ayirici)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Satir basi/sonu bosluklari temizle
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return text.strip()


def remove_urls(text: str) -> str:
    """URL'leri kaldir."""
    return re.sub(r"https?://\S+", "", text)


def remove_html_tags(text: str) -> str:
    """Basit HTML tag'lerini kaldir."""
    return re.sub(r"<[^>]+>", "", text)


def is_likely_turkish(text: str, threshold: float = 0.002) -> bool:
    """
    Basit Turkce dil tespiti.

    Turkce'ye ozgu karakterlerin (ş, ı, ç, ğ, ö, ü) oranina bakar.
    threshold=0.002 -> metnin en az %0.2'si Turkce-ozel karakter olmali.
    Bu oran kasitli olarak dusuk tutulmus: Wikipedia'da bircok Turkce makale
    matematik, bilim, vs. icerdigi icin ozel karakter orani dusuk olabilir.
    """
    if len(text) < 50:
        return False
    lower = text.lower()
    turkish_count = sum(1 for c in lower if c in TURKISH_CHARS)
    ratio = turkish_count / len(lower)
    return ratio >= threshold


def clean_paragraph(text: str) -> str:
    """Tek bir paragrafi temizle."""
    text = remove_urls(text)
    text = remove_html_tags(text)
    text = normalize_whitespace(text)
    return text


def clean_document(text: str, min_paragraph_chars: int = 50) -> Optional[str]:
    """
    Bir belgeyi temizle.

    - Paragraflara ayir
    - Kisa paragraflari at (< min_paragraph_chars)
    - URL ve HTML temizle
    - Bosluklari normalize et
    - Turkce olmayan icerige filtrele

    None doner eger belge tamamen atildiysa.
    """
    # Paragraf ayirma
    paragraphs = text.split("\n\n")
    cleaned = []

    for para in paragraphs:
        para = clean_paragraph(para)

        # Cok kisa paragraflari at
        if len(para) < min_paragraph_chars:
            continue

        cleaned.append(para)

    if not cleaned:
        return None

    result = "\n\n".join(cleaned)

    # Turkce dil kontrolu (tum belge uzerinde)
    if not is_likely_turkish(result):
        return None

    return result


def deduplicate_paragraphs(text: str) -> str:
    """
    Tekrarlanan paragraflari kaldir.

    Hash tabanli: her paragrafin SHA-256 hash'ini tutar,
    ayni hash'e sahip ikinci paragraf atilir.
    """
    paragraphs = text.split("\n\n")
    seen: Set[str] = set()
    unique = []

    for para in paragraphs:
        para_stripped = para.strip()
        if not para_stripped:
            continue
        h = hashlib.sha256(para_stripped.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(para_stripped)

    return "\n\n".join(unique)


# ============================================================
# Veri Kaynaklari
# ============================================================


def download_wikipedia(max_samples: int = 100_000, max_chars: int = 50_000_000) -> List[str]:
    """
    Turkce Wikipedia'yi indir.

    Args:
        max_samples: Maksimum makale sayisi
        max_chars: Maksimum toplam karakter (erken durdurma)

    Returns:
        Temizlenmis belge listesi
    """
    from datasets import load_dataset

    print("\n[Wiki] Turkce Wikipedia indiriliyor...")
    print("  (Ilk seferde biraz zaman alabilir)\n")

    try:
        dataset = load_dataset(
            "wikimedia/wikipedia",
            "20231101.tr",
            split="train",
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"  [HATA] Wikipedia indirilemedi: {e}")
        return []

    print(f"  Toplam makale: {len(dataset):,}")

    documents = []
    total_chars = 0
    skipped_short = 0
    skipped_lang = 0

    for i, item in enumerate(dataset):
        if i >= max_samples:
            break
        if total_chars >= max_chars:
            print(f"  Karakter limitine ulasildi ({max_chars:,}), durduruluyor.")
            break

        text = item.get("text", "").strip()
        cleaned = clean_document(text)

        if cleaned is None:
            if len(text) < 50:
                skipped_short += 1
            else:
                skipped_lang += 1
            continue

        documents.append(cleaned)
        total_chars += len(cleaned)

        if (i + 1) % 10000 == 0:
            print(f"  Islenen: {i + 1:,} makale, {len(documents):,} kabul, {total_chars:,} karakter")

    print("\n  [Wiki] Sonuc:")
    print(f"    Kabul edilen: {len(documents):,}")
    print(f"    Kisa atlanan: {skipped_short:,}")
    print(f"    Dil atlanan:  {skipped_lang:,}")
    print(f"    Toplam karakter: {total_chars:,}")

    return documents


def download_oscar(max_samples: int = 100_000, max_chars: int = 50_000_000) -> List[str]:
    """
    OSCAR corpus'tan Turkce veri indir.
    OSCAR buyuk olcekli bir web corpus'tur, kimlik dogrulama gerektirebilir.
    Erisilemezse bos liste doner.

    Args:
        max_samples: Maksimum ornek sayisi
        max_chars: Maksimum toplam karakter

    Returns:
        Temizlenmis belge listesi
    """
    from datasets import load_dataset

    print("\n[OSCAR] Turkce OSCAR corpus indiriliyor...")

    try:
        dataset = load_dataset(
            "oscar-corpus/OSCAR-2301",
            language="tr",
            split="train",
            streaming=True,
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"  [UYARI] OSCAR indirilemedi (kimlik dogrulama gerekebilir): {e}")
        print("  Atlanıyor...")
        return []

    documents = []
    total_chars = 0
    processed = 0

    try:
        for item in dataset:
            if processed >= max_samples:
                break
            if total_chars >= max_chars:
                print(f"  Karakter limitine ulasildi ({max_chars:,}), durduruluyor.")
                break

            text = item.get("text", "").strip()
            cleaned = clean_document(text)

            if cleaned is None:
                processed += 1
                continue

            documents.append(cleaned)
            total_chars += len(cleaned)
            processed += 1

            if processed % 10000 == 0:
                print(f"  Islenen: {processed:,}, kabul: {len(documents):,}, karakter: {total_chars:,}")
    except Exception as e:
        print(f"  [UYARI] OSCAR isleme hatasi: {e}")

    print("\n  [OSCAR] Sonuc:")
    print(f"    Kabul edilen: {len(documents):,}")
    print(f"    Toplam karakter: {total_chars:,}")

    return documents


def download_culturax(max_samples: int = 100_000, max_chars: int = 50_000_000) -> List[str]:
    """
    CulturaX corpus'tan Turkce veri indir.
    CulturaX cok dilli, temizlenmis bir web corpus'tur.
    Erisilemezse bos liste doner.

    Args:
        max_samples: Maksimum ornek sayisi
        max_chars: Maksimum toplam karakter

    Returns:
        Temizlenmis belge listesi
    """
    from datasets import load_dataset

    print("\n[CulturaX] Turkce CulturaX corpus indiriliyor...")

    try:
        dataset = load_dataset(
            "uonlp/CulturaX",
            "tr",
            split="train",
            streaming=True,
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"  [UYARI] CulturaX indirilemedi: {e}")
        print("  Atlaniyor...")
        return []

    documents = []
    total_chars = 0
    processed = 0

    try:
        for item in dataset:
            if processed >= max_samples:
                break
            if total_chars >= max_chars:
                print(f"  Karakter limitine ulasildi ({max_chars:,}), durduruluyor.")
                break

            text = item.get("text", "").strip()
            cleaned = clean_document(text)

            if cleaned is None:
                processed += 1
                continue

            documents.append(cleaned)
            total_chars += len(cleaned)
            processed += 1

            if processed % 10000 == 0:
                print(f"  Islenen: {processed:,}, kabul: {len(documents):,}, karakter: {total_chars:,}")
    except Exception as e:
        print(f"  [UYARI] CulturaX isleme hatasi: {e}")

    print("\n  [CulturaX] Sonuc:")
    print(f"    Kabul edilen: {len(documents):,}")
    print(f"    Toplam karakter: {total_chars:,}")

    return documents


# Kaynak fonksiyonlari registry
SOURCE_REGISTRY = {
    "wiki": ("Turkce Wikipedia", download_wikipedia),
    "oscar": ("OSCAR Corpus (TR)", download_oscar),
    "culturax": ("CulturaX (TR)", download_culturax),
}


# ============================================================
# Birlestirme ve Kaydetme
# ============================================================


def format_with_boundaries(documents: List[str]) -> str:
    """
    Belgeleri <BOS> ... <EOS> sinirlariyla formatla.

    Her belge:
      <BOS>
      belge metni
      <EOS>

    seklinde yazilir. Bu, modelin belge sinirlarini ogrenmesini saglar.
    """
    formatted_parts = []
    for doc in documents:
        formatted_parts.append(f"{BOS_TOKEN}\n{doc}\n{EOS_TOKEN}")
    return "\n\n".join(formatted_parts)


def compute_statistics(documents: List[str], source_stats: dict) -> dict:
    """
    Veri istatistiklerini hesapla.

    Args:
        documents: Tum belgeler
        source_stats: Kaynak bazinda istatistikler

    Returns:
        Istatistik sozlugu
    """
    if not documents:
        return {
            "total_documents": 0,
            "total_chars": 0,
            "avg_doc_length": 0,
            "median_doc_length": 0,
            "min_doc_length": 0,
            "max_doc_length": 0,
            "unique_words_sample": 0,
            "sources": source_stats,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    doc_lengths = [len(d) for d in documents]
    total_chars = sum(doc_lengths)
    sorted_lengths = sorted(doc_lengths)
    median_idx = len(sorted_lengths) // 2

    # Kelime cesitliligi icin orneklem (tum veri cok yavas olabilir)
    sample_text = " ".join(documents[:1000])
    words = sample_text.lower().split()
    unique_words = len(set(words))

    # Karakter dagilimi (Turkce ozel karakterler)
    char_counter = Counter()
    sample_for_chars = " ".join(documents[:500])
    for c in sample_for_chars.lower():
        if c in TURKISH_CHARS:
            char_counter[c] += 1

    stats = {
        "total_documents": len(documents),
        "total_chars": total_chars,
        "total_chars_human": f"{total_chars / 1e6:.1f}M",
        "avg_doc_length": int(total_chars / len(documents)),
        "median_doc_length": sorted_lengths[median_idx],
        "min_doc_length": sorted_lengths[0],
        "max_doc_length": sorted_lengths[-1],
        "unique_words_sample": unique_words,
        "turkish_char_distribution": dict(char_counter.most_common()),
        "sources": source_stats,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    return stats


def save_output(
    documents: List[str],
    source_stats: dict,
    output_path: Path,
    append: bool = False,
) -> dict:
    """
    Belgeleri dosyaya kaydet ve istatistikleri dondur.

    Args:
        documents: Temizlenmis belgeler
        source_stats: Kaynak bazinda istatistikler
        output_path: Cikti dosya yolu
        append: True ise mevcut dosyaya ekle

    Returns:
        Istatistik sozlugu
    """
    if not documents:
        print("\n[UYARI] Kaydedilecek belge yok!")
        return {}

    # Belge sinirlariyla formatla
    formatted = format_with_boundaries(documents)

    # Tekrarlanan paragraflari kaldir (kaynaklar arasi)
    print("\nTekrarlanan paragraflar kaldiriliyor...")
    before_len = len(formatted)
    formatted = deduplicate_paragraphs(formatted)
    after_len = len(formatted)
    dedup_removed = before_len - after_len
    if dedup_removed > 0:
        print(f"  Kaldirilan: {dedup_removed:,} karakter ({dedup_removed / before_len * 100:.1f}%)")

    # Kaydet
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if append and output_path.exists():
        # Mevcut dosyaya eklerken bosluk birak
        with open(output_path, "a", encoding="utf-8") as f:
            f.write("\n\n" + formatted)
        print(f"\nVeri eklendi: {output_path}")
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(formatted)
        print(f"\nVeri kaydedildi: {output_path}")

    file_size = output_path.stat().st_size
    print(f"  Dosya boyutu: {file_size / 1024 / 1024:.1f} MB")

    # Istatistikleri hesapla ve kaydet
    stats = compute_statistics(documents, source_stats)
    stats["output_file"] = str(output_path)
    stats["output_size_mb"] = round(file_size / 1024 / 1024, 1)
    stats["dedup_removed_chars"] = dedup_removed
    stats["append_mode"] = append

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"  Istatistikler: {STATS_FILE}")

    return stats


def print_statistics(stats: dict):
    """Istatistikleri guzel formatla yazdir."""
    if not stats:
        return

    print("\n" + "=" * 60)
    print("  V4 Veri Pipeline Istatistikleri")
    print("=" * 60)
    print(f"\n  Toplam belge:       {stats['total_documents']:,}")
    print(f"  Toplam karakter:    {stats['total_chars']:,} ({stats.get('total_chars_human', '?')})")
    print(f"  Dosya boyutu:       {stats.get('output_size_mb', '?')} MB")
    print(f"  Ort. belge uzunlugu: {stats['avg_doc_length']:,} karakter")
    print(f"  Medyan uzunluk:     {stats['median_doc_length']:,} karakter")
    print(f"  Min/Max:            {stats['min_doc_length']:,} / {stats['max_doc_length']:,}")
    print(f"  Benzersiz kelime (orneklem): {stats['unique_words_sample']:,}")
    print(f"  Dedup kaldirilan:   {stats.get('dedup_removed_chars', 0):,} karakter")

    if stats.get("sources"):
        print("\n  Kaynaklar:")
        for name, info in stats["sources"].items():
            print(f"    {name}: {info['documents']:,} belge, {info['chars']:,} karakter")

    if stats.get("turkish_char_distribution"):
        print("\n  Turkce karakter dagilimi (orneklem):")
        for char, count in list(stats["turkish_char_distribution"].items())[:6]:
            print(f"    '{char}': {count:,}")

    print(f"\n  Zaman: {stats.get('timestamp', '?')}")
    print("=" * 60)


# ============================================================
# Ana Fonksiyon
# ============================================================


def run_pipeline(
    sources: List[str],
    max_samples_per_source: int = 100_000,
    max_chars_per_source: int = 50_000_000,
    output_path: Optional[Path] = None,
    append: bool = False,
):
    """
    V4 veri pipeline'ini calistir.

    Args:
        sources: Kaynak isimleri listesi (ornegin ["wiki", "oscar", "culturax"])
        max_samples_per_source: Kaynak basina maksimum ornek
        max_chars_per_source: Kaynak basina maksimum karakter
        output_path: Cikti dosya yolu (varsayilan: data/raw/turkish_wiki.txt)
        append: Mevcut dosyaya ekle
    """
    if output_path is None:
        output_path = OUTPUT_FILE

    print("=" * 60)
    print("  newBrain V4 - Turkce Veri Pipeline")
    print("=" * 60)
    print(f"\n  Kaynaklar: {', '.join(sources)}")
    print(f"  Kaynak basina max ornek: {max_samples_per_source:,}")
    print(f"  Kaynak basina max karakter: {max_chars_per_source:,}")
    print(f"  Cikti: {output_path}")
    print(f"  Mod: {'Ekle (append)' if append else 'Yeni yazma'}")

    all_documents: List[str] = []
    source_stats: dict = {}
    start_time = time.time()

    for source_key in sources:
        if source_key not in SOURCE_REGISTRY:
            print(f"\n[HATA] Bilinmeyen kaynak: {source_key}")
            print(f"  Mevcut kaynaklar: {', '.join(SOURCE_REGISTRY.keys())}")
            continue

        source_name, download_fn = SOURCE_REGISTRY[source_key]
        print(f"\n{'─' * 50}")
        print(f"  Kaynak: {source_name}")
        print(f"{'─' * 50}")

        docs = download_fn(
            max_samples=max_samples_per_source,
            max_chars=max_chars_per_source,
        )

        if docs:
            doc_chars = sum(len(d) for d in docs)
            source_stats[source_name] = {
                "documents": len(docs),
                "chars": doc_chars,
            }
            all_documents.extend(docs)
        else:
            source_stats[source_name] = {
                "documents": 0,
                "chars": 0,
                "note": "Veri indirilemedi veya erisilemiyor",
            }

    elapsed = time.time() - start_time
    print(f"\n\nIndirme ve temizleme suresi: {elapsed:.0f} saniye")

    if not all_documents:
        print("\n[HATA] Hicbir kaynaktan veri alinamadi!")
        return

    print(f"\nToplam temiz belge: {len(all_documents):,}")

    # Kaydet ve istatistikleri al
    stats = save_output(all_documents, source_stats, output_path, append=append)
    print_statistics(stats)

    return stats


# ============================================================
# CLI
# ============================================================


def main():
    parser = argparse.ArgumentParser(
        description="newBrain V4 - Turkce Veri Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ornekler:
  # Sadece Wikipedia (hizli, varsayilan)
  python dataprep/prepare_data_v4.py --sources wiki

  # Wikipedia + OSCAR
  python dataprep/prepare_data_v4.py --sources wiki oscar

  # Tum kaynaklar
  python dataprep/prepare_data_v4.py --sources wiki oscar culturax

  # Mevcut veriye ekleme
  python dataprep/prepare_data_v4.py --sources oscar --append

  # Kucuk veri (test icin)
  python dataprep/prepare_data_v4.py --sources wiki --max-samples 1000 --max-chars 1000000

Mevcut kaynaklar: wiki, oscar, culturax
        """,
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["wiki"],
        choices=list(SOURCE_REGISTRY.keys()),
        help="Kullanilacak veri kaynaklari (varsayilan: wiki)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100_000,
        help="Kaynak basina max ornek sayisi (varsayilan: 100000)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=50_000_000,
        help="Kaynak basina max karakter (varsayilan: 50M)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Cikti dosya yolu (varsayilan: data/raw/turkish_wiki.txt)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Mevcut dosyaya ekle (artimsal veri ekleme)",
    )

    args = parser.parse_args()

    output_path = Path(args.output) if args.output else None

    run_pipeline(
        sources=args.sources,
        max_samples_per_source=args.max_samples,
        max_chars_per_source=args.max_chars,
        output_path=output_path,
        append=args.append,
    )


if __name__ == "__main__":
    main()
