from __future__ import annotations  # Python 3.9 uyumlulugu
"""
newBrain Model Evaluation
=========================

Kapsamli model degerlendirme araci:
  1. Perplexity hesaplama (validation set uzerinde)
  2. Uretim kalitesi metrikleri (diversity, repetition, ortalama uzunluk)
  3. Iki checkpoint karsilastirmasi (perplexity + uretim kalitesi)
  4. Hiz benchmark (token/sn, bellek kullanimi)

Kullanim:
  python evaluate.py --checkpoint checkpoints/best_model_v4.pt --tokenizer data/processed_v4/tokenizer.json
  python evaluate.py --compare checkpoints/best_model_v4.pt checkpoints/best_model_v4_ema.pt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import ModelConfigV4
from model.gpt import GPTV4
from tokenizer.tokenizer import BPETokenizer

# ============================================================
#  Yardimci fonksiyonlar
# ============================================================

def select_device() -> str:
    """Uygun cihazi sec."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_checkpoint(checkpoint_path: str, device: str) -> tuple[GPTV4, ModelConfigV4, dict]:
    """Checkpoint'ten model yukle, meta bilgileri dondur."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["model_config"]
    model = GPTV4(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    meta = {
        "global_step": checkpoint.get("global_step", "?"),
        "val_loss": checkpoint.get("val_loss", "?"),
        "epoch": checkpoint.get("epoch", "?"),
    }
    return model, config, meta


def load_tokenizer(tokenizer_path: str) -> BPETokenizer:
    """Tokenizer'i yukle."""
    tok = BPETokenizer()
    tok.load(tokenizer_path)
    return tok


def load_val_tokens(data_dir: str) -> np.ndarray:
    """val_tokens.npy dosyasini yukle."""
    val_path = os.path.join(data_dir, "val_tokens.npy")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"Validation token dosyasi bulunamadi: {val_path}")
    return np.load(val_path)


def sync_device(device: str):
    """GPU senkronizasyonu (MPS / CUDA)."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


# ============================================================
#  1. Perplexity Hesaplama
# ============================================================

@torch.no_grad()
def compute_perplexity(
    model: GPTV4,
    val_tokens: np.ndarray,
    config: ModelConfigV4,
    device: str,
    batch_size: int = 8,
    stride: int | None = None,
) -> dict:
    """
    Validation seti uzerinde per-token perplexity hesapla.

    Sliding window yaklasimi: context_length uzunlugunda parcalar
    uzerinde cross-entropy loss hesaplanir, ardindan exp(avg_loss)
    ile perplexity elde edilir.

    Ayrica parca bazinda perplexity dagilimi dondurur.
    """
    model.eval()
    ctx = config.context_length
    if stride is None:
        stride = ctx

    tokens = torch.tensor(val_tokens, dtype=torch.long)
    n_tokens = len(tokens)

    total_loss = 0.0
    total_count = 0
    doc_perplexities = []

    # Parcalara bol
    starts = list(range(0, n_tokens - ctx, stride))
    # Batch olarak isle
    for batch_start in range(0, len(starts), batch_size):
        batch_indices = starts[batch_start : batch_start + batch_size]
        input_batch = []
        target_batch = []
        for s in batch_indices:
            chunk = tokens[s : s + ctx + 1]
            if len(chunk) < ctx + 1:
                continue
            input_batch.append(chunk[:-1])
            target_batch.append(chunk[1:])

        if not input_batch:
            continue

        x = torch.stack(input_batch).to(device)   # (B, ctx)
        y = torch.stack(target_batch).to(device)   # (B, ctx)

        logits, _ = model(x)
        # Per-sample loss
        B, T, V = logits.shape
        for i in range(B):
            loss_i = F.cross_entropy(logits[i], y[i], reduction="mean")
            ppl_i = math.exp(min(loss_i.item(), 20.0))
            doc_perplexities.append(ppl_i)

        # Toplam loss (token agirligi)
        loss = F.cross_entropy(
            logits.view(-1, V),
            y.view(-1),
            reduction="sum",
        )
        total_loss += loss.item()
        total_count += B * T

    avg_loss = total_loss / max(total_count, 1)
    total_ppl = math.exp(min(avg_loss, 20.0))

    ppl_arr = np.array(doc_perplexities)
    return {
        "total_perplexity": total_ppl,
        "avg_loss": avg_loss,
        "total_tokens": total_count,
        "num_chunks": len(doc_perplexities),
        "ppl_mean": float(ppl_arr.mean()) if len(ppl_arr) > 0 else 0.0,
        "ppl_std": float(ppl_arr.std()) if len(ppl_arr) > 0 else 0.0,
        "ppl_min": float(ppl_arr.min()) if len(ppl_arr) > 0 else 0.0,
        "ppl_max": float(ppl_arr.max()) if len(ppl_arr) > 0 else 0.0,
        "ppl_median": float(np.median(ppl_arr)) if len(ppl_arr) > 0 else 0.0,
    }


# ============================================================
#  2. Uretim Kalitesi Metrikleri
# ============================================================

TURKISH_PROMPTS = [
    "Turkiye",
    "Istanbul",
    "Bilim ve",
    "Futbol",
    "Tarihte",
]


@torch.no_grad()
def evaluate_generation(
    model: GPTV4,
    tokenizer: BPETokenizer,
    device: str,
    prompts: list[str] | None = None,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float | None = 0.95,
    num_samples_per_prompt: int = 1,
) -> dict:
    """
    Uretim kalitesi metriklerini hesapla:
      - Token diversity: unique tokens / total tokens
      - Repetition rate: ardisik tekrar eden token oranlari
      - Ortalama uretim uzunlugu (token)
    """
    model.eval()
    if prompts is None:
        prompts = TURKISH_PROMPTS

    all_samples = []
    all_token_ids = []

    for prompt in prompts:
        for _ in range(num_samples_per_prompt):
            input_ids = tokenizer.encode(prompt)
            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
            output_ids = model.generate(
                input_tensor,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            generated_ids = output_ids[0].tolist()
            generated_text = tokenizer.decode(generated_ids)
            # Sadece yeni uretilen token'lar
            new_ids = generated_ids[len(input_ids):]
            all_token_ids.append(new_ids)
            all_samples.append({
                "prompt": prompt,
                "text": generated_text,
                "num_tokens": len(new_ids),
                "token_ids": new_ids,
            })

    # Metrik hesapla
    diversities = []
    repetition_rates = []
    lengths = []

    for sample in all_samples:
        ids = sample["token_ids"]
        lengths.append(len(ids))
        if len(ids) > 0:
            diversities.append(len(set(ids)) / len(ids))
        else:
            diversities.append(0.0)
        # Repetition: ardisik ayni token ciftleri
        if len(ids) > 1:
            repeats = sum(1 for i in range(1, len(ids)) if ids[i] == ids[i - 1])
            repetition_rates.append(repeats / (len(ids) - 1))
        else:
            repetition_rates.append(0.0)

    return {
        "samples": all_samples,
        "avg_diversity": float(np.mean(diversities)),
        "avg_repetition_rate": float(np.mean(repetition_rates)),
        "avg_length": float(np.mean(lengths)),
        "num_samples": len(all_samples),
    }


def save_samples(samples: list[dict], output_path: str):
    """Uretilen ornekleri dosyaya kaydet."""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, s in enumerate(samples):
            f.write(f"{'='*60}\n")
            f.write(f"Ornek {i+1} | Prompt: \"{s['prompt']}\" | Tokens: {s['num_tokens']}\n")
            f.write(f"{'='*60}\n")
            f.write(s["text"])
            f.write("\n\n")
    print(f"  Ornekler kaydedildi: {output_path}")


# ============================================================
#  3. Model Karsilastirma
# ============================================================

def compare_models(
    ckpt_a_path: str,
    ckpt_b_path: str,
    tokenizer_path: str,
    device: str,
    val_tokens: np.ndarray | None = None,
    data_dir: str | None = None,
) -> dict:
    """Iki checkpoint'i perplexity ve uretim kalitesi acisindan karsilastir."""

    print(f"\n  Model A: {os.path.basename(ckpt_a_path)}")
    model_a, config_a, meta_a = load_checkpoint(ckpt_a_path, device)
    print(f"    step={meta_a['global_step']}, val_loss={meta_a['val_loss']}")
    print(f"    Parametreler: {model_a.count_parameters():,}")

    print(f"\n  Model B: {os.path.basename(ckpt_b_path)}")
    model_b, config_b, meta_b = load_checkpoint(ckpt_b_path, device)
    print(f"    step={meta_b['global_step']}, val_loss={meta_b['val_loss']}")
    print(f"    Parametreler: {model_b.count_parameters():,}")

    tokenizer = load_tokenizer(tokenizer_path)

    # Perplexity
    results = {"model_a": os.path.basename(ckpt_a_path), "model_b": os.path.basename(ckpt_b_path)}

    if val_tokens is not None:
        print("\n  Perplexity hesaplaniyor...")
        ppl_a = compute_perplexity(model_a, val_tokens, config_a, device)
        ppl_b = compute_perplexity(model_b, val_tokens, config_b, device)
        results["perplexity_a"] = ppl_a
        results["perplexity_b"] = ppl_b
    else:
        print("\n  [!] val_tokens bulunamadi, perplexity atlaniyor.")
        ppl_a = ppl_b = None

    # Uretim kalitesi
    print("\n  Uretim kalitesi olculuyor...")
    gen_a = evaluate_generation(model_a, tokenizer, device)
    gen_b = evaluate_generation(model_b, tokenizer, device)
    results["generation_a"] = {k: v for k, v in gen_a.items() if k != "samples"}
    results["generation_b"] = {k: v for k, v in gen_b.items() if k != "samples"}

    # Karsilastirma tablosu
    print("\n" + "=" * 70)
    print("  Model Karsilastirma Tablosu")
    print("=" * 70)
    name_a = os.path.basename(ckpt_a_path)
    name_b = os.path.basename(ckpt_b_path)
    print(f"\n  {'Metrik':35s} {name_a:>15s} {name_b:>15s}")
    print(f"  {'-'*65}")

    if ppl_a and ppl_b:
        print(f"  {'Perplexity (total)':35s} {ppl_a['total_perplexity']:>15.2f} {ppl_b['total_perplexity']:>15.2f}")
        print(f"  {'Avg Loss':35s} {ppl_a['avg_loss']:>15.4f} {ppl_b['avg_loss']:>15.4f}")
        print(f"  {'PPL Median':35s} {ppl_a['ppl_median']:>15.2f} {ppl_b['ppl_median']:>15.2f}")
        print(f"  {'PPL Std':35s} {ppl_a['ppl_std']:>15.2f} {ppl_b['ppl_std']:>15.2f}")

    print(f"  {'Token Diversity':35s} {gen_a['avg_diversity']:>15.4f} {gen_b['avg_diversity']:>15.4f}")
    print(f"  {'Repetition Rate':35s} {gen_a['avg_repetition_rate']:>15.4f} {gen_b['avg_repetition_rate']:>15.4f}")
    print(f"  {'Avg Gen Length (tokens)':35s} {gen_a['avg_length']:>15.1f} {gen_b['avg_length']:>15.1f}")

    # Yan yana ornekler
    print(f"\n  {'='*70}")
    print("  Uretim Ornekleri (yan yana)")
    print(f"  {'='*70}")
    for prompt in TURKISH_PROMPTS:
        sample_a = next((s for s in gen_a["samples"] if s["prompt"] == prompt), None)
        sample_b = next((s for s in gen_b["samples"] if s["prompt"] == prompt), None)
        print(f"\n  Prompt: \"{prompt}\"")
        print(f"  {'-'*66}")
        if sample_a:
            text_a = sample_a["text"][:200].replace("\n", " ")
            print(f"  A: {text_a}...")
        if sample_b:
            text_b = sample_b["text"][:200].replace("\n", " ")
            print(f"  B: {text_b}...")

    return results


# ============================================================
#  4. Hiz Benchmark
# ============================================================

@torch.no_grad()
def speed_benchmark(
    model: GPTV4,
    config: ModelConfigV4,
    device: str,
    batch_size: int = 4,
    seq_len: int = 256,
    gen_tokens: int = 50,
    warmup: int = 3,
    repeats: int = 10,
) -> dict:
    """
    Inference hiz benchmark:
      - Forward pass tok/sn
      - Generation tok/sn
      - Tahmini bellek kullanimi
    """
    model.eval()

    # --- Forward pass ---
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    for _ in range(warmup):
        model(x)
        sync_device(device)

    fwd_times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        sync_device(device)
        fwd_times.append(time.perf_counter() - start)

    fwd_avg = sum(fwd_times) / len(fwd_times)
    fwd_tok_per_sec = (batch_size * seq_len) / fwd_avg

    # --- Generation ---
    prompt = torch.zeros(1, 1, dtype=torch.long, device=device)
    for _ in range(warmup):
        model.generate(prompt, max_new_tokens=10)
        sync_device(device)

    gen_times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.generate(prompt, max_new_tokens=gen_tokens)
        sync_device(device)
        gen_times.append(time.perf_counter() - start)

    gen_avg = sum(gen_times) / len(gen_times)
    gen_tok_per_sec = gen_tokens / gen_avg

    # --- Bellek tahmini ---
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_mb = param_bytes / (1024 * 1024)

    return {
        "forward_avg_ms": fwd_avg * 1000,
        "forward_tok_per_sec": fwd_tok_per_sec,
        "generate_avg_ms": gen_avg * 1000,
        "generate_tok_per_sec": gen_tok_per_sec,
        "param_memory_mb": param_mb,
        "num_parameters": model.count_parameters(),
    }


# ============================================================
#  Ana fonksiyonlar
# ============================================================

def run_full_eval(
    checkpoint_path: str,
    tokenizer_path: str,
    device: str,
    output_dir: str = "eval_output",
):
    """Tek bir checkpoint icin tam degerlendirme calistir."""

    print("=" * 70)
    print("  newBrain Model Degerlendirme")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Tokenizer:  {tokenizer_path}")
    print(f"  Device:     {device}")
    print("=" * 70)

    # Model yukle
    model, config, meta = load_checkpoint(checkpoint_path, device)
    tokenizer = load_tokenizer(tokenizer_path)

    print("\n  Model bilgileri:")
    print(f"    Step:       {meta['global_step']}")
    print(f"    Val Loss:   {meta['val_loss']}")
    print(f"    Parametreler: {model.count_parameters():,}")
    print(f"    Vocab:      {config.vocab_size}")
    print(f"    Context:    {config.context_length}")
    print(f"    Embedding:  {config.embedding_dim}")
    print(f"    Layers:     {config.num_layers}")
    print(f"    Heads:      {config.num_heads}")

    os.makedirs(output_dir, exist_ok=True)
    results = {"checkpoint": checkpoint_path, "meta": meta}

    # 1. Perplexity
    data_dir = os.path.dirname(tokenizer_path)
    val_path = os.path.join(data_dir, "val_tokens.npy")
    if os.path.exists(val_path):
        print("\n" + "-" * 70)
        print("  [1/4] Perplexity Hesaplama")
        print("-" * 70)
        val_tokens = np.load(val_path)
        print(f"  Validation token sayisi: {len(val_tokens):,}")
        ppl = compute_perplexity(model, val_tokens, config, device)
        results["perplexity"] = ppl

        print("\n  Sonuclar:")
        print(f"    Total Perplexity:   {ppl['total_perplexity']:.2f}")
        print(f"    Avg Loss:           {ppl['avg_loss']:.4f}")
        print(f"    Toplam Token:       {ppl['total_tokens']:,}")
        print(f"    Chunk Sayisi:       {ppl['num_chunks']}")
        print(f"    PPL Ortalama:       {ppl['ppl_mean']:.2f}")
        print(f"    PPL Std:            {ppl['ppl_std']:.2f}")
        print(f"    PPL Min:            {ppl['ppl_min']:.2f}")
        print(f"    PPL Max:            {ppl['ppl_max']:.2f}")
        print(f"    PPL Median:         {ppl['ppl_median']:.2f}")
    else:
        print(f"\n  [!] val_tokens.npy bulunamadi ({val_path}), perplexity atlaniyor.")

    # 2. Uretim kalitesi
    print("\n" + "-" * 70)
    print("  [2/4] Uretim Kalitesi Metrikleri")
    print("-" * 70)
    gen = evaluate_generation(model, tokenizer, device)
    results["generation"] = {k: v for k, v in gen.items() if k != "samples"}

    print("\n  Sonuclar:")
    print(f"    Ornek Sayisi:       {gen['num_samples']}")
    print(f"    Token Diversity:    {gen['avg_diversity']:.4f}")
    print(f"    Repetition Rate:    {gen['avg_repetition_rate']:.4f}")
    print(f"    Avg Length (token): {gen['avg_length']:.1f}")

    # Ornekleri goster
    print("\n  Uretim Ornekleri:")
    for i, s in enumerate(gen["samples"]):
        print(f"\n  [{i+1}] Prompt: \"{s['prompt']}\" ({s['num_tokens']} token)")
        # Ilk 300 karakter
        preview = s["text"][:300].replace("\n", " ")
        print(f"      {preview}")

    # Ornekleri dosyaya kaydet
    samples_path = os.path.join(output_dir, "generated_samples.txt")
    save_samples(gen["samples"], samples_path)

    # 3. Hiz benchmark
    print("\n" + "-" * 70)
    print("  [3/4] Hiz Benchmark")
    print("-" * 70)
    speed = speed_benchmark(model, config, device)
    results["speed"] = speed

    print("\n  Forward Pass (batch=4, seq=256):")
    print(f"    Ortalama:     {speed['forward_avg_ms']:.1f} ms")
    print(f"    Tok/sn:       {speed['forward_tok_per_sec']:,.0f}")
    print("\n  Generation (50 token):")
    print(f"    Ortalama:     {speed['generate_avg_ms']:.1f} ms")
    print(f"    Tok/sn:       {speed['generate_tok_per_sec']:.1f}")
    print("\n  Bellek:")
    print(f"    Parametreler: {speed['num_parameters']:,}")
    print(f"    Param RAM:    {speed['param_memory_mb']:.1f} MB")

    # 4. Sonuclari kaydet
    print("\n" + "-" * 70)
    print("  [4/4] Sonuclar Kaydediliyor")
    print("-" * 70)
    results_path = os.path.join(output_dir, "eval_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"  JSON kaydedildi: {results_path}")

    print("\n" + "=" * 70)
    print("  Degerlendirme tamamlandi!")
    print("=" * 70)

    return results


# ============================================================
#  CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="newBrain Model Degerlendirme",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Ornekler:
  python evaluate.py --checkpoint checkpoints/best_model_v4.pt --tokenizer data/processed_v4/tokenizer.json
  python evaluate.py --compare checkpoints/best_model_v4.pt checkpoints/best_model_v4_ema.pt
  python evaluate.py --checkpoint checkpoints/best_model_v4.pt --device cpu
""",
    )

    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Degerlendirmek icin checkpoint yolu",
    )
    parser.add_argument(
        "--tokenizer", type=str, default="data/processed_v4/tokenizer.json",
        help="Tokenizer JSON yolu",
    )
    parser.add_argument(
        "--compare", nargs=2, metavar=("CKPT_A", "CKPT_B"), default=None,
        help="Iki checkpoint'i karsilastir",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Cihaz (cpu, mps, cuda). Belirtilmezse otomatik secilir.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="eval_output",
        help="Sonuclarin kaydedilecegi dizin",
    )

    args = parser.parse_args()
    device = args.device or select_device()

    if args.compare:
        # Karsilastirma modu
        ckpt_a, ckpt_b = args.compare
        tokenizer_path = args.tokenizer

        # Val tokens'i bul
        data_dir = os.path.dirname(tokenizer_path)
        val_path = os.path.join(data_dir, "val_tokens.npy")
        val_tokens = np.load(val_path) if os.path.exists(val_path) else None

        print("=" * 70)
        print("  newBrain Model Karsilastirma")
        print(f"  A: {ckpt_a}")
        print(f"  B: {ckpt_b}")
        print(f"  Device: {device}")
        print("=" * 70)

        results = compare_models(
            ckpt_a, ckpt_b, tokenizer_path, device,
            val_tokens=val_tokens, data_dir=data_dir,
        )

        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, "comparison_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n  Sonuclar kaydedildi: {out_path}")

    elif args.checkpoint:
        # Tek model degerlendirme
        run_full_eval(args.checkpoint, args.tokenizer, device, args.output_dir)

    else:
        # Varsayilan: best_model_v4.pt
        default_ckpt = "checkpoints/best_model_v4.pt"
        if os.path.exists(default_ckpt):
            run_full_eval(default_ckpt, args.tokenizer, device, args.output_dir)
        else:
            parser.print_help()
            print("\n  HATA: --checkpoint veya --compare belirtilmeli.")
            sys.exit(1)


if __name__ == "__main__":
    main()
