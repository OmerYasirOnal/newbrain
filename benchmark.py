"""
newBrain Benchmark — V3 vs V4 Performans Karsilastirmasi
=========================================================
Forward pass suresi, token/sn throughput, bellek kullanimi ve parametre sayilari.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time

import torch
import torch.nn as nn

from config import ModelConfigV3, ModelConfigV4
from model.gpt import GPT, GPTV4


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_forward(model, config, device, batch_size=8, seq_len=512,
                      warmup=5, repeats=20, use_amp=False):
    """Forward pass benchmark."""
    model.eval()
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

    amp_dtype = torch.float16 if device in ("mps", "cuda") else torch.float32

    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast(device_type=device, dtype=amp_dtype):
                    model(x, y)
            else:
                model(x, y)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    # Benchmark
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast(device_type=device, dtype=amp_dtype):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    total_tokens = batch_size * seq_len
    avg_time = sum(times) / len(times)
    min_time = min(times)
    tok_per_sec = total_tokens / avg_time

    return {
        "avg_ms": avg_time * 1000,
        "min_ms": min_time * 1000,
        "tok_per_sec": tok_per_sec,
        "loss": loss.item(),
    }


def benchmark_generate(model, config, device, max_tokens=50, warmup=2, repeats=5):
    """Generation benchmark."""
    model.eval()
    prompt = torch.zeros(1, 1, dtype=torch.long, device=device)

    for _ in range(warmup):
        with torch.no_grad():
            model.generate(prompt, max_new_tokens=10)
        if device == "mps":
            torch.mps.synchronize()

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        with torch.no_grad():
            model.generate(prompt, max_new_tokens=max_tokens)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    avg_time = sum(times) / len(times)
    tok_per_sec = max_tokens / avg_time

    return {
        "avg_ms": avg_time * 1000,
        "tok_per_sec": tok_per_sec,
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("  newBrain Benchmark — V3 vs V4")
    print(f"  Device: {device} | PyTorch {torch.__version__}")
    print("=" * 70)

    # --- V3 ---
    v3_cfg = ModelConfigV3()
    # V3 has num_heads=12 with dim=512 which is not divisible
    # Use compatible config for fair comparison
    v3_cfg.num_heads = 8  # fix for divisibility
    v3_model = GPT(v3_cfg).to(device)

    # --- V4 ---
    v4_cfg = ModelConfigV4()
    v4_model = GPTV4(v4_cfg).to(device)

    print(f"\n  {'':30s} {'V3':>12s} {'V4':>12s}")
    print(f"  {'-'*56}")
    print(f"  {'Embedding dim':30s} {v3_cfg.embedding_dim:>12} {v4_cfg.embedding_dim:>12}")
    print(f"  {'Num heads':30s} {v3_cfg.num_heads:>12} {v4_cfg.num_heads:>12}")
    print(f"  {'Num layers':30s} {v3_cfg.num_layers:>12} {v4_cfg.num_layers:>12}")
    print(f"  {'Context length':30s} {v3_cfg.context_length:>12} {v4_cfg.context_length:>12}")
    print(f"  {'Parameters':30s} {count_params(v3_model):>12,} {count_params(v4_model):>12,}")
    print(f"  {'RoPE':30s} {'No':>12} {'Yes':>12}")
    print(f"  {'SwiGLU':30s} {'No':>12} {'Yes':>12}")
    print(f"  {'SDPA':30s} {'No':>12} {'Yes':>12}")

    # Forward benchmark
    print("\n  Forward Pass (batch=8, seq=512):")
    print(f"  {'-'*56}")

    v3_fwd = benchmark_forward(v3_model, v3_cfg, device)
    v4_fwd = benchmark_forward(v4_model, v4_cfg, device)
    v4_amp = benchmark_forward(v4_model, v4_cfg, device, use_amp=True)

    print(f"  {'V3 (fp32)':30s} {v3_fwd['avg_ms']:>8.1f}ms  {v3_fwd['tok_per_sec']:>8,.0f} tok/s")
    print(f"  {'V4 (fp32)':30s} {v4_fwd['avg_ms']:>8.1f}ms  {v4_fwd['tok_per_sec']:>8,.0f} tok/s")
    print(f"  {'V4 (AMP fp16)':30s} {v4_amp['avg_ms']:>8.1f}ms  {v4_amp['tok_per_sec']:>8,.0f} tok/s")

    speedup_sdpa = v3_fwd['avg_ms'] / v4_fwd['avg_ms']
    speedup_amp = v3_fwd['avg_ms'] / v4_amp['avg_ms']
    print(f"\n  {'SDPA speedup vs V3':30s} {speedup_sdpa:>11.2f}x")
    print(f"  {'SDPA+AMP speedup vs V3':30s} {speedup_amp:>11.2f}x")

    # Generate benchmark
    print("\n  Generation (50 tokens):")
    print(f"  {'-'*56}")

    v3_gen = benchmark_generate(v3_model, v3_cfg, device)
    v4_gen = benchmark_generate(v4_model, v4_cfg, device)

    print(f"  {'V3':30s} {v3_gen['avg_ms']:>8.1f}ms  {v3_gen['tok_per_sec']:>8.1f} tok/s")
    print(f"  {'V4 (RoPE+SDPA)':30s} {v4_gen['avg_ms']:>8.1f}ms  {v4_gen['tok_per_sec']:>8.1f} tok/s")

    gen_speedup = v3_gen['avg_ms'] / v4_gen['avg_ms']
    print(f"\n  {'Generation speedup':30s} {gen_speedup:>11.2f}x")

    print(f"\n{'='*70}")
    print("  Benchmark tamamlandi")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
