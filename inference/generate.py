"""
Metin Üretme (Text Generation)
===============================

Eğitilmiş modelden Türkçe metin üretir.

Üretim stratejileri:
1. Greedy: Her zaman en olası token'ı seç (tekrarlı, sıkıcı)
2. Sampling: Olasılık dağılımından örnekle (çeşitli, riskli)
3. Top-k Sampling: En olası k token'dan örnekle (dengeli)
4. Top-p (Nucleus): Kümülatif olasılığı p'yi geçen token'lardan örnekle
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from config import ModelConfig, ModelConfigV4
from model.gpt import GPT, GPTV4
from tokenizer.tokenizer import BPETokenizer


def load_model(checkpoint_path: str, device: str = "mps") -> tuple[GPT, ModelConfig]:
    """Kayıtlı modeli yükle."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["model_config"]
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    step = checkpoint.get("global_step", "?")
    val_loss = checkpoint.get("val_loss", "?")
    print(f"Model yüklendi: step={step}, val_loss={val_loss}")
    return model, config


def load_model_v4(checkpoint_path: str, device: str = "mps") -> tuple[GPTV4, ModelConfigV4]:
    """Kayıtlı V4 modeli yükle (RoPE + SwiGLU + SDPA)."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["model_config"]
    model = GPTV4(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    step = checkpoint.get("global_step", "?")
    val_loss = checkpoint.get("val_loss", "?")
    print(f"V4 Model yüklendi: step={step}, val_loss={val_loss}")
    return model, config


def resolve_tokenizer_path(checkpoint_path: str | None = None, project_root: Path | None = None) -> str:
    """
    Checkpoint'teki model_config.vocab_size ile uyumlu tokenizer.json yolunu seç.
    """
    root = project_root or Path(__file__).parent.parent
    vs = None
    ck = Path(checkpoint_path) if checkpoint_path else root / "checkpoints" / "best_model.pt"
    if ck.exists():
        try:
            cp = torch.load(str(ck), map_location="cpu", weights_only=False)
            mc = cp.get("model_config")
            if mc is not None and hasattr(mc, "vocab_size"):
                vs = mc.vocab_size
        except Exception:
            pass

    candidates = [
        root / "data" / "processed_v3" / "tokenizer.json",
        root / "data" / "processed_v2" / "tokenizer.json",
        root / "data" / "processed" / "tokenizer.json",
    ]
    for p in candidates:
        if not p.exists():
            continue
        t = BPETokenizer()
        t.load(str(p))
        if vs is None or t.vocab_size == vs:
            return str(p)
    for p in candidates:
        if p.exists():
            return str(p)
    return str(root / "data" / "processed" / "tokenizer.json")


@torch.no_grad()
def sequence_perplexity(model: GPT, tokenizer: BPETokenizer, text: str, device: str) -> float:
    """Tam metin üzerinde ortalama cross-entropy'den perplexity (üretim kalitesi göstergesi)."""
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        return float("nan")
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    logits, _ = model(x)
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        y.view(-1),
        reduction="mean",
    )
    return math.exp(min(loss.item(), 20.0))


def generate_text(
    model: GPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float | None = 0.95,
    device: str = "mps",
) -> str:
    """Verilen prompt'tan metin üret."""
    model.eval()

    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        output_ids = model.generate(
            input_tensor,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    generated_ids = output_ids[0].tolist()
    return tokenizer.decode(generated_ids)


def generate_text_stream(
    model: GPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float | None = 0.95,
    device: str = "mps",
):
    """
    Token token (büyüyen decode) üretim — WebSocket streaming için.
    Her adımda şu ana kadar üretilen tam metin string olarak yield edilir.
    """
    model.eval()
    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    for _ in range(max_tokens):
        idx_cond = input_tensor[:, -model.config.context_length :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        if top_k is not None and top_k > 0:
            top_k_val = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, top_k_val)
            logits[logits < v[:, [-1]]] = float("-inf")

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs_sorted = F.softmax(sorted_logits, dim=-1)
            cumsum = torch.cumsum(probs_sorted, dim=-1)
            sorted_mask = cumsum > top_p
            sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
            sorted_mask[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(-1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_tensor = torch.cat([input_tensor, next_token], dim=1)
        yield tokenizer.decode(input_tensor[0].tolist())


def generate_text_v4(
    model: GPTV4,
    tokenizer: BPETokenizer,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float | None = 0.95,
    device: str = "mps",
) -> str:
    """Verilen prompt'tan V4 modeli ile metin üret."""
    model.eval()

    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        output_ids = model.generate(
            input_tensor,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    generated_ids = output_ids[0].tolist()
    return tokenizer.decode(generated_ids)


def generate_text_stream_v4(
    model: GPTV4,
    tokenizer: BPETokenizer,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float | None = 0.95,
    device: str = "mps",
):
    """
    Token token (büyüyen decode) üretim — GPTV4 modeli ile WebSocket streaming.
    Her adımda şu ana kadar üretilen tam metin string olarak yield edilir.
    """
    model.eval()
    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    for _ in range(max_tokens):
        idx_cond = input_tensor[:, -model.config.context_length:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        if top_k is not None and top_k > 0:
            top_k_val = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, top_k_val)
            logits[logits < v[:, [-1]]] = float("-inf")

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs_sorted = F.softmax(sorted_logits, dim=-1)
            cumsum = torch.cumsum(probs_sorted, dim=-1)
            sorted_mask = cumsum > top_p
            sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
            sorted_mask[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(-1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_tensor = torch.cat([input_tensor, next_token], dim=1)
        yield tokenizer.decode(input_tensor[0].tolist())


def generate_v4(
    checkpoint_path: str,
    tokenizer_path: str,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float | None = 0.95,
    device: str | None = None,
) -> str:
    """
    V4 modelden metin üret (tek çağrılık kolaylık fonksiyonu).

    Checkpoint'i yükler, tokenizer'ı hazırlar, metni üretir ve döndürür.
    """
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)

    model, config = load_model_v4(checkpoint_path, device)

    return generate_text_v4(
        model, tokenizer, prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        device=device,
    )


def interactive_mode(model: GPT | GPTV4, tokenizer: BPETokenizer, device: str = "mps", version: str = "v1"):
    """İnteraktif metin üretme modu."""
    label = "V4" if version == "v4" else "V1"
    print("\n" + "=" * 60)
    print(f"  newBrain ({label}) - İnteraktif Metin Üretme")
    print("  Çıkmak için 'q' yazın")
    print("=" * 60)

    gen_fn = generate_text_v4 if version == "v4" else generate_text

    while True:
        prompt = input("\n  Prompt > ").strip()
        if prompt.lower() in ("q", "quit", "exit", "çık"):
            print("  Hoşça kal!")
            break
        if not prompt:
            continue

        print("\n  Üretiliyor...\n")
        text = gen_fn(
            model, tokenizer, prompt,
            max_tokens=200,
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            device=device,
        )
        print(f"  {text}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="newBrain - Metin Üretme")
    parser.add_argument("--version", type=str, default="v1", choices=["v1", "v4"],
                        help="Model versiyonu: v1 (GPT) veya v4 (GPTV4 - RoPE/SwiGLU/SDPA)")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent

    # Varsayılan checkpoint yolu versiyon'a göre seç
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    elif args.version == "v4":
        checkpoint_path = str(project_root / "checkpoints" / "best_model_v4.pt")
    else:
        checkpoint_path = str(project_root / "checkpoints" / "best_model.pt")

    tokenizer_path = args.tokenizer or resolve_tokenizer_path(checkpoint_path, project_root)

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)

    # Versiyon'a göre model yükle
    if args.version == "v4":
        model, config = load_model_v4(checkpoint_path, device)
        gen_fn = generate_text_v4
    else:
        model, config = load_model(checkpoint_path, device)
        gen_fn = generate_text

    if args.prompt:
        text = gen_fn(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device,
        )
        print(text)
    else:
        interactive_mode(model, tokenizer, device, version=args.version)
