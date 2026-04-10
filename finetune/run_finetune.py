"""
MLX LoRA Fine-Tuning Runner
=============================
Apple Silicon (M4 Pro) uzerinde LoRA ile model fine-tuning.
mlx-lm kullanir - Ollama modelleri ile uyumlu.
"""
import argparse
import subprocess
import sys
from pathlib import Path

FINETUNE_DIR = Path(__file__).parent
DATA_DIR = FINETUNE_DIR / "data"
ADAPTERS_DIR = FINETUNE_DIR / "adapters"


def chat_prompt_prefix(model: str, user_message: str) -> str:
    """
    Model ailesine gore mlx_lm.generate icin tam prompt (cevap kismi bos).
    Qwen/ChatML: <|im_start|>user ... <|im_end|> <|im_start|>assistant
    Llama/Mistral: [INST] ... [/INST]
    """
    m = model.lower()
    if any(x in m for x in ("qwen", "chatglm", "internlm")):
        return (
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    if any(x in m for x in ("llama", "mistral", "mixtral", "phi")):
        return f"[INST] {user_message} [/INST]"
    return (
        f"<|im_start|>user\n{user_message}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def run_finetune(model: str, epochs: int = 3, lr: float = 1e-5, batch_size: int = 4):
    """MLX LoRA fine-tuning baslat."""
    ADAPTERS_DIR.mkdir(exist_ok=True)

    adapter_name = model.split("/")[-1].replace(":", "_")
    adapter_path = ADAPTERS_DIR / adapter_name

    print(f"{'='*60}")
    print(f"  MLX LoRA Fine-Tuning")
    print(f"{'='*60}")
    print(f"  Model:    {model}")
    print(f"  Epochs:   {epochs}")
    print(f"  LR:       {lr}")
    print(f"  Batch:    {batch_size}")
    print(f"  Data:     {DATA_DIR}")
    print(f"  Adapter:  {adapter_path}")
    print(f"{'='*60}\n")

    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", model,
        "--train",
        "--data", str(DATA_DIR),
        "--adapter-path", str(adapter_path),
        "--iters", str(epochs * 100),
        "--batch-size", str(batch_size),
        "--learning-rate", str(lr),
        "--lora-layers", "8",
        "--save-every", "100",
    ]

    print(f"Komut: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=str(FINETUNE_DIR.parent))
    return result.returncode


def run_test(model: str):
    """Fine-tuned modeli test et."""
    adapter_name = model.split("/")[-1].replace(":", "_")
    adapter_path = ADAPTERS_DIR / adapter_name

    if not adapter_path.exists():
        print(f"Adapter bulunamadi: {adapter_path}")
        print("Once fine-tuning calistirin.")
        return

    prompts = [
        "newBrain projesi nedir?",
        "BPE tokenizer nasil calisir?",
        "Turkiye'nin baskenti neresidir?",
    ]

    print(f"{'='*60}")
    print(f"  Fine-Tuned Model Testi")
    print(f"{'='*60}\n")

    for prompt in prompts:
        full_prompt = chat_prompt_prefix(model, prompt)
        cmd = [
            sys.executable, "-m", "mlx_lm.generate",
            "--model", model,
            "--adapter-path", str(adapter_path),
            "--prompt", full_prompt,
            "--max-tokens", "200",
            "--temp", "0.7",
        ]
        print(f"Q: {prompt}")
        subprocess.run(cmd, cwd=str(FINETUNE_DIR.parent))
        print()


def fuse_model(model: str):
    """LoRA adapter'i model ile birlestir (Ollama icin export)."""
    adapter_name = model.split("/")[-1].replace(":", "_")
    adapter_path = ADAPTERS_DIR / adapter_name
    fused_path = FINETUNE_DIR / "fused" / adapter_name

    if not adapter_path.exists():
        print(f"Adapter bulunamadi: {adapter_path}")
        return

    fused_path.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", model,
        "--adapter-path", str(adapter_path),
        "--save-path", str(fused_path),
    ]

    print(f"Model fuselaniyor -> {fused_path}")
    result = subprocess.run(cmd, cwd=str(FINETUNE_DIR.parent))

    if result.returncode == 0:
        print(f"\nFused model kaydedildi: {fused_path}")
        print(f"\nOllama'ya yuklemek icin:")
        print(f"  1. {fused_path}/Modelfile olustur")
        print(f"  2. ollama create newbrain-tuned -f {fused_path}/Modelfile")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLX Fine-Tuning")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--fuse", action="store_true")
    args = parser.parse_args()

    if args.test:
        run_test(args.model)
    elif args.fuse:
        fuse_model(args.model)
    else:
        run_finetune(args.model, args.epochs, args.lr, args.batch_size)
