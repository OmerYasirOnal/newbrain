"""
V4 Tiny Config
==============
Kucuk model, hizli iterasyon. Deney ve hata ayiklama icin.
~5M parametre, kisa context, hizli epoch.

Kullanim:
    python train_v4_fast.py --config configs/v4_tiny.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ModelConfigV4, TrainingConfigV4

# --- Model: kucuk, hizli ---
model_config = ModelConfigV4(
    vocab_size=8000,
    context_length=256,              # 512 -> 256: kisa context
    embedding_dim=256,               # 512 -> 256: kucuk embedding
    num_heads=4,                     # 8 -> 4: az head
    num_layers=6,                    # 12 -> 6: yarisina
    dropout=0.1,
    bias=False,
    use_rope=True,
    use_swiglu=True,
    use_sdpa=True,
)

# --- Egitim: hizli dongu ---
train_config = TrainingConfigV4(
    batch_size=16,                   # 8 -> 16: kucuk model, buyuk batch olur
    gradient_accumulation_steps=2,   # 4 -> 2: hizli adim
    learning_rate=3e-4,
    max_epochs=5,                    # 20 -> 5: hizli iterasyon
    warmup_steps=100,                # 200 -> 100: kucuk model hizli isinir
    early_stopping_patience=3,       # 5 -> 3: kisa kesebilir
    weight_decay=0.1,
    grad_clip=1.0,
    eval_interval=25,                # 50 -> 25: daha sik eval
    save_interval=100,               # 200 -> 100: daha sik checkpoint
    sample_interval=100,
    max_train_chars=5_000_000,       # 20M -> 5M: az veri yeter
    max_tokenize_chars=20_000_000,
    use_amp=True,
    use_ema=True,
    ema_decay=0.999,
    log_dir="data/logs/v4_tiny",
)
