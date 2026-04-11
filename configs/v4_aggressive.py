"""
V4 Aggressive Config
====================
Yuksek LR, buyuk efektif batch, cosine warmup restart.
Bol veri oldugunda agresif ogrenme icin.

Kullanim:
    python train_v4_fast.py --config configs/v4_aggressive.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ModelConfigV4, TrainingConfigV4

# --- Model: varsayilan V4 mimarisi ---
model_config = ModelConfigV4(
    vocab_size=8000,
    context_length=512,
    embedding_dim=512,
    num_heads=8,
    num_layers=12,
    dropout=0.1,
    bias=False,
    use_rope=True,
    use_swiglu=True,
    use_sdpa=True,
)

# --- Egitim: agresif, buyuk batch ---
train_config = TrainingConfigV4(
    batch_size=8,
    gradient_accumulation_steps=8,   # efektif batch: 64 (4 -> 8)
    learning_rate=5e-4,              # 3e-4 -> 5e-4: daha hizli ogrenme
    max_epochs=20,
    warmup_steps=200,
    early_stopping_patience=7,       # 5 -> 7: daha fazla sabir
    weight_decay=0.1,
    grad_clip=1.0,
    eval_interval=50,
    save_interval=200,
    sample_interval=200,
    max_train_chars=20_000_000,
    max_tokenize_chars=80_000_000,
    use_amp=True,
    use_ema=True,
    ema_decay=0.999,
    log_dir="data/logs/v4_aggressive",
)
