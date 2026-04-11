"""
V4 Conservative Config
======================
Dusuk LR, yuksek dropout, az epoch. Veri sinirli oldugunda overfitting'i onler.

Onceki denemede 3.2M token ile overfitting baslamisti (epoch 1 sonu, step 350).
Bu config daha yavash ve dikkatli ogrenme hedefler.

Kullanim:
    python train_v4_fast.py --config configs/v4_conservative.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ModelConfigV4, TrainingConfigV4

# --- Model: varsayilan V4 mimarisi, dropout arttirildi ---
model_config = ModelConfigV4(
    vocab_size=8000,
    context_length=512,
    embedding_dim=512,
    num_heads=8,
    num_layers=12,
    dropout=0.15,          # 0.10 -> 0.15: overfitting'e karsi
    bias=False,
    use_rope=True,
    use_swiglu=True,
    use_sdpa=True,
)

# --- Egitim: yavas ve guvenli ---
train_config = TrainingConfigV4(
    batch_size=8,
    gradient_accumulation_steps=4,   # efektif batch: 32
    learning_rate=3e-4,              # 5x daha fazla veri ile varsayilan LR yeterli
    max_epochs=10,                   # 20 -> 10: az epoch, overfitting onlenir
    warmup_steps=400,                # 200 -> 400: daha uzun isinma
    early_stopping_patience=5,
    weight_decay=0.1,
    grad_clip=1.0,
    eval_interval=50,
    save_interval=200,
    sample_interval=200,
    max_train_chars=50_000_000,
    max_tokenize_chars=80_000_000,
    use_amp=False,             # MPS crash fix: AMP float16 MPS'te stabil degil
    use_ema=True,
    ema_decay=0.999,
    log_dir="data/logs/v4_conservative",
)
