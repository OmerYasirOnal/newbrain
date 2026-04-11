"""
newBrain - Sıfırdan LLM Projesi
================================
Tüm hiperparametreler ve konfigürasyon burada.
M4 Pro 24GB RAM için optimize edilmiş.
"""
from dataclasses import dataclass

import torch


@dataclass
class TokenizerConfig:
    vocab_size: int = 4000          # Türkçe için yeterli, küçük tutuyoruz
    min_frequency: int = 2          # En az 2 kez geçen pair'ler merge edilir
    special_tokens: tuple = ("<PAD>", "<UNK>", "<BOS>", "<EOS>")


@dataclass
class ModelConfig:
    vocab_size: int = 4000
    context_length: int = 256       # Bir seferde kaç token işleyebilir
    embedding_dim: int = 384        # Her token'ın vektör boyutu
    num_heads: int = 6              # Multi-head attention'daki head sayısı
    num_layers: int = 6             # Transformer block sayısı
    dropout: float = 0.1
    bias: bool = False              # Modern LLM'ler bias kullanmıyor

    @property
    def head_dim(self):
        return self.embedding_dim // self.num_heads

    @property
    def num_parameters(self):
        """Yaklaşık parametre sayısını hesapla."""
        emb = self.vocab_size * self.embedding_dim
        pos = self.context_length * self.embedding_dim
        # Her transformer block: attention (4 * d^2) + FFN (8 * d^2 + 2*d) + 2 * layer_norm (2*d)
        attn = 4 * self.embedding_dim ** 2
        ffn = 8 * self.embedding_dim ** 2
        ln = 4 * self.embedding_dim
        block = attn + ffn + ln
        blocks = self.num_layers * block
        head = self.vocab_size * self.embedding_dim
        return emb + pos + blocks + head


@dataclass
class TrainingConfig:
    batch_size: int = 64
    learning_rate: float = 3e-4
    max_epochs: int = 10
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    save_interval: int = 500
    device: str = ""

    def __post_init__(self):
        if not self.device:
            if torch.backends.mps.is_available():
                self.device = "mps"        # Apple Silicon GPU
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"


@dataclass
class ModelConfigV2:
    """Gelismis model: daha buyuk, daha akilli. M4 Pro MPS icin optimize."""
    vocab_size: int = 8000
    context_length: int = 256
    embedding_dim: int = 512
    num_heads: int = 8
    num_layers: int = 8
    dropout: float = 0.1
    bias: bool = False

    @property
    def head_dim(self):
        return self.embedding_dim // self.num_heads

    @property
    def num_parameters(self):
        emb = self.vocab_size * self.embedding_dim
        pos = self.context_length * self.embedding_dim
        attn = 4 * self.embedding_dim ** 2
        ffn = 8 * self.embedding_dim ** 2
        ln = 4 * self.embedding_dim
        block = attn + ffn + ln
        blocks = self.num_layers * block
        head = self.vocab_size * self.embedding_dim
        return emb + pos + blocks + head


@dataclass
class ModelConfigV3:
    """
    Proto beyin hedef mimari ~50M parametre (512 dim, 12 katman, 12 head).
    Egitim: train_v2.py / benzeri pipeline ile daha uzun epoch onerilir.
    """
    vocab_size: int = 8000
    context_length: int = 512
    embedding_dim: int = 512
    num_heads: int = 12
    num_layers: int = 12
    dropout: float = 0.1
    bias: bool = False

    @property
    def head_dim(self):
        return self.embedding_dim // self.num_heads

    @property
    def num_parameters(self):
        emb = self.vocab_size * self.embedding_dim
        pos = self.context_length * self.embedding_dim
        attn = 4 * self.embedding_dim ** 2
        ffn = 8 * self.embedding_dim ** 2
        ln = 4 * self.embedding_dim
        block = attn + ffn + ln
        blocks = self.num_layers * block
        head = self.vocab_size * self.embedding_dim
        return emb + pos + blocks + head


@dataclass
class TrainingConfigV2:
    """Gelismis egitim: daha fazla veri, daha uzun egitim. M4 Pro MPS icin optimize."""
    batch_size: int = 16
    learning_rate: float = 3e-4
    max_epochs: int = 8
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 50
    save_interval: int = 200
    device: str = ""
    max_train_chars: int = 2_000_000
    max_tokenize_chars: int = 50_000_000

    def __post_init__(self):
        if not self.device:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"


@dataclass
class TrainingConfigV3:
    """ModelConfigV3 icin daha uzun egitim onerisi."""
    batch_size: int = 8
    learning_rate: float = 2e-4
    max_epochs: int = 16
    warmup_steps: int = 80
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 40
    save_interval: int = 150
    device: str = ""
    max_train_chars: int = 5_000_000
    max_tokenize_chars: int = 80_000_000

    def __post_init__(self):
        if not self.device:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"


@dataclass
class ModelConfigV4:
    """
    V4 mimari: RoPE + SwiGLU + SDPA. ~50M parametre.
    Modern LLM standartlari (LLaMA/Mistral tarzinda).
    embedding_dim=512, num_heads=8 -> head_dim=64 (SDPA/RoPE uyumlu).
    """
    vocab_size: int = 8000
    context_length: int = 512
    embedding_dim: int = 512
    num_heads: int = 8
    num_layers: int = 12
    dropout: float = 0.1
    bias: bool = False
    use_rope: bool = True
    use_swiglu: bool = True
    use_sdpa: bool = True

    @property
    def head_dim(self):
        return self.embedding_dim // self.num_heads

    @property
    def num_parameters(self):
        emb = self.vocab_size * self.embedding_dim
        pos = 0 if self.use_rope else self.context_length * self.embedding_dim
        attn = 4 * self.embedding_dim ** 2
        if self.use_swiglu:
            hidden = int(2 / 3 * 4 * self.embedding_dim)
            hidden = ((hidden + 63) // 64) * 64
            ffn = 3 * self.embedding_dim * hidden
        else:
            ffn = 8 * self.embedding_dim ** 2
        ln = 4 * self.embedding_dim
        block = attn + ffn + ln
        blocks = self.num_layers * block
        head = self.vocab_size * self.embedding_dim
        return emb + pos + blocks + head


@dataclass
class TrainingConfigV4:
    """V4 egitim: AMP, gradient accumulation, EMA, TensorBoard, early stopping."""
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    max_epochs: int = 20
    warmup_steps: int = 200
    early_stopping_patience: int = 5  # N eval val loss iyilesmezse dur
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 50
    save_interval: int = 200
    sample_interval: int = 200
    device: str = ""
    max_train_chars: int = 20_000_000
    max_tokenize_chars: int = 80_000_000
    use_amp: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999
    log_dir: str = "data/logs/v4"
    resume_from: str = ""

    def __post_init__(self):
        if not self.device:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"


def print_config():
    model = ModelConfig()
    train = TrainingConfig()
    tok = TokenizerConfig()

    print("=" * 50)
    print("  newBrain - LLM Konfigürasyonu")
    print("=" * 50)
    print("\n  Tokenizer:")
    print(f"    Vocab boyutu:     {tok.vocab_size:,}")
    print(f"    Özel tokenlar:    {tok.special_tokens}")
    print("\n  Model:")
    print(f"    Context uzunluğu: {model.context_length}")
    print(f"    Embedding boyutu: {model.embedding_dim}")
    print(f"    Attention heads:  {model.num_heads}")
    print(f"    Transformer katman: {model.num_layers}")
    print(f"    Head boyutu:      {model.head_dim}")
    print(f"    ~Parametre sayısı: {model.num_parameters:,}")
    print("\n  Eğitim:")
    print(f"    Batch boyutu:     {train.batch_size}")
    print(f"    Öğrenme oranı:   {train.learning_rate}")
    print(f"    Cihaz:            {train.device}")
    print("=" * 50)


if __name__ == "__main__":
    print_config()
