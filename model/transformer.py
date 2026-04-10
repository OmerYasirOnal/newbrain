"""
Transformer Block
==================

Bir Transformer Block = Attention + Feed-Forward Network

Her block 2 ana parçadan oluşur:
1. Multi-Head Self-Attention: Token'lar arası ilişkileri yakalar
2. Feed-Forward Network (MLP): Her token'ı bağımsız olarak dönüştürür

Her parçanın etrafında:
- Layer Normalization (Pre-Norm): Değerleri normalize et
- Residual Connection: Girdiyi çıktıya ekle (skip connection)

Neden Residual Connection?
  Derin ağlarda gradyan kaybolması (vanishing gradient) problemi var.
  Residual bağlantı: output = input + f(input)
  Bu sayede gradyan doğrudan geri akabilir. 100+ katmanlı modeller
  ancak bu sayede eğitilebilir.

Neden Layer Normalization?
  Eğitimi stabilize eder. Her katmandaki aktivasyonları normalize eder.
  Pre-Norm (GPT-2+): Önce normalize et, sonra attention/MLP
  Post-Norm (orijinal Transformer): Önce attention/MLP, sonra normalize et
  Pre-Norm daha stabil eğitim sağlar.

Feed-Forward Network (MLP):
  İki katmanlı, GELU aktivasyonlu MLP.
  Boyut: embedding_dim -> 4*embedding_dim -> embedding_dim
  Bu "genişle ve daralt" yapısı, modelin zengin temsiller öğrenmesini sağlar.
  Genişleme faktörü 4x, GPT-2'den beri standart.

GELU neden ReLU değil?
  GELU daha smooth, gradyanlar daha düzgün akar.
  ReLU: max(0, x) -> sert kesim, negatif değerler tamamen ölür
  GELU: x * Φ(x) -> smooth geçiş, küçük negatif değerler de katkı sağlar
"""
import torch
import torch.nn as nn

from model.attention import CausalSelfAttention


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    LLaMA ve modern modellerde kullanılan, LayerNorm'dan daha hızlı varyant.
    Ortalamayı çıkarmaz, sadece RMS ile normalize eder.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Yapı:  Linear(C -> 4C) -> GELU -> Linear(4C -> C) -> Dropout

    Her token bağımsız olarak bu ağdan geçer.
    Attention ilişkileri yakalar, FFN ise dönüştürme yapar.
    """

    def __init__(self, embedding_dim: int, dropout: float = 0.1, bias: bool = False):
        super().__init__()
        hidden_dim = 4 * embedding_dim
        self.fc1 = nn.Linear(embedding_dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, embedding_dim, bias=bias)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)       # (B, T, C) -> (B, T, 4C) genişlet
        x = self.gelu(x)      # non-linearity
        x = self.fc2(x)       # (B, T, 4C) -> (B, T, C) daralt
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    Tek bir Transformer Block.

    Akış:
      x -> RMSNorm -> Attention -> + (residual) -> RMSNorm -> FFN -> + (residual)
      │                            ↑                                  ↑
      └────────────────────────────┘                                  │
      │                                                               │
      └───────────────────────────────────────────────────────────────┘

    GPT-2'de 12 block, GPT-3'te 96 block, LLaMA 70B'de 80 block var.
    Biz 6 block kullanacağız.
    """

    def __init__(self, embedding_dim: int, num_heads: int, context_length: int,
                 dropout: float = 0.1, bias: bool = False):
        super().__init__()
        self.norm1 = RMSNorm(embedding_dim)
        self.attn = CausalSelfAttention(
            embedding_dim, num_heads, context_length, dropout, bias
        )
        self.norm2 = RMSNorm(embedding_dim)
        self.ffn = FeedForward(embedding_dim, dropout, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-Norm + Residual
        x = x + self.attn(self.norm1(x))   # Attention + residual
        x = x + self.ffn(self.norm2(x))    # FFN + residual
        return x


if __name__ == "__main__":
    print("=" * 60)
    print("  Transformer Block Demo")
    print("=" * 60)

    B, T, C = 2, 8, 384
    block = TransformerBlock(
        embedding_dim=C,
        num_heads=6,
        context_length=256,
    )

    x = torch.randn(B, T, C)
    out = block(x)

    print(f"\n  Input:  {x.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Parametreler: {sum(p.numel() for p in block.parameters()):,}")

    print(f"\n  Block bileşenleri:")
    for name, param in block.named_parameters():
        print(f"    {name:30s} {str(param.shape):20s} ({param.numel():,})")
