"""
Self-Attention Mekanizması
==========================

Attention, Transformer'ın en kritik bileşeni. "Attention Is All You Need"
makalesiyle (Vaswani et al., 2017) tanıtıldı.

TEMEL FİKİR:
  Bir cümledeki her kelime, diğer kelimelere "dikkat ederek" anlamını belirler.

  Örnek: "Kedi minderin üstünde uyudu"
  - "uyudu" kelimesi "kedi"ye güçlü dikkat eder (kim uyudu?)
  - "üstünde" kelimesi "minderin"e dikkat eder (neyin üstünde?)

NASIL ÇALIŞIR:
  Her token için 3 vektör hesaplanır:
  - Query (Q): "Ne arıyorum?" - Token'ın sorusu
  - Key (K):   "Ben neyim?" - Token'ın kimliği
  - Value (V): "Ne sunuyorum?" - Token'ın bilgi içeriği

  Attention skoru = Q · K^T / sqrt(d_k)
  Bu skor, hangi token'lara ne kadar dikkat edileceğini belirler.
  Sonra bu skorlar softmax'ten geçirilip Value'larla çarpılır.

  Formül: Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V

CAUSAL MASKING:
  GPT gibi decoder modellerde, bir token sadece kendinden önceki
  token'lara bakabilir (gelecekten bilgi sızmasını önler).
  Bu, üst üçgensel bir maske ile sağlanır.

MULTI-HEAD:
  Tek bir attention yerine, embedding'i birden fazla "head"e böleriz.
  Her head farklı ilişkileri yakalayabilir:
  - Bir head sözdizimi (syntax) ilişkilerini
  - Başka bir head anlamsal (semantic) ilişkileri
  - Bir diğeri uzaklık/pozisyon ilişkilerini yakalar
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.

    Parametre Sayısı:
      - Q, K, V projeksiyon: 3 × (embedding_dim × embedding_dim)
      - Output projeksiyon:  1 × (embedding_dim × embedding_dim)
      - Toplam: 4 × embedding_dim²

    Şekiller (B=batch, T=seq_len, C=embedding_dim, H=num_heads, D=head_dim):
      Input:  (B, T, C)
      Q,K,V:  (B, H, T, D)   her head kendi alt-uzayında çalışır
      Output: (B, T, C)       tekrar birleştirilir
    """

    def __init__(self, embedding_dim: int, num_heads: int, context_length: int,
                 dropout: float = 0.1, bias: bool = False):
        super().__init__()
        assert embedding_dim % num_heads == 0, \
            f"embedding_dim ({embedding_dim}) num_heads ({num_heads}) ile bölünebilmeli"

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.embedding_dim = embedding_dim

        # Q, K, V projeksiyonlarını tek bir matris ile yapıyoruz (verimlilik)
        # 3 ayrı nn.Linear yerine tek bir (3 * C, C) matris
        self.qkv_proj = nn.Linear(embedding_dim, 3 * embedding_dim, bias=bias)

        # Output projeksiyonu: head'leri birleştirdikten sonra
        self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: üst üçgensel matris (gelecekteki token'ları maskeler)
        # register_buffer -> model.state_dict()'e dahil edilir ama gradient hesaplanmaz
        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, C) -> (B, T, C)

        Adım adım:
        1. Q, K, V hesapla
        2. Multi-head'e böl
        3. Attention skorlarını hesapla
        4. Causal mask uygula
        5. Softmax + dropout
        6. Value'larla çarp
        7. Head'leri birleştir + output projeksiyon
        """
        B, T, C = x.shape

        # 1. Q, K, V hesapla - tek matrisle 3'ünü birden
        qkv = self.qkv_proj(x)                         # (B, T, 3*C)
        q, k, v = qkv.chunk(3, dim=-1)                 # her biri (B, T, C)

        # 2. Multi-head'e böl: (B, T, C) -> (B, H, T, D)
        #    Her head, embedding'in bir dilimini alır
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Attention skorları: Q·K^T / √d_k
        #    Neden √d_k ile bölüyoruz? Skor değerlerini normalize etmek için.
        #    Büyük d_k'da dot product çok büyük olur -> softmax doygunlaşır
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, T, T)

        # 4. Causal mask: gelecekteki pozisyonları -inf yap
        #    Softmax sonrası bunlar 0 olur -> model geleceği göremez
        attn_scores = attn_scores.masked_fill(
            self.causal_mask[:T, :T],  # (T, T)
            float("-inf"),
        )

        # 5. Softmax: skorları olasılıklara çevir (0-1 arası, toplamı 1)
        attn_weights = F.softmax(attn_scores, dim=-1)   # (B, H, T, T)
        attn_weights = self.attn_dropout(attn_weights)

        # 6. Value'larla çarp: ağırlıklı toplam
        #    Her token, dikkat ettiği token'ların value'larının ağırlıklı toplamını alır
        out = torch.matmul(attn_weights, v)              # (B, H, T, D)

        # 7. Head'leri birleştir: (B, H, T, D) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Output projeksiyon + dropout
        out = self.resid_dropout(self.out_proj(out))

        return out


# === Attention'ın görselleştirilmesi ===
if __name__ == "__main__":
    print("=" * 60)
    print("  Attention Mekanizması Demo")
    print("=" * 60)

    B, T, C = 2, 8, 384
    num_heads = 6
    context_length = 256

    attn = CausalSelfAttention(C, num_heads, context_length)

    x = torch.randn(B, T, C)
    out = attn(x)

    print(f"\n  Input shape:  {x.shape}   (batch={B}, seq_len={T}, embed_dim={C})")
    print(f"  Output shape: {out.shape}  (aynı boyut - attention boyutu değiştirmez)")
    print(f"  Num heads:    {num_heads}")
    print(f"  Head dim:     {C // num_heads}")
    print(f"  Parametreler: {sum(p.numel() for p in attn.parameters()):,}")

    # Causal mask'ı göster
    print(f"\n  Causal Mask (8x8 örnek):")
    mask = attn.causal_mask[:8, :8]
    for i in range(8):
        row = ""
        for j in range(8):
            if mask[i, j]:
                row += " ✗"  # maskelenmiş (göremez)
            else:
                row += " ✓"  # görebilir
        print(f"    t{i}: {row}")
    print(f"\n  ✓ = görebilir, ✗ = maskelenmiş (gelecek)")
    print(f"  Her token sadece kendisi ve önceki token'ları görebilir")
