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


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).
    Her (Q, K) ciftine pozisyon-bagli sinusoidal rotasyon uygular.
    LLaMA, Qwen, Mistral'in standart pozisyon kodlamasi.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, head_dim/2)
        cos = freqs.cos()
        sin = freqs.sin()
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, seq_len: int):
        if seq_len > self.cos_cached.size(0):
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    RoPE uygula. x shape: (B, H, T, D)
    cos, sin shape: (T, D/2)
    """
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


class CausalSelfAttentionV4(nn.Module):
    """
    V4 Attention: RoPE + SDPA.
    - F.scaled_dot_product_attention ile otomatik causal masking ve bellek optimizasyonu
    - RoPE ile pozisyon bilgisi Q/K'ya dogurdan injekte edilir
    """

    def __init__(self, embedding_dim: int, num_heads: int, context_length: int,
                 dropout: float = 0.1, bias: bool = False, use_rope: bool = True,
                 use_sdpa: bool = True):
        super().__init__()
        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.embedding_dim = embedding_dim
        self.use_rope = use_rope
        self.use_sdpa = use_sdpa
        self.dropout_p = dropout

        self.qkv_proj = nn.Linear(embedding_dim, 3 * embedding_dim, bias=bias)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

        if use_rope:
            self.rope = RotaryEmbedding(self.head_dim, max_seq_len=context_length * 2)
        else:
            self.rope = None

        # Causal mask her zaman olustur (CPU fallback icin gerekli)
        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope and self.rope is not None:
            cos, sin = self.rope(T)
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        can_use_sdpa = self.use_sdpa and x.device.type != "cpu"
        if can_use_sdpa:
            dp = self.dropout_p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dp,
            )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            attn_scores = attn_scores.masked_fill(self.causal_mask[:T, :T], float("-inf"))
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.attn_dropout(attn_weights)
            out = torch.matmul(attn_weights, v)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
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
    print("\n  Causal Mask (8x8 örnek):")
    mask = attn.causal_mask[:8, :8]
    for i in range(8):
        row = ""
        for j in range(8):
            if mask[i, j]:
                row += " ✗"  # maskelenmiş (göremez)
            else:
                row += " ✓"  # görebilir
        print(f"    t{i}: {row}")
    print("\n  ✓ = görebilir, ✗ = maskelenmiş (gelecek)")
    print("  Her token sadece kendisi ve önceki token'ları görebilir")
