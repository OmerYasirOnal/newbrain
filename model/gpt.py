from __future__ import annotations

"""
GPT (Generative Pre-trained Transformer) - Tam Model
=====================================================

GPT, decoder-only bir transformer modelidir.
"Decoder-only" = sadece causal attention kullanır (gelecekteki token'ları göremez).

MODEL MİMARİSİ (aşağıdan yukarıya):

  Input Token IDs: [Merhaba, dünya, nasıl, ...]
       ↓
  ┌─── Token Embedding ───┐   Her token'ı C-boyutlu vektöre çevir
  │    (vocab_size × C)    │   "Merhaba" -> [0.12, -0.34, ...]
  └────────────────────────┘
       ↓ +
  ┌─── Positional Embedding ─┐  Her pozisyona bir vektör ekle
  │    (context_length × C)   │  Modelin sırayı anlaması için
  └───────────────────────────┘
       ↓
  ┌─── Dropout ─────────────┐
  └─────────────────────────┘
       ↓
  ┌─── Transformer Block 1 ─┐  Attention + FFN
  └─────────────────────────┘
       ↓
  ┌─── Transformer Block 2 ─┐
  └─────────────────────────┘
       ↓
       ... (num_layers kez)
       ↓
  ┌─── Transformer Block N ─┐
  └─────────────────────────┘
       ↓
  ┌─── Final RMSNorm ───────┐
  └─────────────────────────┘
       ↓
  ┌─── LM Head ─────────────┐  C -> vocab_size projeksiyon
  │    (C × vocab_size)      │  Her pozisyon için sonraki token
  └─────────────────────────┘  olasılıklarını üret
       ↓
  Output Logits: [0.1, -2.3, 0.8, ...]  (vocab_size boyutlu)
       ↓
  Softmax -> Olasılıklar -> En olası sonraki token

WEIGHT TYING:
  Token embedding ve LM Head aynı ağırlıkları paylaşır.
  Bu parametre sayısını azaltır ve performansı artırır.
  Mantık: bir kelimenin embedding'i ve o kelimenin tahmin ağırlığı
  aynı uzayda olmalı.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig, ModelConfigV4
from model.transformer import RMSNorm, TransformerBlock, TransformerBlockV4


class GPT(nn.Module):
    """
    GPT Language Model.

    M4 Pro 24GB ayarlarımız:
      vocab_size=8000, context_length=256, embedding_dim=384
      num_heads=6, num_layers=6 -> ~17M parametre
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # === EMBEDDING KATMANLARI ===

        # Token Embedding: her token ID -> embedding_dim boyutlu vektör
        # vocab_size = 8000 token, her biri 384 boyutlu
        # Parametre: 8000 × 384 = 3,072,000
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)

        # Positional Embedding: her pozisyon -> embedding_dim boyutlu vektör
        # "Merhaba"nın 1. pozisyondaki anlamı 5. pozisyondakinden farklı olabilir
        # Parametre: 256 × 384 = 98,304
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)

        self.embed_dropout = nn.Dropout(config.dropout)

        # === TRANSFORMER BLOKLARI ===
        # 6 tane, sırayla uygulanır
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.embedding_dim,
                config.num_heads,
                config.context_length,
                config.dropout,
                config.bias,
            )
            for _ in range(config.num_layers)
        ])

        # Final normalization
        self.final_norm = RMSNorm(config.embedding_dim)

        # === LM HEAD ===
        # embedding_dim -> vocab_size projeksiyon
        # Her pozisyon için "sonraki token hangisi?" sorusunun cevabını üretir
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)

        # Weight Tying: token_embedding ve lm_head aynı ağırlıkları paylaşır
        self.lm_head.weight = self.token_embedding.weight

        # Ağırlıkları initialize et
        self._init_weights()

    def _init_weights(self):
        """
        Ağırlık başlatma (initialization).
        İyi initialization, eğitimin stabil başlaması için kritik.
        GPT-2 tarzı: Normal dağılım, std=0.02
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass.

        Args:
            input_ids: (B, T) token ID'leri
            targets:   (B, T) hedef token ID'leri (eğitim için)

        Returns:
            logits: (B, T, vocab_size) her pozisyon için sonraki token skorları
            loss:   cross-entropy loss (targets verilmişse)

        Akış:
          input_ids -> token_emb + pos_emb -> blocks -> norm -> lm_head -> logits
        """
        B, T = input_ids.shape
        device = input_ids.device

        assert T <= self.config.context_length, \
            f"Sekans uzunluğu ({T}) context_length ({self.config.context_length}) aşıyor"

        # Pozisyon indeksleri: [0, 1, 2, ..., T-1]
        positions = torch.arange(T, device=device)

        # Token + Positional Embedding
        tok_emb = self.token_embedding(input_ids)    # (B, T, C)
        pos_emb = self.position_embedding(positions)  # (T, C) -> broadcast
        x = self.embed_dropout(tok_emb + pos_emb)     # (B, T, C)

        # Transformer blokları - bilgi katman katman işlenir
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.final_norm(x)

        # LM Head: her pozisyon için vocab üzerinde skor üret
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Loss hesapla (eğitim sırasında)
        loss = None
        if targets is not None:
            # Cross-Entropy Loss:
            # Model'in tahmin ettiği olasılık dağılımı (logits) ile
            # gerçek token (target) arasındaki farkı ölçer.
            # Düşük loss = model doğru token'ları yüksek olasılıkla tahmin ediyor
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),  # (B*T, vocab_size)
                targets.view(-1),                   # (B*T,)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """
        Metin üretme (autoregressive generation).

        Süreç (her adımda):
        1. Mevcut token'ları modelden geçir
        2. Son pozisyonun logit'lerini al (sonraki token tahmini)
        3. Temperature uygula (yaratıcılık kontrolü)
        4. Top-k filtreleme (en olası k token'dan seç)
        5. Olasılıklardan örnekle (sample)
        6. Yeni token'ı ekle, tekrarla

        Temperature:
          - < 1.0: Daha deterministik, güvenli, tekrarlı
          - = 1.0: Normal örnekleme
          - > 1.0: Daha yaratıcı ama daha riskli

        Top-k:
          Sadece en olası k token'dan örnekle.
          Düşük olasılıklı saçma token'ları engeller.
        """
        for _ in range(max_new_tokens):
            # Context window'u aşmamak için kırp
            idx_cond = input_ids[:, -self.config.context_length:]

            # Forward pass
            logits, _ = self(idx_cond)

            # Son pozisyonun logit'leri (sonraki token tahmini)
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Temperature
            logits = logits / temperature

            # Top-k filtreleme
            if top_k is not None and top_k > 0:
                top_k_val = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, top_k_val)
                # top_k dışındaki her şeyi -inf yap
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-p (nucleus) — kümülatif olasılık eşiği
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

            # Softmax -> olasılıklar
            probs = F.softmax(logits, dim=-1)

            # Örnekle
            next_token = torch.multinomial(probs, num_samples=1)

            # Diziye ekle
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def count_parameters(self) -> int:
        """Eğitilebilir parametre sayısı."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GPTV4(nn.Module):
    """
    GPT V4: RoPE + SwiGLU + SDPA + Residual Scaling.
    Modern LLM standartlarina uygun (LLaMA/Mistral mimarisi).
    """

    def __init__(self, config: ModelConfigV4):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)

        if not config.use_rope:
            self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        else:
            self.position_embedding = None

        self.embed_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlockV4(
                config.embedding_dim,
                config.num_heads,
                config.context_length,
                config.dropout,
                config.bias,
                use_rope=config.use_rope,
                use_swiglu=config.use_swiglu,
                use_sdpa=config.use_sdpa,
            )
            for _ in range(config.num_layers)
        ])

        self.final_norm = RMSNorm(config.embedding_dim)
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        residual_std = std / (2 * self.config.num_layers) ** 0.5

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "out_proj" in name or "down_proj" in name:
                    torch.nn.init.normal_(module.weight, mean=0.0, std=residual_std)
                else:
                    torch.nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = input_ids.shape
        device = input_ids.device

        assert T <= self.config.context_length, \
            f"Sekans uzunlugu ({T}) context_length ({self.config.context_length}) asiyor"

        tok_emb = self.token_embedding(input_ids)

        if self.position_embedding is not None:
            positions = torch.arange(T, device=device)
            pos_emb = self.position_embedding(positions)
            x = self.embed_dropout(tok_emb + pos_emb)
        else:
            x = self.embed_dropout(tok_emb)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = input_ids[:, -self.config.context_length:]
            logits, _ = self(idx_cond)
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
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("=" * 60)
    print("  GPT Model Demo")
    print("=" * 60)

    config = ModelConfig()
    model = GPT(config)

    print("\n  Model Konfigürasyonu:")
    print(f"    Vocab boyutu:      {config.vocab_size:,}")
    print(f"    Context uzunluğu:  {config.context_length}")
    print(f"    Embedding boyutu:  {config.embedding_dim}")
    print(f"    Attention heads:   {config.num_heads}")
    print(f"    Transformer katman: {config.num_layers}")
    print(f"    Toplam parametre:  {model.count_parameters():,}")

    # Forward pass testi
    B, T = 4, 32
    input_ids = torch.randint(0, config.vocab_size, (B, T))
    targets = torch.randint(0, config.vocab_size, (B, T))

    logits, loss = model(input_ids, targets)

    print("\n  Forward Pass:")
    print(f"    Input:   {input_ids.shape}  (batch={B}, seq_len={T})")
    print(f"    Logits:  {logits.shape}  (batch, seq_len, vocab_size)")
    print(f"    Loss:    {loss.item():.4f}")
    print(f"    Beklenen loss (rastgele): {-1 * torch.tensor(1/config.vocab_size).log():.4f}")
    print("    (Eğitimsiz modelin loss'u vocab_size'ın log'una yakın olmalı)")

    # Generation testi
    prompt = torch.zeros(1, 1, dtype=torch.long)
    generated = model.generate(prompt, max_new_tokens=20)
    print("\n  Generation:")
    print(f"    Prompt:    {prompt.shape}")
    print(f"    Generated: {generated.shape}")
    print(f"    Token IDs: {generated[0].tolist()}")

    # Model katmanları
    print("\n  Model Katmanları:")
    for name, module in model.named_children():
        param_count = sum(p.numel() for p in module.parameters())
        print(f"    {name:25s} -> {param_count:>10,} parametre")
