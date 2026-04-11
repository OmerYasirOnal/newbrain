"""V4 model bilesenlerinin kapsamli testleri: config, attention, transformer, GPT, EMA."""
import math

import pytest
import torch

from config import ModelConfigV4, TrainingConfigV4
from model.attention import CausalSelfAttentionV4, RotaryEmbedding, apply_rotary_emb
from model.gpt import GPTV4
from model.transformer import FeedForward, SwiGLUFeedForward, TransformerBlockV4
from training.train import EMA

# ---------------------------------------------------------------------------
# Fixtures — kucuk config'ler, hizli CPU testleri
# ---------------------------------------------------------------------------

@pytest.fixture
def small_cfg():
    """Testler icin kucuk bir ModelConfigV4."""
    return ModelConfigV4(
        vocab_size=256,
        context_length=32,
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
        bias=False,
        use_rope=True,
        use_swiglu=True,
        use_sdpa=True,
    )


@pytest.fixture
def small_model(small_cfg):
    """Kucuk bir GPTV4 modeli (CPU)."""
    model = GPTV4(small_cfg)
    model.eval()
    return model


# ===================================================================
# 1. ModelConfigV4 testleri
# ===================================================================

class TestModelConfigV4:
    def test_head_dim(self):
        cfg = ModelConfigV4(embedding_dim=512, num_heads=8)
        assert cfg.head_dim == 64

    def test_head_dim_divides_evenly(self):
        cfg = ModelConfigV4(embedding_dim=512, num_heads=8)
        assert cfg.embedding_dim % cfg.num_heads == 0

    def test_num_parameters_positive(self):
        cfg = ModelConfigV4()
        assert cfg.num_parameters > 0

    def test_num_parameters_rope_vs_no_rope(self):
        cfg_rope = ModelConfigV4(use_rope=True)
        cfg_no_rope = ModelConfigV4(use_rope=False)
        # RoPE icermez positional embedding -> daha az parametre
        assert cfg_rope.num_parameters < cfg_no_rope.num_parameters

    def test_num_parameters_swiglu_vs_gelu(self):
        cfg_swiglu = ModelConfigV4(use_swiglu=True)
        cfg_gelu = ModelConfigV4(use_swiglu=False)
        # SwiGLU ve GELU farkli parametre sayilarina sahip
        assert cfg_swiglu.num_parameters != cfg_gelu.num_parameters

    def test_default_flags(self):
        cfg = ModelConfigV4()
        assert cfg.use_rope is True
        assert cfg.use_swiglu is True
        assert cfg.use_sdpa is True


# ===================================================================
# 2. TrainingConfigV4 testleri
# ===================================================================

class TestTrainingConfigV4:
    def test_device_set_automatically(self):
        cfg = TrainingConfigV4()
        assert cfg.device in ("cpu", "mps", "cuda")

    def test_explicit_device(self):
        cfg = TrainingConfigV4(device="cpu")
        assert cfg.device == "cpu"

    def test_gradient_accumulation_default(self):
        cfg = TrainingConfigV4()
        assert cfg.gradient_accumulation_steps == 4

    def test_ema_defaults(self):
        cfg = TrainingConfigV4()
        assert cfg.use_ema is True
        assert cfg.ema_decay == 0.999


# ===================================================================
# 3. RotaryEmbedding testleri
# ===================================================================

class TestRotaryEmbedding:
    def test_output_shapes(self):
        head_dim = 64
        rope = RotaryEmbedding(head_dim, max_seq_len=128)
        cos, sin = rope(seq_len=32)
        assert cos.shape == (32, head_dim // 2)
        assert sin.shape == (32, head_dim // 2)

    def test_cache_rebuild_longer_seq(self):
        head_dim = 64
        rope = RotaryEmbedding(head_dim, max_seq_len=32)
        # Baslangicta cache 32 uzunlugunda
        assert rope.cos_cached.shape[0] == 32
        # Daha uzun sekans isteyelim -> cache yeniden olusturulmali
        cos, sin = rope(seq_len=64)
        assert cos.shape == (64, head_dim // 2)
        assert sin.shape == (64, head_dim // 2)
        # Cache simdi >= 64 olmali
        assert rope.cos_cached.shape[0] >= 64

    def test_values_in_range(self):
        rope = RotaryEmbedding(64, max_seq_len=128)
        cos, sin = rope(seq_len=10)
        # cos ve sin degerleri [-1, 1] araliginda olmali
        assert cos.min() >= -1.0
        assert cos.max() <= 1.0
        assert sin.min() >= -1.0
        assert sin.max() <= 1.0


# ===================================================================
# 4. apply_rotary_emb testleri
# ===================================================================

class TestApplyRotaryEmb:
    def test_output_shape_matches_input(self):
        B, H, T, D = 2, 4, 16, 64
        x = torch.randn(B, H, T, D)
        rope = RotaryEmbedding(D, max_seq_len=128)
        cos, sin = rope(T)
        out = apply_rotary_emb(x, cos, sin)
        assert out.shape == x.shape

    def test_values_change_after_rotation(self):
        B, H, T, D = 2, 4, 16, 64
        x = torch.randn(B, H, T, D)
        rope = RotaryEmbedding(D, max_seq_len=128)
        cos, sin = rope(T)
        out = apply_rotary_emb(x, cos, sin)
        # Rotasyon uygulandiktan sonra degerler degismeli
        assert not torch.allclose(out, x, atol=1e-6)

    def test_different_positions_different_rotations(self):
        B, H, T, D = 1, 1, 8, 64
        # Tum pozisyonlarda ayni deger
        x = torch.ones(B, H, T, D)
        rope = RotaryEmbedding(D, max_seq_len=128)
        cos, sin = rope(T)
        out = apply_rotary_emb(x, cos, sin)
        # Farkli pozisyonlardaki ciktilar farkli olmali (pozisyon bilgisi)
        assert not torch.allclose(out[0, 0, 0], out[0, 0, 1], atol=1e-6)


# ===================================================================
# 5. CausalSelfAttentionV4 testleri
# ===================================================================

class TestCausalSelfAttentionV4:
    def test_forward_shapes(self):
        B, T, C = 2, 16, 64
        attn = CausalSelfAttentionV4(
            embedding_dim=C, num_heads=4, context_length=32,
            dropout=0.0, use_rope=True, use_sdpa=True,
        )
        attn.eval()
        x = torch.randn(B, T, C)
        out = attn(x)
        assert out.shape == (B, T, C)

    def test_causal_masking(self):
        """Gelecekteki tokenlar mevcut token'in ciktisini etkilememeli."""
        B, T, C = 1, 8, 64
        attn = CausalSelfAttentionV4(
            embedding_dim=C, num_heads=4, context_length=32,
            dropout=0.0, use_rope=True, use_sdpa=True,
        )
        attn.eval()

        x = torch.randn(B, T, C)
        out_full = attn(x)

        # Sadece ilk 4 token'i isledigimizde, ilk 4 token'in ciktisi ayni olmali
        x_short = x[:, :4, :]
        out_short = attn(x_short)

        # ilk 4 pozisyonun ciktisi, tam sekans icinde de ayni olmali
        assert torch.allclose(out_full[:, :4, :], out_short, atol=1e-5), \
            "Causal masking: gelecekteki tokenlar gecmisi etkilememeli"

    def test_sdpa_vs_manual_similar(self):
        """SDPA ve manual attention benzer sonuclar vermeli."""
        B, T, C = 2, 8, 64
        torch.manual_seed(42)
        attn_sdpa = CausalSelfAttentionV4(
            embedding_dim=C, num_heads=4, context_length=32,
            dropout=0.0, use_rope=True, use_sdpa=True,
        )
        attn_manual = CausalSelfAttentionV4(
            embedding_dim=C, num_heads=4, context_length=32,
            dropout=0.0, use_rope=True, use_sdpa=False,
        )
        # Ayni agirliklari paylas
        attn_manual.load_state_dict(attn_sdpa.state_dict(), strict=False)

        attn_sdpa.eval()
        attn_manual.eval()

        x = torch.randn(B, T, C)
        out_sdpa = attn_sdpa(x)
        out_manual = attn_manual(x)

        assert torch.allclose(out_sdpa, out_manual, atol=1e-4), \
            "SDPA ve manual attention yakin sonuclar vermeli"


# ===================================================================
# 6. SwiGLUFeedForward testleri
# ===================================================================

class TestSwiGLUFeedForward:
    def test_forward_shapes(self):
        B, T, C = 2, 16, 64
        ffn = SwiGLUFeedForward(embedding_dim=C, dropout=0.0)
        x = torch.randn(B, T, C)
        out = ffn(x)
        assert out.shape == (B, T, C)

    def test_output_dim_matches_input(self):
        for dim in [64, 128, 256]:
            ffn = SwiGLUFeedForward(embedding_dim=dim, dropout=0.0)
            x = torch.randn(1, 4, dim)
            out = ffn(x)
            assert out.shape[-1] == dim

    def test_hidden_dim_alignment(self):
        """Hidden dim 64'e yuvarlanmali."""
        ffn = SwiGLUFeedForward(embedding_dim=100, dropout=0.0)
        # gate_proj: (100, hidden_dim) -> hidden_dim 64'in kati olmali
        hidden_dim = ffn.gate_proj.out_features
        assert hidden_dim % 64 == 0


# ===================================================================
# 7. TransformerBlockV4 testleri
# ===================================================================

class TestTransformerBlockV4:
    def test_forward_shapes(self):
        B, T, C = 2, 16, 64
        block = TransformerBlockV4(
            embedding_dim=C, num_heads=4, context_length=32,
            dropout=0.0, use_rope=True, use_swiglu=True, use_sdpa=True,
        )
        block.eval()
        x = torch.randn(B, T, C)
        out = block(x)
        assert out.shape == (B, T, C)

    def test_residual_connections(self):
        """Residual baglantilar: cikti, girdiden cok farkli olmamali (init sonrasi)."""
        B, T, C = 1, 8, 64
        torch.manual_seed(0)
        block = TransformerBlockV4(
            embedding_dim=C, num_heads=4, context_length=32,
            dropout=0.0, use_rope=True, use_swiglu=True, use_sdpa=True,
        )
        block.eval()
        x = torch.randn(B, T, C)
        out = block(x)
        # Init sonrasi agirliklari kucuk -> residual hakim -> out ~ x
        diff = (out - x).abs().mean()
        assert diff < 5.0, f"Residual baglanti: init sonrasi fark cok buyuk: {diff}"

    def test_output_changes_with_input(self):
        B, T, C = 1, 8, 64
        block = TransformerBlockV4(
            embedding_dim=C, num_heads=4, context_length=32,
            dropout=0.0, use_rope=True, use_swiglu=True, use_sdpa=True,
        )
        block.eval()
        x1 = torch.randn(B, T, C)
        x2 = torch.randn(B, T, C)
        out1 = block(x1)
        out2 = block(x2)
        assert not torch.allclose(out1, out2, atol=1e-6)


# ===================================================================
# 8. GPTV4 testleri
# ===================================================================

class TestGPTV4:
    def test_forward_logit_shape(self, small_cfg, small_model):
        B, T = 2, 16
        ids = torch.randint(0, small_cfg.vocab_size, (B, T))
        logits, loss = small_model(ids)
        assert logits.shape == (B, T, small_cfg.vocab_size)
        assert loss is None

    def test_forward_loss_computation(self, small_cfg, small_model):
        B, T = 2, 16
        ids = torch.randint(0, small_cfg.vocab_size, (B, T))
        targets = torch.randint(0, small_cfg.vocab_size, (B, T))
        logits, loss = small_model(ids, targets)
        assert loss is not None
        assert loss.item() > 0
        # Rastgele model icin loss ~ ln(vocab_size) civarinda olmali
        expected = math.log(small_cfg.vocab_size)
        assert abs(loss.item() - expected) < 3.0, \
            f"Loss ({loss.item():.2f}) beklenen ({expected:.2f}) civarindan cok uzak"

    def test_generate_output_grows(self, small_cfg, small_model):
        prompt = torch.randint(0, small_cfg.vocab_size, (1, 3))
        new_tokens = 10
        out = small_model.generate(prompt, max_new_tokens=new_tokens)
        assert out.shape[1] == 3 + new_tokens

    def test_generate_preserves_prompt(self, small_cfg, small_model):
        prompt = torch.randint(0, small_cfg.vocab_size, (1, 5))
        out = small_model.generate(prompt, max_new_tokens=5)
        assert torch.equal(out[:, :5], prompt)

    def test_weight_tying(self, small_model):
        """lm_head.weight ve token_embedding.weight ayni nesne olmali."""
        assert small_model.lm_head.weight is small_model.token_embedding.weight

    def test_residual_scaling(self, small_cfg):
        """out_proj ve down_proj agirliklari diger Linear'lardan daha kucuk std'ye sahip olmali."""
        torch.manual_seed(42)
        model = GPTV4(small_cfg)

        other_stds = []
        residual_stds = []

        for name, param in model.named_parameters():
            if "weight" not in name:
                continue
            if "out_proj" in name or "down_proj" in name:
                residual_stds.append(param.data.std().item())
            elif any(k in name for k in ["qkv_proj", "gate_proj", "up_proj"]):
                other_stds.append(param.data.std().item())

        if residual_stds and other_stds:
            avg_residual = sum(residual_stds) / len(residual_stds)
            avg_other = sum(other_stds) / len(other_stds)
            assert avg_residual < avg_other, \
                f"Residual scaling: out_proj std ({avg_residual:.4f}) >= diger std ({avg_other:.4f})"

    def test_count_parameters(self, small_model):
        count = small_model.count_parameters()
        assert count > 0
        assert isinstance(count, int)

    def test_context_length_assertion(self, small_cfg, small_model):
        """context_length'i asan sekans hata vermeli."""
        B = 1
        T = small_cfg.context_length + 1
        ids = torch.randint(0, small_cfg.vocab_size, (B, T))
        with pytest.raises(AssertionError):
            small_model(ids)

    def test_no_position_embedding_with_rope(self, small_cfg):
        """use_rope=True iken position_embedding olmamali."""
        model = GPTV4(small_cfg)
        assert model.position_embedding is None

    def test_position_embedding_without_rope(self):
        """use_rope=False iken position_embedding olmali."""
        cfg = ModelConfigV4(
            vocab_size=256, context_length=32, embedding_dim=64,
            num_heads=4, num_layers=2, dropout=0.0,
            use_rope=False,
        )
        model = GPTV4(cfg)
        assert model.position_embedding is not None


# ===================================================================
# 9. EMA testleri
# ===================================================================

class TestEMA:
    def test_shadow_tracks_model(self, small_cfg):
        model = GPTV4(small_cfg)
        ema = EMA(model, decay=0.9)

        # Shadow baslangicta model'in agirliklarinin kopyasi
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert torch.equal(ema.shadow[name], param.data)

        # Model'i degistir
        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn_like(param) * 0.1)

        ema.update(model)

        # Shadow artik ne eski ne yeni agirlik -> aralarinda bir yerde
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert not torch.equal(ema.shadow[name], param.data), \
                    "Shadow, model'le ayni olmamali (decay < 1)"

    def test_apply_and_restore(self, small_cfg):
        model = GPTV4(small_cfg)
        ema = EMA(model, decay=0.9)

        # Model'i degistir
        with torch.no_grad():
            for param in model.parameters():
                param.add_(1.0)

        ema.update(model)

        # Apply: shadow agirliklarini model'e yukle
        ema.apply(model)
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert torch.allclose(param.data, ema.shadow[name]), \
                    "Apply sonrasi model shadow ile ayni olmali"

        # Restore: orijinal (modify edilmis) agirliklara geri don
        ema.restore(model)
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Restore sonrasi backup'taki degerler (modify edilmis) geri gelmeli
                assert not torch.allclose(param.data, ema.shadow[name]), \
                    "Restore sonrasi model shadow'dan farkli olmali"

    def test_ema_decay_zero_equals_current(self, small_cfg):
        """decay=0 ise shadow her zaman son model agirliklarina esit olmali."""
        model = GPTV4(small_cfg)
        ema = EMA(model, decay=0.0)

        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn_like(param))

        ema.update(model)

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert torch.allclose(ema.shadow[name], param.data, atol=1e-6), \
                    "decay=0: shadow == current weights"


# ===================================================================
# 10. AMP uyumluluk testleri
# ===================================================================

class TestAMPCompatibility:
    def test_autocast_forward(self, small_cfg, small_model):
        """Model torch.amp.autocast ile calismali."""
        B, T = 2, 16
        ids = torch.randint(0, small_cfg.vocab_size, (B, T))
        targets = torch.randint(0, small_cfg.vocab_size, (B, T))

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits, loss = small_model(ids, targets)

        assert logits.shape == (B, T, small_cfg.vocab_size)
        assert loss is not None
        assert torch.isfinite(loss)

    def test_autocast_generate(self, small_cfg, small_model):
        """Generate autocast altinda calismali."""
        prompt = torch.randint(0, small_cfg.vocab_size, (1, 3))

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = small_model.generate(prompt, max_new_tokens=5)

        assert out.shape[1] == 8


# ===================================================================
# 11. Config toggle testleri
# ===================================================================

class TestConfigToggles:
    def _make_cfg(self, **kwargs):
        defaults = dict(
            vocab_size=256, context_length=32, embedding_dim=64,
            num_heads=4, num_layers=2, dropout=0.0, bias=False,
        )
        defaults.update(kwargs)
        return ModelConfigV4(**defaults)

    def test_no_rope(self):
        """use_rope=False: model calismali, positional embedding olmali."""
        cfg = self._make_cfg(use_rope=False, use_swiglu=True, use_sdpa=True)
        model = GPTV4(cfg)
        model.eval()
        B, T = 1, 8
        ids = torch.randint(0, cfg.vocab_size, (B, T))
        logits, _ = model(ids)
        assert logits.shape == (B, T, cfg.vocab_size)
        assert model.position_embedding is not None

    def test_no_swiglu(self):
        """use_swiglu=False: standart GELU FFN kullanilmali."""
        cfg = self._make_cfg(use_rope=True, use_swiglu=False, use_sdpa=True)
        model = GPTV4(cfg)
        model.eval()
        B, T = 1, 8
        ids = torch.randint(0, cfg.vocab_size, (B, T))
        logits, _ = model(ids)
        assert logits.shape == (B, T, cfg.vocab_size)
        # FFN bloklari FeedForward olmali, SwiGLUFeedForward degil
        for block in model.blocks:
            assert isinstance(block.ffn, FeedForward)

    def test_no_sdpa(self):
        """use_sdpa=False: manual attention fallback calismali."""
        cfg = self._make_cfg(use_rope=True, use_swiglu=True, use_sdpa=False)
        model = GPTV4(cfg)
        model.eval()
        B, T = 1, 8
        ids = torch.randint(0, cfg.vocab_size, (B, T))
        logits, _ = model(ids)
        assert logits.shape == (B, T, cfg.vocab_size)

    def test_all_disabled(self):
        """Tum V4 ozellikler kapatildiginda model yine calismali."""
        cfg = self._make_cfg(use_rope=False, use_swiglu=False, use_sdpa=False)
        model = GPTV4(cfg)
        model.eval()
        B, T = 1, 8
        ids = torch.randint(0, cfg.vocab_size, (B, T))
        targets = torch.randint(0, cfg.vocab_size, (B, T))
        logits, loss = model(ids, targets)
        assert logits.shape == (B, T, cfg.vocab_size)
        assert loss is not None
        assert torch.isfinite(loss)

    def test_all_enabled(self):
        """Tum V4 ozellikler acik (default)."""
        cfg = self._make_cfg(use_rope=True, use_swiglu=True, use_sdpa=True)
        model = GPTV4(cfg)
        model.eval()
        B, T = 1, 8
        ids = torch.randint(0, cfg.vocab_size, (B, T))
        logits, _ = model(ids)
        assert logits.shape == (B, T, cfg.vocab_size)

    def test_generate_with_all_toggles(self):
        """Her toggle kombinasyonunda generate calismali."""
        for rope in (True, False):
            for swiglu in (True, False):
                for sdpa in (True, False):
                    cfg = self._make_cfg(use_rope=rope, use_swiglu=swiglu, use_sdpa=sdpa)
                    model = GPTV4(cfg)
                    model.eval()
                    prompt = torch.randint(0, cfg.vocab_size, (1, 3))
                    out = model.generate(prompt, max_new_tokens=3)
                    assert out.shape == (1, 6), \
                        f"Generate hatasi: rope={rope}, swiglu={swiglu}, sdpa={sdpa}"
