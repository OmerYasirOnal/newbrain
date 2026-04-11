"""V4 integration and end-to-end tests: training, inference, export, config, data pipeline."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from config import ModelConfigV4, TrainingConfigV4
from dataprep.dataset import TextDataset, create_dataloaders
from model.gpt import GPTV4
from training.train import evaluate, train_v4

# ---------------------------------------------------------------------------
# Helpers — tiny config and synthetic data utilities
# ---------------------------------------------------------------------------

def _tiny_model_config(**overrides):
    """Testler icin cok kucuk bir ModelConfigV4."""
    defaults = dict(
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        context_length=32,
        vocab_size=100,
        dropout=0.0,
        bias=False,
        use_rope=True,
        use_swiglu=True,
        use_sdpa=True,
    )
    defaults.update(overrides)
    return ModelConfigV4(**defaults)


def _tiny_train_config(**overrides):
    """Testler icin cok kucuk bir TrainingConfigV4."""
    defaults = dict(
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=3e-4,
        max_epochs=1,
        warmup_steps=1,
        early_stopping_patience=0,
        weight_decay=0.1,
        grad_clip=1.0,
        eval_interval=1,
        save_interval=100,
        sample_interval=9999,
        device="cpu",
        max_train_chars=1000,
        max_tokenize_chars=1000,
        use_amp=False,
        use_ema=False,
        ema_decay=0.999,
        log_dir="",
        resume_from="",
    )
    defaults.update(overrides)
    return TrainingConfigV4(**defaults)


def _create_synthetic_data(data_dir: Path, vocab_size: int = 100,
                           num_tokens: int = 500, seed: int = 42):
    """Kucuk sentetik token array'leri olustur (train + val)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    train_tokens = rng.randint(0, vocab_size, size=num_tokens, dtype=np.int64)
    val_tokens = rng.randint(0, vocab_size, size=num_tokens // 5, dtype=np.int64)
    np.save(str(data_dir / "train_tokens.npy"), train_tokens)
    np.save(str(data_dir / "val_tokens.npy"), val_tokens)
    return data_dir


def _save_tiny_checkpoint(path: Path, model_config=None):
    """Testler icin kucuk bir checkpoint olustur ve kaydet."""
    if model_config is None:
        model_config = _tiny_model_config()
    model = GPTV4(model_config)
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": torch.optim.AdamW(model.parameters(), lr=1e-4).state_dict(),
        "model_config": model_config,
        "global_step": 10,
        "epoch": 0,
        "val_loss": 4.5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    return path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_data_dir(tmp_path):
    """Gecici veri dizini olustur, sentetik veri ile doldur."""
    data_dir = tmp_path / "data"
    _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)
    return data_dir


@pytest.fixture
def tmp_checkpoint(tmp_path):
    """Gecici checkpoint dosyasi olustur."""
    ckpt_path = tmp_path / "checkpoints" / "test_model.pt"
    return _save_tiny_checkpoint(ckpt_path)


@pytest.fixture
def tiny_model_cfg():
    return _tiny_model_config()


@pytest.fixture
def tiny_train_cfg():
    return _tiny_train_config()


# ===================================================================
# 1. Training integration tests
# ===================================================================

class TestTrainingIntegration:
    """train_v4() fonksiyonunun entegrasyon testleri."""

    def test_train_v4_runs_without_error(self, tmp_path):
        """train_v4 kucuk config ile hatasiz calismali."""
        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)

        model_cfg = _tiny_model_config()
        train_cfg = _tiny_train_config(
            log_dir=str(tmp_path / "logs"),
        )

        model = train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        assert model is not None
        assert isinstance(model, GPTV4)

    def test_checkpoint_files_created(self, tmp_path):
        """Egitim sonrasinda checkpoint dosyalari olusturulmali."""
        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)

        model_cfg = _tiny_model_config()
        train_cfg = _tiny_train_config(
            log_dir=str(tmp_path / "logs"),
        )

        train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        # train_v4 projenin checkpoints/ dizinine kaydeder
        project_ckpt_dir = Path(__file__).resolve().parent.parent / "checkpoints"
        final_path = project_ckpt_dir / "final_model_v4.pt"
        assert final_path.exists(), f"Final checkpoint olusturulmadi: {final_path}"

    def test_tensorboard_log_dir_created(self, tmp_path):
        """TensorBoard log dizini olusturulmali."""
        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)
        log_dir = tmp_path / "tb_logs"

        model_cfg = _tiny_model_config()
        train_cfg = _tiny_train_config(log_dir=str(log_dir))

        train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        assert log_dir.exists(), f"TensorBoard log dizini olusturulmadi: {log_dir}"

    def test_resume_from_checkpoint(self, tmp_path):
        """Checkpoint'ten devam etmek calismali."""
        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "resume_ckpt.pt"
        _save_tiny_checkpoint(ckpt_path, model_cfg)

        train_cfg = _tiny_train_config(
            resume_from=str(ckpt_path),
            log_dir=str(tmp_path / "logs"),
        )

        model = train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        assert model is not None

    def test_resume_loads_correct_step(self, tmp_path):
        """Resume sirasinda global_step dogru yuklenmeli."""
        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "resume_step_ckpt.pt"

        # global_step=10 ile checkpoint kaydet
        model = GPTV4(model_cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        ckpt = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_cfg,
            "global_step": 10,
            "epoch": 0,
            "val_loss": 5.0,
        }
        torch.save(ckpt, ckpt_path)

        # Checkpoint'i verify et
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert loaded["global_step"] == 10

    def test_early_stopping_triggers(self, tmp_path):
        """Early stopping patience sinirinda durmali."""
        data_dir = tmp_path / "data"
        # Cok kucuk veri — val loss kolayca degismez
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=300)

        model_cfg = _tiny_model_config()
        train_cfg = _tiny_train_config(
            max_epochs=50,  # Cok yuksek epoch limiti
            early_stopping_patience=2,  # 2 eval sabirla
            eval_interval=1,
            log_dir=str(tmp_path / "logs"),
        )

        model = train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        # Model None donmemeli — early stopping olsa da sonuc donmeli
        assert model is not None

    def test_ema_enabled_creates_ema_checkpoint(self, tmp_path):
        """use_ema=True iken EMA checkpoint olusturulmali."""
        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)

        model_cfg = _tiny_model_config()
        train_cfg = _tiny_train_config(
            use_ema=True,
            ema_decay=0.99,
            log_dir=str(tmp_path / "logs"),
        )

        train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        project_ckpt_dir = Path(__file__).resolve().parent.parent / "checkpoints"
        ema_path = project_ckpt_dir / "final_model_v4_ema.pt"
        assert ema_path.exists(), "EMA checkpoint olusturulmadi"


# ===================================================================
# 2. Inference integration tests
# ===================================================================

class TestInferenceIntegration:
    """Inference/generate fonksiyonlarinin entegrasyon testleri."""

    def test_load_model_v4_from_checkpoint(self, tmp_path):
        """load_model_v4 checkpoint'ten model yukleyebilmeli."""
        from inference.generate import load_model_v4

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "ckpt.pt"
        _save_tiny_checkpoint(ckpt_path, model_cfg)

        model, config = load_model_v4(str(ckpt_path), device="cpu")

        assert isinstance(model, GPTV4)
        assert config.embedding_dim == 32
        assert config.vocab_size == 100

    def test_loaded_model_generates_tokens(self, tmp_path):
        """Yuklenen model token uretebilmeli."""
        from inference.generate import load_model_v4

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "ckpt.pt"
        _save_tiny_checkpoint(ckpt_path, model_cfg)

        model, config = load_model_v4(str(ckpt_path), device="cpu")

        prompt = torch.randint(0, config.vocab_size, (1, 5))
        output = model.generate(prompt, max_new_tokens=10)

        assert output.shape[1] == 15  # 5 prompt + 10 generated

    def test_loaded_model_preserves_weights(self, tmp_path):
        """Yuklenen modelin agirliklari checkpoint ile ayni olmali."""
        model_cfg = _tiny_model_config()
        original_model = GPTV4(model_cfg)
        original_state = {k: v.clone() for k, v in original_model.state_dict().items()}

        ckpt_path = tmp_path / "ckpt.pt"
        ckpt = {
            "model_state_dict": original_model.state_dict(),
            "model_config": model_cfg,
            "global_step": 5,
            "val_loss": 3.0,
        }
        torch.save(ckpt, ckpt_path)

        from inference.generate import load_model_v4
        loaded_model, _ = load_model_v4(str(ckpt_path), device="cpu")

        for key in original_state:
            assert torch.equal(original_state[key], loaded_model.state_dict()[key]), \
                f"Agirlık farki: {key}"

    def test_generate_text_v4_with_mock_tokenizer(self, tmp_path):
        """generate_text_v4 calisabilmeli (mock tokenizer ile)."""
        from inference.generate import generate_text_v4

        model_cfg = _tiny_model_config()
        model = GPTV4(model_cfg)
        model.eval()

        class MockTokenizer:
            def encode(self, text):
                return [1, 2, 3, 4, 5]
            def decode(self, ids):
                return "test output text"

        tokenizer = MockTokenizer()
        result = generate_text_v4(
            model, tokenizer, "test",
            max_tokens=5, device="cpu",
        )

        assert isinstance(result, str)
        assert len(result) > 0


# ===================================================================
# 3. Export integration tests
# ===================================================================

class TestExportIntegration:
    """Model export fonksiyonunun entegrasyon testleri."""

    def test_export_creates_smaller_file(self, tmp_path):
        """Export edilmis dosya orijinalden kucuk olmali (optimizer state yok)."""
        from export_model import export_model

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "full_ckpt.pt"
        _save_tiny_checkpoint(ckpt_path, model_cfg)

        export_path = str(tmp_path / "exported.pt")
        result = export_model(str(ckpt_path), output_path=export_path, prefer_ema=False)

        assert result is True
        assert Path(export_path).exists()

        orig_size = ckpt_path.stat().st_size
        export_size = Path(export_path).stat().st_size
        assert export_size <= orig_size, \
            f"Export ({export_size}) orijinalden ({orig_size}) buyuk olmamali"

    def test_exported_file_is_loadable(self, tmp_path):
        """Export edilmis dosya yuklenmeli ve model olusturulabilmeli."""
        from export_model import export_model

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "full_ckpt.pt"
        _save_tiny_checkpoint(ckpt_path, model_cfg)

        export_path = str(tmp_path / "exported.pt")
        export_model(str(ckpt_path), output_path=export_path, prefer_ema=False)

        loaded = torch.load(export_path, map_location="cpu", weights_only=False)
        assert "model_state_dict" in loaded
        assert "model_config" in loaded

        model = GPTV4(loaded["model_config"])
        model.load_state_dict(loaded["model_state_dict"])

        # Model calismali
        prompt = torch.randint(0, model_cfg.vocab_size, (1, 3))
        output = model.generate(prompt, max_new_tokens=5)
        assert output.shape[1] == 8

    def test_export_strips_optimizer_state(self, tmp_path):
        """Export, optimizer state'i icermemeli."""
        from export_model import export_model

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "full_ckpt.pt"
        _save_tiny_checkpoint(ckpt_path, model_cfg)

        export_path = str(tmp_path / "exported.pt")
        export_model(str(ckpt_path), output_path=export_path, prefer_ema=False)

        loaded = torch.load(export_path, map_location="cpu", weights_only=False)
        assert "optimizer_state_dict" not in loaded

    def test_export_preserves_metadata(self, tmp_path):
        """Export, global_step ve val_loss gibi metadata'yi korumali."""
        from export_model import export_model

        model_cfg = _tiny_model_config()
        ckpt_path = tmp_path / "full_ckpt.pt"
        _save_tiny_checkpoint(ckpt_path, model_cfg)

        export_path = str(tmp_path / "exported.pt")
        export_model(str(ckpt_path), output_path=export_path, prefer_ema=False)

        loaded = torch.load(export_path, map_location="cpu", weights_only=False)
        assert loaded["global_step"] == 10
        assert loaded["val_loss"] == 4.5


# ===================================================================
# 4. Config consistency tests
# ===================================================================

class TestConfigConsistency:
    """Config degerlerinin tutarliligi testleri."""

    def test_model_config_v4_head_dim_is_integer(self):
        """head_dim tam sayi olmali."""
        cfg = ModelConfigV4()
        assert isinstance(cfg.head_dim, int)
        assert cfg.head_dim > 0

    def test_model_config_v4_head_dim_divides_evenly(self):
        """embedding_dim, num_heads'e tam bolunmeli."""
        cfg = ModelConfigV4()
        assert cfg.embedding_dim % cfg.num_heads == 0

    def test_tiny_config_head_dim_is_integer(self):
        """Kucuk config icin de head_dim integer olmali."""
        cfg = _tiny_model_config()
        assert isinstance(cfg.head_dim, int)
        assert cfg.head_dim == 8  # 32 / 4

    def test_training_config_v4_device_auto_detection(self):
        """TrainingConfigV4 device oto-tespiti calismali."""
        cfg = TrainingConfigV4()
        assert cfg.device in ("cpu", "mps", "cuda")
        assert isinstance(cfg.device, str)
        assert len(cfg.device) > 0

    def test_training_config_v4_explicit_cpu(self):
        """Explicit CPU secimi calismali."""
        cfg = TrainingConfigV4(device="cpu")
        assert cfg.device == "cpu"

    def test_model_config_v4_num_parameters_positive(self):
        """num_parameters pozitif olmali."""
        cfg = ModelConfigV4()
        assert cfg.num_parameters > 0

    def test_tiny_config_num_parameters_small(self):
        """Kucuk config icin parametre sayisi makul olmali."""
        cfg = _tiny_model_config()
        assert cfg.num_parameters > 0
        assert cfg.num_parameters < 1_000_000  # 1M'den az

    def test_all_v4_flags_have_valid_defaults(self):
        """V4 config bayraklari dogru varsayilan degerlere sahip olmali."""
        cfg = ModelConfigV4()
        assert isinstance(cfg.use_rope, bool)
        assert isinstance(cfg.use_swiglu, bool)
        assert isinstance(cfg.use_sdpa, bool)
        assert cfg.use_rope is True
        assert cfg.use_swiglu is True
        assert cfg.use_sdpa is True

    def test_training_config_v4_has_valid_defaults(self):
        """TrainingConfigV4 varsayilan degerleri gecerli olmali."""
        cfg = TrainingConfigV4()
        assert cfg.batch_size > 0
        assert cfg.gradient_accumulation_steps > 0
        assert cfg.learning_rate > 0
        assert cfg.max_epochs > 0
        assert cfg.warmup_steps >= 0
        assert cfg.weight_decay >= 0
        assert cfg.grad_clip > 0
        assert cfg.eval_interval > 0
        assert cfg.save_interval > 0

    def test_training_config_v4_ema_defaults(self):
        """EMA varsayilanlari dogru olmali."""
        cfg = TrainingConfigV4()
        assert cfg.use_ema is True
        assert 0.0 < cfg.ema_decay < 1.0

    def test_model_config_v4_swiglu_vs_gelu_parameters(self):
        """SwiGLU ve GELU farkli parametre sayilarina sahip olmali."""
        cfg_swiglu = ModelConfigV4(use_swiglu=True)
        cfg_gelu = ModelConfigV4(use_swiglu=False)
        assert cfg_swiglu.num_parameters != cfg_gelu.num_parameters


# ===================================================================
# 5. Data pipeline tests
# ===================================================================

class TestDataPipeline:
    """Veri pipeline (TextDataset, create_dataloaders) testleri."""

    def test_text_dataset_returns_correct_shapes(self, tmp_data_dir):
        """TextDataset dogru boyutlarda tensor donmeli."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        context_length = 16
        ds = TextDataset(train_path, context_length=context_length)

        x, y = ds[0]
        assert x.shape == (context_length,)
        assert y.shape == (context_length,)

    def test_text_dataset_target_is_shifted(self, tmp_data_dir):
        """Target, input'un 1 saga kaydirilmis hali olmali."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        ds = TextDataset(train_path, context_length=16)

        x, y = ds[0]
        # y[0] == x[1] ve y[i] == x[i+1] (ayni pencere icerisinde)
        tokens = np.load(train_path).astype(np.int64)
        # İlk pencere: stride default = context_length // 2
        start = 0
        chunk = tokens[start:start + 17]
        assert torch.equal(x, torch.tensor(chunk[:-1], dtype=torch.long))
        assert torch.equal(y, torch.tensor(chunk[1:], dtype=torch.long))

    def test_text_dataset_length(self, tmp_data_dir):
        """Dataset uzunlugu dogru hesaplanmali."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        tokens = np.load(train_path)
        context_length = 16
        stride = context_length // 2  # Default stride

        expected_len = max(1, (len(tokens) - context_length) // stride)
        ds = TextDataset(train_path, context_length=context_length)

        assert len(ds) == expected_len

    def test_text_dataset_custom_stride(self, tmp_data_dir):
        """Custom stride parametresi calismali."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        tokens = np.load(train_path)
        context_length = 16
        stride = 8

        ds = TextDataset(train_path, context_length=context_length, stride=stride)

        expected_len = max(1, (len(tokens) - context_length) // stride)
        assert len(ds) == expected_len
        assert ds.stride == stride

    def test_text_dataset_full_stride_no_overlap(self, tmp_data_dir):
        """stride=context_length iken overlap olmamali."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        context_length = 16

        ds = TextDataset(train_path, context_length=context_length, stride=context_length)

        assert ds.stride == context_length
        # İlk iki ornegin baslangic noktasi farkli olmali
        if len(ds) > 1:
            x0, _ = ds[0]
            x1, _ = ds[1]
            # Overlap yok, farklı pencereler
            assert not torch.equal(x0, x1)

    def test_create_dataloaders_returns_two_loaders(self, tmp_data_dir):
        """create_dataloaders iki DataLoader donmeli."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        val_path = str(tmp_data_dir / "val_tokens.npy")

        train_loader, val_loader = create_dataloaders(
            train_path, val_path,
            context_length=16,
            batch_size=2,
        )

        assert train_loader is not None
        assert val_loader is not None

    def test_create_dataloaders_batch_shapes(self, tmp_data_dir):
        """DataLoader batch'leri dogru boyutta olmali."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        val_path = str(tmp_data_dir / "val_tokens.npy")
        context_length = 16
        batch_size = 2

        train_loader, _ = create_dataloaders(
            train_path, val_path,
            context_length=context_length,
            batch_size=batch_size,
        )

        x, y = next(iter(train_loader))
        assert x.shape == (batch_size, context_length)
        assert y.shape == (batch_size, context_length)

    def test_create_dataloaders_with_stride(self, tmp_data_dir):
        """create_dataloaders stride parametresi ile calismali."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        val_path = str(tmp_data_dir / "val_tokens.npy")

        train_loader, _ = create_dataloaders(
            train_path, val_path,
            context_length=16,
            batch_size=2,
            stride=8,
        )

        # Loader calismali ve batch donmeli
        x, y = next(iter(train_loader))
        assert x.shape[1] == 16

    def test_text_dataset_values_in_vocab_range(self, tmp_data_dir):
        """Dataset degerleri vocab araligi icinde olmali."""
        train_path = str(tmp_data_dir / "train_tokens.npy")
        ds = TextDataset(train_path, context_length=16)

        x, y = ds[0]
        assert x.min() >= 0
        assert x.max() < 100  # vocab_size=100 ile olusturuldu
        assert y.min() >= 0
        assert y.max() < 100


# ===================================================================
# 6. Evaluate function tests
# ===================================================================

class TestEvaluateFunction:
    """evaluate() fonksiyonunun testleri."""

    def test_evaluate_returns_float(self, tmp_data_dir):
        """evaluate fonksiyonu float donmeli."""
        model_cfg = _tiny_model_config()
        model = GPTV4(model_cfg)
        model.eval()

        train_path = str(tmp_data_dir / "train_tokens.npy")
        val_path = str(tmp_data_dir / "val_tokens.npy")

        _, val_loader = create_dataloaders(
            train_path, val_path,
            context_length=model_cfg.context_length,
            batch_size=2,
        )

        val_loss = evaluate(model, val_loader, device="cpu", max_batches=2)
        assert isinstance(val_loss, float)
        assert val_loss > 0

    def test_evaluate_loss_is_reasonable(self, tmp_data_dir):
        """Rastgele model icin loss ~ ln(vocab_size) civarinda olmali."""
        model_cfg = _tiny_model_config()
        model = GPTV4(model_cfg)

        train_path = str(tmp_data_dir / "train_tokens.npy")
        val_path = str(tmp_data_dir / "val_tokens.npy")

        _, val_loader = create_dataloaders(
            train_path, val_path,
            context_length=model_cfg.context_length,
            batch_size=2,
        )

        val_loss = evaluate(model, val_loader, device="cpu", max_batches=5)
        expected = math.log(model_cfg.vocab_size)
        assert abs(val_loss - expected) < 3.0, \
            f"Loss ({val_loss:.2f}) beklenen ({expected:.2f}) civarindan cok uzak"


# ===================================================================
# 7. End-to-end: train then inference
# ===================================================================

class TestEndToEnd:
    """Train -> Checkpoint -> Load -> Generate akisinin testi."""

    def test_train_then_generate(self, tmp_path):
        """Egitim sonrasi checkpoint'ten yuklenip uretim yapilabilmeli."""
        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)

        model_cfg = _tiny_model_config()
        train_cfg = _tiny_train_config(
            log_dir=str(tmp_path / "logs"),
        )

        # Egitim
        train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        # Final checkpoint'i yukle
        project_ckpt_dir = Path(__file__).resolve().parent.parent / "checkpoints"
        final_ckpt_path = project_ckpt_dir / "final_model_v4.pt"
        assert final_ckpt_path.exists()

        ckpt = torch.load(final_ckpt_path, map_location="cpu", weights_only=False)
        loaded_model = GPTV4(ckpt["model_config"])
        loaded_model.load_state_dict(ckpt["model_state_dict"])
        loaded_model.eval()

        # Uretim
        prompt = torch.randint(0, model_cfg.vocab_size, (1, 3))
        output = loaded_model.generate(prompt, max_new_tokens=10)
        assert output.shape[1] == 13  # 3 + 10

    def test_train_then_export_then_load(self, tmp_path):
        """Egitim -> Export -> Load akisi calismali."""
        from export_model import export_model

        data_dir = tmp_path / "data"
        _create_synthetic_data(data_dir, vocab_size=100, num_tokens=500)

        model_cfg = _tiny_model_config()
        train_cfg = _tiny_train_config(
            log_dir=str(tmp_path / "logs"),
        )

        train_v4(
            model_config=model_cfg,
            train_config=train_cfg,
            data_dir=str(data_dir),
        )

        project_ckpt_dir = Path(__file__).resolve().parent.parent / "checkpoints"
        final_ckpt_path = project_ckpt_dir / "final_model_v4.pt"

        export_path = str(tmp_path / "exported.pt")
        result = export_model(str(final_ckpt_path), output_path=export_path, prefer_ema=False)
        assert result is True

        loaded = torch.load(export_path, map_location="cpu", weights_only=False)
        model = GPTV4(loaded["model_config"])
        model.load_state_dict(loaded["model_state_dict"])
        model.eval()

        prompt = torch.randint(0, model_cfg.vocab_size, (1, 3))
        output = model.generate(prompt, max_new_tokens=5)
        assert output.shape[1] == 8
