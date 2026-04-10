"""prepare_data.py CLI: HF atlanabilir (hizli smoke)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PREPARE = ROOT / "finetune" / "prepare_data.py"


@pytest.mark.skipif(not PREPARE.exists(), reason="prepare_data.py yok")
def test_prepare_data_cli_skip_hf(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out_data = tmp_path / "ftdata"
    out_data.mkdir()
    env = {
        **os.environ,
        "NEWBRAIN_SKIP_HF_DATA": "1",
        "NEWBRAIN_FINETUNE_DATA": str(out_data),
    }
    r = subprocess.run(
        [sys.executable, str(PREPARE), "--hf-max", "0"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert r.returncode == 0, r.stderr
    train = out_data / "train.jsonl"
    assert train.exists(), "train.jsonl uretilmeli"
