"""
PyTorch Dataset - LLM Eğitimi İçin
====================================

Token'lanmış veriyi PyTorch DataLoader'a uygun formata çevirir.

LLM'lerin eğitim verisi çok basit:
- Input:  [t1, t2, t3, ..., t_n]     (context_length token)
- Target: [t2, t3, t4, ..., t_{n+1}] (1 kaydırılmış)

Model, her token'dan sonraki token'ı tahmin etmeye çalışır.
Bu "next-token prediction" / "causal language modeling" denir.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from config import ModelConfig


class TextDataset(Dataset):
    """
    Token dizisinden (input, target) çiftleri üreten dataset.

    Bellek-verimli: tüm token'lar memmap ile yüklenir,
    sadece istenen pencere okunur.

    stride parametresi ile overlapping pencere sayısı kontrol edilir.
    stride=context_length: overlap yok (hızlı)
    stride=1: tam overlap (yavaş, orijinal davranış)
    """

    def __init__(self, tokens_path: str, context_length: int, stride: int = 0):
        self.context_length = context_length
        self.tokens = np.load(tokens_path).astype(np.int64)
        if stride <= 0:
            stride = context_length // 2
        self.stride = stride
        self.num_samples = max(1, (len(self.tokens) - context_length) // self.stride)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        start = idx * self.stride
        chunk = self.tokens[start : start + self.context_length + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def create_dataloaders(
    train_path: str,
    val_path: str,
    context_length: int,
    batch_size: int,
    num_workers: int = 0,
    stride: int = 0,
):
    """Eğitim ve doğrulama DataLoader'larını oluştur."""
    train_ds = TextDataset(train_path, context_length, stride=stride)
    val_ds = TextDataset(val_path, context_length, stride=stride)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )

    print(f"DataLoader'lar hazır:")
    print(f"  Eğitim:    {len(train_ds):,} örnek, {len(train_loader):,} batch")
    print(f"  Doğrulama: {len(val_ds):,} örnek, {len(val_loader):,} batch")
    print(f"  Batch boyutu: {batch_size}")
    print(f"  Context uzunluğu: {context_length}")

    return train_loader, val_loader


if __name__ == "__main__":
    config = ModelConfig()
    data_dir = Path(__file__).parent.parent / "data" / "processed"

    train_path = str(data_dir / "train_tokens.npy")
    val_path = str(data_dir / "val_tokens.npy")

    if not Path(train_path).exists():
        print("Önce prepare_data.py'yi çalıştırın!")
        exit(1)

    train_loader, val_loader = create_dataloaders(
        train_path, val_path,
        context_length=config.context_length,
        batch_size=64,
    )

    # Bir batch görelim
    x, y = next(iter(train_loader))
    print(f"\nÖrnek batch:")
    print(f"  Input shape:  {x.shape}  (batch_size x context_length)")
    print(f"  Target shape: {y.shape}  (batch_size x context_length)")
    print(f"  Input[0][:10]:  {x[0][:10].tolist()}")
    print(f"  Target[0][:10]: {y[0][:10].tolist()}")
    print(f"  (Target, input'un 1 sağa kaydırılmış hali)")
