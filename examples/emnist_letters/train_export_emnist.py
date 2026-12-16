#!/usr/bin/env python3
"""PyTorch EMNIST Letters (26-class A-Z) CNN trainer & ExistNN (.enn) exporter.

Exports both W8A8 (`emnist_w8a8.enn`) and mixed W4A8-FC1 (`emnist_w4a8.enn`)
static graphs with automatic Q16.16 SiLU LUT generation and arena planning.

Architecture:
  Input : 28x28x1 (uint8 [0..255] -> int8 [0..127] via x >> 1, scale = 1/127)
  Conv1 : 3x3,  1->16, stride=1, pad=1 -> ReLU -> MaxPool2x2 -> 14x14x16
  Conv2 : 3x3, 16->32, stride=1, pad=1 -> ReLU -> MaxPool2x2 ->  7x7x32
  Conv3 : 3x3, 32->48, stride=2, pad=1 -> ReLU               ->  4x4x48 (768)
  FC1   : 768->256 -> SiLU (exported as both W8A8 and W4A8)
  FC2   : 256->26  (A-Z logits)

Usage:
  python3 examples/emnist_letters/train_export_emnist.py --data-dir /path/to/emnist_letters
  python3 examples/emnist_letters/train_export_emnist.py --synthetic --epochs 1 --out-dir /tmp/test_emnist
"""

from __future__ import annotations

import argparse
import gzip
import os
import pathlib
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
from export_pytorch import export_pytorch_model  # noqa: E402


def load_idx_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, h, w = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Bad IDX magic {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w)
    # EMNIST images are stored transposed (column-major); transpose to upright
    return np.ascontiguousarray(data.transpose(0, 2, 1))


def load_idx_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, _n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Bad IDX magic {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    # EMNIST Letters labels are 1..26 -> map to 0..25 ('A'..'Z')
    return data.astype(np.int64) - 1


class EmnistCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1)
        self.relu3 = nn.ReLU()
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(48 * 4 * 4, 256)
        self.silu = nn.SiLU()
        self.fc2 = nn.Linear(256, 26)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.flat(x)
        x = self.silu(self.fc1(x))
        return self.fc2(x)


def load_emnist(data_dir: str, synthetic: bool):
    if synthetic:
        rng = np.random.default_rng(42)
        x_tr = rng.integers(0, 256, size=(512, 28, 28), dtype=np.uint8)
        y_tr = rng.integers(0, 26, size=(512,), dtype=np.int64)
        x_te = rng.integers(0, 256, size=(128, 28, 28), dtype=np.uint8)
        y_te = rng.integers(0, 26, size=(128,), dtype=np.int64)
        return x_tr, y_tr, x_te, y_te

    req = os.path.join(data_dir, "emnist-letters-train-images-idx3-ubyte.gz")
    if not os.path.isfile(req):
        print(
            f"Error: EMNIST Letters IDX files not found in {data_dir!r}.\n"
            "Download gzip.zip from NIST, extract emnist-letters-*-idx*-ubyte.gz, "
            "and pass --data-dir /path/to/emnist_letters (or --synthetic for smoke test).",
            file=sys.stderr,
        )
        sys.exit(2)

    x_tr = load_idx_images(req)
    y_tr = load_idx_labels(os.path.join(data_dir, "emnist-letters-train-labels-idx1-ubyte.gz"))
    x_te = load_idx_images(os.path.join(data_dir, "emnist-letters-test-images-idx3-ubyte.gz"))
    y_te = load_idx_labels(os.path.join(data_dir, "emnist-letters-test-labels-idx1-ubyte.gz"))
    # Deterministic shuffle so first 100 test samples span all 26 letters A-Z
    perm = np.random.default_rng(2026).permutation(len(x_te))
    return x_tr, y_tr, x_te[perm], y_te[perm]


def main() -> int:
    script_dir = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Train PyTorch EMNIST Letters CNN and export W8A8/W4A8 .enn")
    ap.add_argument("--data-dir", default="./data/emnist_letters")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic random data for smoke testing")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out-dir", type=pathlib.Path, default=script_dir)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()

    x_tr_u8, y_tr, x_te_u8, y_te = load_emnist(args.data_dir, args.synthetic)
    x_tr_i8 = (x_tr_u8 >> 1).astype(np.int8)
    x_te_i8 = (x_te_u8 >> 1).astype(np.int8)

    x_tr_t = torch.from_numpy(x_tr_i8.astype(np.float32) / 127.0).unsqueeze(1)
    y_tr_t = torch.from_numpy(y_tr)
    x_te_t = torch.from_numpy(x_te_i8.astype(np.float32) / 127.0).unsqueeze(1)
    y_te_t = torch.from_numpy(y_te)

    loader = DataLoader(TensorDataset(x_tr_t, y_tr_t), batch_size=args.batch_size, shuffle=True)
    model = EmnistCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            acc = (model(x_te_t[:2000]).argmax(dim=1) == y_te_t[:2000]).float().mean().item()
        print(f"Epoch {ep + 1}/{args.epochs}: loss={total_loss / len(x_tr_t):.4f} val_acc={acc * 100:.2f}% ({time.time() - t0:.1f}s)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    calib = x_te_t[:1000]
    export_pytorch_model(
        model, calib, str(args.out_dir / "emnist_w8a8.enn"),
        input_scale=1.0 / 127.0, budget_bytes=28672,
    )
    export_pytorch_model(
        model, calib, str(args.out_dir / "emnist_w4a8.enn"),
        input_scale=1.0 / 127.0, w4_layers={"fc1"}, budget_bytes=28672,
    )

    n_dump = min(100, len(x_te_i8))
    ds_path = args.out_dir / "emnist100.bin"
    with open(ds_path, "wb") as f:
        f.write(struct.pack("<I", n_dump))
        for i in range(n_dump):
            f.write(x_te_i8[i].tobytes())
            f.write(struct.pack("<B", int(y_te[i])))
    print(f"Exported {ds_path} ({n_dump} test samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
