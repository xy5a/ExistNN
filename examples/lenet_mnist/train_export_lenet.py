#!/usr/bin/env python3
"""PyTorch MNIST LeNet-5 trainer & ExistNN (.enn) static-graph exporter.

Architecture:
  Input : 28x28x1 (uint8 [0..255] -> int8 [0..127] via x >> 1, scale = 1/127)
  Conv1 : 5x5, 1->6,  stride=1, pad=2 -> ReLU -> MaxPool2x2 -> 14x14x6
  Conv2 : 5x5, 6->16, stride=1, pad=0 -> ReLU -> MaxPool2x2 ->  5x5x16 (400)
  FC1   : 400->120 -> ReLU
  FC2   : 120->84  -> ReLU
  FC3   :  84->10  (logits)

Usage:
  python3 examples/lenet_mnist/train_export_lenet.py --data /path/to/mnist.npz
  python3 examples/lenet_mnist/train_export_lenet.py --synthetic --epochs 1 --out-dir /tmp/test_lenet
"""

from __future__ import annotations

import argparse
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


class LeNet5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flat(x)
        x = self.relu3(self.fc1(x))
        x = self.relu4(self.fc2(x))
        return self.fc3(x)


def load_mnist(data_path: str | None, synthetic: bool):
    if synthetic:
        rng = np.random.default_rng(42)
        x_tr = rng.integers(0, 256, size=(512, 28, 28), dtype=np.uint8)
        y_tr = rng.integers(0, 10, size=(512,), dtype=np.int64)
        x_te = rng.integers(0, 256, size=(128, 28, 28), dtype=np.uint8)
        y_te = rng.integers(0, 10, size=(128,), dtype=np.int64)
        return x_tr, y_tr, x_te, y_te

    if not data_path or not os.path.isfile(data_path):
        print(
            f"Error: MNIST npz not found at {data_path!r}. Pass --data /path/to/mnist.npz "
            "(or --synthetic for a quick smoke test).",
            file=sys.stderr,
        )
        sys.exit(2)
    d = np.load(data_path)
    return (
        d["x_train"].astype(np.uint8),
        d["y_train"].astype(np.int64),
        d["x_test"].astype(np.uint8),
        d["y_test"].astype(np.int64),
    )


def main() -> int:
    script_dir = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Train PyTorch LeNet-5 and export ExistNN .enn")
    ap.add_argument("--data", default="mnist.npz", help="Path to mnist.npz (x_train, y_train, x_test, y_test)")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic random data for smoke testing")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out-dir", type=pathlib.Path, default=script_dir)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()

    x_tr_u8, y_tr, x_te_u8, y_te = load_mnist(args.data, args.synthetic)
    x_tr_i8 = (x_tr_u8 >> 1).astype(np.int8)
    x_te_i8 = (x_te_u8 >> 1).astype(np.int8)

    x_tr_t = torch.from_numpy(x_tr_i8.astype(np.float32) / 127.0).unsqueeze(1)
    y_tr_t = torch.from_numpy(y_tr)
    x_te_t = torch.from_numpy(x_te_i8.astype(np.float32) / 127.0).unsqueeze(1)
    y_te_t = torch.from_numpy(y_te)

    loader = DataLoader(TensorDataset(x_tr_t, y_tr_t), batch_size=args.batch_size, shuffle=True)
    model = LeNet5()
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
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
        model.eval()
        with torch.no_grad():
            acc = (model(x_te_t[:2000]).argmax(dim=1) == y_te_t[:2000]).float().mean().item()
        print(f"Epoch {ep + 1}/{args.epochs}: loss={total_loss / len(x_tr_t):.4f} val_acc={acc * 100:.2f}% ({time.time() - t0:.1f}s)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_enn = args.out_dir / "lenet5.enn"
    export_pytorch_model(
        model,
        calib_data=x_te_t[:1000],
        out_enn=str(out_enn),
        input_scale=1.0 / 127.0,
        budget_bytes=16384,
    )

    n_dump = min(100, len(x_te_i8))
    ds_path = args.out_dir / "mnist100.bin"
    with open(ds_path, "wb") as f:
        f.write(struct.pack("<I", n_dump))
        for i in range(n_dump):
            f.write(x_te_i8[i].tobytes())
            f.write(struct.pack("<B", int(y_te[i])))
    print(f"Exported {ds_path} ({n_dump} test samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
