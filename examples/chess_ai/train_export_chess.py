#!/usr/bin/env python3
"""PyTorch Chess AI (NNUE-lite) trainer & ExistNN (.enn) exporter.

Architecture (768 -> 32 -> 16 -> 1 MLP, ~25.9 KB .enn, 25,104 MACs/eval):
  Input : 768 binary features (12 piece types x 64 squares, side-to-move POV)
  FC1   : 768 -> 32 (per-channel INT8, fused ReLU [0, 127])
  FC2   :  32 -> 16 (per-channel INT8, fused ReLU [0, 127])
  FC3   :  16 ->  1 (per-channel INT8, signed centipawn regression [-128, 127])

Training labels are distilled from a PeSTO-style tapered middlegame/endgame
evaluation teacher across diverse chess positions (zero external dataset needed).

Usage:
  python3 examples/chess_ai/train_export_chess.py
  python3 examples/chess_ai/train_export_chess.py --samples 4000 --epochs 3 --out /tmp/chess_test.enn
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
from export_pytorch import export_pytorch_model  # noqa: E402

# Piece indices (STM POV): 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K; Opponent: 6..11
MG_VAL = np.array([82, 337, 365, 477, 1025, 0], dtype=np.float32)
EG_VAL = np.array([94, 281, 297, 512, 936, 0], dtype=np.float32)
PHASE_W = np.array([0, 1, 1, 2, 4, 0], dtype=np.float32)

MG_PST = np.array([
    [  0,   0,   0,   0,   0,   0,   0,   0,
      98, 134,  61,  95,  68, 126,  34, -11,
      -6,   7,  26,  31,  65,  56,  25, -20,
     -14,  13,   6,  21,  23,  12,  17, -23,
     -27,  -2,  -5,  12,  17,   6,  10, -25,
     -26,  -4,  -4, -10,   3,   3,  33, -12,
     -35,  -1, -20, -23, -15,  24,  38, -22,
       0,   0,   0,   0,   0,   0,   0,   0],
    [-167, -89, -34, -49,  61, -97, -15,-107,
      -73, -41,  72,  36,  23,  62,   7, -17,
      -47,  60,  37,  65,  84, 129,  73,  44,
       -9,  17,  19,  53,  37,  69,  18,  22,
      -13,   4,  16,  13,  28,  19,  21,  -8,
      -23,  -9,  12,  10,  19,  17,  25, -16,
      -29, -53, -12,  -3,  -1,  18, -14, -19,
     -105, -21, -58, -33, -17, -28, -19, -23],
    [ -29,   4, -82, -37, -25, -42,   7,  -8,
      -26,  16, -18, -13,  30,  59,  18, -47,
      -16,  37,  43,  40,  35,  50,  37,  -2,
       -4,   5,  19,  50,  37,  37,   7,  -2,
       -6,  13,  13,  26,  34,  12,  10,   4,
        0,  15,  15,  15,  14,  27,  18,  10,
        4,  15,  16,   0,   7,  21,  33,   1,
      -33,  -3, -14, -21, -13, -12, -39, -21],
    [  32,  42,  32,  51,  63,   9,  31,  43,
       27,  32,  58,  62,  80,  67,  26,  44,
       -5,  19,  26,  36,  17,  45,  61,  16,
      -24, -11,   7,  26,  24,  35,  -8, -20,
      -36, -26, -12,  -1,   9,  -7,   6, -23,
      -45, -25, -16, -17,   3,   0,  -5, -33,
      -44, -16, -20,  -9,  -1,  11,  -6, -71,
      -19, -13,   1,  17,  16,   7, -37, -26],
    [ -28,   0,  29,  12,  59,  44,  43,  45,
      -24, -39,  -5,   1, -16,  57,  28,  54,
      -13, -17,   7,   8,  29,  56,  47,  57,
      -27, -27, -16, -16,  -1,  17,  -2,   1,
       -9, -26,  -9, -10,  -2,  -4,   3,  -3,
      -14,   2, -11,  -2,  -5,   2,  14,   5,
      -35,  -8,  11,   2,   8,  15,  -3,   1,
       -1, -18,  -9,  10, -15, -25, -31, -50],
    [ -65,  23,  16, -15, -56, -34,   2,  13,
       29,  -1, -20,  -7,  -8,  -4, -38, -29,
       -9,  24,   2, -16, -20,   6,  22, -22,
      -17, -20, -12, -27, -30, -25, -14, -36,
      -49,  -1, -27, -39, -46, -44, -33, -51,
      -14, -14, -22, -46, -44, -30, -15, -27,
        1,   7,  -8, -64, -43, -16,   9,   8,
      -15,  36,  12, -54,   8, -28,  24,  14],
], dtype=np.float32)

EG_PST = np.array([
    [  0,   0,   0,   0,   0,   0,   0,   0,
     178, 173, 158, 134, 147, 132, 165, 187,
      94, 100,  85,  67,  56,  53,  82,  84,
      32,  24,  13,   5,  -2,   4,  17,  17,
      13,   9,  -3,  -7,  -7,  -8,   3,  -1,
       4,   7,  -6,   1,   0,  -5,  -1,  -8,
      13,   8,   8,  10,  13,   0,   2,  -7,
       0,   0,   0,   0,   0,   0,   0,   0],
    [-58, -38, -13, -28, -31, -27, -63, -99,
     -25,  -8, -25,  -2,  -9, -25, -24, -52,
     -24, -20,  10,   9,  -1,  -9, -19, -41,
     -17,   3,  22,  22,  22,  11,   8, -18,
     -18,  -6,  16,  25,  16,  17,   4, -18,
     -23,  -3,  -1,  15,  10,  -3, -20, -22,
     -42, -20, -10,  -5,  -2, -20, -23, -44,
     -29, -51, -23, -15, -22, -18, -50, -64],
    [-14, -21, -11,  -8,  -7,  -9, -17, -24,
      -8,  -4,   7, -12,  -3, -13,  -4, -14,
       2,  -8,   0,  -1,  -2,   6,   0,   4,
      -3,   9,  12,   9,  14,  10,   3,   2,
      -6,   3,  13,  19,   7,  10,  -3,  -9,
     -12,  -3,   8,  10,  13,   3,  -7, -15,
     -14, -18,  -7,  -1,   4,  -9, -15, -27,
     -23,  -9, -23,  -5,  -9, -16,  -5, -17],
    [ 13,  10,  18,  15,  12,  12,   8,   5,
      11,  13,  13,  11,  -3,   3,   8,   3,
       7,   7,   7,   5,   4,  -3,  -5,  -3,
       4,   3,  13,   1,   2,   1,  -1,   2,
       3,   5,   8,   4,  -5,  -6,  -8, -11,
      -4,   0,  -5,  -1,  -7, -12,  -8, -16,
      -6,  -6,   0,   2,  -9,  -9, -11,  -3,
      -9,   2,   3,  -1,  -5, -13,   4, -20],
    [ -9,  22,  22,  27,  27,  19,  10,  20,
     -17,  20,  32,  41,  58,  25,  30,   0,
     -20,   6,   9,  49,  47,  35,  19,   9,
       3,  22,  24,  45,  57,  40,  57,  36,
     -18,  28,  19,  47,  31,  34,  39,  23,
     -16, -27,  15,   6,   9,  17,  10,   5,
     -22, -23, -30, -16, -16, -23, -36, -32,
     -33, -28, -22, -43,  -5, -32, -20, -41],
    [-74, -35, -18, -18, -11,  15,   4, -17,
     -12,  17,  14,  17,  17,  38,  23,  11,
      10,  17,  23,  15,  20,  45,  44,  13,
      -8,  22,  24,  27,  26,  33,  26,   3,
     -18,  -4,  21,  24,  27,  23,   9, -11,
     -19,  -3,  11,  21,  23,  16,   7,  -9,
     -27, -11,   4,  13,  14,   4,  -5, -17,
     -53, -34, -21, -11, -28, -14, -24, -43],
], dtype=np.float32)

FLIP_IDX = np.array([sq ^ 56 for sq in range(64)], dtype=np.int32)
MG_ALL = np.zeros((12, 64), dtype=np.float32)
EG_ALL = np.zeros((12, 64), dtype=np.float32)
PHASE_ALL = np.zeros((12, 64), dtype=np.float32)
for _p in range(6):
    MG_ALL[_p] = MG_VAL[_p] + MG_PST[_p]
    EG_ALL[_p] = EG_VAL[_p] + EG_PST[_p]
    MG_ALL[_p + 6] = -(MG_VAL[_p] + MG_PST[_p][FLIP_IDX])
    EG_ALL[_p + 6] = -(EG_VAL[_p] + EG_PST[_p][FLIP_IDX])
    PHASE_ALL[_p] = PHASE_W[_p]
    PHASE_ALL[_p + 6] = PHASE_W[_p]

MG_FLAT = MG_ALL.reshape(768)
EG_FLAT = EG_ALL.reshape(768)
PHASE_FLAT = PHASE_ALL.reshape(768)


def teacher_eval_batch(X: np.ndarray) -> np.ndarray:
    mg = X @ MG_FLAT
    eg = X @ EG_FLAT
    phase = np.clip(X @ PHASE_FLAT, 0.0, 24.0)
    score = (mg * phase + eg * (24.0 - phase)) / 24.0
    stm_b = np.sum(X[:, 2 * 64 : 3 * 64], axis=1) >= 2
    opp_b = np.sum(X[:, 8 * 64 : 9 * 64], axis=1) >= 2
    score += 35.0 * stm_b.astype(np.float32) - 35.0 * opp_b.astype(np.float32)
    score += 12.0
    return score


def sample_positions(n_samples: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 768), dtype=np.float32)
    start_pieces = [
        (3, 56), (1, 57), (2, 58), (4, 59), (5, 60), (2, 61), (1, 62), (3, 63),
        *[(0, 48 + f) for f in range(8)],
        (9, 0), (7, 1), (8, 2), (10, 3), (11, 4), (8, 5), (7, 6), (9, 7),
        *[(6, 8 + f) for f in range(8)],
    ]
    for i in range(n_samples):
        mode = i % 10
        occ = set()
        if mode < 3:
            board = list(start_pieces)
            n_drop = int(rng.integers(0, 11))
            n_move = int(rng.integers(2, 11))
            non_kings = [idx for idx, (pc, _) in enumerate(board) if pc not in (5, 11)]
            drop_set = set(rng.choice(non_kings, size=min(n_drop, len(non_kings)), replace=False).tolist())
            kept = [item for idx, item in enumerate(board) if idx not in drop_set]
            for _, sq in kept:
                occ.add(sq)
            for _ in range(n_move):
                k = int(rng.integers(0, len(kept)))
                pc, old_sq = kept[k]
                sq = int(rng.integers(8, 56)) if pc in (0, 6) else int(rng.integers(0, 64))
                if sq not in occ:
                    occ.remove(old_sq)
                    occ.add(sq)
                    kept[k] = (pc, sq)
            for pc, sq in kept:
                X[i, pc * 64 + sq] = 1.0
        else:
            wk = int(rng.integers(0, 64))
            bk = int(rng.integers(0, 64))
            while bk == wk:
                bk = int(rng.integers(0, 64))
            occ.add(wk)
            occ.add(bk)
            X[i, 5 * 64 + wk] = 1.0
            X[i, 11 * 64 + bk] = 1.0
            if mode <= 5:
                max_p, max_minor, max_r, max_q = 5, 2, 1, 1
            elif mode <= 7:
                max_p, max_minor, max_r, max_q = 8, 4, 2, 1
            else:
                max_p, max_minor, max_r, max_q = 7, 4, 2, 2
            for side_off in (0, 6):
                counts = [
                    int(rng.integers(0, max_p + 1)),
                    int(rng.integers(0, max_minor // 2 + 1)),
                    int(rng.integers(0, max_minor // 2 + 1)),
                    int(rng.integers(0, max_r + 1)),
                    int(rng.integers(0, max_q + 1)),
                ]
                for ptype, cnt in enumerate(counts):
                    for _ in range(cnt):
                        for _try in range(8):
                            sq = int(rng.integers(8, 56)) if ptype == 0 else int(rng.integers(0, 64))
                            if sq not in occ:
                                occ.add(sq)
                                X[i, (side_off + ptype) * 64 + sq] = 1.0
                                break
    return X


class ChessNNUE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(768, 32)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(32, 16)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)


def main() -> int:
    script_dir = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Train PyTorch Chess NNUE-lite and export ExistNN .enn")
    ap.add_argument("--out", type=pathlib.Path, default=script_dir / "chess_nnue.enn")
    ap.add_argument("--samples", type=int, default=52000)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--graph", action="store_true", help="Export as static graph instead of weight-only pack")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()

    n_val = max(256, args.samples // 13)
    n_tr = args.samples - n_val
    print(f"Generating {n_tr} train + {n_val} val chess positions...")
    X_all = sample_positions(args.samples, seed=2026)
    cp_all = teacher_eval_batch(X_all)
    Y_all = np.clip(cp_all / 1000.0, -1.0, 1.0).astype(np.float32)[:, None]

    X_tr_t = torch.from_numpy(X_all[:n_tr])
    Y_tr_t = torch.from_numpy(Y_all[:n_tr])
    X_va_t = torch.from_numpy(X_all[n_tr:])
    cp_va = np.clip(cp_all[n_tr:], -1000.0, 1000.0)

    loader = DataLoader(TensorDataset(X_tr_t, Y_tr_t), batch_size=args.batch_size, shuffle=True)
    model = ChessNNUE()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    loss_fn = nn.MSELoss()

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
        if (ep + 1) in (1, 5, 10, 14, args.epochs):
            model.eval()
            with torch.no_grad():
                pred_va = model(X_va_t).squeeze(-1).numpy()
            mae_cp = float(np.mean(np.abs(pred_va * 1000.0 - cp_va)))
            print(f"Epoch {ep + 1:2d}/{args.epochs}: mse={total_loss / n_tr:.5f}, val_MAE={mae_cp:.1f} cp ({time.time() - t0:.1f}s)")

    export_pytorch_model(
        model,
        calib_data=X_va_t[:2000],
        out_enn=str(args.out),
        input_scale=1.0,
        percentile=99.95,
        pack_only=(not args.graph),
        budget_bytes=1024 if args.graph else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
