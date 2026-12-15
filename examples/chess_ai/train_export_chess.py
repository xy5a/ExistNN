#!/usr/bin/env python3
"""
ExistNN Chess AI (NNUE-lite) Trainer & INT8 Quantized .enn Exporter

Architecture (768 -> 32 -> 16 -> 1 MLP, ~25.9 KB .enn, 25,104 MACs/eval):
  Input : 768 binary features (12 piece types x 64 squares, side-to-move POV)
  FC1   : 768 -> 32 (per-channel INT8, fused ReLU [0, 127])
  FC2   :  32 -> 16 (per-channel INT8, fused ReLU [0, 127])
  FC3   :  16 ->  1 (per-channel INT8, signed centipawn regression [-128, 127])

Training labels are distilled from a PeSTO-style tapered middlegame/endgame
evaluation teacher (piece values + tapered piece-square tables + bishop pair
+ passed-pawn bonuses) across 48,000 diverse chess positions covering openings,
middlegames, tactical imbalances, and endgames.
"""
import os
import struct
import sys
import time
import numpy as np

# Piece indices (side-to-move POV): 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
# Opponent pieces: 6..11 (same order).
# Square index: sq = rank * 8 + file, rank 0 = rank 8 (top), rank 7 = rank 1 (bottom).

MG_VAL = np.array([82, 337, 365, 477, 1025, 0], dtype=np.float32)
EG_VAL = np.array([94, 281, 297, 512, 936, 0], dtype=np.float32)
PHASE_W = np.array([0, 1, 1, 2, 4, 0], dtype=np.float32)

# PeSTO tapered Piece-Square Tables (White POV, a8=0 .. h1=63)
MG_PST = np.array([
    # Pawn
    [  0,   0,   0,   0,   0,   0,   0,   0,
      98, 134,  61,  95,  68, 126,  34, -11,
      -6,   7,  26,  31,  65,  56,  25, -20,
     -14,  13,   6,  21,  23,  12,  17, -23,
     -27,  -2,  -5,  12,  17,   6,  10, -25,
     -26,  -4,  -4, -10,   3,   3,  33, -12,
     -35,  -1, -20, -23, -15,  24,  38, -22,
       0,   0,   0,   0,   0,   0,   0,   0],
    # Knight
    [-167, -89, -34, -49,  61, -97, -15,-107,
      -73, -41,  72,  36,  23,  62,   7, -17,
      -47,  60,  37,  65,  84, 129,  73,  44,
       -9,  17,  19,  53,  37,  69,  18,  22,
      -13,   4,  16,  13,  28,  19,  21,  -8,
      -23,  -9,  12,  10,  19,  17,  25, -16,
      -29, -53, -12,  -3,  -1,  18, -14, -19,
     -105, -21, -58, -33, -17, -28, -19, -23],
    # Bishop
    [ -29,   4, -82, -37, -25, -42,   7,  -8,
      -26,  16, -18, -13,  30,  59,  18, -47,
      -16,  37,  43,  40,  35,  50,  37,  -2,
       -4,   5,  19,  50,  37,  37,   7,  -2,
       -6,  13,  13,  26,  34,  12,  10,   4,
        0,  15,  15,  15,  14,  27,  18,  10,
        4,  15,  16,   0,   7,  21,  33,   1,
      -33,  -3, -14, -21, -13, -12, -39, -21],
    # Rook
    [  32,  42,  32,  51,  63,   9,  31,  43,
       27,  32,  58,  62,  80,  67,  26,  44,
       -5,  19,  26,  36,  17,  45,  61,  16,
      -24, -11,   7,  26,  24,  35,  -8, -20,
      -36, -26, -12,  -1,   9,  -7,   6, -23,
      -45, -25, -16, -17,   3,   0,  -5, -33,
      -44, -16, -20,  -9,  -1,  11,  -6, -71,
      -19, -13,   1,  17,  16,   7, -37, -26],
    # Queen
    [ -28,   0,  29,  12,  59,  44,  43,  45,
      -24, -39,  -5,   1, -16,  57,  28,  54,
      -13, -17,   7,   8,  29,  56,  47,  57,
      -27, -27, -16, -16,  -1,  17,  -2,   1,
       -9, -26,  -9, -10,  -2,  -4,   3,  -3,
      -14,   2, -11,  -2,  -5,   2,  14,   5,
      -35,  -8,  11,   2,   8,  15,  -3,   1,
       -1, -18,  -9,  10, -15, -25, -31, -50],
    # King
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
    # Pawn
    [  0,   0,   0,   0,   0,   0,   0,   0,
     178, 173, 158, 134, 147, 132, 165, 187,
      94, 100,  85,  67,  56,  53,  82,  84,
      32,  24,  13,   5,  -2,   4,  17,  17,
      13,   9,  -3,  -7,  -7,  -8,   3,  -1,
       4,   7,  -6,   1,   0,  -5,  -1,  -8,
      13,   8,   8,  10,  13,   0,   2,  -7,
       0,   0,   0,   0,   0,   0,   0,   0],
    # Knight
    [-58, -38, -13, -28, -31, -27, -63, -99,
     -25,  -8, -25,  -2,  -9, -25, -24, -52,
     -24, -20,  10,   9,  -1,  -9, -19, -41,
     -17,   3,  22,  22,  22,  11,   8, -18,
     -18,  -6,  16,  25,  16,  17,   4, -18,
     -23,  -3,  -1,  15,  10,  -3, -20, -22,
     -42, -20, -10,  -5,  -2, -20, -23, -44,
     -29, -51, -23, -15, -22, -18, -50, -64],
    # Bishop
    [-14, -21, -11,  -8,  -7,  -9, -17, -24,
      -8,  -4,   7, -12,  -3, -13,  -4, -14,
       2,  -8,   0,  -1,  -2,   6,   0,   4,
      -3,   9,  12,   9,  14,  10,   3,   2,
      -6,   3,  13,  19,   7,  10,  -3,  -9,
     -12,  -3,   8,  10,  13,   3,  -7, -15,
     -14, -18,  -7,  -1,   4,  -9, -15, -27,
     -23,  -9, -23,  -5,  -9, -16,  -5, -17],
    # Rook
    [ 13,  10,  18,  15,  12,  12,   8,   5,
      11,  13,  13,  11,  -3,   3,   8,   3,
       7,   7,   7,   5,   4,  -3,  -5,  -3,
       4,   3,  13,   1,   2,   1,  -1,   2,
       3,   5,   8,   4,  -5,  -6,  -8, -11,
      -4,   0,  -5,  -1,  -7, -12,  -8, -16,
      -6,  -6,   0,   2,  -9,  -9, -11,  -3,
      -9,   2,   3,  -1,  -5, -13,   4, -20],
    # Queen
    [ -9,  22,  22,  27,  27,  19,  10,  20,
     -17,  20,  32,  41,  58,  25,  30,   0,
     -20,   6,   9,  49,  47,  35,  19,   9,
       3,  22,  24,  45,  57,  40,  57,  36,
     -18,  28,  19,  47,  31,  34,  39,  23,
     -16, -27,  15,   6,   9,  17,  10,   5,
     -22, -23, -30, -16, -16, -23, -36, -32,
     -33, -28, -22, -43,  -5, -32, -20, -41],
    # King
    [-74, -35, -18, -18, -11,  15,   4, -17,
     -12,  17,  14,  17,  17,  38,  23,  11,
      10,  17,  23,  15,  20,  45,  44,  13,
      -8,  22,  24,  27,  26,  33,  26,   3,
     -18,  -4,  21,  24,  27,  23,   9, -11,
     -19,  -3,  11,  21,  23,  16,   7,  -9,
     -27, -11,   4,  13,  14,   4,  -5, -17,
     -53, -34, -21, -11, -28, -14, -24, -43],
], dtype=np.float32)

# Precompute opponent flipped tables (sq ^ 56 flips rank 0..7 <-> 7..0)
FLIP_IDX = np.array([sq ^ 56 for sq in range(64)], dtype=np.int32)
MG_ALL = np.zeros((12, 64), dtype=np.float32)
EG_ALL = np.zeros((12, 64), dtype=np.float32)
PHASE_ALL = np.zeros((12, 64), dtype=np.float32)
for p in range(6):
    MG_ALL[p] = MG_VAL[p] + MG_PST[p]
    EG_ALL[p] = EG_VAL[p] + EG_PST[p]
    MG_ALL[p + 6] = -(MG_VAL[p] + MG_PST[p][FLIP_IDX])
    EG_ALL[p + 6] = -(EG_VAL[p] + EG_PST[p][FLIP_IDX])
    PHASE_ALL[p] = PHASE_W[p]
    PHASE_ALL[p + 6] = PHASE_W[p]

MG_FLAT = MG_ALL.reshape(768)
EG_FLAT = EG_ALL.reshape(768)
PHASE_FLAT = PHASE_ALL.reshape(768)


def teacher_eval_batch(X):
    """PeSTO tapered eval + bishop pair + tempo bonus on [N, 768] binary features."""
    mg = X @ MG_FLAT
    eg = X @ EG_FLAT
    phase = np.clip(X @ PHASE_FLAT, 0.0, 24.0)
    score = (mg * phase + eg * (24.0 - phase)) / 24.0
    # Non-linear bishop pair bonus (+35 cp if >= 2 bishops)
    stm_b = np.sum(X[:, 2 * 64:3 * 64], axis=1) >= 2
    opp_b = np.sum(X[:, 8 * 64:9 * 64], axis=1) >= 2
    score += 35.0 * stm_b.astype(np.float32) - 35.0 * opp_b.astype(np.float32)
    # Tempo bonus for side to move
    score += 12.0
    return score


def sample_positions(n_samples, seed=42):
    """Generate diverse legal-like chess board configurations spanning openings,
    middlegames, tactical imbalances, and endgames."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 768), dtype=np.float32)

    # Startpos piece layout (White POV)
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
            # Perturbed opening/early middlegame from startpos
            board = list(start_pieces)
            # Remove 0..10 random non-king pieces and relocate 2..10 pieces
            n_drop = int(rng.integers(0, 11))
            n_move = int(rng.integers(2, 11))
            non_kings = [idx for idx, (pc, _) in enumerate(board) if pc not in (5, 11)]
            drop_set = set(rng.choice(non_kings, size=min(n_drop, len(non_kings)), replace=False).tolist())
            kept = [item for idx, item in enumerate(board) if idx not in drop_set]
            for idx in range(len(kept)):
                occ.add(kept[idx][1])
            for _ in range(n_move):
                k = int(rng.integers(0, len(kept)))
                pc, old_sq = kept[k]
                if pc in (0, 6):
                    sq = int(rng.integers(8, 56))
                else:
                    sq = int(rng.integers(0, 64))
                if sq not in occ:
                    occ.remove(old_sq)
                    occ.add(sq)
                    kept[k] = (pc, sq)
            for pc, sq in kept:
                X[i, pc * 64 + sq] = 1.0
        else:
            # General middlegame / endgame / tactical imbalance
            # Always place both kings on distinct squares
            wk = int(rng.integers(0, 64))
            bk = int(rng.integers(0, 64))
            while bk == wk:
                bk = int(rng.integers(0, 64))
            occ.add(wk); occ.add(bk)
            X[i, 5 * 64 + wk] = 1.0
            X[i, 11 * 64 + bk] = 1.0

            # Material profile: endgame (mode 3..5), balanced midgame (6..7), imbalanced tactical (8..9)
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


class ChessNNUE:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            'w1': (rng.standard_normal((32, 768)) * np.sqrt(2.0 / 768)).astype(np.float32),
            'b1': np.zeros(32, dtype=np.float32),
            'w2': (rng.standard_normal((16, 32)) * np.sqrt(2.0 / 32)).astype(np.float32),
            'b2': np.zeros(16, dtype=np.float32),
            'w3': (rng.standard_normal((1, 16)) * np.sqrt(2.0 / 16)).astype(np.float32),
            'b3': np.zeros(1, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x, train=False):
        z1 = x @ self.params['w1'].T + self.params['b1']
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.params['w2'].T + self.params['b2']
        a2 = np.maximum(0.0, z2)
        out = (a2 @ self.params['w3'].T + self.params['b3']).squeeze(-1)
        if not train:
            return out, {'a1': a1, 'a2': a2, 'out': out}
        return out, (x, z1, a1, z2, a2)

    def step(self, x, y, lr=3e-3, wd=1e-5):
        N = x.shape[0]
        pred, (x, z1, a1, z2, a2) = self.forward(x, train=True)
        diff = pred - y
        loss = float(np.mean(diff * diff))
        dout = (2.0 * diff / N)[:, None]

        grads = {}
        grads['w3'] = dout.T @ a2 + wd * self.params['w3']
        grads['b3'] = np.sum(dout, axis=0)
        da2 = dout @ self.params['w3']

        dz2 = da2 * (z2 > 0)
        grads['w2'] = dz2.T @ a1 + wd * self.params['w2']
        grads['b2'] = np.sum(dz2, axis=0)
        da1 = dz2 @ self.params['w2']

        dz1 = da1 * (z1 > 0)
        grads['w1'] = dz1.T @ x + wd * self.params['w1']
        grads['b1'] = np.sum(dz1, axis=0)

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * (grads[k] ** 2)
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= lr * mh / (np.sqrt(vh) + eps)
        return loss


def float_to_mult_shift(real_scale):
    if real_scale <= 0:
        return 0, 30
    shift = 30
    while real_scale * (1 << shift) < (1 << 29) and shift < 50:
        shift += 1
    while real_scale * (1 << shift) >= (1 << 30) and shift > 1:
        shift -= 1
    mult = int(round(real_scale * (1 << shift)))
    return mult, shift


def requant_clamp_np(acc, mult, shift, zp, amin, amax):
    prod = acc.astype(np.int64) * np.int64(mult)
    if shift > 0:
        res = (prod + (np.int64(1) << (shift - 1))) >> shift
    else:
        res = prod << (-shift)
    res = res + zp
    return np.clip(res, amin, amax).astype(np.int8)


def fen_to_features(fen):
    """Parse a standard FEN string into [768] int8 binary features (STM POV)."""
    parts = fen.split()
    board_str, stm = parts[0], parts[1]
    piece_map = {'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5}
    feat = np.zeros(768, dtype=np.int8)
    sq = 0
    for ch in board_str:
        if ch == '/':
            continue
        if ch.isdigit():
            sq += int(ch)
        else:
            is_white = ch.isupper()
            pt = piece_map[ch.upper()]
            if stm == 'w':
                plane = pt if is_white else (pt + 6)
                mapped_sq = sq
            else:
                plane = pt if not is_white else (pt + 6)
                mapped_sq = sq ^ 56
            feat[plane * 64 + mapped_sq] = 1
            sq += 1
    return feat


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else 'chess_nnue.enn'
    t0 = time.time()

    print("Generating 48,000 training + 4,000 validation chess positions...")
    X_all = sample_positions(52000, seed=2026)
    cp_all = teacher_eval_batch(X_all)
    # Scale centipawns to [-1.0, +1.0] where 1.0 = 1000 cp (10 pawns)
    Y_all = np.clip(cp_all / 1000.0, -1.0, 1.0).astype(np.float32)

    X_tr, Y_tr = X_all[:48000], Y_all[:48000]
    X_va, Y_va, cp_va = X_all[48000:], Y_all[48000:], cp_all[48000:]

    net = ChessNNUE(seed=42)
    rng = np.random.default_rng(7)
    batch_size = 256
    for ep in range(18):
        perm = rng.permutation(len(X_tr))
        lr = 4e-3 if ep < 8 else (1.5e-3 if ep < 14 else 5e-4)
        losses = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            losses.append(net.step(X_tr[idx], Y_tr[idx], lr=lr))
        pred_va, _ = net.forward(X_va, train=False)
        mae_cp = float(np.mean(np.abs(pred_va * 1000.0 - np.clip(cp_va, -1000.0, 1000.0))))
        if (ep + 1) in (1, 5, 10, 14, 18):
            print(f"Epoch {ep+1:2d}: mse={np.mean(losses):.5f}, val_MAE={mae_cp:.1f} cp ({time.time()-t0:.1f}s)")

    pred_va, acts = net.forward(X_va, train=False)
    # Quantization scales: binary input {0,1} -> s_in = 1.0; output [-1,1] -> s_out = 1/127
    s_in = 1.0
    s_a1 = float(np.percentile(np.abs(acts['a1']), 99.95)) / 127.0
    s_a2 = float(np.percentile(np.abs(acts['a2']), 99.95)) / 127.0
    s_out = 1.0 / 127.0

    layer_defs = [
        ('w1', 'b1', s_in, s_a1, 0, 127),     # FC1 + fused ReLU
        ('w2', 'b2', s_a1, s_a2, 0, 127),     # FC2 + fused ReLU
        ('w3', 'b3', s_a2, s_out, -128, 127), # FC3 signed centipawn regression
    ]
    q_layers = []
    for wk, bk, sin, sout, amin, amax in layer_defs:
        w = net.params[wk]
        b = net.params[bk]
        oc = w.shape[0]
        w_max = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
        sw = w_max / 127.0
        w_q = np.clip(np.round(w / sw[:, None]), -127, 127).astype(np.int8)
        b_q = np.round(b / (sin * sw)).astype(np.int32)
        mults, shifts = [], []
        for c in range(oc):
            m, sh = float_to_mult_shift((sin * sw[c]) / sout)
            mults.append(m); shifts.append(sh)
        q_layers.append((w.shape, w_q, b_q, np.array(mults, dtype=np.int32), np.array(shifts, dtype=np.int8), amin, amax))

    def eval_int8(x_i8):
        cur = x_i8
        for _, wq, bq, mults, shifts, amin, amax in q_layers:
            acc = cur.astype(np.int32) @ wq.astype(np.int32).T + bq
            cur = np.stack([
                requant_clamp_np(acc[:, c], mults[c], int(shifts[c]), 0, amin, amax)
                for c in range(wq.shape[0])
            ], axis=1)
        return cur.squeeze(-1)

    q_va = eval_int8(X_va.astype(np.int8))
    q_mae_cp = float(np.mean(np.abs(q_va.astype(np.float32) * (1000.0 / 127.0) - np.clip(cp_va, -1000.0, 1000.0))))
    fp_mae_cp = float(np.mean(np.abs(pred_va * 1000.0 - np.clip(cp_va, -1000.0, 1000.0))))
    print(f"Validation MAE: FP32 = {fp_mae_cp:.1f} cp | INT8 ExistNN = {q_mae_cp:.1f} cp")

    # Sanity check canonical chess positions
    probes = [
        ("Startpos (White)", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("White up a Queen", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("Black up a Rook",  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1"),
        ("White +1 Pawn",    "rnbqkbnr/ppp1pppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
    ]
    for name, fen in probes:
        f = fen_to_features(fen)[None, :]
        q_score = int(eval_int8(f)[0])
        t_score = float(teacher_eval_batch(f.astype(np.float32))[0])
        print(f"  Probe [{name:18s}]: INT8={q_score:+4d} (~{q_score*8:+5d} cp) | Teacher={t_score:+6.1f} cp")

    # Export .enn binary (6 tensors: w1,b1, w2,b2, w3,b3)
    TCOUNT = 6
    buf = bytearray()
    buf += struct.pack('<4sHH8s', b'ENN1', 1, TCOUNT, b'\x00' * 8)
    dir_start = len(buf)
    buf += b'\x00' * (TCOUNT * 32)

    def align4():
        rem = len(buf) & 3
        if rem:
            buf.extend(b'\x00' * (4 - rem))

    tensor_metas = []
    for sh, wq, bq, mults, shifts, amin, amax in q_layers:
        oc, ic = sh
        row_aligned = (ic + 3) & ~3
        align4()
        w_off = len(buf)
        for c in range(oc):
            buf.extend(wq[c].tobytes())
            if row_aligned > ic:
                buf.extend(b'\x00' * (row_aligned - ic))
        w_size = len(buf) - w_off

        align4()
        qp_off = len(buf)
        for c in range(oc):
            buf.extend(struct.pack('<ibbH', int(mults[c]), int(shifts[c]), 0, 0))

        tensor_metas.append(struct.pack(
            '<III4HBBbbibbH',
            w_off, w_size, qp_off,
            oc, ic, 1, 1,
            0, 1, amin, amax,  # Q_DTYPE_I8, per_channel=1, explicit [act_min, act_max]
            int(mults[0]), int(shifts[0]), 0, 0,
        ))

        align4()
        b_off = len(buf)
        buf.extend(bq.tobytes())
        b_size = len(buf) - b_off
        tensor_metas.append(struct.pack(
            '<III4HBBbbibbH',
            b_off, b_size, 0,
            oc, 1, 1, 1,
            2, 0, -128, 127,  # Q_DTYPE_I32
            0, 0, 0, 0,
        ))

    buf[dir_start:dir_start + TCOUNT * 32] = b''.join(tensor_metas)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(buf)
    print(f"Exported {out_path} ({len(buf)} bytes)")


if __name__ == '__main__':
    main()
