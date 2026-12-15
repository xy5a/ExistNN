import argparse
import gzip
import os
import struct
import sys
import time
import numpy as np

# ============================================================
# Vectorized NumPy EMNIST Letters (26-class A-Z) CNN Trainer
# + Per-Channel INT8 (W8A8) & Mixed W4A8 (FC1 Q_DTYPE_I4) -> .enn
#
# Architecture (NHWC activations, OHWI weights):
#   Input : 28x28x1 (uint8 [0..255] -> int8 [0..127] via x >> 1)
#   Conv1 : 3x3,  1->16, stride=1, pad=1 -> 28x28x16 -> ReLU -> MaxPool2x2 -> 14x14x16
#   Conv2 : 3x3, 16->32, stride=1, pad=1 -> 14x14x32 -> ReLU -> MaxPool2x2 ->  7x7x32
#   Conv3 : 3x3, 32->48, stride=2, pad=1 ->  4x4x48  -> ReLU (flat 768)
#   FC1   : 768->256 -> ReLU (196,608 params; exported as both W8A8 and W4A8)
#   FC2   : 256->26  (A-Z logits)
# Total: 221,840 weights, 1.44M MACs (~225 KB W8A8 / ~151 KB W4A8)
# ============================================================


def load_idx_images(path):
    with gzip.open(path, 'rb') as f:
        magic, n, h, w = struct.unpack('>IIII', f.read(16))
        assert magic == 2051, f'Bad magic {magic}'
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w)
    # EMNIST images are stored transposed (column-major); transpose to upright
    return np.ascontiguousarray(data.transpose(0, 2, 1))


def load_idx_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, n = struct.unpack('>II', f.read(8))
        assert magic == 2049, f'Bad magic {magic}'
        data = np.frombuffer(f.read(), dtype=np.uint8)
    # EMNIST Letters labels are 1..26 -> map to 0..25 ('A'..'Z')
    return (data.astype(np.int64) - 1)


def im2col(x, kh, kw, stride=1, pad=0):
    N, H, W, C = x.shape
    if pad > 0:
        x_pad = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='constant')
    else:
        x_pad = x
    oh = (H + 2 * pad - kh) // stride + 1
    ow = (W + 2 * pad - kw) // stride + 1
    sN, sH, sW, sC = x_pad.strides
    cols = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(N, oh, ow, kh, kw, C),
        strides=(sN, sH * stride, sW * stride, sH, sW, sC),
    ).reshape(N * oh * ow, kh * kw * C)
    return cols, oh, ow


def col2im(dcols, x_shape, kh, kw, stride=1, pad=0):
    N, H, W, C = x_shape
    oh = (H + 2 * pad - kh) // stride + 1
    ow = (W + 2 * pad - kw) // stride + 1
    dcols = dcols.reshape(N, oh, ow, kh, kw, C)
    dx_pad = np.zeros((N, H + 2 * pad, W + 2 * pad, C), dtype=np.float32)
    for fh in range(kh):
        for fw in range(kw):
            dx_pad[:, fh:fh + oh * stride:stride, fw:fw + ow * stride:stride, :] += dcols[:, :, :, fh, fw, :]
    if pad > 0:
        return dx_pad[:, pad:-pad, pad:-pad, :]
    return dx_pad


def maxpool2x2_fwd(x):
    N, H, W, C = x.shape
    xr = x.reshape(N, H // 2, 2, W // 2, 2, C).transpose(0, 1, 3, 5, 2, 4).reshape(N, H // 2, W // 2, C, 4)
    idx = np.argmax(xr, axis=-1)
    out = np.max(xr, axis=-1)
    return out, idx


def maxpool2x2_bwd(dout, idx, x_shape):
    N, H, W, C = x_shape
    dxr = np.zeros((N, H // 2, W // 2, C, 4), dtype=np.float32)
    grid = np.indices((N, H // 2, W // 2, C))
    dxr[grid[0], grid[1], grid[2], grid[3], idx] = dout
    return dxr.reshape(N, H // 2, W // 2, C, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(x_shape)


class EmnistCNN:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            'w1': (rng.standard_normal((16, 3, 3, 1)) * np.sqrt(2.0 / 9)).astype(np.float32),
            'b1': np.zeros(16, dtype=np.float32),
            'w2': (rng.standard_normal((32, 3, 3, 16)) * np.sqrt(2.0 / 144)).astype(np.float32),
            'b2': np.zeros(32, dtype=np.float32),
            'w3': (rng.standard_normal((48, 3, 3, 32)) * np.sqrt(2.0 / 288)).astype(np.float32),
            'b3': np.zeros(48, dtype=np.float32),
            'w4': (rng.standard_normal((256, 768)) * np.sqrt(2.0 / 768)).astype(np.float32),
            'b4': np.zeros(256, dtype=np.float32),
            'w5': (rng.standard_normal((26, 256)) * np.sqrt(2.0 / 256)).astype(np.float32),
            'b5': np.zeros(26, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x, train=False):
        N = x.shape[0]
        c1_col, h1, w1 = im2col(x, 3, 3, stride=1, pad=1)
        z1 = (c1_col @ self.params['w1'].reshape(16, -1).T + self.params['b1']).reshape(N, h1, w1, 16)
        a1 = np.maximum(0, z1)
        p1, idx1 = maxpool2x2_fwd(a1)

        c2_col, h2, w2 = im2col(p1, 3, 3, stride=1, pad=1)
        z2 = (c2_col @ self.params['w2'].reshape(32, -1).T + self.params['b2']).reshape(N, h2, w2, 32)
        a2 = np.maximum(0, z2)
        p2, idx2 = maxpool2x2_fwd(a2)

        c3_col, h3, w3 = im2col(p2, 3, 3, stride=2, pad=1)
        z3 = (c3_col @ self.params['w3'].reshape(48, -1).T + self.params['b3']).reshape(N, h3, w3, 48)
        a3 = np.maximum(0, z3)

        flat = a3.reshape(N, 768)
        z4 = flat @ self.params['w4'].T + self.params['b4']
        sig4 = 1.0 / (1.0 + np.exp(-np.clip(z4, -20.0, 20.0)))
        a4 = z4 * sig4  # SiLU (Swish) activation on FC1

        logits = a4 @ self.params['w5'].T + self.params['b5']

        if not train:
            return logits, {'a1': a1, 'p1': p1, 'a2': a2, 'p2': p2, 'a3': a3, 'z4': z4, 'a4': a4, 'logits': logits}
        cache = (x, c1_col, z1, a1.shape, idx1, p1, c2_col, z2, a2.shape, idx2, p2, c3_col, z3, a3.shape, flat, z4, sig4, a4)
        return logits, cache

    def step(self, x, y, lr=2e-3, wd=1e-4):
        N = x.shape[0]
        logits, cache = self.forward(x, train=True)
        (x, c1_col, z1, a1_sh, idx1, p1, c2_col, z2, a2_sh, idx2, p2, c3_col, z3, a3_sh, flat, z4, sig4, a4) = cache

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=1, keepdims=True)
        loss = -np.mean(np.log(probs[np.arange(N), y] + 1e-9))

        dlogits = probs
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        grads = {}
        grads['w5'] = dlogits.T @ a4 + wd * self.params['w5']
        grads['b5'] = np.sum(dlogits, axis=0)
        da4 = dlogits @ self.params['w5']

        dz4 = da4 * (sig4 * (1.0 + z4 * (1.0 - sig4)))
        grads['w4'] = dz4.T @ flat + wd * self.params['w4']
        grads['b4'] = np.sum(dz4, axis=0)
        da3 = (dz4 @ self.params['w4']).reshape(a3_sh)

        dz3 = (da3 * (z3 > 0)).reshape(N * 16, 48)
        grads['w3'] = (dz3.T @ c3_col).reshape(48, 3, 3, 32) + wd * self.params['w3']
        grads['b3'] = np.sum(dz3, axis=0)
        dp2 = col2im(dz3 @ self.params['w3'].reshape(48, -1), p2.shape, 3, 3, stride=2, pad=1)

        da2 = maxpool2x2_bwd(dp2, idx2, a2_sh)
        dz2 = (da2 * (z2 > 0)).reshape(N * 196, 32)
        grads['w2'] = (dz2.T @ c2_col).reshape(32, 3, 3, 16) + wd * self.params['w2']
        grads['b2'] = np.sum(dz2, axis=0)
        dp1 = col2im(dz2 @ self.params['w2'].reshape(32, -1), p1.shape, 3, 3, stride=1, pad=1)

        da1 = maxpool2x2_bwd(dp1, idx1, a1_sh)
        dz1 = (da1 * (z1 > 0)).reshape(N * 784, 16)
        grads['w1'] = (dz1.T @ c1_col).reshape(16, 3, 3, 1) + wd * self.params['w1']
        grads['b1'] = np.sum(dz1, axis=0)

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * (grads[k] ** 2)
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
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


def requant_np(acc, mult, shift, zp=0):
    prod = acc.astype(np.int64) * np.int64(mult)
    if shift > 0:
        res = (prod + (np.int64(1) << (shift - 1))) >> shift
    else:
        res = prod << (-shift)
    res = res + zp
    return np.clip(res, -128, 127).astype(np.int8)


def quantize_fc_w4a8(w, b, sin, sout):
    """Quantize FC layer [oc, ic] (ic % 32 == 0) into ExistNN Q_DTYPE_I4 q_block_i4_t blocks.
    ExistNN C kernel computes:
      acc = bias + sum_blk( (dot(i4_blk, x_blk) * scale_q15) >> 15 )
      out = requant(acc, mult, shift, 0)
    So if w_blk ≈ i4 * (sw_blk), we pick a global layer scale sw_max = max(sw_blk),
    set scale_q15 = round((sw_blk / sw_max) * 32767) in [0..32767],
    and global (mult, shift) represents (sin * sw_max) / sout, bias_q = round(b / (sin * sw_max)).
    """
    oc, ic = w.shape
    assert ic % 32 == 0
    num_blk = ic // 32
    w_blks = w.reshape(oc, num_blk, 32)
    blk_max = np.maximum(np.max(np.abs(w_blks), axis=2), 1e-8)
    sw_blk = blk_max / 7.0  # symmetric int4 in [-7, +7]
    sw_max = float(np.max(sw_blk))
    scale_q15 = np.clip(np.round((sw_blk / sw_max) * 32767.0), 1, 32767).astype(np.int16)
    eff_sw = sw_max * (scale_q15.astype(np.float32) / 32767.0)
    w_i4 = np.clip(np.round(w_blks / eff_sw[:, :, None]), -7, 7).astype(np.int8)

    b_q = np.round(b / (sin * sw_max)).astype(np.int32)
    mult, shift = float_to_mult_shift((sin * sw_max) / sout)

    # Pack blocks into bytes (20B per block: int16 scale_q15, int8 zp=0, uint8 res=0, uint8 qs[16])
    packed_rows = []
    for c in range(oc):
        row = bytearray()
        for blk in range(num_blk):
            row += struct.pack('<hbB', int(scale_q15[c, blk]), 0, 0)
            vals = w_i4[c, blk]
            for k in range(0, 32, 2):
                lo = int(vals[k]) & 0x0F
                hi = int(vals[k + 1]) & 0x0F
                row.append(lo | (hi << 4))
        packed_rows.append(bytes(row))
    return w_i4, scale_q15, b_q, mult, shift, packed_rows


def export_enn(path, q_layers, fc1_w4=None):
    TCOUNT = 10
    buf = bytearray()
    buf += struct.pack('<4sHH8s', b'ENN1', 1, TCOUNT, b'\x00' * 8)
    dir_start = len(buf)
    buf += b'\x00' * (TCOUNT * 32)

    def align4():
        rem = len(buf) & 3
        if rem:
            buf.extend(b'\x00' * (4 - rem))

    tensor_metas = []
    for idx, (sh, wq, bq, mults, shifts) in enumerate(q_layers):
        # Conv1/Conv2/Conv3 use fused ReLU [0, 127]; FC1 (idx=3) uses SiLU LUT -> [-128, 127]; FC2 -> [-128, 127]
        act_min, act_max = (0, 127) if idx < 3 else (-128, 127)
        if idx == 3 and fc1_w4 is not None:
            _, _, b4q, m4, s4, packed_rows = fc1_w4
            oc, ic = sh[0], sh[1]
            align4()
            w_off = len(buf)
            for row in packed_rows:
                buf.extend(row)
            w_size = len(buf) - w_off
            tensor_metas.append(struct.pack(
                '<III4HBBbbibbH',
                w_off, w_size, 0,
                oc, ic, 1, 1,
                1, 0, act_min, act_max,  # Q_DTYPE_I4, per_channel=0
                int(m4), int(s4), 0, 32,
            ))
            align4()
            b_off = len(buf)
            buf.extend(b4q.tobytes())
            b_size = len(buf) - b_off
            tensor_metas.append(struct.pack(
                '<III4HBBbbibbH',
                b_off, b_size, 0,
                oc, 1, 1, 1,
                2, 0, -128, 127,
                0, 0, 0, 0,
            ))
            continue

        oc = wq.shape[0]
        row_len = wq.shape[1]
        row_aligned = (row_len + 3) & ~3
        align4()
        w_off = len(buf)
        for c in range(oc):
            buf.extend(wq[c].tobytes())
            if row_aligned > row_len:
                buf.extend(b'\x00' * (row_aligned - row_len))
        w_size = len(buf) - w_off

        align4()
        qp_off = len(buf)
        for c in range(oc):
            buf.extend(struct.pack('<ibbH', int(mults[c]), int(shifts[c]), 0, 0))

        dims = (sh[0], sh[1], sh[2], sh[3]) if len(sh) == 4 else (sh[0], sh[1], 1, 1)
        tensor_metas.append(struct.pack(
            '<III4HBBbbibbH',
            w_off, w_size, qp_off,
            dims[0], dims[1], dims[2], dims[3],
            0, 1, act_min, act_max,  # Q_DTYPE_I8, per_channel=1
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
            2, 0, -128, 127,
            0, 0, 0, 0,
        ))

    buf[dir_start:dir_start + TCOUNT * 32] = b''.join(tensor_metas)
    with open(path, 'wb') as f:
        f.write(buf)
    print(f"Exported {path} ({len(buf)} bytes)")


def build_silu_lut_q16(scale_q16):
    """Bit-exact replica of ExistNN C q_lut_init_silu (pure-integer Q16.16)."""
    def q_sigmoid_q16(x_q16):
        if x_q16 >= 655360: return 65536
        if x_q16 <= -655360: return 0
        if x_q16 < 0: return 65536 - q_sigmoid_q16(-x_q16)
        ln2 = 45426
        k = x_q16 // ln2
        r = x_q16 - k * ln2
        r2 = (r * r) >> 16
        r3 = (r2 * r) >> 16
        r4 = (r3 * r) >> 16
        r5 = (r4 * r) >> 16
        exp_neg_r = max(0, 65536 - r + (r2 >> 1) - (r3 // 6) + (r4 // 24) - (r5 // 120))
        exp_neg_x = ((exp_neg_r + (1 << (k - 1))) >> k) if k > 0 else exp_neg_r
        denom = 65536 + exp_neg_x
        return ((65536 * 65536) + (denom >> 1)) // denom

    lut = np.zeros(256, dtype=np.int8)
    for i in range(256):
        qv = i - 256 if i >= 128 else i
        x_q16 = qv * scale_q16
        sig = q_sigmoid_q16(x_q16)
        y_q16 = (x_q16 * sig + 32768) >> 16
        half = scale_q16 >> 1
        q = ((y_q16 + half) // scale_q16) if y_q16 >= 0 else -((-y_q16 + half) // scale_q16)
        lut[i] = np.int8(max(-128, min(127, q)))
    return lut


def eval_int8_bitexact(x_q_batch, q_layers, silu_lut, fc1_w4=None):
    N = x_q_batch.shape[0]
    # Conv1
    _, w1q, b1q, m1, s1 = q_layers[0]
    col1, h1, w1 = im2col(x_q_batch, 3, 3, stride=1, pad=1)
    acc1 = col1.astype(np.int32) @ w1q.astype(np.int32).T + b1q
    a1q = np.stack([requant_np(acc1[:, c], m1[c], int(s1[c])) for c in range(16)], axis=1).reshape(N, h1, w1, 16)
    a1q = np.maximum(0, a1q)
    p1q, _ = maxpool2x2_fwd(a1q)

    # Conv2
    _, w2q, b2q, m2, s2 = q_layers[1]
    col2, h2, w2 = im2col(p1q, 3, 3, stride=1, pad=1)
    acc2 = col2.astype(np.int32) @ w2q.astype(np.int32).T + b2q
    a2q = np.stack([requant_np(acc2[:, c], m2[c], int(s2[c])) for c in range(32)], axis=1).reshape(N, h2, w2, 32)
    a2q = np.maximum(0, a2q)
    p2q, _ = maxpool2x2_fwd(a2q)

    # Conv3 (stride=2, pad=1)
    _, w3q, b3q, m3, s3 = q_layers[2]
    col3, h3, w3 = im2col(p2q, 3, 3, stride=2, pad=1)
    acc3 = col3.astype(np.int32) @ w3q.astype(np.int32).T + b3q
    a3q = np.stack([requant_np(acc3[:, c], m3[c], int(s3[c])) for c in range(48)], axis=1).reshape(N, h3, w3, 48)
    a3q = np.maximum(0, a3q)

    flat = a3q.reshape(N, 768)
    # FC1 + SiLU LUT (no ReLU clamp)
    if fc1_w4 is None:
        _, w4q, b4q, m4, s4 = q_layers[3]
        acc4 = flat.astype(np.int32) @ w4q.astype(np.int32).T + b4q
        a4q = np.stack([requant_np(acc4[:, c], m4[c], int(s4[c])) for c in range(256)], axis=1)
    else:
        w4_i4, scale_q15, b4q, m4, s4, _ = fc1_w4
        x_blks = flat.reshape(N, 24, 32).astype(np.int32)
        dots = np.einsum('nbk,cbk->ncb', x_blks, w4_i4.astype(np.int32))
        scaled = (dots * scale_q15[None, :, :].astype(np.int32)) >> 15
        acc4 = np.sum(scaled, axis=2) + b4q[None, :]
        a4q = requant_np(acc4, m4, int(s4))
    a4q = silu_lut[a4q.view(np.uint8)]

    # FC2
    _, w5q, b5q, m5, s5 = q_layers[4]
    acc5 = a4q.astype(np.int32) @ w5q.astype(np.int32).T + b5q
    outq = np.stack([requant_np(acc5[:, c], m5[c], int(s5[c])) for c in range(26)], axis=1)
    return outq


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='Train 26-class EMNIST Letters CNN and export ExistNN W8A8/W4A8 .enn + emnist100.bin')
    ap.add_argument('--data-dir', default='./data/emnist_letters',
                    help='Directory containing EMNIST Letters IDX .gz files (from https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip)')
    ap.add_argument('--out-dir', default=script_dir,
                    help='Output directory for emnist_w8a8.enn and emnist_w4a8.enn (default: script directory)')
    ap.add_argument('--dataset-out', default=None,
                    help='Output path for emnist100.bin (default: <out-dir>/emnist100.bin)')
    args = ap.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir
    dataset_out = args.dataset_out or os.path.join(out_dir, 'emnist100.bin')

    req_file = os.path.join(data_dir, 'emnist-letters-train-images-idx3-ubyte.gz')
    if not os.path.isfile(req_file):
        print(
            f'Error: EMNIST Letters IDX files not found in {data_dir!r}.\n'
            'Download gzip.zip from NIST (https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip),\n'
            'extract emnist-letters-*-idx*-ubyte.gz, and pass --data-dir /path/to/emnist_letters.',
            file=sys.stderr,
        )
        sys.exit(2)

    t0 = time.time()
    x_tr_u8 = load_idx_images(req_file)
    y_tr = load_idx_labels(os.path.join(data_dir, 'emnist-letters-train-labels-idx1-ubyte.gz'))
    x_te_u8 = load_idx_images(os.path.join(data_dir, 'emnist-letters-test-images-idx3-ubyte.gz'))
    y_te = load_idx_labels(os.path.join(data_dir, 'emnist-letters-test-labels-idx1-ubyte.gz'))
    print(f"Loaded EMNIST Letters: train={x_tr_u8.shape} labels=[{y_tr.min()}..{y_tr.max()}], test={x_te_u8.shape}")

    # Shuffle test set deterministically so first 100 samples span all 26 letters A-Z
    rng_te = np.random.default_rng(2026)
    te_perm = rng_te.permutation(len(x_te_u8))
    x_te_u8 = x_te_u8[te_perm]
    y_te = y_te[te_perm]

    x_train_i8 = (x_tr_u8 >> 1).astype(np.int8)
    x_test_i8 = (x_te_u8 >> 1).astype(np.int8)
    x_train = (x_train_i8.astype(np.float32) / 127.0)[..., None]
    x_test = (x_test_i8.astype(np.float32) / 127.0)[..., None]

    net = EmnistCNN(seed=42)
    rng = np.random.default_rng(123)
    batch_size = 128
    # Train 5 epochs x 38,400 samples/epoch (~1500 Adam steps) for solid ~90%+ 26-class accuracy
    for ep in range(5):
        perm = rng.permutation(len(x_train))[:38400]
        lr = 2.5e-3 if ep < 2 else (1.0e-3 if ep < 4 else 4e-4)
        losses = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            losses.append(net.step(x_train[idx], y_tr[idx], lr=lr))
        logits_val, _ = net.forward(x_test[:2000], train=False)
        acc = np.mean(np.argmax(logits_val, axis=1) == y_te[:2000])
        print(f"Epoch {ep+1}: loss={np.mean(losses):.4f}, val_acc(2k)={acc*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    logits_fp32, acts = net.forward(x_test[:2000], train=False)
    fp32_acc = np.mean(np.argmax(logits_fp32, axis=1) == y_te[:2000])

    s_in = 1.0 / 127.0
    s_a1 = float(np.percentile(np.abs(acts['a1']), 99.95)) / 127.0
    s_a2 = float(np.percentile(np.abs(acts['a2']), 99.95)) / 127.0
    s_a3 = float(np.percentile(np.abs(acts['a3']), 99.95)) / 127.0
    # Shared Q16 scale for FC1 pre/post SiLU LUT (bit-exact with q_lut_init_silu)
    s_fc1_raw = max(float(np.percentile(np.abs(acts['z4']), 99.95)),
                    float(np.percentile(np.abs(acts['a4']), 99.95))) / 127.0
    fc1_silu_scale_q16 = max(1, int(round(s_fc1_raw * 65536.0)))
    s_a4 = fc1_silu_scale_q16 / 65536.0
    silu_lut = build_silu_lut_q16(fc1_silu_scale_q16)
    print(f"EMNIST_FC1_SILU_SCALE_Q16 = {fc1_silu_scale_q16} (scale={s_a4:.6f})")
    s_out = float(np.percentile(np.abs(acts['logits']), 99.95)) / 127.0

    layer_defs = [
        ('w1', 'b1', s_in, s_a1),
        ('w2', 'b2', s_a1, s_a2),
        ('w3', 'b3', s_a2, s_a3),
        ('w4', 'b4', s_a3, s_a4),
        ('w5', 'b5', s_a4, s_out),
    ]
    q_layers = []
    for wk, bk, sin, sout in layer_defs:
        w = net.params[wk]
        b = net.params[bk]
        oc = w.shape[0]
        w_flat = w.reshape(oc, -1)
        w_max = np.maximum(np.max(np.abs(w_flat), axis=1), 1e-8)
        sw = w_max / 127.0
        w_q = np.clip(np.round(w_flat / sw[:, None]), -127, 127).astype(np.int8)
        b_q = np.round(b / (sin * sw)).astype(np.int32)
        mults, shifts = [], []
        for c in range(oc):
            m, sh = float_to_mult_shift((sin * sw[c]) / sout)
            mults.append(m)
            shifts.append(sh)
        q_layers.append((w.shape, w_q, b_q, np.array(mults, dtype=np.int32), np.array(shifts, dtype=np.int8)))

    fc1_w4 = quantize_fc_w4a8(net.params['w4'], net.params['b4'], s_a3, s_a4)

    x_q_2k = x_test_i8[:2000, ..., None]
    out_w8 = eval_int8_bitexact(x_q_2k, q_layers, silu_lut, fc1_w4=None)
    out_w4 = eval_int8_bitexact(x_q_2k, q_layers, silu_lut, fc1_w4=fc1_w4)

    w8_2k = np.mean(np.argmax(out_w8, axis=1) == y_te[:2000])
    w8_100 = np.mean(np.argmax(out_w8[:100], axis=1) == y_te[:100])
    w4_2k = np.mean(np.argmax(out_w4, axis=1) == y_te[:2000])
    w4_100 = np.mean(np.argmax(out_w4[:100], axis=1) == y_te[:100])
    print(f"FP32(2k): {fp32_acc*100:.2f}% | W8A8(2k): {w8_2k*100:.2f}% (100: {w8_100*100:.1f}%) | W4A8-FC1(2k): {w4_2k*100:.2f}% (100: {w4_100*100:.1f}%)")
    print("Sample[0] label:", chr(ord('A') + int(y_te[0])), f"({int(y_te[0])})")
    print("  W8A8 logits[:10]:", out_w8[0, :10].tolist(), "pred:", chr(ord('A') + int(np.argmax(out_w8[0]))))
    print("  W4A8 logits[:10]:", out_w4[0, :10].tolist(), "pred:", chr(ord('A') + int(np.argmax(out_w4[0]))))

    os.makedirs(out_dir, exist_ok=True)
    export_enn(os.path.join(out_dir, 'emnist_w8a8.enn'), q_layers, fc1_w4=None)
    export_enn(os.path.join(out_dir, 'emnist_w4a8.enn'), q_layers, fc1_w4=fc1_w4)

    os.makedirs(os.path.dirname(dataset_out), exist_ok=True)
    with open(dataset_out, 'wb') as f:
        f.write(struct.pack('<I', 100))
        for i in range(100):
            f.write(x_test_i8[i].tobytes())
            f.write(struct.pack('<B', int(y_te[i])))
    print(f"Exported {dataset_out} (100 shuffled EMNIST A-Z test images)")


if __name__ == '__main__':
    main()
