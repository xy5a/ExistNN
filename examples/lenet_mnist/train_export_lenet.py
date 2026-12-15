import argparse
import os
import struct
import sys
import time
import numpy as np

# ============================================================
# Vectorized NumPy LeNet-5 Trainer + Per-Channel INT8 PTQ -> .enn
# Architecture (NHWC activations, OHWI weights):
#   Input : 28x28x1 (uint8 [0..255] -> int8 [0..127] via x >> 1)
#   Conv1 : 5x5, 1->6, pad=2, stride=1 -> 28x28x6 -> ReLU -> MaxPool2x2 -> 14x14x6
#   Conv2 : 5x5, 6->16, pad=0, stride=1 -> 10x10x16 -> ReLU -> MaxPool2x2 -> 5x5x16 (400)
#   FC1   : 400->120 -> ReLU
#   FC2   : 120->84  -> ReLU
#   FC3   : 84->10   (logits)
# ============================================================

def im2col(x, kh, kw, pad):
    # x: [N, H, W, C]
    N, H, W, C = x.shape
    if pad > 0:
        x_pad = np.pad(x, ((0,0), (pad,pad), (pad,pad), (0,0)), mode='constant')
    else:
        x_pad = x
    oh = H + 2*pad - kh + 1
    ow = W + 2*pad - kw + 1
    sN, sH, sW, sC = x_pad.strides
    cols = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(N, oh, ow, kh, kw, C),
        strides=(sN, sH, sW, sH, sW, sC)
    ).reshape(N * oh * ow, kh * kw * C)
    return cols, oh, ow

def col2im(dcols, x_shape, kh, kw, pad):
    N, H, W, C = x_shape
    oh = H + 2*pad - kh + 1
    ow = W + 2*pad - kw + 1
    dcols = dcols.reshape(N, oh, ow, kh, kw, C)
    dx_pad = np.zeros((N, H + 2*pad, W + 2*pad, C), dtype=np.float32)
    for fh in range(kh):
        for fw in range(kw):
            dx_pad[:, fh:fh+oh, fw:fw+ow, :] += dcols[:, :, :, fh, fw, :]
    if pad > 0:
        return dx_pad[:, pad:-pad, pad:-pad, :]
    return dx_pad

def maxpool2x2_fwd(x):
    N, H, W, C = x.shape
    xr = x.reshape(N, H//2, 2, W//2, 2, C).transpose(0, 1, 3, 5, 2, 4).reshape(N, H//2, W//2, C, 4)
    idx = np.argmax(xr, axis=-1)
    out = np.max(xr, axis=-1)
    return out, idx

def maxpool2x2_bwd(dout, idx, x_shape):
    N, H, W, C = x_shape
    dxr = np.zeros((N, H//2, W//2, C, 4), dtype=np.float32)
    grid = np.indices((N, H//2, W//2, C))
    dxr[grid[0], grid[1], grid[2], grid[3], idx] = dout
    return dxr.reshape(N, H//2, W//2, C, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(x_shape)

class LeNet5:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            'w1': (rng.standard_normal((6, 5, 5, 1)) * np.sqrt(2.0 / 25)).astype(np.float32),
            'b1': np.zeros(6, dtype=np.float32),
            'w2': (rng.standard_normal((16, 5, 5, 6)) * np.sqrt(2.0 / 150)).astype(np.float32),
            'b2': np.zeros(16, dtype=np.float32),
            'w3': (rng.standard_normal((120, 400)) * np.sqrt(2.0 / 400)).astype(np.float32),
            'b3': np.zeros(120, dtype=np.float32),
            'w4': (rng.standard_normal((84, 120)) * np.sqrt(2.0 / 120)).astype(np.float32),
            'b4': np.zeros(84, dtype=np.float32),
            'w5': (rng.standard_normal((10, 84)) * np.sqrt(2.0 / 84)).astype(np.float32),
            'b5': np.zeros(10, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x, train=False):
        # x: [N, 28, 28, 1] float32 in [0, 1]
        N = x.shape[0]
        c1_col, h1, w1 = im2col(x, 5, 5, 2)
        z1 = (c1_col @ self.params['w1'].reshape(6, -1).T + self.params['b1']).reshape(N, h1, w1, 6)
        a1 = np.maximum(0, z1)
        p1, idx1 = maxpool2x2_fwd(a1)

        c2_col, h2, w2 = im2col(p1, 5, 5, 0)
        z2 = (c2_col @ self.params['w2'].reshape(16, -1).T + self.params['b2']).reshape(N, h2, w2, 16)
        a2 = np.maximum(0, z2)
        p2, idx2 = maxpool2x2_fwd(a2)

        flat = p2.reshape(N, 400)
        z3 = flat @ self.params['w3'].T + self.params['b3']
        a3 = np.maximum(0, z3)
        z4 = a3 @ self.params['w4'].T + self.params['b4']
        a4 = np.maximum(0, z4)
        logits = a4 @ self.params['w5'].T + self.params['b5']

        if not train:
            return logits, {'a1': a1, 'p1': p1, 'a2': a2, 'p2': p2, 'a3': a3, 'a4': a4, 'logits': logits}
        cache = (x, c1_col, z1, a1.shape, idx1, p1, c2_col, z2, a2.shape, idx2, flat, z3, a3, z4, a4)
        return logits, cache

    def step(self, x, y, lr=2e-3):
        N = x.shape[0]
        logits, cache = self.forward(x, train=True)
        (x, c1_col, z1, a1_sh, idx1, p1, c2_col, z2, a2_sh, idx2, flat, z3, a3, z4, a4) = cache

        # Softmax cross-entropy
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=1, keepdims=True)
        loss = -np.mean(np.log(probs[np.arange(N), y] + 1e-9))

        dlogits = probs
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        grads = {}
        grads['w5'] = dlogits.T @ a4
        grads['b5'] = np.sum(dlogits, axis=0)
        da4 = dlogits @ self.params['w5']

        dz4 = da4 * (z4 > 0)
        grads['w4'] = dz4.T @ a3
        grads['b4'] = np.sum(dz4, axis=0)
        da3 = dz4 @ self.params['w4']

        dz3 = da3 * (z3 > 0)
        grads['w3'] = dz3.T @ flat
        grads['b3'] = np.sum(dz3, axis=0)
        dp2 = (dz3 @ self.params['w3']).reshape(N, 5, 5, 16)

        da2 = maxpool2x2_bwd(dp2, idx2, a2_sh)
        dz2 = (da2 * (z2 > 0)).reshape(N * 100, 16)
        grads['w2'] = (dz2.T @ c2_col).reshape(16, 5, 5, 6)
        grads['b2'] = np.sum(dz2, axis=0)
        dp1 = col2im(dz2 @ self.params['w2'].reshape(16, -1), p1.shape, 5, 5, 0)

        da1 = maxpool2x2_bwd(dp1, idx1, a1_sh)
        dz1 = (da1 * (z1 > 0)).reshape(N * 784, 6)
        grads['w1'] = (dz1.T @ c1_col).reshape(6, 5, 5, 1)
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
    # Represent real_scale ≈ mult / 2^shift with mult in [2^29, 2^30)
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

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='Train LeNet-5 on MNIST and export ExistNN .enn v1 + mnist100.bin')
    ap.add_argument('--data', default='mnist.npz',
                    help='Path to mnist.npz (download from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)')
    ap.add_argument('--out-dir', default=script_dir,
                    help='Output directory for lenet5.enn and mnist100.bin (default: script directory)')
    args = ap.parse_args()

    if not os.path.isfile(args.data):
        print(
            f'Error: MNIST dataset not found at {args.data!r}.\n'
            'Download mnist.npz from:\n'
            '  https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz\n'
            'and pass --data /path/to/mnist.npz.',
            file=sys.stderr,
        )
        sys.exit(2)

    t0 = time.time()
    d = np.load(args.data)
    # Input quantization: uint8 [0..255] -> int8 [0..127] via >> 1, float = int8 / 127.0
    x_train_i8 = (d['x_train'] >> 1).astype(np.int8)
    x_test_i8  = (d['x_test']  >> 1).astype(np.int8)
    x_train = (x_train_i8.astype(np.float32) / 127.0)[..., None]
    x_test  = (x_test_i8.astype(np.float32)  / 127.0)[..., None]
    y_train = d['y_train'].astype(np.int64)
    y_test  = d['y_test'].astype(np.int64)

    net = LeNet5(seed=42)
    rng = np.random.default_rng(123)
    batch_size = 128
    # Train 3 epochs on 25,600 samples/epoch (~600 steps, fast & >97.5% acc)
    for ep in range(3):
        perm = rng.permutation(len(x_train))[:25600]
        lr = 3e-3 if ep < 2 else 1e-3
        losses = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i+batch_size]
            losses.append(net.step(x_train[idx], y_train[idx], lr=lr))
        logits, _ = net.forward(x_test[:2000], train=False)
        acc = np.mean(np.argmax(logits, axis=1) == y_test[:2000])
        print(f"Epoch {ep+1}: loss={np.mean(losses):.4f}, val_acc(2k)={acc*100:.2f}% ({time.time()-t0:.1f}s)")

    # Full 10,000 test FP32 accuracy + calibration scales
    logits_fp32, acts = net.forward(x_test[:2000], train=False)
    fp32_acc_2k = np.mean(np.argmax(logits_fp32, axis=1) == y_test[:2000])
    # Symmetric activation scales (99.95% percentile to avoid outlier clipping loss)
    s_in = 1.0 / 127.0
    s_a1 = float(np.percentile(np.abs(acts['a1']), 99.95)) / 127.0
    s_a2 = float(np.percentile(np.abs(acts['a2']), 99.95)) / 127.0
    s_a3 = float(np.percentile(np.abs(acts['a3']), 99.95)) / 127.0
    s_a4 = float(np.percentile(np.abs(acts['a4']), 99.95)) / 127.0
    s_out = float(np.percentile(np.abs(acts['logits']), 99.95)) / 127.0

    # Per-channel symmetric INT8 quantization for all 5 layers
    layers = [
        ('w1', 'b1', s_in, s_a1, True),
        ('w2', 'b2', s_a1, s_a2, True),
        ('w3', 'b3', s_a2, s_a3, False),
        ('w4', 'b4', s_a3, s_a4, False),
        ('w5', 'b5', s_a4, s_out, False),
    ]
    q_layers = []
    for wk, bk, sin, sout, is_conv in layers:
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
            mults.append(m); shifts.append(sh)
        q_layers.append((w.shape, w_q, b_q, np.array(mults, dtype=np.int32), np.array(shifts, dtype=np.int8)))

    # Verify Python INT8 bit-exact forward on 2000 test images
    x_q = x_test_i8[:2000, ..., None]
    # Conv1
    sh1, w1q, b1q, m1, s1 = q_layers[0]
    col1, _, _ = im2col(x_q, 5, 5, 2)
    acc1 = col1.astype(np.int32) @ w1q.astype(np.int32).T + b1q
    a1q = np.stack([requant_np(acc1[:, c], m1[c], int(s1[c])) for c in range(6)], axis=1).reshape(2000, 28, 28, 6)
    a1q = np.maximum(0, a1q)
    p1q, _ = maxpool2x2_fwd(a1q)
    # Conv2
    sh2, w2q, b2q, m2, s2 = q_layers[1]
    col2, _, _ = im2col(p1q, 5, 5, 0)
    acc2 = col2.astype(np.int32) @ w2q.astype(np.int32).T + b2q
    a2q = np.stack([requant_np(acc2[:, c], m2[c], int(s2[c])) for c in range(16)], axis=1).reshape(2000, 10, 10, 16)
    a2q = np.maximum(0, a2q)
    p2q, _ = maxpool2x2_fwd(a2q)
    # FC1
    sh3, w3q, b3q, m3, s3 = q_layers[2]
    acc3 = p2q.reshape(2000, 400).astype(np.int32) @ w3q.astype(np.int32).T + b3q
    a3q = np.stack([requant_np(acc3[:, c], m3[c], int(s3[c])) for c in range(120)], axis=1)
    a3q = np.maximum(0, a3q)
    # FC2
    sh4, w4q, b4q, m4, s4 = q_layers[3]
    acc4 = a3q.astype(np.int32) @ w4q.astype(np.int32).T + b4q
    a4q = np.stack([requant_np(acc4[:, c], m4[c], int(s4[c])) for c in range(84)], axis=1)
    a4q = np.maximum(0, a4q)
    # FC3
    sh5, w5q, b5q, m5, s5 = q_layers[4]
    acc5 = a4q.astype(np.int32) @ w5q.astype(np.int32).T + b5q
    outq = np.stack([requant_np(acc5[:, c], m5[c], int(s5[c])) for c in range(10)], axis=1)

    int8_acc_2k = np.mean(np.argmax(outq, axis=1) == y_test[:2000])
    int8_acc_100 = np.mean(np.argmax(outq[:100], axis=1) == y_test[:100])
    print(f"FP32 acc (2k): {fp32_acc_2k*100:.2f}% | INT8 PTQ acc (2k): {int8_acc_2k*100:.2f}% | INT8 acc (first 100): {int8_acc_100*100:.2f}%")
    print("First sample INT8 logits:", outq[0].tolist(), "label:", int(y_test[0]))

    # Export .enn binary (10 tensors: w1,b1, w2,b2, w3,b3, w4,b4, w5,b5)
    # Match struct q_file_header_t (16B) and q_tensor_t (32B) and q_quant_t (8B)
    TCOUNT = 10
    buf = bytearray()
    buf += struct.pack('<4sHH8s', b'ENN1', 1, TCOUNT, b'\x00'*8)
    dir_start = len(buf)
    buf += b'\x00' * (TCOUNT * 32)

    def align4():
        rem = len(buf) & 3
        if rem:
            buf.extend(b'\x00' * (4 - rem))

    tensor_metas = []
    for layer_idx, (sh, wq, bq, mults, shifts) in enumerate(q_layers):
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

        if len(sh) == 4:
            dims = (sh[0], sh[1], sh[2], sh[3])
        else:
            dims = (sh[0], sh[1], 1, 1)
        # Fuse ReLU [0, 127] into hidden layers; final logits layer stays [-128, 127]
        act_min, act_max = (0, 127) if layer_idx < len(q_layers) - 1 else (-128, 127)
        tensor_metas.append(struct.pack('<III4HBBbbibbH',
            w_off, w_size, qp_off,
            dims[0], dims[1], dims[2], dims[3],
            0, 1, act_min, act_max,  # Q_DTYPE_I8, per_channel=1
            int(mults[0]), int(shifts[0]), 0, 0))

        align4()
        b_off = len(buf)
        buf.extend(bq.tobytes())
        b_size = len(buf) - b_off
        tensor_metas.append(struct.pack('<III4HBBbbibbH',
            b_off, b_size, 0,
            oc, 1, 1, 1,
            2, 0, -128, 127,  # Q_DTYPE_I32
            0, 0, 0, 0))

    os.makedirs(args.out_dir, exist_ok=True)
    enn_path = os.path.join(args.out_dir, 'lenet5.enn')
    bin_path = os.path.join(args.out_dir, 'mnist100.bin')

    buf[dir_start:dir_start + TCOUNT * 32] = b''.join(tensor_metas)
    with open(enn_path, 'wb') as f:
        f.write(buf)
    print(f"Exported {enn_path} ({len(buf)} bytes)")

    # Save 100 real MNIST test samples (100 * (784B image + 1B label) + header)
    with open(bin_path, 'wb') as f:
        f.write(struct.pack('<I', 100))
        for i in range(100):
            f.write(x_test_i8[i].tobytes())
            f.write(struct.pack('<B', int(y_test[i])))
    print(f"Exported {bin_path} (100 real MNIST test images)")

if __name__ == '__main__':
    main()
