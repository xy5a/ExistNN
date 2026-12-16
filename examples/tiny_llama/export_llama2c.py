#!/usr/bin/env python3
"""
Convert a llama2.c v0 FP32 checkpoint (e.g. stories260K.bin, stories15M.bin)
into a standalone ExistNN v2 (ENN2) static graph with RoPE + GQA/MHA KV-cache.

Features:
  - Folds RMSNorm gamma into downstream Linear weights (zero extra gamma tensors,
    exact RMS=64 normalized input scale).
  - Supports W8A8 (`--dtype i8`) or mixed W4A8 (`--dtype i4`, automatically uses
    block-interleaved Q4_0 for layers with in_ch % 32 == 0 and W8A8 otherwise).
  - Separates hot activation `arena` (96 KiB SRAM Scratchpad) from `Q_SLOT_KV`
    (packed into SRAM when arena+KV <= 96 KiB, or spilled to ZRAM/Swap otherwise).

Example:
  python3 examples/tiny_llama/export_llama2c.py \
      --ckpt stories260K.bin --tok tok512.bin --out stories260k.enn \
      --max-seq 256 --dtype i8
"""

import argparse
import math
import pathlib
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import export_enn as enn  # noqa: E402


def load_tokenizer(path: pathlib.Path, vocab_size: int) -> Tuple[List[str], List[float]]:
    raw = path.read_bytes()
    off = 4  # skip max_token_length
    vocab: List[str] = []
    scores: List[float] = []
    for _ in range(vocab_size):
        sc, slen = struct.unpack_from("<fi", raw, off)
        off += 8
        vocab.append(raw[off : off + slen].decode("utf-8", errors="replace"))
        off += slen
        scores.append(sc)
    return vocab, scores


def bpe_encode(text: str, vocab: Sequence[str], scores: Sequence[float]) -> List[int]:
    tok_to_id = {t: i for i, t in enumerate(vocab)}
    tokens = [1]  # BOS
    for ch in text:
        if ch in tok_to_id:
            tokens.append(tok_to_id[ch])
        else:
            for b in ch.encode("utf-8"):
                bt = f"<0x{b:02X}>"
                if bt in tok_to_id:
                    tokens.append(tok_to_id[bt])
    while True:
        best_score = -1e10
        best_id = -1
        best_idx = -1
        for i in range(len(tokens) - 1):
            mid = tok_to_id.get(vocab[tokens[i]] + vocab[tokens[i + 1]], -1)
            if mid != -1 and scores[mid] > best_score:
                best_score = scores[mid]
                best_id = mid
                best_idx = i
        if best_idx == -1:
            break
        tokens[best_idx] = best_id
        tokens.pop(best_idx + 1)
    return tokens


def bpe_decode(tokens: Sequence[int], vocab: Sequence[str]) -> str:
    out: List[str] = []
    for t in tokens:
        if t in (0, 1, 2):
            continue
        s = vocab[t]
        if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            out.append(chr(int(s[3:5], 16)))
        else:
            out.append(s)
    return "".join(out)


def load_llama2c(path: pathlib.Path) -> Tuple[Dict[str, int], Dict[str, np.ndarray]]:
    raw = path.read_bytes()
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack_from("<7i", raw, 0)
    shared = vocab_size > 0
    vocab_size = abs(vocab_size)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim

    arr = np.frombuffer(raw, dtype=np.float32, offset=28)
    pos = 0

    def take(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        v = arr[pos : pos + n].reshape(shape).copy()
        pos += n
        return v

    w: Dict[str, np.ndarray] = {}
    w["emb"] = take((vocab_size, dim))
    w["rms_att"] = take((n_layers, dim))
    w["wq"] = take((n_layers, dim, dim))
    w["wk"] = take((n_layers, kv_dim, dim))
    w["wv"] = take((n_layers, kv_dim, dim))
    w["wo"] = take((n_layers, dim, dim))
    w["rms_ffn"] = take((n_layers, dim))
    w["w1"] = take((n_layers, hidden_dim, dim))
    w["w2"] = take((n_layers, dim, hidden_dim))
    w["w3"] = take((n_layers, hidden_dim, dim))
    w["rms_final"] = take((dim,))
    if shared:
        w["wcls"] = w["emb"]
    else:
        rem = len(arr) - pos
        if rem > vocab_size * dim:
            pos += seq_len * head_dim
        w["wcls"] = take((vocab_size, dim))

    cfg = dict(
        dim=dim, hidden_dim=hidden_dim, n_layers=n_layers,
        n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim,
        kv_dim=kv_dim, vocab_size=vocab_size, seq_len=seq_len, shared=int(shared),
    )
    return cfg, w


def _rmsnorm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return (x / math.sqrt(float(np.mean(x * x)) + 1e-5)) * weight


def _rope(x: np.ndarray, pos: int, n_heads: int, head_dim: int) -> np.ndarray:
    out = x.reshape(n_heads, head_dim).copy()
    for i in range(0, head_dim, 2):
        ang = pos / (10000.0 ** (i / head_dim))
        c, s = math.cos(ang), math.sin(ang)
        x0 = out[:, i].copy()
        x1 = out[:, i + 1].copy()
        out[:, i] = x0 * c - x1 * s
        out[:, i + 1] = x0 * s + x1 * c
    return out.reshape(-1)


def calibrate_fp32(cfg: Dict[str, int], w: Dict[str, np.ndarray],
                   prompt_toks: Sequence[int], gen_steps: int,
                   stats: Dict[str, float]) -> List[int]:
    n_layers = cfg["n_layers"]
    dim, kv_dim = cfg["dim"], cfg["kv_dim"]
    n_heads, n_kv_heads, head_dim = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    kv_mul = n_heads // n_kv_heads

    k_cache = np.zeros((n_layers, cfg["seq_len"], kv_dim), dtype=np.float32)
    v_cache = np.zeros((n_layers, cfg["seq_len"], kv_dim), dtype=np.float32)

    def rec(key: str, arr: np.ndarray) -> None:
        m = float(np.max(np.abs(arr)))
        stats[key] = max(stats.get(key, 1e-6), m)

    toks = list(prompt_toks)
    out_toks: List[int] = []
    for p in range(len(toks) + gen_steps - 1):
        tok = toks[p] if p < len(toks) else out_toks[-1]
        x = w["emb"][tok].copy()
        rec("x_emb", x)
        for l in range(n_layers):
            xn = _rmsnorm(x, w["rms_att"][l])
            q = _rope(w["wq"][l] @ xn, p, n_heads, head_dim)
            k = _rope(w["wk"][l] @ xn, p, n_kv_heads, head_dim)
            v = w["wv"][l] @ xn
            rec(f"l{l}_q", q)
            rec(f"l{l}_k", k)
            rec(f"l{l}_v", v)
            k_cache[l, p] = k
            v_cache[l, p] = v

            att = np.zeros(dim, dtype=np.float32)
            for h in range(n_heads):
                qh = q[h * head_dim : (h + 1) * head_dim]
                kvh = h // kv_mul
                kt = k_cache[l, : p + 1, kvh * head_dim : (kvh + 1) * head_dim]
                vt = v_cache[l, : p + 1, kvh * head_dim : (kvh + 1) * head_dim]
                sc = (kt @ qh) / math.sqrt(head_dim)
                sc -= np.max(sc)
                pr = np.exp(sc)
                pr /= np.sum(pr)
                att[h * head_dim : (h + 1) * head_dim] = pr @ vt
            ao = w["wo"][l] @ att
            rec(f"l{l}_ao", ao)
            x = x + ao
            rec(f"l{l}_x1", x)

            fn = _rmsnorm(x, w["rms_ffn"][l])
            h1 = w["w1"][l] @ fn
            h3 = w["w3"][l] @ fn
            rec(f"l{l}_h1", h1)
            rec(f"l{l}_h3", h3)
            h1_s = h1 / (1.0 + np.exp(-np.clip(h1, -30.0, 30.0)))
            rec(f"l{l}_silu", h1_s)
            hm = h1_s * h3
            rec(f"l{l}_hm", hm)
            h2 = w["w2"][l] @ hm
            rec(f"l{l}_h2", h2)
            x = x + h2
            rec(f"l{l}_x2", x)

        xf = _rmsnorm(x, w["rms_final"])
        logits = w["wcls"] @ xf
        rec("logits", logits)
        if p >= len(toks) - 1:
            out_toks.append(int(np.argmax(logits)))
    return out_toks


def pack_i4_numpy(W_f32: np.ndarray) -> Tuple[bytes, float]:
    """Fast vectorized Q4_0 (group_size=32) packer bit-exact with export_enn.pack_i4_matrix."""
    out_ch, in_ch = W_f32.shape
    if in_ch % 32 != 0:
        raise ValueError(f"W4A8 requires in_ch % 32 == 0, got {in_ch}")
    max_abs = float(np.max(np.abs(W_f32)))
    global_scale = max(max_abs / 7.0, 1e-8)

    n_blk = in_ch // 32
    g = W_f32.reshape(out_ch, n_blk, 32)
    g_max = np.max(np.abs(g), axis=2)
    g_scale = g_max / 7.0
    rel_q15 = np.where(
        g_scale > 0.0,
        np.clip(np.round((g_scale / global_scale) * 32768.0), 0, 32767),
        0,
    ).astype(np.int16)

    safe_scale = np.where(g_scale > 0.0, g_scale, 1.0)[:, :, None]
    q = np.where(g_scale[:, :, None] > 0.0, np.clip(np.round(g / safe_scale), -8, 7), 0).astype(np.int8)
    lo = (q[:, :, 0::2] & 0x0F).astype(np.uint8)
    hi = ((q[:, :, 1::2] & 0x0F).astype(np.uint8)) << 4
    qs = lo | hi  # [out_ch, n_blk, 16]

    # Each block is 20 bytes: <h (scale_q15), <b (zp=0), <B (pad=0), 16B qs
    blk = np.zeros((out_ch, n_blk, 20), dtype=np.uint8)
    blk[:, :, 0:2] = rel_q15.view(np.uint8).reshape(out_ch, n_blk, 2)
    blk[:, :, 4:20] = qs
    return blk.tobytes(), global_scale


def quant_linear(g: enn.ENN2Graph, W_f32: np.ndarray, in_scale: float, out_scale: float,
                 prefer_i4: bool) -> int:
    out_ch, in_ch = W_f32.shape
    if prefer_i4 and (in_ch % 32 == 0):
        data, w_scale = pack_i4_numpy(W_f32)
        mult, shift = enn.quantize_multiplier((in_scale * w_scale) / out_scale)
        return g.add_tensor(enn.TensorEntry(
            data=data, dims=(out_ch, in_ch, 1, 1), dtype=enn.Q_DTYPE_I4,
            mult=mult, shift=shift, group_size=32,
        ))
    w_max = float(np.max(np.abs(W_f32)))
    w_scale = max(w_max / 127.0, 1e-8)
    W_i8 = np.clip(np.round(W_f32 / w_scale), -127, 127).astype(np.int8)
    pad = enn.align4(in_ch) - in_ch
    if pad:
        W_i8 = np.pad(W_i8, ((0, 0), (0, pad)), mode="constant")
    mult, shift = enn.quantize_multiplier((in_scale * w_scale) / out_scale)
    return g.add_tensor(enn.TensorEntry(
        data=W_i8.tobytes(), dims=(out_ch, in_ch, 1, 1), dtype=enn.Q_DTYPE_I8,
        mult=mult, shift=shift,
    ))


def export_model(ckpt: pathlib.Path, tok: Optional[pathlib.Path], out_path: pathlib.Path,
                 max_seq: int, dtype: str, calib_steps: int, budget_bytes: int) -> None:
    cfg, w = load_llama2c(ckpt)
    print(f"[llama2c] Loaded {ckpt.name}: {cfg}")

    stats: Dict[str, float] = {}
    if tok is not None:
        vocab, scores = load_tokenizer(tok, cfg["vocab_size"])
        prompts = [
            "Once upon a time, there was a little girl named Lily.",
            "One day, a big dog saw a red ball in the park.",
        ]
        for p_str in prompts:
            ptoks = bpe_encode(p_str, vocab, scores)
            gen = calibrate_fp32(cfg, w, ptoks, gen_steps=calib_steps, stats=stats)
            if p_str == prompts[0]:
                print("[FP32 Ref]", p_str + bpe_decode(gen, vocab))
    else:
        gen = calibrate_fp32(cfg, w, [1], gen_steps=calib_steps, stats=stats)
        print("[FP32 Ref token IDs]", gen)

    dim = cfg["dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    head_dim = cfg["head_dim"]
    kv_dim = cfg["kv_dim"]
    vocab_size = cfg["vocab_size"]
    prefer_i4 = (dtype == "i4")

    # Start residual stream at tight embedding scale; step up dynamically via 256B LUT
    # whenever residual magnitude grows across layers (prevents embedding underflow).
    s_x = max(float(np.max(np.abs(w["emb"]))), stats["x_emb"] * 1.15) / 127.0
    s_norm = 1.0 / 64.0

    g = enn.ENN2Graph()
    emb_i8 = np.clip(np.round(w["emb"] / s_x), -127, 127).astype(np.int8)
    pad = enn.align4(dim) - dim
    if pad:
        emb_i8 = np.pad(emb_i8, ((0, 0), (0, pad)), mode="constant")
    t_emb = g.add_tensor(enn.TensorEntry(data=emb_i8.tobytes(), dims=(vocab_size, dim, 1, 1)))
    t_rope = g.add_rope_table(max_seq, head_dim)

    def maybe_step_residual(x_buf, cur_scale: float, delta_max: float, post_max: float) -> Tuple[object, float]:
        need = max(delta_max, post_max) * 1.15 / 120.0
        if need <= cur_scale:
            return x_buf, cur_scale
        ratio = cur_scale / need
        lut = bytes(
            max(-128, min(127, int(round((i if i < 128 else i - 256) * ratio)))) & 0xFF
            for i in range(256)
        )
        t_res = g.add_lut(lut)
        x_buf = g.lut(x_buf, t_res, inplace=True)
        return x_buf, need

    tok_in = g.add_input("tok_in", (1, 1), 2)
    pos_in = g.add_input("pos_in", (1, 1), 2)
    x = g.embed(tok_in, t_emb, dim, u16_tok=True, name="emb")

    for l in range(n_layers):
        kv_slot = g.add_kv_cache(f"kv_{l}", max_seq, kv_dim)
        ga = w["rms_att"][l][None, :]
        s_q = (stats[f"l{l}_q"] * 1.15) / 127.0
        s_k = (stats[f"l{l}_k"] * 1.15) / 127.0
        s_v = (stats[f"l{l}_v"] * 1.15) / 127.0

        xn = g.rmsnorm(x, name=f"l{l}_anorm")
        q = g.linear(xn, quant_linear(g, w["wq"][l] * ga, s_norm, s_q, prefer_i4), name=f"l{l}_wq")
        k = g.linear(xn, quant_linear(g, w["wk"][l] * ga, s_norm, s_k, prefer_i4), name=f"l{l}_wk")
        v = g.linear(xn, quant_linear(g, w["wv"][l] * ga, s_norm, s_v, prefer_i4), name=f"l{l}_wv")
        g.rope(q, pos_in, t_rope, n_heads, head_dim, max_seq, split_half=False, inplace=True)
        g.rope(k, pos_in, t_rope, n_kv_heads, head_dim, max_seq, split_half=False, inplace=True)
        g.kv_write(k, kv_slot, pos_in, kv_dim, max_seq, is_v=False)
        g.kv_write(v, kv_slot, pos_in, kv_dim, max_seq, is_v=True)

        qk_mult = max(1, min(65535, int(round((s_q * s_k / math.sqrt(head_dim)) * 256.0 * 32768.0))))
        att = g.attn(q, kv_slot, pos_in, n_heads, n_kv_heads, head_dim, max_seq, qk_mult, name=f"l{l}_attn")
        x, s_x = maybe_step_residual(x, s_x, stats[f"l{l}_ao"], stats[f"l{l}_x1"])
        ao = g.linear(att, quant_linear(g, w["wo"][l], s_v, s_x, prefer_i4), name=f"l{l}_wo")
        x = g.add(x, ao, rshift=0, name=f"l{l}_res1")

        gf = w["rms_ffn"][l][None, :]
        s_h1 = (stats[f"l{l}_h1"] * 1.15) / 127.0
        s_h3 = (stats[f"l{l}_h3"] * 1.15) / 127.0
        s_silu = (stats[f"l{l}_silu"] * 1.15) / 127.0
        hm_max = stats[f"l{l}_hm"] * 1.15
        rshift = 0
        while rshift < 15 and (hm_max / (s_silu * s_h3 * (1 << rshift))) > 115.0:
            rshift += 1
        s_hm = s_silu * s_h3 * (1 << rshift)

        t_silu = g.add_lut(enn.build_lut(
            "silu",
            in_scale_q16=max(1, int(round(s_h1 * 65536.0))),
            out_scale_q16=max(1, int(round(s_silu * 65536.0))),
        ))
        fn = g.rmsnorm(x, name=f"l{l}_fnorm")
        h1 = g.linear(fn, quant_linear(g, w["w1"][l] * gf, s_norm, s_h1, prefer_i4), name=f"l{l}_w1")
        h1 = g.lut(h1, t_silu, inplace=True)
        h3 = g.linear(fn, quant_linear(g, w["w3"][l] * gf, s_norm, s_h3, prefer_i4), name=f"l{l}_w3")
        hm = g.mul(h1, h3, rshift=rshift, name=f"l{l}_mul")
        x, s_x = maybe_step_residual(x, s_x, stats[f"l{l}_h2"], stats[f"l{l}_x2"])
        h2 = g.linear(hm, quant_linear(g, w["w2"][l], s_hm, s_x, prefer_i4), name=f"l{l}_w2")
        x = g.add(x, h2, rshift=0, name=f"l{l}_res2")

    s_logits = (stats["logits"] * 1.15) / 127.0
    xf = g.rmsnorm(x, name="fnorm")
    logits = g.linear(xf, quant_linear(g, w["wcls"] * w["rms_final"][None, :], s_norm, s_logits, prefer_i4), name="lm_head")
    g.set_output(logits)

    g.export(out_path, budget_bytes=budget_bytes)
    print(f"[llama2c] arena={g.min_arena_bytes} B ({g.min_arena_bytes/1024:.2f} KiB) | "
          f"kv_cache={g.kv_cache_bytes} B ({g.kv_cache_bytes/1024:.2f} KiB) | "
          f"SRAM-packable={g.min_arena_bytes + g.kv_cache_bytes <= 96 * 1024}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export llama2.c FP32 checkpoint to ExistNN ENN2")
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--tok", type=pathlib.Path, default=None, help="Optional llama2.c tokenizer.bin for text prompts")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--dtype", choices=("i8", "i4"), default="i8")
    ap.add_argument("--calib-steps", type=int, default=24)
    ap.add_argument("--budget-bytes", type=int, default=96 * 1024)
    args = ap.parse_args()
    export_model(args.ckpt, args.tok, args.out, args.max_seq, args.dtype, args.calib_steps, args.budget_bytes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
