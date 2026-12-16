#!/usr/bin/env python3
"""PyTorch Post-Training Quantization (PTQ) -> ExistNN v2 (ENN2) Static Graph Compiler.

Traces arbitrary PyTorch DAGs via `torch.fx` and compiles them into runnable
ENN2 static graphs (with interval-graph planned SRAM arena, swap-backed
Q_SLOT_KV cache, zero-copy input/output slots, and bit-exact fixed-point LUTs)
or weight-only ENN2 packs (`pack_only=True`).

Supported PyTorch modules & functional ops:
  - nn.Conv2d (groups=1, dilation=1, symmetric stride/padding; OIHW -> OHWI)
  - nn.Linear (auto CHW -> HWC permutation after Conv/Pool; W8A8 or grouped W4A8)
  - nn.BatchNorm2d / nn.BatchNorm1d (auto-folded into preceding Conv2d / Linear)
  - nn.MaxPool2d / F.max_pool2d (2x2, stride=2, padding=0 -> Q_OP_MAXPOOL2X2)
  - nn.Flatten / torch.flatten / view / reshape (zero-cost layout transition)
  - nn.ReLU / nn.ReLU6 / F.relu / F.relu6 (fused into Conv2d/Linear or Q_OP_RELU)
  - nn.SiLU / nn.GELU / nn.Sigmoid / nn.Tanh & F.* (256B Q16.16 LUT + Q_OP_LUT)
  - nn.LeakyReLU / F.leaky_relu (Q_OP_LEAKY_RELU)
  - nn.Embedding (symmetric INT8 table + Q_OP_EMBED, u8 or u16 token IDs)
  - nn.RMSNorm / F.rms_norm (pure-integer Q_OP_RMSNORM with optional INT8 gamma)
  - Residual / elementwise Add (`x + y`, `torch.add`) -> Q_OP_ADD with auto scale alignment
  - Elementwise Mul / SwiGLU (`a * b`, `torch.mul`) -> Q_OP_MUL with auto rshift
  - ExistRoPE -> Q_OP_ROPE (shared Q15 cos/sin table, interleaved or split-half)
  - ExistKVCausalAttention / ExistCausalAttn -> Q_SLOT_KV + Q_OP_KV_WRITE + Q_OP_ATTN

Usage (Python API):
    from tools.export_pytorch import export_pytorch_model, ExistCausalAttn, ExistRoPE
    report = export_pytorch_model(
        model,
        calib_data=x_calib,          # Tensor, (tok, pos), or DataLoader/iterable
        out_enn="model.enn",
        input_scale=1.0 / 127.0,     # optional fixed input scale (else calibrated)
        w4_layers={"fc1"},           # optional Linear names to pack as W4A8
        budget_bytes=96 * 1024,      # optional target SRAM arena budget check
    )

CLI:
    python3 tools/export_pytorch.py inspect <model.enn>
    python3 tools/export_pytorch.py self-test
"""

from __future__ import annotations

import math
import operator
import os
import pathlib
import re
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# Allow importing sibling export_enn.py whether run as script or package module
_TOOLS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from export_enn import (  # noqa: E402
    ActNode,
    ENN2Graph,
    Q_DTYPE_I4,
    Q_DTYPE_I8,
    Q_DTYPE_I32,
    Q_TENSOR_NONE,
    TensorEntry,
    build_lut,
    inspect_enn,
)


# ---------------------------------------------------------------------------
# Fixed-Point Arithmetic & Quantization Helpers (Pure NumPy, Bit-Exact with C)
# ---------------------------------------------------------------------------
def float_to_mult_shift(real_scale: float) -> Tuple[int, int]:
    """Represent real_scale ~= mult / 2^shift with mult in [2^29, 2^30)."""
    if real_scale <= 0.0:
        return 0, 30
    shift = 30
    while real_scale * (1 << shift) < (1 << 29) and shift < 50:
        shift += 1
    while real_scale * (1 << shift) >= (1 << 30) and shift > 1:
        shift -= 1
    mult = int(round(real_scale * (1 << shift)))
    if mult >= (1 << 31):
        mult >>= 1
        shift -= 1
    return mult, shift


def requant_clamp_np(
    acc: np.ndarray,
    mult: int,
    shift: int,
    zp: int = 0,
    act_min: int = -128,
    act_max: int = 127,
) -> np.ndarray:
    """Bit-exact NumPy replica of ExistNN C q_requant_clamp()."""
    prod = acc.astype(np.int64) * np.int64(mult)
    if shift > 0:
        res = (prod + (np.int64(1) << (shift - 1))) >> shift
    else:
        res = prod << (-shift)
    res = res + zp
    return np.clip(res, act_min, act_max).astype(np.int8)


def fold_batchnorm_np(
    weight: np.ndarray,
    bias: Optional[np.ndarray],
    bn_weight: Optional[np.ndarray],
    bn_bias: Optional[np.ndarray],
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm1d/2d parameters into preceding Linear/Conv2d weight and bias."""
    oc = weight.shape[0]
    w = weight.astype(np.float64, copy=True)
    b = (
        bias.astype(np.float64, copy=True)
        if bias is not None
        else np.zeros(oc, dtype=np.float64)
    )
    gamma = (
        bn_weight.astype(np.float64)
        if bn_weight is not None
        else np.ones(oc, dtype=np.float64)
    )
    beta = (
        bn_bias.astype(np.float64)
        if bn_bias is not None
        else np.zeros(oc, dtype=np.float64)
    )
    scale = gamma / np.sqrt(bn_var.astype(np.float64) + float(eps))
    w_shape = [oc] + [1] * (w.ndim - 1)
    w_folded = (w * scale.reshape(w_shape)).astype(np.float32)
    b_folded = ((b - bn_mean.astype(np.float64)) * scale + beta).astype(np.float32)
    return w_folded, b_folded


def permute_linear_chw_to_hwc(weight_oi: np.ndarray, chw: Tuple[int, int, int]) -> np.ndarray:
    """Permute Linear weight columns from PyTorch CHW flatten order to ExistNN HWC order."""
    c, h, w = chw
    oc, ic = weight_oi.shape
    if c * h * w != ic:
        raise ValueError(
            f"Cannot permute Linear input {ic} with CHW shape {(c, h, w)} (product={c*h*w})"
        )
    return np.ascontiguousarray(
        weight_oi.reshape(oc, c, h, w).transpose(0, 2, 3, 1).reshape(oc, ic)
    )


def quantize_w8a8_per_channel(
    w_ohwi_or_oi: np.ndarray,
    b: np.ndarray,
    s_in: float,
    s_out: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-channel INT8 weight quantization + INT32 bias + (mult, shift)."""
    oc = w_ohwi_or_oi.shape[0]
    w_flat = w_ohwi_or_oi.reshape(oc, -1).astype(np.float64)
    w_max = np.maximum(np.max(np.abs(w_flat), axis=1), 1e-8)
    sw = w_max / 127.0
    w_q = np.clip(np.round(w_flat / sw[:, None]), -127, 127).astype(np.int8)
    b_q = np.round(b.astype(np.float64) / (s_in * sw)).astype(np.int32)
    mults = np.empty(oc, dtype=np.int32)
    shifts = np.empty(oc, dtype=np.int8)
    for c in range(oc):
        m, sh = float_to_mult_shift((s_in * sw[c]) / s_out)
        mults[c] = m
        shifts[c] = sh
    return w_q, b_q, mults, shifts


def quantize_linear_w4a8(
    w_oi: np.ndarray,
    b: np.ndarray,
    s_in: float,
    s_out: float,
) -> Tuple[bytes, np.ndarray, int, int]:
    """Vectorized Q4_0 (group_size=32) packer into 20-byte q_block_i4_t rows."""
    oc, ic = w_oi.shape
    if ic % 32 != 0:
        raise ValueError(f"W4A8 requires in_features % 32 == 0, got {ic}")
    num_blk = ic // 32
    w_blks = w_oi.astype(np.float64).reshape(oc, num_blk, 32)
    blk_max = np.maximum(np.max(np.abs(w_blks), axis=2), 1e-8)
    sw_blk = blk_max / 7.0
    sw_max = float(np.max(sw_blk))
    scale_q15 = np.clip(np.round((sw_blk / sw_max) * 32767.0), 1, 32767).astype(np.int16)
    eff_sw = sw_max * (scale_q15.astype(np.float64) / 32767.0)
    w_i4 = np.clip(np.round(w_blks / eff_sw[:, :, None]), -7, 7).astype(np.int8)

    b_q = np.round(b.astype(np.float64) / (s_in * sw_max)).astype(np.int32)
    mult, shift = float_to_mult_shift((s_in * sw_max) / s_out)

    lo = (w_i4[:, :, 0::2] & 0x0F).astype(np.uint8)
    hi = ((w_i4[:, :, 1::2] & 0x0F).astype(np.uint8)) << 4
    qs = lo | hi

    blk = np.zeros((oc, num_blk, 20), dtype=np.uint8)
    blk[:, :, 0:2] = scale_q15.astype("<i2").view(np.uint8).reshape(oc, num_blk, 2)
    blk[:, :, 4:20] = qs
    return blk.tobytes(), b_q, mult, shift


def _build_rescale_lut(s_from: float, s_to: float) -> bytes:
    """256-byte linear-scale LUT mapping int8(x / s_from) -> int8(x / s_to)."""
    ratio = s_from / max(s_to, 1e-12)
    return bytes(
        max(-128, min(127, int(round((i if i < 128 else i - 256) * ratio)))) & 0xFF
        for i in range(256)
    )


def _add_w8a8_tensors(
    g: ENN2Graph,
    w_ohwi_or_oi: np.ndarray,
    b: Optional[np.ndarray],
    s_in: float,
    s_out: float,
    act_min: int = -128,
    act_max: int = 127,
) -> Tuple[int, int]:
    """Quantize and add per-channel W8A8 weight + optional I32 bias tensors to ENN2Graph."""
    oc = w_ohwi_or_oi.shape[0]
    has_bias = b is not None and bool(np.any(b != 0.0))
    b_eff = b if b is not None else np.zeros(oc, dtype=np.float32)
    w_q, b_q, mults, shifts = quantize_w8a8_per_channel(w_ohwi_or_oi, b_eff, s_in, s_out)
    _, row_len = w_q.shape
    row_aligned = (row_len + 3) & ~3
    pad_len = row_aligned - row_len

    if pad_len:
        w_q = np.pad(w_q, ((0, 0), (0, pad_len)), mode="constant")
    w_bytes = np.ascontiguousarray(w_q).tobytes()

    qp_buf = bytearray()
    for c in range(oc):
        qp_buf.extend(struct.pack("<ibbH", int(mults[c]), int(shifts[c]), 0, 0))

    sh = w_ohwi_or_oi.shape
    dims = (sh[0], sh[1], sh[2], sh[3]) if len(sh) == 4 else (sh[0], sh[1], 1, 1)

    w_idx = g.add_tensor(TensorEntry(
        data=w_bytes,
        dims=dims,
        dtype=Q_DTYPE_I8,
        per_channel=1,
        act_min=int(act_min),
        act_max=int(act_max),
        mult=int(mults[0]),
        shift=int(shifts[0]),
        zp=0,
        group_size=0,
        qparam_data=bytes(qp_buf),
    ))
    if has_bias or b is not None:
        b_idx = g.add_tensor(TensorEntry(
            data=b_q.astype("<i4").tobytes(),
            dims=(oc, 1, 1, 1),
            dtype=Q_DTYPE_I32,
        ))
    else:
        b_idx = Q_TENSOR_NONE
    return w_idx, b_idx


def _add_w4a8_tensors(
    g: ENN2Graph,
    w_oi: np.ndarray,
    b: Optional[np.ndarray],
    s_in: float,
    s_out: float,
    act_min: int = -128,
    act_max: int = 127,
) -> Tuple[int, int]:
    """Quantize and add grouped W4A8 Linear weight + optional I32 bias tensors to ENN2Graph."""
    oc, ic = w_oi.shape
    b_eff = b if b is not None else np.zeros(oc, dtype=np.float32)
    packed_bytes, b_q, mult, shift = quantize_linear_w4a8(w_oi, b_eff, s_in, s_out)
    w_idx = g.add_tensor(TensorEntry(
        data=packed_bytes,
        dims=(oc, ic, 1, 1),
        dtype=Q_DTYPE_I4,
        per_channel=0,
        act_min=int(act_min),
        act_max=int(act_max),
        mult=int(mult),
        shift=int(shift),
        zp=0,
        group_size=32,
    ))
    if b is not None:
        b_idx = g.add_tensor(TensorEntry(
            data=b_q.astype("<i4").tobytes(),
            dims=(oc, 1, 1, 1),
            dtype=Q_DTYPE_I32,
        ))
    else:
        b_idx = Q_TENSOR_NONE
    return w_idx, b_idx


# ---------------------------------------------------------------------------
# Export Metadata & Optional C Header Generator
# ---------------------------------------------------------------------------
@dataclass
class ExportedLayerInfo:
    name: str
    kind: str  # "Conv2d", "Linear", "Embedding", "RMSNorm", "MaxPool2d", "Add", "Mul", "RoPE", "Attention"
    weight_idx: int
    bias_idx: int
    dtype: str  # "I8", "I4", "-"
    dims: Tuple[int, int, int, int]
    act_min: int
    act_max: int
    activation: str
    s_in: float
    s_out: float
    lut_tensor_idx: Optional[int] = None
    lut_in_scale_q16: Optional[int] = None
    lut_out_scale_q16: Optional[int] = None
    leaky_neg_shift: Optional[int] = None
    folded_bn: bool = False
    permuted_chw_to_hwc: Optional[Tuple[int, int, int]] = None
    conv_stride: Optional[int] = None
    conv_pad: Optional[int] = None


@dataclass
class ExportReport:
    enn_path: str
    byte_size: int
    tensor_count: int
    op_count: int
    min_arena_bytes: int
    input_scale: float
    input_scale_q16: int
    output_scale: float
    output_scale_q16: int
    layers: List[ExportedLayerInfo] = field(default_factory=list)
    kv_cache_bytes: int = 0


def _c_ident(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").upper()
    return s or "LAYER"


def generate_c_header(report: ExportReport, prefix: str = "MODEL") -> str:
    """Generate a C header with ENN2 tensor indices, arena/KV sizes, and Q16.16 scales."""
    p = _c_ident(prefix)
    guard = f"{p}_ENN_META_H"
    lines = [
        "/* Auto-generated by ExistNN tools/export_pytorch.py (ENN2) — do not edit manually. */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        f"#define {p}_TENSOR_COUNT     {report.tensor_count}",
        f"#define {p}_OP_COUNT         {report.op_count}",
        f"#define {p}_MIN_ARENA_BYTES  {report.min_arena_bytes}",
        f"#define {p}_KV_CACHE_BYTES   {report.kv_cache_bytes}",
        f"#define {p}_INPUT_SCALE_Q16  {report.input_scale_q16}  /* {report.input_scale:.8f} */",
        f"#define {p}_OUTPUT_SCALE_Q16 {report.output_scale_q16}  /* {report.output_scale:.8f} */",
        "",
    ]
    for lyr in report.layers:
        if lyr.weight_idx == Q_TENSOR_NONE and lyr.lut_tensor_idx is None:
            continue
        lid = _c_ident(lyr.name)
        extra = []
        if lyr.conv_stride is not None:
            extra.append(f"stride={lyr.conv_stride}, pad={lyr.conv_pad}")
        if lyr.folded_bn:
            extra.append("BN-folded")
        if lyr.permuted_chw_to_hwc:
            extra.append(f"CHW->HWC{lyr.permuted_chw_to_hwc}")
        note = f" ({', '.join(extra)})" if extra else ""
        lines.append(
            f"/* {lyr.name}: {lyr.kind} {lyr.dtype} dims={list(lyr.dims)} "
            f"act={lyr.activation} clamp=[{lyr.act_min},{lyr.act_max}]{note} */"
        )
        if lyr.weight_idx != Q_TENSOR_NONE:
            lines.append(f"#define {p}_{lid}_W {lyr.weight_idx}")
        if lyr.bias_idx != Q_TENSOR_NONE:
            lines.append(f"#define {p}_{lid}_B {lyr.bias_idx}")
        if lyr.lut_tensor_idx is not None:
            act_tag = lyr.activation.upper()
            lines.append(f"#define {p}_{lid}_{act_tag}_LUT {lyr.lut_tensor_idx}")
            lines.append(f"#define {p}_{lid}_{act_tag}_IN_SCALE_Q16  {lyr.lut_in_scale_q16}")
            lines.append(f"#define {p}_{lid}_{act_tag}_OUT_SCALE_Q16 {lyr.lut_out_scale_q16}")
        if lyr.leaky_neg_shift is not None:
            lines.append(f"#define {p}_{lid}_LEAKY_NEG_SHIFT {lyr.leaky_neg_shift}")
        lines.append("")

    lines.append(f"#endif /* {guard} */")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# First-Class PyTorch Transformer Modules (Exportable to Q_OP_ROPE / Q_OP_ATTN)
# ---------------------------------------------------------------------------
try:
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _F

    class ExistRoPE(_nn.Module):
        """Runnable PyTorch RoPE module that compiles directly to ExistNN Q_OP_ROPE.

        Args:
            n_heads: Number of attention heads in input tensor.
            head_dim: Dimension per head (even, <= 128).
            max_seq: Maximum sequence length for precomputed cos/sin table.
            theta: RoPE frequency base (default 10000.0).
            split_half: False for llama2.c interleaved pairs (x[2i], x[2i+1]);
                True for HuggingFace/Llama half-split pairs (x[i], x[i + hd/2]).
        """

        def __init__(
            self,
            n_heads: int,
            head_dim: int,
            max_seq: int = 256,
            theta: float = 10000.0,
            split_half: bool = False,
        ) -> None:
            super().__init__()
            if head_dim <= 0 or (head_dim & 1) or head_dim > 128:
                raise ValueError(f"head_dim must be even and in [2, 128], got {head_dim}")
            self.n_heads = int(n_heads)
            self.head_dim = int(head_dim)
            self.max_seq = int(max_seq)
            self.theta = float(theta)
            self.split_half = bool(split_half)

            half = head_dim // 2
            pos = _torch.arange(max_seq, dtype=_torch.float32)[:, None]
            idx = _torch.arange(half, dtype=_torch.float32)[None, :]
            ang = pos / (theta ** (2.0 * idx / head_dim))
            self.register_buffer("cos_tbl", _torch.cos(ang), persistent=False)
            self.register_buffer("sin_tbl", _torch.sin(ang), persistent=False)

        def forward(self, x: _torch.Tensor, pos: _torch.Tensor) -> _torch.Tensor:
            orig_shape = x.shape
            if x.ndim == 1:
                x_b = x.unsqueeze(0)
                pos_idx = pos.reshape(1).long()
            else:
                x_b = x
                pos_idx = pos.reshape(-1).long()
                if pos_idx.numel() == 1 and x_b.shape[0] > 1:
                    pos_idx = pos_idx.expand(x_b.shape[0])

            bsz = x_b.shape[0]
            xh = x_b.reshape(bsz, self.n_heads, self.head_dim)
            c = self.cos_tbl[pos_idx].unsqueeze(1)  # [B, 1, hd/2]
            s = self.sin_tbl[pos_idx].unsqueeze(1)
            if self.split_half:
                half = self.head_dim // 2
                x0 = xh[..., :half]
                x1 = xh[..., half:]
                out = _torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
            else:
                x0 = xh[..., 0::2]
                x1 = xh[..., 1::2]
                out = _torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)
            return out.reshape(orig_shape)


    class ExistKVCausalAttention(_nn.Module):
        """Runnable single-step causal GQA/MHA attention with KV-cache -> Q_SLOT_KV + Q_OP_ATTN.

        Forward signature: `forward(q, k, v, pos)`
          - `q`: `[B, n_heads * head_dim]` (or 1D)
          - `k`, `v`: `[B, n_kv_heads * head_dim]` (or 1D)
          - `pos`: `[B]` or scalar integer position in `[0, max_seq - 1]`
        """

        def __init__(
            self,
            n_heads: int,
            n_kv_heads: int,
            head_dim: int,
            max_seq: int = 256,
        ) -> None:
            super().__init__()
            if n_heads % n_kv_heads != 0:
                raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
            self.n_heads = int(n_heads)
            self.n_kv_heads = int(n_kv_heads)
            self.head_dim = int(head_dim)
            self.max_seq = int(max_seq)
            self.kv_dim = self.n_kv_heads * self.head_dim
            self.register_buffer("k_cache", _torch.zeros(max_seq, self.kv_dim), persistent=False)
            self.register_buffer("v_cache", _torch.zeros(max_seq, self.kv_dim), persistent=False)

        def reset_cache(self) -> None:
            self.k_cache.zero_()
            self.v_cache.zero_()

        def forward(
            self,
            q: _torch.Tensor,
            k: _torch.Tensor,
            v: _torch.Tensor,
            pos: _torch.Tensor,
        ) -> _torch.Tensor:
            is_1d = q.ndim == 1
            qb = q.unsqueeze(0) if is_1d else q
            kb = k.unsqueeze(0) if is_1d else k
            vb = v.unsqueeze(0) if is_1d else v
            pb = pos.reshape(-1).long()
            if pb.numel() == 1 and qb.shape[0] > 1:
                pb = pb.expand(qb.shape[0])

            kv_mul = self.n_heads // self.n_kv_heads
            inv_sqrt = 1.0 / math.sqrt(self.head_dim)
            outs = []
            for b in range(qb.shape[0]):
                p = int(pb[b].item())
                self.k_cache[p] = kb[b].detach()
                self.v_cache[p] = vb[b].detach()
                qh = qb[b].reshape(self.n_heads, self.head_dim)
                kh = self.k_cache[: p + 1].reshape(p + 1, self.n_kv_heads, self.head_dim)
                vh = self.v_cache[: p + 1].reshape(p + 1, self.n_kv_heads, self.head_dim)
                if kv_mul > 1:
                    kh = kh.repeat_interleave(kv_mul, dim=1)
                    vh = vh.repeat_interleave(kv_mul, dim=1)
                # qh: [H, D], kh: [T, H, D] -> scores: [H, T]
                scores = _torch.einsum("hd,thd->ht", qh, kh) * inv_sqrt
                probs = _F.softmax(scores, dim=-1)
                att = _torch.einsum("ht,thd->hd", probs, vh).reshape(-1)
                outs.append(att)
            out = _torch.stack(outs, dim=0)
            return out.squeeze(0) if is_1d else out


    class ExistCausalAttn(_nn.Module):
        """Complete Llama-style causal GQA/MHA attention block (wq/wk/wv + RoPE + KV-Attn + wo).

        Composable with standard `nn.RMSNorm`, SwiGLU FFN, and residual `+` in any
        PyTorch Transformer model and traced cleanly by `export_pytorch_model()`.
        """

        def __init__(
            self,
            dim: int,
            n_heads: int,
            n_kv_heads: Optional[int] = None,
            max_seq: int = 256,
            rope: bool = True,
            rope_theta: float = 10000.0,
            split_half: bool = False,
            bias: bool = False,
        ) -> None:
            super().__init__()
            n_kv = n_kv_heads if n_kv_heads is not None else n_heads
            head_dim = dim // n_heads
            if head_dim * n_heads != dim:
                raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
            kv_dim = n_kv * head_dim
            self.wq = _nn.Linear(dim, dim, bias=bias)
            self.wk = _nn.Linear(dim, kv_dim, bias=bias)
            self.wv = _nn.Linear(dim, kv_dim, bias=bias)
            self.wo = _nn.Linear(dim, dim, bias=bias)
            self.rope_q = ExistRoPE(n_heads, head_dim, max_seq, rope_theta, split_half) if rope else None
            self.rope_k = ExistRoPE(n_kv, head_dim, max_seq, rope_theta, split_half) if rope else None
            self.kv_attn = ExistKVCausalAttention(n_heads, n_kv, head_dim, max_seq)

        def reset_cache(self) -> None:
            self.kv_attn.reset_cache()

        def forward(self, x: _torch.Tensor, pos: _torch.Tensor) -> _torch.Tensor:
            q = self.wq(x)
            k = self.wk(x)
            v = self.wv(x)
            if self.rope_q is not None:
                q = self.rope_q(q, pos)
                k = self.rope_k(k, pos)
            att = self.kv_attn(q, k, v, pos)
            return self.wo(att)

except ImportError:  # Allow `inspect` CLI without PyTorch installed
    ExistRoPE = None  # type: ignore
    ExistKVCausalAttention = None  # type: ignore
    ExistCausalAttn = None  # type: ignore


# ---------------------------------------------------------------------------
# PyTorch FX PTQ -> ENN2 DAG Compiler (Lazy `import torch`)
# ---------------------------------------------------------------------------
def _to_numpy(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _pair_int(v: Any) -> Tuple[int, int]:
    if isinstance(v, int):
        return (v, v)
    return (int(v[0]), int(v[1]))


def _iter_calib_batches(calib_data: Any, n_inputs: int, torch_mod: Any) -> Iterable[Tuple[Any, ...]]:
    def _as_t(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return torch_mod.from_numpy(v)
        return v

    # Single tensor/array for 1-input models
    if isinstance(calib_data, np.ndarray) or (hasattr(calib_data, "shape") and hasattr(calib_data, "dtype")):
        yield (_as_t(calib_data),)
        return

    # Tuple of N tensors directly matching multi-input model signature, e.g. (toks, pos)
    if (
        n_inputs > 1
        and isinstance(calib_data, tuple)
        and len(calib_data) == n_inputs
        and all(
            isinstance(x, np.ndarray) or (hasattr(x, "shape") and hasattr(x, "dtype"))
            for x in calib_data
        )
    ):
        yield tuple(_as_t(x) for x in calib_data)
        return

    for batch in calib_data:
        if isinstance(batch, (tuple, list)):
            if n_inputs == 1:
                yield (_as_t(batch[0]),)
            else:
                yield tuple(_as_t(x) for x in batch[:n_inputs])
        else:
            yield (_as_t(batch),)


def _classify_activation(node: Any, modules: Dict[str, Any], nn_mod: Any, f_mod: Any, torch_mod: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Identify an activation FX node (call_module or call_function)."""
    if node.op == "call_module":
        mod = modules[node.target]
        if isinstance(mod, nn_mod.ReLU):
            return ("relu", {})
        if isinstance(mod, nn_mod.ReLU6):
            return ("relu6", {})
        if isinstance(mod, nn_mod.SiLU):
            return ("silu", {})
        if isinstance(mod, nn_mod.GELU):
            return ("gelu", {})
        if isinstance(mod, nn_mod.Sigmoid):
            return ("sigmoid", {})
        if isinstance(mod, nn_mod.Tanh):
            return ("tanh", {})
        if isinstance(mod, nn_mod.LeakyReLU):
            return ("leaky_relu", {"negative_slope": float(mod.negative_slope)})
    elif node.op == "call_function":
        fn = node.target
        if fn is f_mod.relu:
            return ("relu", {})
        if fn is f_mod.relu6:
            return ("relu6", {})
        if fn is f_mod.silu:
            return ("silu", {})
        if fn is f_mod.gelu:
            return ("gelu", {})
        if fn in (f_mod.sigmoid, torch_mod.sigmoid):
            return ("sigmoid", {})
        if fn in (f_mod.tanh, torch_mod.tanh):
            return ("tanh", {})
        if fn is f_mod.leaky_relu:
            slope = node.kwargs.get("negative_slope", node.args[1] if len(node.args) > 1 else 0.01)
            return ("leaky_relu", {"negative_slope": float(slope)})
    elif node.op == "call_method":
        if node.target == "relu":
            return ("relu", {})
        if node.target == "sigmoid":
            return ("sigmoid", {})
        if node.target == "tanh":
            return ("tanh", {})
    return None


def export_pytorch_model(
    model: Any,
    calib_data: Any,
    out_enn: str,
    out_header: Optional[str] = None,
    prefix: str = "MODEL",
    input_scale: Optional[float] = None,
    w4_layers: Optional[Set[str]] = None,
    w4_min_params: Optional[int] = None,
    percentile: float = 99.95,
    max_calib_batches: int = 32,
    budget_bytes: Optional[int] = None,
    pack_only: bool = False,
    verbose: bool = True,
) -> ExportReport:
    """Quantize and compile a PyTorch nn.Module DAG into an ExistNN v2 (ENN2) file.

    Args:
        model: Trained PyTorch nn.Module (placed in eval() mode during calibration).
        calib_data: Calibration tensor, tuple of input tensors, or DataLoader/iterable.
        out_enn: Destination .enn (ENN2) file path.
        out_header: Optional destination .h file path for tensor indices & scales.
        prefix: C macro prefix for out_header (default: "MODEL").
        input_scale: Fixed symmetric input scale (e.g. 1/127.0 for [0,1] inputs).
            If None, calibrated from calib_data using `percentile`.
        w4_layers: Optional set of Linear module names to quantize as W4A8 (Q_DTYPE_I4).
        w4_min_params: Optional parameter-count threshold to auto-select W4A8 Linear layers.
        percentile: Activation calibration percentile (default 99.95; use 100.0 for absmax).
        max_calib_batches: Maximum calibration batches to sample from an iterable/DataLoader.
        budget_bytes: Optional SRAM arena budget check (raises ValueError if exceeded).
        pack_only: If True, emit a weight-only ENN2 Pack (op_count=0, slot_count=0).
        verbose: Print per-layer export and arena/KV summary.
    """
    import torch
    import torch.fx as fx
    import torch.nn as nn
    import torch.nn.functional as F

    w4_set = set(w4_layers or ())
    was_training = model.training
    model.eval()

    # 1. Trace PyTorch DAG with torch.fx (keeping ExistRoPE/ExistKVCausalAttention/RMSNorm as leaves)
    leaf_types_list: List[type] = []
    if ExistRoPE is not None:
        leaf_types_list.append(ExistRoPE)
    if ExistKVCausalAttention is not None:
        leaf_types_list.append(ExistKVCausalAttention)
    if hasattr(nn, "RMSNorm"):
        leaf_types_list.append(nn.RMSNorm)
    leaf_types = tuple(leaf_types_list)

    class _ExistNNTracer(fx.Tracer):
        def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
            if isinstance(m, leaf_types):
                return True
            return super().is_leaf_module(m, module_qualified_name)

    traced_graph = _ExistNNTracer().trace(model)
    gm = fx.GraphModule(model, traced_graph)
    modules = dict(gm.named_modules())

    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    n_inputs = len(placeholders)

    # Reset any KV caches before calibration
    for m in gm.modules():
        if ExistKVCausalAttention is not None and isinstance(m, ExistKVCausalAttention):
            m.reset_cache()

    # 2. Run calibration via FX Interpreter to record exact per-node shapes, dtypes, and ranges
    node_stats: Dict[fx.Node, Dict[str, Any]] = {}

    class _CalibInterpreter(fx.Interpreter):
        def run_node(self, n: fx.Node) -> Any:
            res = super().run_node(n)
            if isinstance(res, torch.Tensor):
                arr = _to_numpy(res)
                st = node_stats.get(n)
                if st is None:
                    st = {
                        "shape": tuple(int(d) for d in arr.shape),
                        "dtype": res.dtype,
                        "abs": [],
                    }
                    node_stats[n] = st
                if res.is_floating_point():
                    st["abs"].append(np.abs(arr.astype(np.float32)).ravel())
            return res

    interp = _CalibInterpreter(gm)
    try:
        with torch.no_grad():
            for b_idx, batch_args in enumerate(_iter_calib_batches(calib_data, n_inputs, torch)):
                if b_idx >= max_calib_batches:
                    break
                interp.run(*batch_args)
    finally:
        if was_training:
            model.train()

    def calc_scale(n: fx.Node) -> float:
        st = node_stats.get(n)
        if st is None or not st["abs"]:
            return 1.0 / 127.0
        merged = np.concatenate(st["abs"])
        val = float(np.max(merged)) if percentile >= 100.0 else float(np.percentile(merged, percentile))
        return max(val, 1e-8) / 127.0

    def calc_max_abs(n: fx.Node) -> float:
        st = node_stats.get(n)
        if st is None or not st["abs"]:
            return 1.0
        merged = np.concatenate(st["abs"])
        val = float(np.max(merged)) if percentile >= 100.0 else float(np.percentile(merged, percentile))
        return max(val, 1e-8)

    # 3. Compile FX DAG -> ENN2Graph
    g = ENN2Graph()
    node_map: Dict[fx.Node, ActNode] = {}      # FX node -> ENN2 ActNode
    scale_map: Dict[fx.Node, float] = {}       # FX node -> real quantization scale
    chw_map: Dict[fx.Node, Optional[Tuple[int, int, int]]] = {}  # FX node -> 4D CHW layout if applicable
    consumed: Set[fx.Node] = set()             # FX nodes folded/fused into a producer
    rope_tables: Dict[Tuple[int, int, float], int] = {}
    exported_layers: List[ExportedLayerInfo] = []
    initial_input_scale: Optional[float] = input_scale
    last_scale: float = input_scale or (1.0 / 127.0)
    output_act: Optional[ActNode] = None

    def get_rope_table(max_seq: int, head_dim: int, theta: float) -> int:
        key = (max_seq, head_dim, float(theta))
        if key not in rope_tables:
            rope_tables[key] = g.add_rope_table(max_seq, head_dim, theta=theta)
        return rope_tables[key]

    def can_inplace(src_fx: fx.Node) -> bool:
        return src_fx.op != "placeholder" and len(src_fx.users) == 1

    def infer_placeholder_role(pnode: fx.Node) -> Tuple[str, int]:
        """Determine byte width for integer placeholder inputs (Embedding tok vs RoPE/Attn pos)."""
        for u in pnode.users:
            if u.op == "call_module":
                um = modules[u.target]
                if isinstance(um, nn.Embedding):
                    return ("tok", 2 if um.num_embeddings > 256 else 1)
                if ExistRoPE is not None and isinstance(um, ExistRoPE) and len(u.args) > 1 and u.args[1] is pnode:
                    return ("pos", 2)
                if ExistKVCausalAttention is not None and isinstance(um, ExistKVCausalAttention) and len(u.args) > 3 and u.args[3] is pnode:
                    return ("pos", 2)
        return ("float", 0)

    for fx_node in gm.graph.nodes:
        if fx_node in consumed:
            continue

        # --- Inputs ---
        if fx_node.op == "placeholder":
            st = node_stats.get(fx_node)
            role, int_bytes = infer_placeholder_role(fx_node)
            if not pack_only:
                if role in ("tok", "pos"):
                    act = g.add_input(fx_node.name, (1, 1), int_bytes)
                    node_map[fx_node] = act
                    scale_map[fx_node] = 1.0
                    chw_map[fx_node] = None
                else:
                    sh = st["shape"] if st else (1, 1)
                    if len(sh) == 4:
                        _, ic, ih, iw = sh
                        slot_shape = (ih, iw) if ic == 1 else (ih * iw, ic)
                        act = g.add_input(fx_node.name, slot_shape, ih * iw * ic)
                        chw_map[fx_node] = (ic, ih, iw)
                    elif len(sh) == 2:
                        _, feat = sh
                        act = g.add_input(fx_node.name, (feat, 1), feat)
                        chw_map[fx_node] = None
                    else:
                        flat_n = int(np.prod(sh[1:])) if len(sh) > 1 else int(sh[0])
                        act = g.add_input(fx_node.name, (flat_n, 1), flat_n)
                        chw_map[fx_node] = None
                    node_map[fx_node] = act
                    s_in = input_scale if input_scale is not None else calc_scale(fx_node)
                    scale_map[fx_node] = s_in
                    if initial_input_scale is None:
                        initial_input_scale = s_in
            else:
                sh = st["shape"] if st else (1, 1)
                chw_map[fx_node] = (sh[1], sh[2], sh[3]) if len(sh) == 4 else None
                s_in = input_scale if input_scale is not None else calc_scale(fx_node)
                scale_map[fx_node] = s_in
                if initial_input_scale is None:
                    initial_input_scale = s_in
            continue

        # --- Output ---
        if fx_node.op == "output":
            out_arg = fx_node.args[0]
            if isinstance(out_arg, (tuple, list)):
                out_arg = out_arg[0]
            if isinstance(out_arg, fx.Node):
                last_scale = scale_map.get(out_arg, last_scale)
                if not pack_only and out_arg in node_map:
                    output_act = node_map[out_arg]
                    g.set_output(output_act)
            continue

        # --- Modules ---
        if fx_node.op == "call_module":
            mod = modules[fx_node.target]
            m_name = str(fx_node.target)
            src_fx = fx_node.args[0]

            # 1. nn.Embedding
            if isinstance(mod, nn.Embedding):
                w_np = _to_numpy(mod.weight).astype(np.float32, copy=True)
                vocab, dim = w_np.shape
                s_emb = max(float(np.max(np.abs(w_np))), 1e-8) / 127.0
                w_q = np.clip(np.round(w_np / s_emb), -127, 127).astype(np.int8)
                w_idx = g.add_tensor(TensorEntry(
                    data=np.ascontiguousarray(w_q).tobytes(),
                    dims=(vocab, dim, 1, 1),
                    dtype=Q_DTYPE_I8,
                ))
                if not pack_only:
                    node_map[fx_node] = g.embed(node_map[src_fx], w_idx, dim, u16_tok=(vocab > 256), name=m_name)
                scale_map[fx_node] = s_emb
                chw_map[fx_node] = None
                if initial_input_scale is None:
                    initial_input_scale = s_emb
                exported_layers.append(ExportedLayerInfo(
                    name=m_name, kind="Embedding", weight_idx=w_idx, bias_idx=Q_TENSOR_NONE,
                    dtype="I8", dims=(vocab, dim, 1, 1), act_min=-128, act_max=127,
                    activation="none", s_in=1.0, s_out=s_emb,
                ))
                continue

            # 2. nn.RMSNorm
            if hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm):
                s_in = scale_map.get(src_fx, calc_scale(src_fx))
                gamma_idx = Q_TENSOR_NONE
                g_max = 1.0
                dim = int(node_stats[fx_node]["shape"][-1])
                if getattr(mod, "weight", None) is not None:
                    g_np = _to_numpy(mod.weight).astype(np.float32).ravel()
                    g_max = max(float(np.max(np.abs(g_np))), 1e-8)
                    g_q = np.clip(np.round((g_np / g_max) * 127.0), -127, 127).astype(np.int8)
                    gamma_idx = g.add_tensor(TensorEntry(
                        data=g_q.tobytes(), dims=(len(g_q), 1, 1, 1), dtype=Q_DTYPE_I8,
                    ))
                s_out = (g_max / 63.5) if gamma_idx != Q_TENSOR_NONE else (1.0 / 64.0)
                if not pack_only:
                    node_map[fx_node] = g.rmsnorm(node_map[src_fx], gamma_idx=gamma_idx, name=m_name)
                scale_map[fx_node] = s_out
                chw_map[fx_node] = None
                exported_layers.append(ExportedLayerInfo(
                    name=m_name, kind="RMSNorm", weight_idx=gamma_idx, bias_idx=Q_TENSOR_NONE,
                    dtype="I8" if gamma_idx != Q_TENSOR_NONE else "-",
                    dims=(dim, 1, 1, 1), act_min=-128, act_max=127,
                    activation="none", s_in=s_in, s_out=s_out,
                ))
                continue

            # 3. ExistRoPE
            if ExistRoPE is not None and isinstance(mod, ExistRoPE):
                pos_fx = fx_node.args[1]
                s_in = scale_map[src_fx]
                t_rope = get_rope_table(mod.max_seq, mod.head_dim, mod.theta)
                if not pack_only:
                    node_map[fx_node] = g.rope(
                        node_map[src_fx], node_map[pos_fx], t_rope,
                        mod.n_heads, mod.head_dim, mod.max_seq,
                        split_half=mod.split_half, inplace=can_inplace(src_fx), name=m_name,
                    )
                scale_map[fx_node] = s_in
                chw_map[fx_node] = None
                exported_layers.append(ExportedLayerInfo(
                    name=m_name, kind="RoPE", weight_idx=t_rope, bias_idx=Q_TENSOR_NONE,
                    dtype="I8", dims=(mod.max_seq, mod.head_dim, 1, 1), act_min=-128, act_max=127,
                    activation="split_half" if mod.split_half else "interleaved",
                    s_in=s_in, s_out=s_in,
                ))
                continue

            # 4. ExistKVCausalAttention
            if ExistKVCausalAttention is not None and isinstance(mod, ExistKVCausalAttention):
                q_fx, k_fx, v_fx, pos_fx = fx_node.args[0], fx_node.args[1], fx_node.args[2], fx_node.args[3]
                s_q = scale_map[q_fx]
                s_k = scale_map[k_fx]
                s_v = scale_map[v_fx]
                qk_mult = max(1, min(65535, int(round((s_q * s_k / math.sqrt(mod.head_dim)) * 256.0 * 32768.0))))
                if not pack_only:
                    kv_slot = g.add_kv_cache(f"{m_name}_kv", mod.max_seq, mod.kv_dim)
                    g.kv_write(node_map[k_fx], kv_slot, node_map[pos_fx], mod.kv_dim, mod.max_seq, is_v=False)
                    g.kv_write(node_map[v_fx], kv_slot, node_map[pos_fx], mod.kv_dim, mod.max_seq, is_v=True)
                    node_map[fx_node] = g.attn(
                        node_map[q_fx], kv_slot, node_map[pos_fx],
                        mod.n_heads, mod.n_kv_heads, mod.head_dim, mod.max_seq,
                        qk_mult, name=m_name,
                    )
                scale_map[fx_node] = s_v
                chw_map[fx_node] = None
                exported_layers.append(ExportedLayerInfo(
                    name=m_name, kind="Attention", weight_idx=Q_TENSOR_NONE, bias_idx=Q_TENSOR_NONE,
                    dtype="I8", dims=(mod.n_heads, mod.n_kv_heads, mod.head_dim, mod.max_seq),
                    act_min=-128, act_max=127, activation=f"qk_mult={qk_mult}",
                    s_in=s_q, s_out=s_v,
                ))
                continue

            # 5. nn.MaxPool2d
            if isinstance(mod, nn.MaxPool2d):
                ks = _pair_int(mod.kernel_size)
                st_p = _pair_int(mod.stride if mod.stride is not None else mod.kernel_size)
                pd = _pair_int(mod.padding)
                if ks != (2, 2) or st_p != (2, 2) or pd != (0, 0):
                    raise ValueError(
                        f"{m_name}: only MaxPool2d(kernel_size=2, stride=2, padding=0) is supported "
                        f"(got k={ks}, s={st_p}, p={pd})"
                    )
                _, ic, ih, iw = node_stats[src_fx]["shape"]
                _, oc, oh, ow = node_stats[fx_node]["shape"]
                if not pack_only:
                    node_map[fx_node] = g.maxpool2x2(node_map[src_fx], ih, iw, ic, name=m_name)
                scale_map[fx_node] = scale_map[src_fx]
                chw_map[fx_node] = (oc, oh, ow)
                exported_layers.append(ExportedLayerInfo(
                    name=m_name, kind="MaxPool2d", weight_idx=Q_TENSOR_NONE, bias_idx=Q_TENSOR_NONE,
                    dtype="-", dims=(oc, oh, ow, 1), act_min=-128, act_max=127,
                    activation="none", s_in=scale_map[src_fx], s_out=scale_map[src_fx],
                ))
                continue

            # 6. nn.Flatten
            if isinstance(mod, nn.Flatten):
                if not pack_only:
                    node_map[fx_node] = node_map[src_fx]
                scale_map[fx_node] = scale_map[src_fx]
                chw_map[fx_node] = chw_map.get(src_fx)
                continue

            # 7. nn.Conv2d / nn.Linear (with single-consumer BN folding & activation fusion)
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                if isinstance(mod, nn.Conv2d):
                    if mod.groups != 1:
                        raise ValueError(f"{m_name}: grouped/depthwise Conv2d (groups={mod.groups}) is not supported")
                    if mod.dilation != (1, 1):
                        raise ValueError(f"{m_name}: dilated Conv2d (dilation={mod.dilation}) is not supported")
                    if mod.stride[0] != mod.stride[1]:
                        raise ValueError(f"{m_name}: asymmetric stride {mod.stride} is not supported")
                    if mod.padding[0] != mod.padding[1]:
                        raise ValueError(f"{m_name}: asymmetric padding {mod.padding} is not supported")

                s_in = scale_map[src_fx]
                w_np = _to_numpy(mod.weight).astype(np.float32, copy=True)
                b_np = _to_numpy(mod.bias).astype(np.float32, copy=True) if mod.bias is not None else None

                # Fold single-consumer BatchNorm1d/2d
                folded_bn = False
                tail_fx = fx_node
                if len(tail_fx.users) == 1:
                    u = next(iter(tail_fx.users))
                    if u.op == "call_module":
                        um = modules[u.target]
                        if (isinstance(mod, nn.Conv2d) and isinstance(um, nn.BatchNorm2d)) or (
                            isinstance(mod, nn.Linear) and isinstance(um, nn.BatchNorm1d)
                        ):
                            w_np, b_np = fold_batchnorm_np(
                                w_np,
                                b_np,
                                _to_numpy(um.weight) if um.weight is not None else None,
                                _to_numpy(um.bias) if um.bias is not None else None,
                                _to_numpy(um.running_mean),
                                _to_numpy(um.running_var),
                                eps=float(um.eps),
                            )
                            folded_bn = True
                            consumed.add(u)
                            tail_fx = u

                # Fuse single-consumer activation
                act_name = "none"
                act_min, act_max = -128, 127
                lut_in_q16: Optional[int] = None
                lut_out_q16: Optional[int] = None
                leaky_shift: Optional[int] = None
                pre_act_scale = calc_scale(tail_fx)
                s_out = pre_act_scale
                next_scale = pre_act_scale

                if len(tail_fx.users) == 1:
                    u = next(iter(tail_fx.users))
                    act_info = _classify_activation(u, modules, nn, F, torch)
                    if act_info is not None:
                        kind_a, kw_a = act_info
                        if kind_a == "relu":
                            act_name = "relu"
                            act_min, act_max = 0, 127
                            s_out = calc_scale(u)
                            next_scale = s_out
                            consumed.add(u)
                            tail_fx = u
                        elif kind_a == "relu6":
                            act_name = "relu6"
                            s_out = calc_scale(u)
                            q6 = max(0, min(127, int(round(6.0 / s_out))))
                            act_min, act_max = 0, q6
                            next_scale = s_out
                            consumed.add(u)
                            tail_fx = u
                        elif kind_a in ("silu", "gelu"):
                            act_name = kind_a
                            post_act_scale = calc_scale(u)
                            shared_raw = max(pre_act_scale, post_act_scale)
                            q16 = max(1, int(round(shared_raw * 65536.0)))
                            s_out = q16 / 65536.0
                            lut_in_q16 = q16
                            lut_out_q16 = q16
                            next_scale = s_out
                            consumed.add(u)
                            tail_fx = u
                        elif kind_a in ("sigmoid", "tanh"):
                            act_name = kind_a
                            in_q16 = max(1, int(round(pre_act_scale * 65536.0)))
                            out_q16 = max(1, int(round((1.0 / 127.0) * 65536.0)))
                            s_out = in_q16 / 65536.0
                            lut_in_q16 = in_q16
                            lut_out_q16 = out_q16
                            next_scale = out_q16 / 65536.0
                            consumed.add(u)
                            tail_fx = u
                        elif kind_a == "leaky_relu":
                            act_name = "leaky_relu"
                            slope = max(float(kw_a["negative_slope"]), 1e-4)
                            leaky_shift = max(0, min(7, int(round(-math.log2(slope)))))
                            s_out = pre_act_scale
                            next_scale = s_out
                            consumed.add(u)
                            tail_fx = u

                permuted_chw: Optional[Tuple[int, int, int]] = None
                conv_stride = None
                conv_pad = None
                if isinstance(mod, nn.Conv2d):
                    w_ready = np.ascontiguousarray(w_np.transpose(0, 2, 3, 1))
                    conv_stride = int(mod.stride[0])
                    conv_pad = int(mod.padding[0])
                    w_idx, b_idx = _add_w8a8_tensors(g, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max)
                    dtype_str = "I8"
                    dims = tuple(int(d) for d in w_ready.shape)
                    _, _ic, ih, iw = node_stats[src_fx]["shape"]
                    _, oc4, oh4, ow4 = node_stats[fx_node]["shape"]
                    out_act = g.conv2d(node_map[src_fx], w_idx, b_idx, ih, iw, stride=conv_stride, pad=conv_pad, name=m_name) if not pack_only else None
                    out_chw = (oc4, oh4, ow4)
                else:
                    w_ready = w_np
                    src_chw = chw_map.get(src_fx)
                    if src_chw is not None and (src_chw[0] * src_chw[1] * src_chw[2] == w_ready.shape[1]):
                        w_ready = permute_linear_chw_to_hwc(w_ready, src_chw)
                        permuted_chw = src_chw
                    use_w4 = (
                        (m_name in w4_set)
                        or (w4_min_params is not None and w_ready.size >= w4_min_params)
                    ) and (w_ready.shape[1] % 32 == 0)
                    if use_w4:
                        w_idx, b_idx = _add_w4a8_tensors(g, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max)
                        dtype_str = "I4"
                    else:
                        w_idx, b_idx = _add_w8a8_tensors(g, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max)
                        dtype_str = "I8"
                    dims = (int(w_ready.shape[0]), int(w_ready.shape[1]), 1, 1)
                    out_act = g.linear(node_map[src_fx], w_idx, b_idx, name=m_name) if not pack_only else None
                    out_chw = None

                lut_tensor_idx: Optional[int] = None
                if lut_in_q16 is not None and lut_out_q16 is not None:
                    lut_tensor_idx = g.add_lut(build_lut(act_name, lut_in_q16, 0, lut_out_q16, 0))
                    if not pack_only and out_act is not None:
                        out_act = g.lut(out_act, lut_tensor_idx, inplace=True)
                elif leaky_shift is not None and not pack_only and out_act is not None:
                    out_act = g.leaky_relu(out_act, neg_shift=leaky_shift, inplace=True)

                if not pack_only and out_act is not None:
                    node_map[tail_fx] = out_act
                scale_map[tail_fx] = next_scale
                chw_map[tail_fx] = out_chw
                exported_layers.append(ExportedLayerInfo(
                    name=m_name,
                    kind="Conv2d" if isinstance(mod, nn.Conv2d) else "Linear",
                    weight_idx=w_idx,
                    bias_idx=b_idx,
                    dtype=dtype_str,
                    dims=dims,
                    act_min=act_min,
                    act_max=act_max,
                    activation=act_name,
                    s_in=s_in,
                    s_out=s_out,
                    lut_tensor_idx=lut_tensor_idx,
                    lut_in_scale_q16=lut_in_q16,
                    lut_out_scale_q16=lut_out_q16,
                    leaky_neg_shift=leaky_shift,
                    folded_bn=folded_bn,
                    permuted_chw_to_hwc=permuted_chw,
                    conv_stride=conv_stride,
                    conv_pad=conv_pad,
                ))
                continue

            # 8. Standalone activation modules
            act_info = _classify_activation(fx_node, modules, nn, F, torch)
            if act_info is not None:
                kind_a, kw_a = act_info
                s_in = scale_map[src_fx]
                ip = can_inplace(src_fx)
                if kind_a == "relu":
                    if not pack_only:
                        node_map[fx_node] = g.relu(node_map[src_fx], inplace=ip)
                    scale_map[fx_node] = s_in
                elif kind_a == "leaky_relu":
                    slope = max(float(kw_a["negative_slope"]), 1e-4)
                    sh = max(0, min(7, int(round(-math.log2(slope)))))
                    if not pack_only:
                        node_map[fx_node] = g.leaky_relu(node_map[src_fx], neg_shift=sh, inplace=ip)
                    scale_map[fx_node] = s_in
                elif kind_a in ("silu", "gelu", "sigmoid", "tanh", "relu6"):
                    in_q16 = max(1, int(round(s_in * 65536.0)))
                    if kind_a in ("sigmoid", "tanh"):
                        out_q16 = max(1, int(round((1.0 / 127.0) * 65536.0)))
                    else:
                        out_q16 = max(1, int(round(max(s_in, calc_scale(fx_node)) * 65536.0)))
                    lut_name = "relu" if kind_a == "relu6" else kind_a
                    lut_idx = g.add_lut(build_lut(lut_name, in_q16, 0, out_q16, 0))
                    if not pack_only:
                        node_map[fx_node] = g.lut(node_map[src_fx], lut_idx, inplace=ip)
                    scale_map[fx_node] = out_q16 / 65536.0
                chw_map[fx_node] = chw_map.get(src_fx)
                continue

            raise NotImplementedError(f"Unsupported PyTorch module '{m_name}' ({type(mod).__name__})")

        # --- Functional Ops & Tensor Methods ---
        if fx_node.op in ("call_function", "call_method"):
            fn = fx_node.target

            # 1. Add (`a + b`, `torch.add`, `a.add(b)`) -> Q_OP_ADD with auto scale alignment
            if fn in (operator.add, torch.add, "add"):
                a_fx, b_fx = fx_node.args[0], fx_node.args[1]
                s_a, s_b = scale_map[a_fx], scale_map[b_fx]
                out_max = calc_max_abs(fx_node)

                if abs(s_a - s_b) / max(s_a, s_b, 1e-12) <= 0.02 and out_max <= 120.0 * max(s_a, s_b):
                    s_out = max(s_a, s_b)
                    if not pack_only:
                        node_map[fx_node] = g.add(node_map[a_fx], node_map[b_fx], rshift=0, name=fx_node.name)
                elif abs(s_a - s_b) / max(s_a, s_b, 1e-12) <= 0.02 and out_max <= 240.0 * max(s_a, s_b):
                    s_out = max(s_a, s_b) * 2.0
                    if not pack_only:
                        node_map[fx_node] = g.add(node_map[a_fx], node_map[b_fx], rshift=1, name=fx_node.name)
                else:
                    s_target = max(s_a, s_b, (out_max * 1.10) / 120.0)
                    s_out = s_target
                    if not pack_only:
                        a_act = node_map[a_fx]
                        b_act = node_map[b_fx]
                        if s_a < s_target * 0.98:
                            t_la = g.add_lut(_build_rescale_lut(s_a, s_target))
                            a_act = g.lut(a_act, t_la, inplace=False)
                        if s_b < s_target * 0.98:
                            t_lb = g.add_lut(_build_rescale_lut(s_b, s_target))
                            b_act = g.lut(b_act, t_lb, inplace=False)
                        node_map[fx_node] = g.add(a_act, b_act, rshift=0, name=fx_node.name)

                scale_map[fx_node] = s_out
                chw_map[fx_node] = chw_map.get(a_fx)
                sh = node_stats[fx_node]["shape"]
                flat_n = int(np.prod(sh[1:])) if len(sh) > 1 else int(sh[0])
                exported_layers.append(ExportedLayerInfo(
                    name=fx_node.name, kind="Add", weight_idx=Q_TENSOR_NONE, bias_idx=Q_TENSOR_NONE,
                    dtype="I8", dims=(flat_n, 1, 1, 1), act_min=-128, act_max=127,
                    activation="none", s_in=max(s_a, s_b), s_out=s_out,
                ))
                continue

            # 2. Mul (`a * b`, `torch.mul`, `a.mul(b)`) -> Q_OP_MUL with auto rshift
            if fn in (operator.mul, torch.mul, "mul"):
                a_fx, b_fx = fx_node.args[0], fx_node.args[1]
                s_a, s_b = scale_map[a_fx], scale_map[b_fx]
                out_max = calc_max_abs(fx_node) * 1.15
                rshift = 0
                while rshift < 15 and (out_max / (s_a * s_b * (1 << rshift))) > 115.0:
                    rshift += 1
                s_out = s_a * s_b * (1 << rshift)
                if not pack_only:
                    node_map[fx_node] = g.mul(node_map[a_fx], node_map[b_fx], rshift=rshift, name=fx_node.name)
                scale_map[fx_node] = s_out
                chw_map[fx_node] = chw_map.get(a_fx)
                sh = node_stats[fx_node]["shape"]
                flat_n = int(np.prod(sh[1:])) if len(sh) > 1 else int(sh[0])
                exported_layers.append(ExportedLayerInfo(
                    name=fx_node.name, kind="Mul", weight_idx=Q_TENSOR_NONE, bias_idx=Q_TENSOR_NONE,
                    dtype="I8", dims=(flat_n, 1, 1, 1), act_min=-128, act_max=127,
                    activation=f"rshift={rshift}", s_in=s_a, s_out=s_out,
                ))
                continue

            # 3. Functional activations (unfused)
            act_info = _classify_activation(fx_node, modules, nn, F, torch)
            if act_info is not None:
                src_fx = fx_node.args[0]
                kind_a, kw_a = act_info
                s_in = scale_map[src_fx]
                ip = can_inplace(src_fx)
                if kind_a == "relu":
                    if not pack_only:
                        node_map[fx_node] = g.relu(node_map[src_fx], inplace=ip)
                    scale_map[fx_node] = s_in
                elif kind_a == "leaky_relu":
                    slope = max(float(kw_a["negative_slope"]), 1e-4)
                    sh = max(0, min(7, int(round(-math.log2(slope)))))
                    if not pack_only:
                        node_map[fx_node] = g.leaky_relu(node_map[src_fx], neg_shift=sh, inplace=ip)
                    scale_map[fx_node] = s_in
                else:
                    in_q16 = max(1, int(round(s_in * 65536.0)))
                    if kind_a in ("sigmoid", "tanh"):
                        out_q16 = max(1, int(round((1.0 / 127.0) * 65536.0)))
                    else:
                        out_q16 = max(1, int(round(max(s_in, calc_scale(fx_node)) * 65536.0)))
                    lut_name = "relu" if kind_a == "relu6" else kind_a
                    lut_idx = g.add_lut(build_lut(lut_name, in_q16, 0, out_q16, 0))
                    if not pack_only:
                        node_map[fx_node] = g.lut(node_map[src_fx], lut_idx, inplace=ip)
                    scale_map[fx_node] = out_q16 / 65536.0
                chw_map[fx_node] = chw_map.get(src_fx)
                continue

            # 4. Functional MaxPool2d
            if fn is F.max_pool2d:
                src_fx = fx_node.args[0]
                ks_raw = fx_node.args[1] if len(fx_node.args) > 1 else fx_node.kwargs.get("kernel_size", 2)
                ks = _pair_int(2 if ks_raw is None else ks_raw)
                st_raw = fx_node.args[2] if len(fx_node.args) > 2 else fx_node.kwargs.get("stride", None)
                st_p = _pair_int(ks if st_raw is None else st_raw)
                pd_raw = fx_node.args[3] if len(fx_node.args) > 3 else fx_node.kwargs.get("padding", 0)
                pd = _pair_int(0 if pd_raw is None else pd_raw)
                if ks != (2, 2) or st_p != (2, 2) or pd != (0, 0):
                    raise ValueError(f"{fx_node.name}: only 2x2 stride=2 pad=0 max_pool2d is supported")
                _, ic, ih, iw = node_stats[src_fx]["shape"]
                _, oc, oh, ow = node_stats[fx_node]["shape"]
                if not pack_only:
                    node_map[fx_node] = g.maxpool2x2(node_map[src_fx], ih, iw, ic, name=fx_node.name)
                scale_map[fx_node] = scale_map[src_fx]
                chw_map[fx_node] = (oc, oh, ow)
                continue

            # 5. Functional RMSNorm (PyTorch 2.4+ F.rms_norm)
            if hasattr(F, "rms_norm") and fn is F.rms_norm:
                src_fx = fx_node.args[0]
                s_in = scale_map[src_fx]
                if not pack_only:
                    node_map[fx_node] = g.rmsnorm(node_map[src_fx], gamma_idx=Q_TENSOR_NONE, name=fx_node.name)
                scale_map[fx_node] = 1.0 / 64.0
                chw_map[fx_node] = None
                continue

            # 6. Zero-cost layout ops (flatten, view, reshape, contiguous)
            if fn in (torch.flatten, "flatten", "view", "reshape", "contiguous"):
                src_fx = fx_node.args[0]
                if not pack_only:
                    node_map[fx_node] = node_map[src_fx]
                scale_map[fx_node] = scale_map[src_fx]
                chw_map[fx_node] = chw_map.get(src_fx)
                continue

            raise NotImplementedError(f"Unsupported FX op '{fx_node.op}' target='{fn}' ({fx_node.name})")

    if not exported_layers:
        raise RuntimeError("No exportable layers found in traced model.")

    byte_size = g.export(pathlib.Path(out_enn), budget_bytes=budget_bytes, verbose=False)
    final_in_scale = initial_input_scale or (1.0 / 127.0)
    final_out_scale = last_scale

    report = ExportReport(
        enn_path=str(out_enn),
        byte_size=byte_size,
        tensor_count=len(g.tensors),
        op_count=len(g.ops),
        min_arena_bytes=g.min_arena_bytes,
        kv_cache_bytes=g.kv_cache_bytes,
        input_scale=final_in_scale,
        input_scale_q16=max(1, int(round(final_in_scale * 65536.0))),
        output_scale=final_out_scale,
        output_scale_q16=max(1, int(round(final_out_scale * 65536.0))),
        layers=exported_layers,
    )

    if out_header:
        hdr_text = generate_c_header(report, prefix=prefix)
        parent = os.path.dirname(os.path.abspath(out_header))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_header, "w", encoding="utf-8") as f:
            f.write(hdr_text)

    if verbose:
        kv_s = f" kv_cache={report.kv_cache_bytes} B" if report.kv_cache_bytes else ""
        mode_s = "PACK" if pack_only else f"GRAPH ops={report.op_count} min_arena={report.min_arena_bytes} B{kv_s}"
        print(f"[ENN2/PyTorch] Exported {out_enn} ({byte_size:,} B | tensors={report.tensor_count} | {mode_s})")
        for lyr in exported_layers:
            tags = [lyr.dtype, f"act={lyr.activation}", f"clamp=[{lyr.act_min},{lyr.act_max}]"]
            if lyr.folded_bn:
                tags.append("BN-folded")
            if lyr.permuted_chw_to_hwc:
                tags.append(f"CHW->HWC{lyr.permuted_chw_to_hwc}")
            if lyr.lut_tensor_idx is not None:
                tags.append(f"lut=T{lyr.lut_tensor_idx}({lyr.lut_in_scale_q16}->{lyr.lut_out_scale_q16})")
            if lyr.leaky_neg_shift is not None:
                tags.append(f"leaky_sh={lyr.leaky_neg_shift}")
            w_s = "-" if lyr.weight_idx == Q_TENSOR_NONE else str(lyr.weight_idx)
            b_s = "-" if lyr.bias_idx == Q_TENSOR_NONE else str(lyr.bias_idx)
            print(f"  [{w_s:>2s}/{b_s:>2s}] {lyr.name:20s} {lyr.kind:9s} {str(list(lyr.dims)):18s}  " + "  ".join(tags))
        if out_header:
            print(f"Generated C header: {out_header}")

    return report


# ---------------------------------------------------------------------------
# Built-in Self-Test (Requires PyTorch)
# ---------------------------------------------------------------------------
def _run_self_test() -> int:
    import tempfile
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(42)

    class MiniCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
            self.bn1 = nn.BatchNorm2d(8)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
            self.bn2 = nn.BatchNorm2d(16)
            self.lrelu = nn.LeakyReLU(0.125)
            self.flat = nn.Flatten()
            self.fc1 = nn.Linear(16 * 4 * 4, 32)  # 256 -> 32 (divisible by 32 for W4A8!)
            self.silu = nn.SiLU()
            self.fc2 = nn.Linear(32, 10)

        def forward(self, x):
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.lrelu(self.bn2(self.conv2(x)))
            x = self.flat(x)
            x = self.silu(self.fc1(x))
            return self.fc2(x)

    class MiniTransformerLM(nn.Module):
        def __init__(self, vocab=64, dim=32, hidden=64, n_heads=4, n_kv_heads=2, max_seq=32):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.n1 = nn.RMSNorm(dim)
            self.attn = ExistCausalAttn(dim, n_heads, n_kv_heads, max_seq=max_seq, rope=True)
            self.n2 = nn.RMSNorm(dim)
            self.w1 = nn.Linear(dim, hidden, bias=False)
            self.w3 = nn.Linear(dim, hidden, bias=False)
            self.w2 = nn.Linear(hidden, dim, bias=False)
            self.nf = nn.RMSNorm(dim)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, tok, pos):
            x = self.emb(tok)
            x = x + self.attn(self.n1(x), pos)
            fn = self.n2(x)
            x = x + self.w2(F.silu(self.w1(fn)) * self.w3(fn))
            return self.head(self.nf(x))

    with tempfile.TemporaryDirectory() as td:
        cnn_path = os.path.join(td, "mini_cnn.enn")
        x_calib = torch.rand(16, 1, 16, 16)
        rep1 = export_pytorch_model(
            MiniCNN(), x_calib, cnn_path,
            input_scale=1.0 / 127.0, w4_layers={"fc1"}, budget_bytes=8192,
        )
        inspect_enn(pathlib.Path(cnn_path))
        assert rep1.op_count == 7 and rep1.min_arena_bytes <= 8192

        tf_path = os.path.join(td, "mini_tf.enn")
        tf_model = MiniTransformerLM()
        calib_steps = [
            (torch.tensor([i % 64], dtype=torch.long), torch.tensor([i], dtype=torch.long))
            for i in range(8)
        ]
        rep2 = export_pytorch_model(
            tf_model, calib_steps, tf_path,
            w4_layers={"w1", "w2", "w3", "head"}, budget_bytes=4096,
        )
        inspect_enn(pathlib.Path(tf_path))
        assert rep2.kv_cache_bytes == 2 * 32 * 16 and rep2.min_arena_bytes <= 4096

    print("SELF-TEST PASSED")
    return 0


def _cli() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = sys.argv[1]
    if cmd == "inspect":
        if len(sys.argv) != 3:
            print("Usage: python3 tools/export_pytorch.py inspect <model.enn>", file=sys.stderr)
            return 2
        inspect_enn(pathlib.Path(sys.argv[2]))
        return 0
    if cmd == "self-test":
        return _run_self_test()
    print(f"Unknown subcommand: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
