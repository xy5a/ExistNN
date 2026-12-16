#!/usr/bin/env python3
"""PyTorch Post-Training Quantization (PTQ) -> ExistNN v2 (ENN2) Static Graph Compiler.

Compiles trained PyTorch models directly into runnable ENN2 static graphs
(with interval-graph planned SRAM arena, zero-copy input/output slots,
and bit-exact fixed-point LUTs) or weight-only ENN2 packs (`pack_only=True`).

Supported PyTorch modules:
  - nn.Conv2d (groups=1, dilation=1, symmetric stride/padding; OIHW -> OHWI)
  - nn.Linear (auto CHW -> HWC permutation after Conv/Pool; W8A8 or grouped W4A8)
  - nn.BatchNorm2d / nn.BatchNorm1d (folded into preceding Conv2d / Linear)
  - nn.MaxPool2d (kernel_size=2, stride=2, padding=0 -> Q_OP_MAXPOOL2X2)
  - nn.Flatten (zero-cost layout transition)
  - nn.ReLU / nn.ReLU6 (fused into preceding Conv2d / Linear act_min/act_max)
  - nn.SiLU / nn.GELU / nn.Sigmoid / nn.Tanh (auto 256B Q16.16 LUT + Q_OP_LUT)
  - nn.LeakyReLU (Q_OP_LEAKY_RELU)
  - nn.Embedding (symmetric INT8 table + Q_OP_EMBED, u8 or u16 token IDs)
  - nn.RMSNorm (pure-integer Q_OP_RMSNORM with optional INT8 gamma)

Usage (Python API):
    from tools.export_pytorch import export_pytorch_model
    report = export_pytorch_model(
        model,
        calib_data=x_calib,          # NCHW, (N, F), token IDs, or DataLoader
        out_enn="model.enn",
        input_scale=1.0 / 127.0,     # optional fixed input scale (else calibrated)
        w4_layers={"fc1"},           # optional Linear names to pack as W4A8
        budget_bytes=16384,          # optional target SRAM arena budget check
    )

CLI:
    python3 tools/export_pytorch.py inspect <model.enn>
    python3 tools/export_pytorch.py self-test
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

# Allow importing sibling export_enn.py whether run as script or package module
_TOOLS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from export_enn import (  # noqa: E402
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
) -> Tuple[List[bytes], np.ndarray, int, int]:
    """Quantize Linear [Out, In] (In % 32 == 0) into 20-byte q_block_i4_t rows."""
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

    packed_rows: List[bytes] = []
    for c in range(oc):
        row = bytearray()
        for blk in range(num_blk):
            row += struct.pack("<hbB", int(scale_q15[c, blk]), 0, 0)
            vals = w_i4[c, blk]
            for k in range(0, 32, 2):
                lo = int(vals[k]) & 0x0F
                hi = int(vals[k + 1]) & 0x0F
                row.append(lo | (hi << 4))
        packed_rows.append(bytes(row))
    return packed_rows, b_q, mult, shift


def _add_w8a8_tensors(
    g: ENN2Graph,
    w_ohwi_or_oi: np.ndarray,
    b: np.ndarray,
    s_in: float,
    s_out: float,
    act_min: int = -128,
    act_max: int = 127,
) -> Tuple[int, int]:
    """Quantize and add per-channel W8A8 weight + I32 bias tensors to ENN2Graph."""
    w_q, b_q, mults, shifts = quantize_w8a8_per_channel(w_ohwi_or_oi, b, s_in, s_out)
    oc, row_len = w_q.shape
    row_aligned = (row_len + 3) & ~3
    pad_len = row_aligned - row_len

    w_buf = bytearray()
    for c in range(oc):
        w_buf.extend(w_q[c].tobytes())
        if pad_len:
            w_buf.extend(b"\x00" * pad_len)

    qp_buf = bytearray()
    for c in range(oc):
        qp_buf.extend(struct.pack("<ibbH", int(mults[c]), int(shifts[c]), 0, 0))

    sh = w_ohwi_or_oi.shape
    dims = (sh[0], sh[1], sh[2], sh[3]) if len(sh) == 4 else (sh[0], sh[1], 1, 1)

    w_idx = g.add_tensor(TensorEntry(
        data=bytes(w_buf),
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
    b_idx = g.add_tensor(TensorEntry(
        data=b_q.astype("<i4").tobytes(),
        dims=(oc, 1, 1, 1),
        dtype=Q_DTYPE_I32,
    ))
    return w_idx, b_idx


def _add_w4a8_tensors(
    g: ENN2Graph,
    w_oi: np.ndarray,
    b: np.ndarray,
    s_in: float,
    s_out: float,
    act_min: int = -128,
    act_max: int = 127,
) -> Tuple[int, int]:
    """Quantize and add grouped W4A8 Linear weight + I32 bias tensors to ENN2Graph."""
    packed_rows, b_q, mult, shift = quantize_linear_w4a8(w_oi, b, s_in, s_out)
    oc, ic = w_oi.shape
    w_idx = g.add_tensor(TensorEntry(
        data=b"".join(packed_rows),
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
    b_idx = g.add_tensor(TensorEntry(
        data=b_q.astype("<i4").tobytes(),
        dims=(oc, 1, 1, 1),
        dtype=Q_DTYPE_I32,
    ))
    return w_idx, b_idx


# ---------------------------------------------------------------------------
# Export Metadata & Optional C Header Generator
# ---------------------------------------------------------------------------
@dataclass
class ExportedLayerInfo:
    name: str
    kind: str  # "Conv2d", "Linear", "Embedding", "RMSNorm", "MaxPool2d"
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


def _c_ident(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").upper()
    return s or "LAYER"


def generate_c_header(report: ExportReport, prefix: str = "MODEL") -> str:
    """Generate a C header with ENN2 tensor indices, arena size, and Q16.16 scales."""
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
# PyTorch PTQ -> ENN2 Compiler Frontend (Lazy `import torch`)
# ---------------------------------------------------------------------------
def _to_numpy(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _iter_calib_batches(calib_data: Any, torch_mod: Any) -> Iterable[Any]:
    if isinstance(calib_data, np.ndarray):
        yield torch_mod.from_numpy(calib_data)
        return
    if hasattr(calib_data, "shape") and hasattr(calib_data, "dtype"):
        yield calib_data
        return
    for batch in calib_data:
        if isinstance(batch, (tuple, list)):
            batch = batch[0]
        if isinstance(batch, np.ndarray):
            yield torch_mod.from_numpy(batch)
        else:
            yield batch


def _pair_int(v: Any) -> Tuple[int, int]:
    if isinstance(v, int):
        return (v, v)
    return (int(v[0]), int(v[1]))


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
    """Quantize and compile a PyTorch nn.Module directly into an ExistNN v2 (ENN2) file.

    Args:
        model: Trained PyTorch nn.Module (placed in eval() mode during calibration).
        calib_data: Calibration tensor, numpy array, or DataLoader/iterable.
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
        verbose: Print per-layer export and arena summary.
    """
    import torch
    import torch.nn as nn

    w4_set = set(w4_layers or ())
    was_training = model.training
    model.eval()

    supported_list = [
        nn.Conv2d,
        nn.Linear,
        nn.BatchNorm2d,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.ReLU6,
        nn.SiLU,
        nn.Sigmoid,
        nn.Tanh,
        nn.GELU,
        nn.LeakyReLU,
        nn.MaxPool2d,
        nn.Flatten,
        nn.Embedding,
    ]
    if hasattr(nn, "RMSNorm"):
        supported_list.append(nn.RMSNorm)
    supported_leaves = tuple(supported_list)

    # 1. Trace execution order and collect calibration activations via forward hooks
    trace_order: List[Tuple[str, Any]] = []
    stats: Dict[int, Dict[str, Any]] = {}
    first_batch = True
    step_cursor = [0]

    def make_hook(m_name: str, mod: Any):
        def hook(_module: Any, inputs: Tuple[Any, ...], output: Any) -> None:
            x_in = inputs[0] if isinstance(inputs, tuple) else inputs
            x_np = _to_numpy(x_in)
            y_np = _to_numpy(output)
            if first_batch:
                idx = len(trace_order)
                trace_order.append((m_name, mod))
                stats[idx] = {
                    "in_shape": tuple(int(d) for d in x_np.shape),
                    "out_shape": tuple(int(d) for d in y_np.shape),
                    "in_abs": [np.abs(x_np.astype(np.float32)).ravel()],
                    "out_abs": [np.abs(y_np.astype(np.float32)).ravel()],
                }
            else:
                idx = step_cursor[0]
                step_cursor[0] += 1
                if idx < len(trace_order):
                    stats[idx]["in_abs"].append(np.abs(x_np.astype(np.float32)).ravel())
                    stats[idx]["out_abs"].append(np.abs(y_np.astype(np.float32)).ravel())

        return hook

    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, supported_leaves):
            hooks.append(mod.register_forward_hook(make_hook(name, mod)))

    try:
        with torch.no_grad():
            for b_idx, batch in enumerate(_iter_calib_batches(calib_data, torch)):
                if b_idx >= max_calib_batches:
                    break
                step_cursor[0] = 0
                model(batch)
                first_batch = False
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    if not trace_order:
        raise RuntimeError(
            "No supported PyTorch layers were executed during tracing. "
            "Ensure Conv2d/Linear/MaxPool2d/activation layers are nn.Module attributes."
        )

    def calc_scale(arrays: List[np.ndarray]) -> float:
        merged = np.concatenate(arrays)
        if percentile >= 100.0:
            val = float(np.max(merged))
        else:
            val = float(np.percentile(merged, percentile))
        return max(val, 1e-8) / 127.0

    # 2. Initialize ENN2Graph & Input Slot from first traced layer
    g = ENN2Graph()
    cur_node = None
    first_mod = trace_order[0][1]
    first_in_shape = stats[0]["in_shape"]

    if not pack_only:
        if isinstance(first_mod, nn.Embedding):
            tok_bytes = 2 if first_mod.num_embeddings > 256 else 1
            cur_node = g.add_input("tok_in", (1, 1), tok_bytes)
        elif len(first_in_shape) == 4:
            _, ic, ih, iw = first_in_shape
            slot_shape = (ih, iw) if ic == 1 else (ih * iw, ic)
            cur_node = g.add_input("input", slot_shape, ih * iw * ic)
        elif len(first_in_shape) == 2:
            _, feat = first_in_shape
            cur_node = g.add_input("input", (feat, 1), feat)
        else:
            flat_n = int(np.prod(first_in_shape[1:])) if len(first_in_shape) > 1 else int(first_in_shape[0])
            cur_node = g.add_input("input", (flat_n, 1), flat_n)

    exported_layers: List[ExportedLayerInfo] = []
    last_4d_chw: Optional[Tuple[int, int, int]] = None
    if len(first_in_shape) == 4:
        last_4d_chw = (first_in_shape[1], first_in_shape[2], first_in_shape[3])

    current_scale: Optional[float] = input_scale
    initial_input_scale: Optional[float] = input_scale

    # 3. Walk traced sequence: fold BN, permute CHW->HWC, fuse ReLU/ReLU6, emit ENN2 ops
    i = 0
    n_steps = len(trace_order)
    while i < n_steps:
        name, mod = trace_order[i]
        st = stats[i]

        if isinstance(mod, nn.Embedding):
            w_np = _to_numpy(mod.weight).astype(np.float32, copy=True)
            vocab, dim = w_np.shape
            s_emb = max(float(np.max(np.abs(w_np))), 1e-8) / 127.0
            w_q = np.clip(np.round(w_np / s_emb), -127, 127).astype(np.int8)
            # Q_OP_EMBED indexes rows contiguously at tok * dim (no per-row padding)
            w_idx = g.add_tensor(TensorEntry(
                data=np.ascontiguousarray(w_q).tobytes(),
                dims=(vocab, dim, 1, 1),
                dtype=Q_DTYPE_I8,
            ))
            if not pack_only:
                cur_node = g.embed(cur_node, w_idx, dim, u16_tok=(vocab > 256), name=name)
            if initial_input_scale is None:
                initial_input_scale = s_emb
            current_scale = s_emb
            exported_layers.append(ExportedLayerInfo(
                name=name, kind="Embedding", weight_idx=w_idx, bias_idx=Q_TENSOR_NONE,
                dtype="I8", dims=(vocab, dim, 1, 1), act_min=-128, act_max=127,
                activation="none", s_in=1.0, s_out=s_emb,
            ))
            i += 1
            continue

        if hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm):
            s_in = current_scale if current_scale is not None else calc_scale(st["in_abs"])
            if initial_input_scale is None:
                initial_input_scale = s_in
            gamma_idx = Q_TENSOR_NONE
            g_max = 1.0
            dim = int(st["out_shape"][-1])
            if getattr(mod, "weight", None) is not None:
                g_np = _to_numpy(mod.weight).astype(np.float32).ravel()
                g_max = max(float(np.max(np.abs(g_np))), 1e-8)
                g_q = np.clip(np.round((g_np / g_max) * 127.0), -127, 127).astype(np.int8)
                gamma_idx = g.add_tensor(TensorEntry(
                    data=g_q.tobytes(), dims=(len(g_q), 1, 1, 1), dtype=Q_DTYPE_I8,
                ))
            # q_rmsnorm_i8 targets RMS ~ 64 in int8, scaled by gamma_q / 128
            s_out = (g_max / 63.5) if gamma_idx != Q_TENSOR_NONE else (1.0 / 64.0)
            if not pack_only:
                cur_node = g.rmsnorm(cur_node, gamma_idx=gamma_idx, name=name)
            current_scale = s_out
            exported_layers.append(ExportedLayerInfo(
                name=name, kind="RMSNorm", weight_idx=gamma_idx, bias_idx=Q_TENSOR_NONE,
                dtype="I8" if gamma_idx != Q_TENSOR_NONE else "-",
                dims=(dim, 1, 1, 1), act_min=-128, act_max=127,
                activation="none", s_in=s_in, s_out=s_out,
            ))
            i += 1
            continue

        if isinstance(mod, nn.MaxPool2d):
            ks = _pair_int(mod.kernel_size)
            st_p = _pair_int(mod.stride if mod.stride is not None else mod.kernel_size)
            pd = _pair_int(mod.padding)
            if ks != (2, 2) or st_p != (2, 2) or pd != (0, 0):
                raise ValueError(
                    f"{name}: only MaxPool2d(kernel_size=2, stride=2, padding=0) is supported "
                    f"(got k={ks}, s={st_p}, p={pd})"
                )
            _, ic, ih, iw = st["in_shape"]
            _, oc, oh, ow = st["out_shape"]
            if not pack_only:
                cur_node = g.maxpool2x2(cur_node, ih, iw, ic, name=name)
            last_4d_chw = (oc, oh, ow)
            exported_layers.append(ExportedLayerInfo(
                name=name, kind="MaxPool2d", weight_idx=Q_TENSOR_NONE, bias_idx=Q_TENSOR_NONE,
                dtype="-", dims=(oc, oh, ow, 1), act_min=-128, act_max=127,
                activation="none", s_in=current_scale or 1.0, s_out=current_scale or 1.0,
            ))
            i += 1
            continue

        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            if isinstance(mod, nn.Conv2d):
                if mod.groups != 1:
                    raise ValueError(f"{name}: grouped/depthwise Conv2d (groups={mod.groups}) is not supported")
                if mod.dilation != (1, 1):
                    raise ValueError(f"{name}: dilated Conv2d (dilation={mod.dilation}) is not supported")
                if mod.stride[0] != mod.stride[1]:
                    raise ValueError(f"{name}: asymmetric stride {mod.stride} is not supported")
                if mod.padding[0] != mod.padding[1]:
                    raise ValueError(f"{name}: asymmetric padding {mod.padding} is not supported")

            s_in = current_scale if current_scale is not None else calc_scale(st["in_abs"])
            if initial_input_scale is None:
                initial_input_scale = s_in

            w_np = _to_numpy(mod.weight).astype(np.float32, copy=True)
            b_np = (
                _to_numpy(mod.bias).astype(np.float32, copy=True)
                if mod.bias is not None
                else np.zeros(w_np.shape[0], dtype=np.float32)
            )

            # Fold immediately following BatchNorm1d/2d
            folded_bn = False
            post_linear_idx = i
            if i + 1 < n_steps:
                _, next_mod = trace_order[i + 1]
                if (isinstance(mod, nn.Conv2d) and isinstance(next_mod, nn.BatchNorm2d)) or (
                    isinstance(mod, nn.Linear) and isinstance(next_mod, nn.BatchNorm1d)
                ):
                    w_np, b_np = fold_batchnorm_np(
                        w_np,
                        b_np,
                        _to_numpy(next_mod.weight) if next_mod.weight is not None else None,
                        _to_numpy(next_mod.bias) if next_mod.bias is not None else None,
                        _to_numpy(next_mod.running_mean),
                        _to_numpy(next_mod.running_var),
                        eps=float(next_mod.eps),
                    )
                    folded_bn = True
                    post_linear_idx = i + 1
                    i += 1

            # Pair immediately following activation
            act_name = "none"
            act_min, act_max = -128, 127
            lut_in_q16: Optional[int] = None
            lut_out_q16: Optional[int] = None
            leaky_shift: Optional[int] = None
            pre_act_scale = calc_scale(stats[post_linear_idx]["out_abs"])

            if i + 1 < n_steps:
                _, act_mod = trace_order[i + 1]
                if isinstance(act_mod, nn.ReLU):
                    act_name = "relu"
                    act_min, act_max = 0, 127
                    s_out = calc_scale(stats[i + 1]["out_abs"])
                    next_scale = s_out
                    i += 1
                elif isinstance(act_mod, nn.ReLU6):
                    act_name = "relu6"
                    s_out = calc_scale(stats[i + 1]["out_abs"])
                    q6 = max(0, min(127, int(round(6.0 / s_out))))
                    act_min, act_max = 0, q6
                    next_scale = s_out
                    i += 1
                elif isinstance(act_mod, (nn.SiLU, nn.GELU)):
                    act_name = "silu" if isinstance(act_mod, nn.SiLU) else "gelu"
                    post_act_scale = calc_scale(stats[i + 1]["out_abs"])
                    shared_raw = max(pre_act_scale, post_act_scale)
                    q16 = max(1, int(round(shared_raw * 65536.0)))
                    s_out = q16 / 65536.0
                    lut_in_q16 = q16
                    lut_out_q16 = q16
                    next_scale = s_out
                    i += 1
                elif isinstance(act_mod, (nn.Sigmoid, nn.Tanh)):
                    act_name = "sigmoid" if isinstance(act_mod, nn.Sigmoid) else "tanh"
                    in_q16 = max(1, int(round(pre_act_scale * 65536.0)))
                    out_q16 = max(1, int(round((1.0 / 127.0) * 65536.0)))
                    s_out = in_q16 / 65536.0
                    lut_in_q16 = in_q16
                    lut_out_q16 = out_q16
                    next_scale = out_q16 / 65536.0
                    i += 1
                elif isinstance(act_mod, nn.LeakyReLU):
                    act_name = "leaky_relu"
                    slope = max(float(act_mod.negative_slope), 1e-4)
                    leaky_shift = max(0, min(7, int(round(-math.log2(slope)))))
                    s_out = pre_act_scale
                    next_scale = s_out
                    i += 1
                else:
                    s_out = pre_act_scale
                    next_scale = s_out
            else:
                s_out = pre_act_scale
                next_scale = s_out

            # Layout conversion & weight packing
            permuted_chw: Optional[Tuple[int, int, int]] = None
            conv_stride = None
            conv_pad = None
            if isinstance(mod, nn.Conv2d):
                w_ready = np.ascontiguousarray(w_np.transpose(0, 2, 3, 1))  # OIHW -> OHWI
                conv_stride = int(mod.stride[0])
                conv_pad = int(mod.padding[0])
                w_idx, b_idx = _add_w8a8_tensors(g, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max)
                dtype_str = "I8"
                dims = tuple(int(d) for d in w_ready.shape)
                _, _ic, ih, iw = st["in_shape"]
                _, oc4, oh4, ow4 = st["out_shape"]
                if not pack_only:
                    cur_node = g.conv2d(cur_node, w_idx, b_idx, ih, iw, stride=conv_stride, pad=conv_pad, name=name)
                last_4d_chw = (oc4, oh4, ow4)
            else:
                w_ready = w_np
                if last_4d_chw is not None and (
                    last_4d_chw[0] * last_4d_chw[1] * last_4d_chw[2] == w_ready.shape[1]
                ):
                    w_ready = permute_linear_chw_to_hwc(w_ready, last_4d_chw)
                    permuted_chw = last_4d_chw
                last_4d_chw = None

                use_w4 = (
                    (name in w4_set)
                    or (w4_min_params is not None and w_ready.size >= w4_min_params)
                ) and (w_ready.shape[1] % 32 == 0)

                if use_w4:
                    w_idx, b_idx = _add_w4a8_tensors(g, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max)
                    dtype_str = "I4"
                else:
                    w_idx, b_idx = _add_w8a8_tensors(g, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max)
                    dtype_str = "I8"
                dims = (int(w_ready.shape[0]), int(w_ready.shape[1]), 1, 1)
                if not pack_only:
                    cur_node = g.linear(cur_node, w_idx, b_idx, name=name)

            # Emit post-op LUT or LeakyReLU into ENN2 static graph
            lut_tensor_idx: Optional[int] = None
            if lut_in_q16 is not None and lut_out_q16 is not None:
                lut_bytes = build_lut(act_name, lut_in_q16, 0, lut_out_q16, 0)
                lut_tensor_idx = g.add_lut(lut_bytes)
                if not pack_only:
                    cur_node = g.lut(cur_node, lut_tensor_idx, inplace=True)
            elif leaky_shift is not None and not pack_only:
                cur_node = g.leaky_relu(cur_node, neg_shift=leaky_shift, inplace=True)

            exported_layers.append(ExportedLayerInfo(
                name=name,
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
            current_scale = next_scale
            i += 1
            continue

        # Standalone activations (e.g. after Embedding/RMSNorm)
        if not pack_only and isinstance(mod, nn.ReLU):
            cur_node = g.relu(cur_node, inplace=True)
        elif not pack_only and isinstance(mod, nn.LeakyReLU):
            slope = max(float(mod.negative_slope), 1e-4)
            sh = max(0, min(7, int(round(-math.log2(slope)))))
            cur_node = g.leaky_relu(cur_node, neg_shift=sh, inplace=True)
        elif not pack_only and isinstance(mod, (nn.SiLU, nn.GELU, nn.Sigmoid, nn.Tanh)):
            act_tag = mod.__class__.__name__.lower()
            s_in = current_scale if current_scale is not None else calc_scale(st["in_abs"])
            in_q16 = max(1, int(round(s_in * 65536.0)))
            out_q16 = max(1, int(round((1.0 / 127.0) * 65536.0))) if act_tag in ("sigmoid", "tanh") else in_q16
            lut_idx = g.add_lut(build_lut(act_tag, in_q16, 0, out_q16, 0))
            cur_node = g.lut(cur_node, lut_idx, inplace=True)
            current_scale = out_q16 / 65536.0

        i += 1

    if not exported_layers:
        raise RuntimeError("No exportable layers found in traced model.")

    if not pack_only and cur_node is not None:
        g.set_output(cur_node)

    byte_size = g.export(pathlib.Path(out_enn), budget_bytes=budget_bytes, verbose=False)
    final_in_scale = initial_input_scale or (1.0 / 127.0)
    final_out_scale = current_scale or (1.0 / 127.0)

    report = ExportReport(
        enn_path=str(out_enn),
        byte_size=byte_size,
        tensor_count=len(g.tensors),
        op_count=len(g.ops),
        min_arena_bytes=g.min_arena_bytes,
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
        mode_s = "PACK" if pack_only else f"GRAPH ops={report.op_count} min_arena={report.min_arena_bytes} B"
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
            print(f"  [{w_s:>2s}/{b_s:>2s}] {lyr.name:16s} {lyr.kind:9s} {str(list(lyr.dims)):18s}  " + "  ".join(tags))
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

    class MiniEmbedLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.norm = nn.RMSNorm(16)
            self.head = nn.Linear(16, 32)

        def forward(self, tok):
            return self.head(self.norm(self.emb(tok)))

    with tempfile.TemporaryDirectory() as td:
        cnn_path = os.path.join(td, "mini_cnn.enn")
        x_calib = torch.rand(16, 1, 16, 16)
        rep1 = export_pytorch_model(
            MiniCNN(), x_calib, cnn_path,
            input_scale=1.0 / 127.0, w4_layers={"fc1"}, budget_bytes=8192,
        )
        inspect_enn(pathlib.Path(cnn_path))
        assert rep1.op_count == 7 and rep1.min_arena_bytes <= 8192

        lm_path = os.path.join(td, "mini_lm.enn")
        tok_calib = torch.randint(0, 32, (16,))
        rep2 = export_pytorch_model(MiniEmbedLM(), tok_calib, lm_path, budget_bytes=512)
        inspect_enn(pathlib.Path(lm_path))
        assert rep2.op_count == 3 and rep2.min_arena_bytes <= 512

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
