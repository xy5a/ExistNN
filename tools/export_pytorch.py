#!/usr/bin/env python3
"""PyTorch Post-Training Quantization (PTQ) exporter for ExistNN (.enn v1).

Converts trained PyTorch models (nn.Conv2d, nn.Linear, nn.BatchNorm1d/2d,
nn.ReLU, nn.ReLU6, nn.SiLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.LeakyReLU,
nn.MaxPool2d, nn.Flatten) into ExistNN .enn v1 binaries and an optional C
metadata header containing tensor indices and Q16.16 LUT scales.

Key features:
  - Non-destructive BatchNorm folding (Conv2d+BN2d, Linear+BN1d)
  - Automatic OIHW -> OHWI weight transpose for Conv2d
  - Automatic CHW -> HWC column permutation for the first Linear layer after Conv/Pool
  - Zero-overhead fused ReLU / ReLU6 via q_tensor_t.act_min / act_max
  - Automatic Q16.16 scale export for SiLU / Sigmoid / Tanh / GELU LUTs & LeakyReLU
  - Per-channel W8A8 (Q_DTYPE_I8) and optional grouped W4A8 (Q_DTYPE_I4, group_size=32)
  - Standalone .enn inspector (`python3 tools/export_pytorch.py inspect model.enn`)

Usage (Python API):
    from tools.export_pytorch import export_pytorch_model
    info = export_pytorch_model(
        model,
        calib_data=x_calib,            # NCHW or (N, F) float32 tensor/ndarray/DataLoader
        out_enn="model.enn",
        out_header="model_meta.h",     # optional C header with tensor indices & LUT scales
        prefix="MODEL",                # C macro prefix
        input_scale=1.0 / 127.0,       # optional fixed input scale (else calibrated)
        w4_layers={"fc1"},             # optional Linear module names to pack as W4A8
        percentile=99.95,              # activation calibration percentile
    )
"""

from __future__ import annotations

import math
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# ExistNN .enn v1 Binary Constants
# ---------------------------------------------------------------------------
ENN_MAGIC = b"ENN1"
ENN_VERSION = 1

Q_DTYPE_I8 = 0
Q_DTYPE_I4 = 1
Q_DTYPE_I32 = 2

DTYPE_NAMES = {Q_DTYPE_I8: "I8", Q_DTYPE_I4: "I4", Q_DTYPE_I32: "I32"}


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


# ---------------------------------------------------------------------------
# .enn v1 Binary Builder (Pure NumPy)
# ---------------------------------------------------------------------------
@dataclass
class _PendingTensor:
    name: str
    dims: Tuple[int, int, int, int]
    dtype: int
    per_channel: int
    act_min: int
    act_max: int
    default_quant: Tuple[int, int, int, int]  # (mult, shift, zp, group_size)
    payload: bytes
    qparams: Optional[bytes] = None


class EnnBuilder:
    """Low-level builder for 4-byte aligned .enn v1 binary files."""

    def __init__(self) -> None:
        self._tensors: List[_PendingTensor] = []

    def add_w8a8_layer(
        self,
        name: str,
        w_ohwi_or_oi: np.ndarray,
        b: np.ndarray,
        s_in: float,
        s_out: float,
        act_min: int = -128,
        act_max: int = 127,
    ) -> Tuple[int, int]:
        """Quantize and append a per-channel INT8 weight tensor and INT32 bias tensor."""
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

        w_idx = len(self._tensors)
        self._tensors.append(
            _PendingTensor(
                name=f"{name}.weight",
                dims=dims,
                dtype=Q_DTYPE_I8,
                per_channel=1,
                act_min=int(act_min),
                act_max=int(act_max),
                default_quant=(int(mults[0]), int(shifts[0]), 0, 0),
                payload=bytes(w_buf),
                qparams=bytes(qp_buf),
            )
        )

        b_idx = len(self._tensors)
        self._tensors.append(
            _PendingTensor(
                name=f"{name}.bias",
                dims=(oc, 1, 1, 1),
                dtype=Q_DTYPE_I32,
                per_channel=0,
                act_min=-128,
                act_max=127,
                default_quant=(0, 0, 0, 0),
                payload=b_q.astype("<i4").tobytes(),
            )
        )
        return w_idx, b_idx

    def add_w4a8_linear(
        self,
        name: str,
        w_oi: np.ndarray,
        b: np.ndarray,
        s_in: float,
        s_out: float,
        act_min: int = -128,
        act_max: int = 127,
    ) -> Tuple[int, int]:
        """Quantize and append a grouped W4A8 Linear weight tensor and INT32 bias tensor."""
        packed_rows, b_q, mult, shift = quantize_linear_w4a8(w_oi, b, s_in, s_out)
        oc, ic = w_oi.shape
        w_idx = len(self._tensors)
        self._tensors.append(
            _PendingTensor(
                name=f"{name}.weight",
                dims=(oc, ic, 1, 1),
                dtype=Q_DTYPE_I4,
                per_channel=0,
                act_min=int(act_min),
                act_max=int(act_max),
                default_quant=(int(mult), int(shift), 0, 32),
                payload=b"".join(packed_rows),
            )
        )

        b_idx = len(self._tensors)
        self._tensors.append(
            _PendingTensor(
                name=f"{name}.bias",
                dims=(oc, 1, 1, 1),
                dtype=Q_DTYPE_I32,
                per_channel=0,
                act_min=-128,
                act_max=127,
                default_quant=(0, 0, 0, 0),
                payload=b_q.astype("<i4").tobytes(),
            )
        )
        return w_idx, b_idx

    def build_bytes(self) -> bytes:
        """Serialize all added tensors into a valid .enn v1 byte buffer."""
        tcount = len(self._tensors)
        buf = bytearray()
        buf += struct.pack("<4sHH8s", ENN_MAGIC, ENN_VERSION, tcount, b"\x00" * 8)
        dir_start = len(buf)
        buf += b"\x00" * (tcount * 32)

        def align4() -> None:
            rem = len(buf) & 3
            if rem:
                buf.extend(b"\x00" * (4 - rem))

        metas = []
        for t in self._tensors:
            align4()
            w_off = len(buf)
            buf.extend(t.payload)
            w_size = len(t.payload)

            qp_off = 0
            if t.qparams is not None:
                align4()
                qp_off = len(buf)
                buf.extend(t.qparams)

            m, sh, zp, gs = t.default_quant
            metas.append(
                struct.pack(
                    "<III4HBBbbibbH",
                    w_off,
                    w_size,
                    qp_off,
                    t.dims[0],
                    t.dims[1],
                    t.dims[2],
                    t.dims[3],
                    t.dtype,
                    t.per_channel,
                    t.act_min,
                    t.act_max,
                    m,
                    sh,
                    zp,
                    gs,
                )
            )

        buf[dir_start : dir_start + tcount * 32] = b"".join(metas)
        return bytes(buf)

    def write(self, path: str) -> int:
        data = self.build_bytes()
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return len(data)


# ---------------------------------------------------------------------------
# Export Metadata & C Header Generator
# ---------------------------------------------------------------------------
@dataclass
class ExportedLayerInfo:
    name: str
    kind: str  # "Conv2d" or "Linear"
    weight_idx: int
    bias_idx: int
    dtype: str  # "I8" or "I4"
    dims: Tuple[int, int, int, int]
    act_min: int
    act_max: int
    activation: str  # "none", "relu", "relu6", "silu", "sigmoid", "tanh", "gelu", "leaky_relu"
    s_in: float
    s_out: float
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
    input_scale: float
    input_scale_q16: int
    output_scale: float
    output_scale_q16: int
    layers: List[ExportedLayerInfo] = field(default_factory=list)


def _c_ident(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").upper()
    return s or "LAYER"


def generate_c_header(report: ExportReport, prefix: str = "MODEL") -> str:
    """Generate a self-contained C header with tensor indices and Q16.16 LUT scales."""
    p = _c_ident(prefix)
    guard = f"{p}_ENN_META_H"
    lines = [
        f"/* Auto-generated by ExistNN tools/export_pytorch.py — do not edit manually. */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        f"#define {p}_TENSOR_COUNT {len(report.layers) * 2}",
        f"#define {p}_INPUT_SCALE_Q16  {report.input_scale_q16}  /* {report.input_scale:.8f} */",
        f"#define {p}_OUTPUT_SCALE_Q16 {report.output_scale_q16}  /* {report.output_scale:.8f} */",
        "",
    ]
    for lyr in report.layers:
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
        lines.append(f"#define {p}_{lid}_W {lyr.weight_idx}")
        lines.append(f"#define {p}_{lid}_B {lyr.bias_idx}")
        if lyr.lut_in_scale_q16 is not None and lyr.lut_out_scale_q16 is not None:
            act_tag = lyr.activation.upper()
            lines.append(f"#define {p}_{lid}_{act_tag}_IN_SCALE_Q16  {lyr.lut_in_scale_q16}")
            lines.append(f"#define {p}_{lid}_{act_tag}_OUT_SCALE_Q16 {lyr.lut_out_scale_q16}")
        if lyr.leaky_neg_shift is not None:
            lines.append(f"#define {p}_{lid}_LEAKY_NEG_SHIFT {lyr.leaky_neg_shift}")
        lines.append("")

    lines.append(f"#endif /* {guard} */")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PyTorch PTQ Frontend (Lazy `import torch`)
# ---------------------------------------------------------------------------
def _to_numpy(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _iter_calib_batches(calib_data: Any, torch_mod: Any) -> Iterable[Any]:
    if isinstance(calib_data, np.ndarray):
        yield torch_mod.from_numpy(calib_data.astype(np.float32))
        return
    if hasattr(calib_data, "shape") and hasattr(calib_data, "dtype"):
        yield calib_data
        return
    for batch in calib_data:
        if isinstance(batch, (tuple, list)):
            batch = batch[0]
        if isinstance(batch, np.ndarray):
            yield torch_mod.from_numpy(batch.astype(np.float32))
        else:
            yield batch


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
    verbose: bool = True,
) -> ExportReport:
    """Quantize and export a PyTorch nn.Module to ExistNN .enn v1 format.

    Args:
        model: Trained PyTorch nn.Module (placed in eval() mode during calibration).
        calib_data: Float32 calibration tensor, numpy array, or DataLoader/iterable.
        out_enn: Destination .enn file path.
        out_header: Optional destination .h file path for tensor indices & LUT scales.
        prefix: C macro prefix for out_header (default: "MODEL").
        input_scale: Fixed symmetric input scale (e.g. 1/127.0 for [0,1] inputs).
            If None, calibrated from calib_data using `percentile`.
        w4_layers: Optional set of Linear module names to quantize as W4A8 (Q_DTYPE_I4).
        w4_min_params: Optional parameter-count threshold to auto-select W4A8 Linear layers.
        percentile: Activation calibration percentile (default 99.95; use 100.0 for absmax).
        max_calib_batches: Maximum calibration batches to sample from an iterable/DataLoader.
        verbose: Print per-layer export summary.
    """
    import torch
    import torch.nn as nn

    w4_set = set(w4_layers or ())
    was_training = model.training
    model.eval()

    # Map module instance -> qualified name
    mod_names: Dict[int, str] = {}
    for name, mod in model.named_modules():
        if name:
            mod_names[id(mod)] = name

    supported_leaves = (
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
    )

    # 1. Trace execution order and collect calibration activations via forward hooks
    trace_order: List[Tuple[str, Any]] = []
    seen_step_keys: List[Tuple[int, int]] = []
    # stats[step_idx] = {"in_vals": [...], "out_vals": [...], "in_shape": ..., "out_shape": ...}
    stats: Dict[int, Dict[str, Any]] = {}
    call_counter: Dict[str, int] = {}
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
                    "in_shape": tuple(x_np.shape),
                    "out_shape": tuple(y_np.shape),
                    "in_abs": [np.abs(x_np).ravel()],
                    "out_abs": [np.abs(y_np).ravel()],
                }
            else:
                idx = step_cursor[0]
                step_cursor[0] += 1
                if idx < len(trace_order):
                    stats[idx]["in_abs"].append(np.abs(x_np).ravel())
                    stats[idx]["out_abs"].append(np.abs(y_np).ravel())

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
            "Ensure Conv2d/Linear/activation layers are nn.Module attributes."
        )

    def calc_scale(arrays: List[np.ndarray]) -> float:
        merged = np.concatenate(arrays)
        if percentile >= 100.0:
            val = float(np.max(merged))
        else:
            val = float(np.percentile(merged, percentile))
        return max(val, 1e-8) / 127.0

    # 2. Walk traced sequence: fold BN, detect CHW->HWC boundary, pair activations
    builder = EnnBuilder()
    exported_layers: List[ExportedLayerInfo] = []
    last_4d_chw: Optional[Tuple[int, int, int]] = None
    current_scale: Optional[float] = input_scale
    initial_input_scale: Optional[float] = input_scale

    i = 0
    n_steps = len(trace_order)
    while i < n_steps:
        name, mod = trace_order[i]
        st = stats[i]

        # Track most recent 4D (N, C, H, W) tensor shape for Conv/Pool -> Flatten -> Linear
        if len(st["out_shape"]) == 4:
            _, c4, h4, w4 = st["out_shape"]
            last_4d_chw = (int(c4), int(h4), int(w4))

        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            if isinstance(mod, nn.Conv2d):
                if mod.groups != 1:
                    raise ValueError(f"{name}: grouped/depthwise Conv2d (groups={mod.groups}) is not supported by .enn v1")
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

            # Check for immediately following BatchNorm to fold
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

            # Check for immediately following activation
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
                    # Shared Q16.16 scale so pre/post LUT stays compact & bit-exact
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
                    out_q16 = max(1, int(round((1.0 / 127.0) * 65536.0)))  # 516
                    s_out = in_q16 / 65536.0
                    lut_in_q16 = in_q16
                    lut_out_q16 = out_q16
                    next_scale = out_q16 / 65536.0
                    i += 1
                elif isinstance(act_mod, nn.LeakyReLU):
                    act_name = "leaky_relu"
                    slope = max(float(act_mod.negative_slope), 1e-4)
                    leaky_shift = max(0, min(7, int(round(-math.log2(slope)))))
                    s_out = calc_scale(stats[i + 1]["out_abs"])
                    next_scale = s_out
                    i += 1
                else:
                    s_out = pre_act_scale
                    next_scale = s_out
            else:
                s_out = pre_act_scale
                next_scale = s_out

            # Layout conversion
            permuted_chw: Optional[Tuple[int, int, int]] = None
            conv_stride = None
            conv_pad = None
            if isinstance(mod, nn.Conv2d):
                # OIHW -> OHWI
                w_ready = np.ascontiguousarray(w_np.transpose(0, 2, 3, 1))
                conv_stride = int(mod.stride[0])
                conv_pad = int(mod.padding[0])
                w_idx, b_idx = builder.add_w8a8_layer(
                    name, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max
                )
                dtype_str = "I8"
                dims = tuple(int(d) for d in w_ready.shape)
            else:
                w_ready = w_np
                if last_4d_chw is not None and (
                    last_4d_chw[0] * last_4d_chw[1] * last_4d_chw[2] == w_ready.shape[1]
                ):
                    w_ready = permute_linear_chw_to_hwc(w_ready, last_4d_chw)
                    permuted_chw = last_4d_chw
                last_4d_chw = None  # consumed by first Linear

                use_w4 = (
                    (name in w4_set)
                    or (w4_min_params is not None and w_ready.size >= w4_min_params)
                ) and (w_ready.shape[1] % 32 == 0)

                if use_w4:
                    w_idx, b_idx = builder.add_w4a8_linear(
                        name, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max
                    )
                    dtype_str = "I4"
                else:
                    w_idx, b_idx = builder.add_w8a8_layer(
                        name, w_ready, b_np, s_in, s_out, act_min=act_min, act_max=act_max
                    )
                    dtype_str = "I8"
                dims = (int(w_ready.shape[0]), int(w_ready.shape[1]), 1, 1)

            exported_layers.append(
                ExportedLayerInfo(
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
                    lut_in_scale_q16=lut_in_q16,
                    lut_out_scale_q16=lut_out_q16,
                    leaky_neg_shift=leaky_shift,
                    folded_bn=folded_bn,
                    permuted_chw_to_hwc=permuted_chw,
                    conv_stride=conv_stride,
                    conv_pad=conv_pad,
                )
            )
            current_scale = next_scale

        i += 1

    if not exported_layers:
        raise RuntimeError("No Conv2d or Linear layers found in traced model.")

    byte_size = builder.write(out_enn)
    final_in_scale = initial_input_scale or 1.0 / 127.0
    final_out_scale = current_scale or 1.0 / 127.0

    report = ExportReport(
        enn_path=out_enn,
        byte_size=byte_size,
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
        print(f"Exported {out_enn} ({byte_size:,} bytes, {len(exported_layers) * 2} tensors)")
        for lyr in exported_layers:
            tags = [lyr.dtype, f"act={lyr.activation}", f"clamp=[{lyr.act_min},{lyr.act_max}]"]
            if lyr.folded_bn:
                tags.append("BN-folded")
            if lyr.permuted_chw_to_hwc:
                tags.append(f"CHW->HWC{lyr.permuted_chw_to_hwc}")
            if lyr.lut_in_scale_q16 is not None:
                tags.append(f"lut_q16=({lyr.lut_in_scale_q16},{lyr.lut_out_scale_q16})")
            print(f"  [{lyr.weight_idx:2d}/{lyr.bias_idx:2d}] {lyr.name:16s} {lyr.kind:6s} {list(lyr.dims)}  " + "  ".join(tags))
        if out_header:
            print(f"Generated C header: {out_header}")

    return report


# ---------------------------------------------------------------------------
# Standalone .enn v1 Inspector (Zero PyTorch Dependency)
# ---------------------------------------------------------------------------
def inspect_enn(path: str) -> None:
    """Print header and tensor directory of an .enn v1 binary file."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 16:
        raise ValueError(f"{path}: file too small ({len(data)} bytes)")
    magic, version, tcount, _ = struct.unpack_from("<4sHH8s", data, 0)
    if magic != ENN_MAGIC or version != ENN_VERSION:
        raise ValueError(f"{path}: invalid magic/version ({magic!r}, v{version})")

    print(f"File: {path} ({len(data):,} bytes) | ENN v{version} | tensors={tcount}")
    print(f"{'Idx':>3s}  {'Dtype':5s} {'PC':2s} {'Dims':20s} {'Clamp':10s} {'Offset':>8s} {'Bytes':>8s} {'Mult':>11s} {'Sh':>3s} {'GS':>3s}")
    for idx in range(tcount):
        off, sz, qoff, d0, d1, d2, d3, dt, pc, amin, amax, mult, sh, zp, gs = struct.unpack_from(
            "<III4HBBbbibbH", data, 16 + idx * 32
        )
        dname = DTYPE_NAMES.get(dt, f"?{dt}")
        dims_s = f"[{d0},{d1},{d2},{d3}]"
        clamp_s = f"[{amin},{amax}]"
        print(f"{idx:3d}  {dname:5s} {pc:2d} {dims_s:20s} {clamp_s:10s} {off:8d} {sz:8d} {mult:11d} {sh:3d} {gs:3d}")


def _cli() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        print("CLI subcommands:")
        print("  python3 tools/export_pytorch.py inspect <model.enn>")
        return 0
    cmd = sys.argv[1]
    if cmd == "inspect":
        if len(sys.argv) != 3:
            print("Usage: python3 tools/export_pytorch.py inspect <model.enn>", file=sys.stderr)
            return 2
        inspect_enn(sys.argv[2])
        return 0
    print(f"Unknown subcommand: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
