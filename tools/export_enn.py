#!/usr/bin/env python3
"""
ExistNN (ENN2) PC Compiler & Exporter

Handles all heavy lifting on the PC host so the calculator runtime stays tiny:
  - Static Arena Memory Planner (interval-graph coloring, 4-byte aligned,
    persistent STATE slots never overwritten, non-inplace op aliasing guard,
    target device SRAM budget check)
  - Fixed-point multiplier/shift & W8A8 / W4A8 (block-interleaved Q4_0) packing
  - Bit-exact Q16.16 integer activation LUT generation (ReLU/Sigmoid/Tanh/SiLU/GELU)
  - Unified ENN2 format for BOTH static graphs (Model) and weight-only packs (Pack)

CLI examples:
  python3 tools/export_enn.py inspect examples/lenet_mnist/lenet5.enn
  python3 tools/export_enn.py demo-ar ar_step.enn
"""

import argparse
import math
import pathlib
import struct
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

# --- Constants matching include/exist_nn.h & include/exist_nn_graph.h ---
Q_DTYPE_I8  = 0
Q_DTYPE_I4  = 1
Q_DTYPE_I32 = 2

Q_TENSOR_NONE = 0xFFFF

Q_SLOT_INPUT  = 0
Q_SLOT_OUTPUT = 1
Q_SLOT_STATE  = 2
Q_SLOT_KV     = 3

Q_OP_NOP        = 0
Q_OP_CONV2D     = 1
Q_OP_MAXPOOL2X2 = 2
Q_OP_LINEAR     = 3
Q_OP_RELU       = 4
Q_OP_LEAKY_RELU = 5
Q_OP_LUT        = 6
Q_OP_ADD        = 7
Q_OP_MUL        = 8
Q_OP_RMSNORM    = 9
Q_OP_EMBED      = 10
Q_OP_ROPE       = 11
Q_OP_KV_WRITE   = 12
Q_OP_ATTN       = 13

NON_INPLACE_OPS = {Q_OP_CONV2D, Q_OP_MAXPOOL2X2, Q_OP_LINEAR, Q_OP_EMBED, Q_OP_ATTN}

EMNIST_FC1_SILU_SCALE_Q16 = 5680


def align4(n: int) -> int:
    return (n + 3) & ~3


def clamp_i8(v: int) -> int:
    return max(-128, min(127, int(v)))


# ============================================================================
# Bit-Exact Pure-Integer Q16.16 LUT Generators (matches src/exist_nn.c)
# ============================================================================

def _q_sigmoid_q16(x_q16: int) -> int:
    if x_q16 >= 655360:
        return 65536
    if x_q16 <= -655360:
        return 0
    if x_q16 < 0:
        return 65536 - _q_sigmoid_q16(-x_q16)
    ln2_q16 = 45426
    k = x_q16 // ln2_q16
    r = x_q16 - k * ln2_q16
    r2 = (r * r) >> 16
    r3 = (r2 * r) >> 16
    r4 = (r3 * r) >> 16
    r5 = (r4 * r) >> 16
    exp_neg_r = 65536 - r + (r2 >> 1) - (r3 // 6) + (r4 // 24) - (r5 // 120)
    if exp_neg_r < 0:
        exp_neg_r = 0
    exp_neg_x = ((exp_neg_r + (1 << (k - 1))) >> k) if k > 0 else exp_neg_r
    denom = 65536 + exp_neg_x
    return ((65536 * 65536) + (denom >> 1)) // denom


def _q_quantize_q16(y_q16: int, out_scale_q16: int, out_zp: int) -> int:
    if out_scale_q16 <= 0:
        return out_zp
    half = out_scale_q16 >> 1
    if y_q16 >= 0:
        q = (y_q16 + half) // out_scale_q16
    else:
        q = -((-y_q16 + half) // out_scale_q16)
    return clamp_i8(q + out_zp)


def build_lut(kind: str, in_scale_q16: int = 3096, in_zp: int = 0,
              out_scale_q16: int = 3096, out_zp: int = 0) -> bytes:
    """Generate a 256-byte int8 LUT bit-exact with exist_nn.c."""
    out = bytearray(256)
    for i in range(256):
        qv = i if i < 128 else i - 256
        if kind == "relu":
            v = out_zp if qv < out_zp else qv
        else:
            x_q16 = (qv - in_zp) * in_scale_q16
            if kind == "sigmoid":
                y_q16 = _q_sigmoid_q16(x_q16)
            elif kind == "tanh":
                y_q16 = 2 * _q_sigmoid_q16(2 * x_q16) - 65536
            elif kind == "silu":
                sig = _q_sigmoid_q16(x_q16)
                y_q16 = (x_q16 * sig + 32768) >> 16
            elif kind == "gelu":
                xs_q16 = (x_q16 * 111542) >> 16
                sig = _q_sigmoid_q16(xs_q16)
                y_q16 = (x_q16 * sig + 32768) >> 16
            else:
                raise ValueError(f"Unknown LUT kind: {kind}")
            v = _q_quantize_q16(y_q16, out_scale_q16, out_zp)
        out[i] = v & 0xFF
    return bytes(out)


# ============================================================================
# Fixed-Point Quantization Helpers
# ============================================================================

def quantize_multiplier(real_mult: float) -> Tuple[int, int]:
    """Convert real_mult > 0 into (mult_q31, right_shift) for q_requant."""
    if real_mult <= 0.0:
        return 0, 31
    mant, exp = math.frexp(real_mult)  # real_mult = mant * 2^exp, mant in [0.5, 1.0)
    q31 = int(round(mant * (1 << 31)))
    if q31 == (1 << 31):
        q31 >>= 1
        exp += 1
    shift = 31 - exp
    return q31, shift


def pack_i8_matrix(rows: Sequence[Sequence[int]]) -> bytes:
    """Pack 2D int8 rows with 4-byte row alignment required by q_linear_stream."""
    buf = bytearray()
    for row in rows:
        row_b = bytes((clamp_i8(v) & 0xFF) for v in row)
        pad = align4(len(row_b)) - len(row_b)
        buf += row_b + b"\x00" * pad
    return bytes(buf)


def pack_i32_bias(vals: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(vals)}i", *[int(v) for v in vals])


def pack_i4_matrix(rows_f32: Sequence[Sequence[float]], group_size: int = 32) -> Tuple[bytes, float]:
    """Pack float weight matrix into block-interleaved Q4_0 blocks (group_size=32).
    Returns (packed_bytes, max_row_scale)."""
    if group_size != 32:
        raise ValueError("Only group_size=32 is supported by ExistNN W4A8 kernel")
    max_abs = max((abs(v) for row in rows_f32 for v in row), default=1e-6)
    global_scale = max(max_abs / 7.0, 1e-8)
    out = bytearray()
    for row in rows_f32:
        if len(row) % 32 != 0:
            raise ValueError(f"W4A8 input dim {len(row)} must be a multiple of 32")
        for g0 in range(0, len(row), 32):
            grp = row[g0 : g0 + 32]
            g_max = max((abs(v) for v in grp), default=0.0)
            g_scale = g_max / 7.0 if g_max > 0 else 0.0
            rel_q15 = min(32767, int(round((g_scale / global_scale) * 32768.0))) if g_scale > 0 else 0
            qs = bytearray(16)
            for k in range(0, 32, 2):
                q0 = max(-8, min(7, int(round(grp[k] / g_scale)))) if g_scale > 0 else 0
                q1 = max(-8, min(7, int(round(grp[k + 1] / g_scale)))) if g_scale > 0 else 0
                qs[k >> 1] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
            out += struct.pack("<hbB", rel_q15, 0, 0) + qs
    return bytes(out), global_scale


# ============================================================================
# ENN2 Graph IR & Static Arena Memory Planner
# ============================================================================

@dataclass
class TensorEntry:
    data: bytes
    dims: Tuple[int, int, int, int]
    dtype: int = Q_DTYPE_I8
    per_channel: int = 0
    act_min: int = -128
    act_max: int = 127
    mult: int = 0
    shift: int = 31
    zp: int = 0
    group_size: int = 0
    qparam_data: bytes = b""


@dataclass
class ActNode:
    node_id: int
    name: str
    shape: Tuple[int, int]
    byte_size: int
    dtype: int = Q_DTYPE_I8
    is_input: bool = False
    is_output: bool = False
    is_state: bool = False
    is_kv: bool = False
    arena_offset: int = -1


@dataclass
class OpNode:
    op_type: int
    in_node: ActNode
    out_node: ActNode
    aux_node: Optional[ActNode] = None
    kv_node: Optional[ActNode] = None
    w_tensor: int = Q_TENSOR_NONE
    b_tensor: int = Q_TENSOR_NONE
    p0: int = 0
    p1: int = 0
    p2: int = 0
    flags: int = 0


class ENN2Graph:
    """PC-side static graph builder + interval-graph arena memory planner."""

    def __init__(self) -> None:
        self.tensors: List[TensorEntry] = []
        self.nodes: List[ActNode] = []
        self.ops: List[OpNode] = []
        self.min_arena_bytes: int = 0
        self.kv_cache_bytes: int = 0

    def _new_node(self, name: str, byte_size: int, shape: Tuple[int, int],
                  dtype: int = Q_DTYPE_I8, **flags) -> ActNode:
        n = ActNode(len(self.nodes), name, shape, byte_size, dtype, **flags)
        self.nodes.append(n)
        return n

    # --- Weight / Param Tensors ---
    def add_tensor(self, entry: TensorEntry) -> int:
        idx = len(self.tensors)
        self.tensors.append(entry)
        return idx

    def add_weight_i8(self, rows: Sequence[Sequence[int]], dims: Tuple[int, int, int, int],
                      mult: int, shift: int, zp: int = 0,
                      act_min: int = -128, act_max: int = 127) -> int:
        return self.add_tensor(TensorEntry(
            data=pack_i8_matrix(rows), dims=dims, dtype=Q_DTYPE_I8,
            act_min=act_min, act_max=act_max, mult=mult, shift=shift, zp=zp,
        ))

    def add_bias_i32(self, vals: Sequence[int]) -> int:
        return self.add_tensor(TensorEntry(
            data=pack_i32_bias(vals), dims=(len(vals), 1, 1, 1), dtype=Q_DTYPE_I32,
        ))

    def add_lut(self, lut_bytes: bytes) -> int:
        if len(lut_bytes) != 256:
            raise ValueError("LUT must be 256 bytes")
        return self.add_tensor(TensorEntry(
            data=lut_bytes, dims=(256, 1, 1, 1), dtype=Q_DTYPE_I8,
        ))

    def add_rope_table(self, max_seq: int, head_dim: int, theta: float = 10000.0) -> int:
        if head_dim <= 0 or (head_dim & 1) or head_dim > 128:
            raise ValueError(f"head_dim must be even and in [2, 128], got {head_dim}")
        half = head_dim // 2
        vals = []
        for pos in range(max_seq):
            for i in range(half):
                freq = 1.0 / (theta ** ((2.0 * i) / head_dim))
                ang = pos * freq
                c = max(-32767, min(32767, int(round(math.cos(ang) * 32768.0))))
                s = max(-32767, min(32767, int(round(math.sin(ang) * 32768.0))))
                vals.append(c)
                vals.append(s)
        raw = struct.pack(f"<{len(vals)}h", *vals)
        return self.add_tensor(TensorEntry(
            data=raw, dims=(max_seq, head_dim, 1, 1), dtype=Q_DTYPE_I8,
        ))

    # --- Graph Slots ---
    def add_input(self, name: str, shape: Tuple[int, int], byte_size: Optional[int] = None,
                  dtype: int = Q_DTYPE_I8) -> ActNode:
        sz = byte_size if byte_size is not None else (shape[0] * shape[1])
        return self._new_node(name, sz, shape, dtype=dtype, is_input=True)

    def add_state(self, name: str, shape: Tuple[int, int], byte_size: Optional[int] = None,
                  dtype: int = Q_DTYPE_I8) -> ActNode:
        sz = byte_size if byte_size is not None else (shape[0] * shape[1])
        return self._new_node(name, sz, shape, dtype=dtype, is_state=True)

    def add_kv_cache(self, name: str, max_seq: int, kv_dim: int) -> ActNode:
        sz = 2 * max_seq * kv_dim
        return self._new_node(name, sz, (max_seq, kv_dim), dtype=Q_DTYPE_I8, is_kv=True)

    def set_output(self, node: ActNode) -> ActNode:
        node.is_output = True
        return node

    # --- Graph Ops ---
    def conv2d(self, x: ActNode, w_idx: int, b_idx: int, in_h: int, in_w: int,
               stride: int = 1, pad: int = 0, name: str = "conv") -> ActNode:
        wt = self.tensors[w_idx]
        oc, kh, kw, _ic = wt.dims
        oh = (in_h + 2 * pad - kh) // stride + 1
        ow = (in_w + 2 * pad - kw) // stride + 1
        out = self._new_node(name, oh * ow * oc, (oh * ow, oc))
        self.ops.append(OpNode(Q_OP_CONV2D, x, out, w_tensor=w_idx, b_tensor=b_idx,
                               p0=in_h, p1=in_w, p2=((stride & 0xF) << 4) | (pad & 0xF)))
        return out

    def maxpool2x2(self, x: ActNode, in_h: int, in_w: int, ch: int, name: str = "pool") -> ActNode:
        oh, ow = in_h // 2, in_w // 2
        out = self._new_node(name, oh * ow * ch, (oh * ow, ch))
        self.ops.append(OpNode(Q_OP_MAXPOOL2X2, x, out, p0=in_h, p1=in_w, p2=ch))
        return out

    def linear(self, x: ActNode, w_idx: int, b_idx: int = Q_TENSOR_NONE, name: str = "linear") -> ActNode:
        oc = self.tensors[w_idx].dims[0]
        out = self._new_node(name, oc, (oc, 1))
        self.ops.append(OpNode(Q_OP_LINEAR, x, out, w_tensor=w_idx, b_tensor=b_idx))
        return out

    def relu(self, x: ActNode, zp: int = 0, inplace: bool = True) -> ActNode:
        out = x if inplace else self._new_node(x.name + "_relu", x.byte_size, x.shape)
        self.ops.append(OpNode(Q_OP_RELU, x, out, p0=x.byte_size, p1=zp & 0xFF))
        return out

    def leaky_relu(self, x: ActNode, neg_shift: int = 3, zp: int = 0, inplace: bool = True) -> ActNode:
        out = x if inplace else self._new_node(x.name + "_lrelu", x.byte_size, x.shape)
        self.ops.append(OpNode(Q_OP_LEAKY_RELU, x, out, p0=x.byte_size, p1=zp & 0xFF, p2=neg_shift & 0xFF))
        return out

    def lut(self, x: ActNode, lut_idx: int, inplace: bool = True) -> ActNode:
        out = x if inplace else self._new_node(x.name + "_lut", x.byte_size, x.shape)
        self.ops.append(OpNode(Q_OP_LUT, x, out, w_tensor=lut_idx, p0=x.byte_size))
        return out

    def add(self, a: ActNode, b: ActNode, rshift: int = 0, out: Optional[ActNode] = None,
            name: str = "add") -> ActNode:
        if out is None:
            out = self._new_node(name, a.byte_size, a.shape)
        self.ops.append(OpNode(Q_OP_ADD, a, out, aux_node=b, p0=a.byte_size, p1=rshift))
        return out

    def mul(self, a: ActNode, b: ActNode, rshift: int = 7, out: Optional[ActNode] = None,
            name: str = "mul") -> ActNode:
        if out is None:
            out = self._new_node(name, a.byte_size, a.shape)
        self.ops.append(OpNode(Q_OP_MUL, a, out, aux_node=b, p0=a.byte_size, p1=rshift))
        return out

    def rmsnorm(self, x: ActNode, gamma_idx: int = Q_TENSOR_NONE, out: Optional[ActNode] = None,
                name: str = "rmsnorm") -> ActNode:
        if out is None:
            out = self._new_node(name, x.byte_size, x.shape)
        self.ops.append(OpNode(Q_OP_RMSNORM, x, out, w_tensor=gamma_idx, p0=x.byte_size))
        return out

    def embed(self, tok: ActNode, w_idx: int, dim: int, u16_tok: bool = False, name: str = "embed") -> ActNode:
        out = self._new_node(name, dim, (dim, 1))
        self.ops.append(OpNode(Q_OP_EMBED, tok, out, w_tensor=w_idx, p0=dim, flags=1 if u16_tok else 0))
        return out

    def rope(self, x: ActNode, pos_node: ActNode, rope_tbl_idx: int,
             n_heads: int, head_dim: int, max_seq: int,
             split_half: bool = False, inplace: bool = True, name: str = "rope") -> ActNode:
        out = x if inplace else self._new_node(name, x.byte_size, x.shape)
        self.ops.append(OpNode(
            Q_OP_ROPE, x, out, aux_node=pos_node, w_tensor=rope_tbl_idx,
            p0=n_heads, p1=head_dim, p2=max_seq, flags=1 if split_half else 0,
        ))
        return out

    def kv_write(self, val: ActNode, kv_node: ActNode, pos_node: ActNode,
                 kv_dim: int, max_seq: int, is_v: bool = False) -> None:
        self.ops.append(OpNode(
            Q_OP_KV_WRITE, val, val, aux_node=pos_node, kv_node=kv_node,
            p0=kv_dim, p1=max_seq, flags=1 if is_v else 0,
        ))

    def attn(self, q: ActNode, kv_node: ActNode, pos_node: ActNode,
             n_heads: int, n_kv_heads: int, head_dim: int, max_seq: int,
             qk_mult_q15: int, name: str = "attn") -> ActNode:
        out = self._new_node(name, n_heads * head_dim, (n_heads * head_dim, 1))
        self.ops.append(OpNode(
            Q_OP_ATTN, q, out, aux_node=pos_node, kv_node=kv_node,
            b_tensor=max_seq, p0=n_heads, p1=((n_kv_heads & 0xFF) << 8) | (head_dim & 0xFF),
            p2=qk_mult_q15 & 0xFFFF,
        ))
        return out

    # --- Static Interval-Graph Arena Planner ---
    def plan_arena(self, budget_bytes: Optional[int] = None) -> int:
        if not self.ops:
            self.min_arena_bytes = 0
            self.kv_cache_bytes = 0
            return 0

        # 0. Place swap-backed Q_SLOT_KV offsets in separate KV buffer (outside 96KB SRAM arena)
        kv_cursor = 0
        for n in self.nodes:
            if n.is_kv:
                n.arena_offset = kv_cursor
                kv_cursor = align4(kv_cursor + n.byte_size)
        self.kv_cache_bytes = kv_cursor

        # 1. Pin persistent STATE slots permanently at the start of the arena
        cursor = 0
        for n in self.nodes:
            if n.is_state:
                n.arena_offset = cursor
                cursor = align4(cursor + n.byte_size)
        state_end = cursor

        # 2. Compute [birth, last_use] liveness intervals for non-state activations
        n_ops = len(self.ops)
        birth = {}
        last_use = {}
        for n in self.nodes:
            if n.is_state or n.is_kv:
                continue
            if n.is_input:
                birth[n.node_id] = -1
                last_use[n.node_id] = -1
        for i, op in enumerate(self.ops):
            for inp in (op.in_node, op.aux_node):
                if inp is not None and not inp.is_state and not inp.is_kv:
                    last_use[inp.node_id] = max(last_use.get(inp.node_id, i), i)
            out = op.out_node
            if not out.is_state and not out.is_kv:
                if out.node_id not in birth:
                    birth[out.node_id] = i
                last_use[out.node_id] = max(last_use.get(out.node_id, i), i)
                # For non-inplace ops, input must stay alive through op i so out cannot alias in
                if op.op_type in NON_INPLACE_OPS and not op.in_node.is_state:
                    last_use[op.in_node.node_id] = max(last_use.get(op.in_node.node_id, i), i)
        for n in self.nodes:
            if n.is_output and not n.is_state and not n.is_kv:
                last_use[n.node_id] = n_ops

        # 3. Sort live non-state nodes by size descending (first-fit interval coloring)
        live_nodes = [n for n in self.nodes if (not n.is_state) and (not n.is_kv) and (n.node_id in birth)]
        live_nodes.sort(key=lambda n: (-n.byte_size, birth[n.node_id]))

        placed: List[Tuple[int, int, int, int]] = []  # (start_off, end_off, b_op, e_op)
        peak = state_end

        for n in live_nodes:
            b_op = birth[n.node_id]
            e_op = last_use[n.node_id]
            sz = align4(n.byte_size)

            # Collect occupied ranges that overlap [b_op, e_op] (inclusive endpoints prevent aliasing)
            blocked = []
            for ps, pe, pb, pe_op in placed:
                if not (e_op < pb or b_op > pe_op):
                    blocked.append((ps, pe))
            blocked.sort()

            cand = state_end
            for bs, be in blocked:
                if cand + sz <= bs:
                    break
                if cand < be:
                    cand = align4(be)
            n.arena_offset = cand
            placed.append((cand, cand + sz, b_op, e_op))
            if cand + sz > peak:
                peak = cand + sz

        self.min_arena_bytes = align4(peak)
        if budget_bytes is not None and self.min_arena_bytes > budget_bytes:
            raise ValueError(
                f"Planned arena {self.min_arena_bytes} B exceeds target budget {budget_bytes} B"
            )
        return self.min_arena_bytes

    # --- Binary Serialization (ENN2) ---
    def export(self, dst_path: pathlib.Path, budget_bytes: Optional[int] = None, verbose: bool = True) -> int:
        self.plan_arena(budget_bytes=budget_bytes)

        # Collect slots in deterministic order: inputs, states, outputs, kv_caches
        slots: List[Tuple[int, ActNode]] = []
        kv_slot_idx = {}
        for n in self.nodes:
            if n.is_input:
                slots.append((Q_SLOT_INPUT, n))
        for n in self.nodes:
            if n.is_state:
                slots.append((Q_SLOT_STATE, n))
        for n in self.nodes:
            if n.is_output:
                slots.append((Q_SLOT_OUTPUT, n))
        for n in self.nodes:
            if n.is_kv:
                kv_slot_idx[n.node_id] = len(slots)
                slots.append((Q_SLOT_KV, n))

        tcount = len(self.tensors)
        scount = len(slots)
        ocount = len(self.ops)

        payload_base = 16 + tcount * 32 + scount * 16 + ocount * 24
        payload = bytearray()
        tensor_dir = bytearray()

        for t in self.tensors:
            # Align data to 4 bytes
            while (payload_base + len(payload)) & 3:
                payload.append(0)
            data_off = payload_base + len(payload)
            payload += t.data

            qparam_off = 0
            if t.per_channel and t.qparam_data:
                while (payload_base + len(payload)) & 3:
                    payload.append(0)
                qparam_off = payload_base + len(payload)
                payload += t.qparam_data

            tensor_dir += struct.pack(
                "<IIIHHHHBBbbibbH",
                data_off,
                len(t.data),
                qparam_off,
                t.dims[0], t.dims[1], t.dims[2], t.dims[3],
                t.dtype,
                t.per_channel,
                t.act_min,
                t.act_max,
                t.mult,
                t.shift,
                t.zp,
                t.group_size,
            )

        slot_bytes = bytearray()
        for kind, n in slots:
            slot_bytes += struct.pack(
                "<BBBBHHII",
                kind, n.dtype, 0, 0,
                n.shape[0] & 0xFFFF, n.shape[1] & 0xFFFF,
                n.arena_offset, n.byte_size,
            )

        op_bytes = bytearray()
        for op in self.ops:
            aux_off = op.aux_node.arena_offset if op.aux_node is not None else 0
            w_idx = kv_slot_idx[op.kv_node.node_id] if op.kv_node is not None else op.w_tensor
            op_bytes += struct.pack(
                "<BBHHHIIIHH",
                op.op_type, op.flags, w_idx, op.b_tensor, op.p0,
                op.in_node.arena_offset, op.out_node.arena_offset, aux_off,
                op.p1, op.p2,
            )

        header = struct.pack("<4sHHHHI", b"ENN2", 2, tcount, ocount, scount, self.min_arena_bytes)
        blob = header + bytes(tensor_dir) + bytes(slot_bytes) + bytes(op_bytes) + bytes(payload)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(blob)

        if verbose:
            print(f"[ENN2] Exported {dst_path}: {len(blob)} B | tensors={tcount} ops={ocount} "
                  f"slots={scount} min_arena={self.min_arena_bytes} B")
        return len(blob)


# ============================================================================
# Loader for Existing ENN2 Tensor Directories
# ============================================================================

def load_existing_tensors(src_path: pathlib.Path) -> List[TensorEntry]:
    raw = src_path.read_bytes()
    if len(raw) < 16:
        raise ValueError(f"{src_path}: too small")
    magic, ver, tcount = struct.unpack_from("<4sHH", raw, 0)
    if magic != b"ENN2" or ver != 2:
        raise ValueError(f"{src_path}: expected ENN2 v2, got {magic!r} v{ver}")
    entries: List[TensorEntry] = []
    for i in range(tcount):
        off = 16 + i * 32
        (data_off, byte_size, qparam_off,
         d0, d1, d2, d3, dtype, per_ch, act_min, act_max,
         mult, shift, zp, gs) = struct.unpack_from("<IIIHHHHBBbbibbH", raw, off)
        data = raw[data_off : data_off + byte_size]
        qdata = b""
        if per_ch and qparam_off != 0:
            qdata = raw[qparam_off : qparam_off + d0 * 8]
        entries.append(TensorEntry(
            data=data, dims=(d0, d1, d2, d3), dtype=dtype,
            per_channel=per_ch, act_min=act_min, act_max=act_max,
            mult=mult, shift=shift, zp=zp, group_size=gs, qparam_data=qdata,
        ))
    return entries


# ============================================================================
# Standalone ENN2 Binary Inspector
# ============================================================================

DTYPE_NAMES = {Q_DTYPE_I8: "I8", Q_DTYPE_I4: "I4", Q_DTYPE_I32: "I32"}
SLOT_NAMES = {Q_SLOT_INPUT: "INPUT", Q_SLOT_OUTPUT: "OUTPUT", Q_SLOT_STATE: "STATE", Q_SLOT_KV: "KV"}
OP_NAMES = {
    Q_OP_NOP: "NOP", Q_OP_CONV2D: "CONV2D", Q_OP_MAXPOOL2X2: "MAXPOOL2X2",
    Q_OP_LINEAR: "LINEAR", Q_OP_RELU: "RELU", Q_OP_LEAKY_RELU: "LEAKY_RELU",
    Q_OP_LUT: "LUT", Q_OP_ADD: "ADD", Q_OP_MUL: "MUL",
    Q_OP_RMSNORM: "RMSNORM", Q_OP_EMBED: "EMBED",
    Q_OP_ROPE: "ROPE", Q_OP_KV_WRITE: "KV_WRITE", Q_OP_ATTN: "ATTN",
}


def inspect_enn(path: pathlib.Path) -> None:
    raw = pathlib.Path(path).read_bytes()
    if len(raw) < 16:
        raise ValueError(f"{path}: file too small ({len(raw)} bytes)")
    magic, ver, tcount, ocount, scount, min_arena = struct.unpack_from("<4sHHHHI", raw, 0)
    if magic != b"ENN2" or ver != 2:
        raise ValueError(f"{path}: expected ENN2 v2, got {magic!r} v{ver}")
    kind = "STATIC_GRAPH" if ocount > 0 else "WEIGHT_PACK"
    print(f"File: {path} ({len(raw):,} B) | ENN2 ({kind}) | tensors={tcount} ops={ocount} slots={scount} min_arena={min_arena} B")
    print(f"  {'T#':>3s} {'Dtype':5s} {'PC':2s} {'Dims':18s} {'Clamp':10s} {'Off':>7s} {'Bytes':>7s} {'Mult':>11s} {'Sh':>3s} {'GS':>3s}")
    for i in range(tcount):
        off, sz, _qoff, d0, d1, d2, d3, dt, pc, amin, amax, mult, sh, _zp, gs = struct.unpack_from(
            "<III4HBBbbibbH", raw, 16 + i * 32
        )
        print(f"  {i:3d} {DTYPE_NAMES.get(dt, f'?{dt}'):5s} {pc:2d} {str([d0,d1,d2,d3]):18s} "
              f"{str([amin,amax]):10s} {off:7d} {sz:7d} {mult:11d} {sh:3d} {gs:3d}")
    if scount > 0:
        print("  Slots:")
        sbase = 16 + tcount * 32
        for i in range(scount):
            sk, dt, _f, _r, d0, d1, aoff, bsz = struct.unpack_from("<BBBBHHII", raw, sbase + i * 16)
            print(f"    [{i}] {SLOT_NAMES.get(sk, f'?{sk}'):6s} {DTYPE_NAMES.get(dt, '?'):3s} shape=({d0},{d1}) arena_off={aoff} bytes={bsz}")
    if ocount > 0:
        print("  Ops:")
        obase = 16 + tcount * 32 + scount * 16
        for i in range(ocount):
            ot, fl, wt, bt, p0, ioff, ooff, aoff, p1, p2 = struct.unpack_from("<BBHHHIIIHH", raw, obase + i * 24)
            w_s = "-" if wt == Q_TENSOR_NONE else str(wt)
            b_s = "-" if bt == Q_TENSOR_NONE else str(bt)
            print(f"    [{i:2d}] {OP_NAMES.get(ot, f'?{ot}'):10s} in={ioff:5d} out={ooff:5d} aux={aoff:5d} w={w_s:>2s} b={b_s:>2s} p=({p0},{p1},{p2}) fl={fl}")


# ============================================================================
# Built-in Demo Exporter
# ============================================================================

def cmd_demo_ar(dst: pathlib.Path) -> None:
    """Build a deterministic stateful autoregressive step model:
      tok_in (1B) -> Embed[16, 16] -> Linear(16->16) -> Add(state0 -> state0)
                  -> RMSNorm(state0 -> h) -> LM Head Linear(16->16) -> logits (16B)
    Demonstrates Q_OP_EMBED, Q_OP_ADD, Q_OP_RMSNORM, persistent state(0), reset_states().
    """
    vocab, dim = 16, 16
    g = ENN2Graph()

    # T0: Embedding table [16, 16] (deterministic one-hot-like + pattern)
    emb_rows = []
    for tok in range(vocab):
        row = [0] * dim
        row[tok % dim] = 64
        row[(tok + 1) % dim] = 32
        row[(tok + 3) % dim] = -16
        emb_rows.append(row)
    t_emb = g.add_tensor(TensorEntry(data=pack_i8_matrix(emb_rows), dims=(vocab, dim, 1, 1)))

    # T1: Recurrent input projection [16, 16] (shifted identity so state evolves cleanly)
    w_in = [[64 if j == ((i + 1) % dim) else 0 for j in range(dim)] for i in range(dim)]
    mult_id, shift_id = quantize_multiplier(1.0 / 64.0)
    t_win = g.add_weight_i8(w_in, (dim, dim, 1, 1), mult_id, shift_id)
    t_bin = g.add_bias_i32([0] * dim)

    # T3: LM head [16, 16] (shifted identity to predict next token cleanly)
    w_lm = [[64 if j == ((i - 1) % dim) else 0 for j in range(dim)] for i in range(dim)]
    t_wlm = g.add_weight_i8(w_lm, (vocab, dim, 1, 1), mult_id, shift_id)
    t_blm = g.add_bias_i32([0] * vocab)

    tok_in = g.add_input("tok_in", (1, 1), 1)
    h_state = g.add_state("h_state", (dim, 1), dim)

    e = g.embed(tok_in, t_emb, dim, name="emb")
    u = g.linear(e, t_win, t_bin, name="proj")
    # Update persistent state in-place: h_state = (h_state + u) >> 1
    g.add(h_state, u, rshift=1, out=h_state, name="state_upd")
    hn = g.rmsnorm(h_state, name="norm")
    logits = g.linear(hn, t_wlm, t_blm, name="lm_head")
    g.set_output(logits)

    g.export(dst, budget_bytes=1024)


def main() -> int:
    ap = argparse.ArgumentParser(description="ExistNN (ENN2) PC Compiler & Exporter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect")
    p_insp.add_argument("src", type=pathlib.Path)

    p_ar = sub.add_parser("demo-ar")
    p_ar.add_argument("dst", type=pathlib.Path)

    args = ap.parse_args()
    if args.cmd == "inspect":
        inspect_enn(args.src)
    elif args.cmd == "demo-ar":
        cmd_demo_ar(args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
