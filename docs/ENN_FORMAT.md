# `.enn` (`ENN2`) Binary Format Specification

The `.enn` (`ENN2`) binary format is a flat, little-endian, pointer-free container designed for sequential tile streaming from non-XIP NAND Flash and zero-copy RAM execution on ARM926EJ-S.

One unified format covers both:
- **Static Computation Graphs (`enn.Model`)**: `op_count > 0`, `slot_count > 0`, with PC-planned SRAM arena offsets (`min_arena_bytes`).
- **Weight-Only Packs (`enn.Pack`)**: `op_count == 0`, `slot_count == 0`, `min_arena_bytes == 0` (zero extra bytes).

All section offsets and per-row payloads are **4-byte aligned**.

## 1. File Layout

```text
+-----------------------------------+  offset 0
| q_file_header_t (16 bytes)        |
+-----------------------------------+  offset 16
| q_tensor_t[tensor_count] (32 B ea)|
+-----------------------------------+
| q_slot_t[slot_count]     (16 B ea)|  (omitted when slot_count == 0)
+-----------------------------------+
| q_op_t[op_count]         (24 B ea)|  (omitted when op_count == 0)
+-----------------------------------+  4-byte aligned
| Tensor payloads:                  |
|   W8A8 / W4A8 weights,            |
|   per-channel q_quant_t[] arrays, |
|   INT32 bias vectors,             |
|   256-byte activation LUTs        |
+-----------------------------------+
```

## 2. Binary Structs

### `q_file_header_t` (16 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `uint8_t[4]` | `magic` | ASCII `'E'`, `'N'`, `'N'`, `'2'` |
| `4` | `uint16_t` | `version` | Format version (`2`) |
| `6` | `uint16_t` | `tensor_count` | Number of `q_tensor_t` entries |
| `8` | `uint16_t` | `op_count` | Number of `q_op_t` entries (`0` for weight-only packs) |
| `10` | `uint16_t` | `slot_count` | Number of `q_slot_t` entries (`0` for weight-only packs) |
| `12` | `uint32_t` | `min_arena_bytes` | Minimum SRAM arena size planned on PC (`0` for weight packs) |

### `q_quant_t` (8 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `int32_t` | `mult` | Fixed-point multiplier (typically in `[2^29, 2^30)`) |
| `4` | `int8_t` | `shift` | Right shift applied to 64-bit product |
| `5` | `int8_t` | `zp` | Output zero-point (`0` for symmetric quantization) |
| `6` | `uint16_t` | `group_size` | `0` for `Q_DTYPE_I8`; `32` for `Q_DTYPE_I4` |

### `q_tensor_t` (32 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `uint32_t` | `offset` | Byte offset to tensor payload (4-byte aligned) |
| `4` | `uint32_t` | `byte_size` | Payload size in bytes |
| `8` | `uint32_t` | `qparam_offset` | Byte offset to `q_quant_t[Out]` array if `per_channel == 1`, else `0` |
| `12` | `uint16_t[4]` | `dims` | Conv2D: `[Out, KH, KW, In]` (OHWI); Linear: `[Out, In, 1, 1]`; Bias: `[Out, 1, 1, 1]`; LUT: `[256, 1, 1, 1]` |
| `20` | `uint8_t` | `dtype` | `0 = Q_DTYPE_I8`, `1 = Q_DTYPE_I4`, `2 = Q_DTYPE_I32` |
| `21` | `uint8_t` | `per_channel` | `0 = per-tensor` (use `quant`), `1 = per-channel` (use `qparam_offset`) |
| `22` | `int8_t` | `act_min` | Fused activation lower clamp (`-128` for linear/unclamped, `zp` for fused ReLU) |
| `23` | `int8_t` | `act_max` | Fused activation upper clamp (`127` for linear/ReLU, quantized `6` for ReLU6) |
| `24` | `q_quant_t` | `quant` | Default / per-tensor quantization parameters |

### `q_slot_t` (16 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `uint8_t` | `kind` | `0 = INPUT`, `1 = OUTPUT`, `2 = STATE` (persistent across `run()`) |
| `1` | `uint8_t` | `dtype` | Tensor dtype (`Q_DTYPE_I8`, etc.) |
| `2` | `uint8_t[2]` | `flags / reserved` | Reserved (`0`) |
| `4` | `uint16_t[2]` | `dims` | 2D logical shape `(d0, d1)` |
| `8` | `uint32_t` | `arena_offset` | Byte offset inside the SRAM arena |
| `12` | `uint32_t` | `byte_size` | Slot size in bytes |

### `q_op_t` (24 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `uint8_t` | `op_type` | `1=CONV2D`, `2=MAXPOOL2X2`, `3=LINEAR`, `4=RELU`, `5=LEAKY_RELU`, `6=LUT`, `7=ADD`, `8=MUL`, `9=RMSNORM`, `10=EMBED` |
| `1` | `uint8_t` | `flags` | Op-specific flags (e.g. `1 = u16 token` for `EMBED`) |
| `2` | `uint16_t` | `w_tensor` | Weight / LUT / gamma tensor index (`0xFFFF` if unused) |
| `4` | `uint16_t` | `b_tensor` | Bias tensor index (`0xFFFF` if unused) |
| `6` | `uint16_t` | `p0` | Op parameter 0 (e.g. `in_h`, element length, or embed dim) |
| `8` | `uint32_t` | `in_off` | Input activation byte offset in arena |
| `12` | `uint32_t` | `out_off` | Output activation byte offset in arena |
| `16` | `uint32_t` | `aux_off` | Secondary input byte offset in arena (`ADD`/`MUL`) |
| `20` | `uint16_t` | `p1` | Op parameter 1 (e.g. `in_w`, `zp`, or `rshift`) |
| `22` | `uint16_t` | `p2` | Op parameter 2 (e.g. `(stride << 4) | pad`, `ch`, or `neg_shift`) |

## 3. Payload Layouts

### `Q_DTYPE_I8` (W8A8)
- Each output row has length `row_len = KH * KW * In` (Conv2D) or `In` (Linear).
- Every row is zero-padded to a 4-byte boundary: `row_bytes = (row_len + 3) & ~3`.
- Total payload size: `Out * row_bytes`.

### `Q_DTYPE_I4` (W4A8 Block-Interleaved)
- Supported for Linear layers where `In % 32 == 0`.
- Each row consists of `In / 32` contiguous `q_block_i4_t` blocks (**20 bytes each**, 4-byte aligned):

```c
typedef struct {
    int16_t scale_q15;  /* Block scale relative to layer max scale, in Q15 [1..32767] */
    int8_t  zp;         /* Zero-point (0 for symmetric) */
    uint8_t reserved;
    uint8_t qs[16];     /* 32 signed 4-bit weights (two's complement, -8..+7) */
} q_block_i4_t;
```

- Nibble packing: `qs[k]` stores weight `2k` in bits `[3:0]` and weight `2k+1` in bits `[7:4]`.
- Accumulation formula per output neuron:
  ```c
  acc = bias[c] + sum_over_blocks( (q_dot_i4_i8(blk.qs, x_blk, 32) * blk.scale_q15 + 16384) >> 15 );
  out[c] = q_requant(acc, w->quant.mult, w->quant.shift, w->quant.zp);
  ```

### `Q_DTYPE_I32` (Bias)
- Contiguous `int32_t[Out]` array (already 4-byte aligned), scaled by `scale_in * scale_w[c]`.

## 4. Requantization & Fused Activation Arithmetic

Given an INT32 accumulator `acc`, `q_requant_clamp` computes:

```c
int64_t prod = (int64_t)acc * (int64_t)mult;
int64_t res  = (shift > 0) ? ((prod + (1LL << (shift - 1))) >> shift) : (prod << (-shift));
res += zp;
return clamp(res, act_min, act_max);
```

`act_min` and `act_max` are applied directly without special-case fallbacks: exporters write `(-128, 127)` for unclamped/linear layers (or layers followed by a nonlinear LUT) and `(zp, 127)` for fused ReLU with zero extra memory pass.

This matches the `SMULL`-based 64-bit arithmetic on ARM926EJ-S and produces identical outputs on x86_64, ARM64, and ARMv5TEJ.
