# `.enn` v1 Binary Format Specification

The `.enn` (ExistNN) binary format is a flat, little-endian, pointer-free model container designed for sequential tile streaming from non-XIP NAND Flash and zero-copy `mmap` execution on ARM926EJ-S.

All section offsets and per-row payloads are **4-byte aligned**.

---

## 1. File Layout

```text
+-----------------------------------+  offset 0
| q_file_header_t (16 bytes)        |
+-----------------------------------+  offset 16
| q_tensor_t[0]   (32 bytes)        |
| q_tensor_t[1]   (32 bytes)        |
| ...                               |
| q_tensor_t[N-1] (32 bytes)        |
+-----------------------------------+  4-byte aligned
| Tensor weight payloads,           |
| per-channel q_quant_t[] arrays,   |
| and INT32 bias payloads           |
+-----------------------------------+
```

---

## 2. Binary Structs

### `q_file_header_t` (16 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `uint8_t[4]` | `magic` | ASCII `'E'`, `'N'`, `'N'`, `'1'` |
| `4` | `uint16_t` | `version` | Format version (`1`) |
| `6` | `uint16_t` | `tensor_count` | Number of `q_tensor_t` entries following the header |
| `8` | `uint8_t[8]` | `reserved` | Zero-filled |

### `q_quant_t` (8 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `int32_t` | `mult` | Fixed-point multiplier (typically in `[2^29, 2^30)`) |
| `4` | `int8_t` | `shift` | Right shift applied to 64-bit product (typically `20..40`) |
| `5` | `int8_t` | `zp` | Output zero-point (`0` for symmetric quantization) |
| `6` | `uint16_t` | `group_size` | `0` for `Q_DTYPE_I8`; `32` for `Q_DTYPE_I4` |

### `q_tensor_t` (32 bytes)
| Offset | Type | Field | Description |
| :---: | :--- | :--- | :--- |
| `0` | `uint32_t` | `offset` | Byte offset to tensor payload (4-byte aligned) |
| `4` | `uint32_t` | `byte_size` | Payload size in bytes |
| `8` | `uint32_t` | `qparam_offset` | Byte offset to `q_quant_t[Out]` array if `per_channel == 1`, else `0` |
| `12` | `uint16_t[4]` | `dims` | Conv2D: `[Out, KH, KW, In]` (OHWI); Linear: `[Out, In, 1, 1]`; Bias: `[Out, 1, 1, 1]` |
| `20` | `uint8_t` | `dtype` | `0 = Q_DTYPE_I8`, `1 = Q_DTYPE_I4`, `2 = Q_DTYPE_I32` |
| `21` | `uint8_t` | `per_channel` | `0 = per-tensor` (use `quant`), `1 = per-channel` (use `qparam_offset`) |
| `22` | `int8_t` | `act_min` | Fused activation lower clamp (`-128` for linear/unclamped, `zp` for fused ReLU) |
| `23` | `int8_t` | `act_max` | Fused activation upper clamp (`127` for linear/ReLU, quantized `6` for ReLU6) |
| `24` | `q_quant_t` | `quant` | Default / per-tensor quantization parameters |

---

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

---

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
