# ExistNN API Reference

ExistNN exposes two headers in `include/`:
1. **`exist_nn.h`** — Core platform-agnostic inference engine (required).
2. **`exist_nn_existos.h`** — Optional ExistOS system bindings, Flash-streaming adapter, DVFS tuning, and bare-metal CRT.

---

## 1. Core Engine (`include/exist_nn.h`)

### Return Codes
| Constant | Value | Meaning |
| :--- | :---: | :--- |
| `Q_OK` | `0` | Operation succeeded |
| `Q_ERR_MAGIC` | `-1` | Invalid `.enn` magic bytes or unsupported version |
| `Q_ERR_IO` | `-2` | Streaming `read_weights` callback returned non-zero |
| `Q_ERR_BUF` | `-3` | Tile buffer or caller array is too small for one row/block |
| `Q_ERR_ARG` | `-4` | Invalid argument (NULL pointer, bad dtype, or unsupported dimensions) |

### Data Types & Context

```c
typedef enum {
    Q_DTYPE_I8  = 0,  /* W8A8: per-tensor or per-channel signed 8-bit weights */
    Q_DTYPE_I4  = 1,  /* W4A8: block-interleaved grouped 4-bit weights (group_size=32) */
    Q_DTYPE_I32 = 2   /* Signed 32-bit bias vector */
} q_dtype_t;

typedef int (*q_read_fn)(void *file_handle, uint32_t offset, void *dst, uint32_t size);

typedef struct {
    void          *file_handle;
    q_read_fn      read_weights;
    uint8_t       *tile_buf;
    uint32_t       tile_buf_size;
    const uint8_t *direct_base;  /* Non-NULL enables zero-copy direct pointer access */
} q_ctx_t;
```

#### Context Initialization Helpers
- **`void q_ctx_init_stream(q_ctx_t *ctx, void *file_handle, q_read_fn read_fn, uint8_t *tile_buf, uint32_t tile_size)`**
  Initializes `ctx` for tile-buffered streaming (sets `direct_base = NULL`). `tile_buf` should be 4-byte aligned and at least large enough to hold one weight row (8–12 KB recommended for CNNs).
- **`void q_ctx_init_ram(q_ctx_t *ctx, const uint8_t *model_base)`**
  Initializes `ctx` for zero-copy execution from a RAM-resident or `mmap`'d `.enn` image. No `read_weights` calls or tile copies occur.

---

### L4: `.enn` Model Parser

- **`int q_enn_read_header(q_ctx_t *ctx, q_file_header_t *hdr)`**
  Reads and validates the 16-byte `.enn` v1 header (`magic == "ENN1"`, `version == 1`).
- **`int q_enn_read_tensors(q_ctx_t *ctx, q_tensor_t *tensors, uint16_t max_tensors, uint16_t *out_count)`**
  Validates the header and reads up to `max_tensors` tensor descriptors into `tensors[]`, writing the actual tensor count to `*out_count`.

---

### L1: Core Kernels

- **`int32_t q_dot_i8(const int8_t *w, const int8_t *x, int len)`**
  Signed 8-bit dot product returning a 32-bit accumulator. Uses ARMv5TE `SMLABB` assembly automatically on ARM926EJ-S unless `EXIST_NN_NO_ASM` is defined.
- **`int32_t q_dot_i8_ref(const int8_t *w, const int8_t *x, int len)`**
  Pure-C reference implementation of `q_dot_i8` (for parity testing).
- **`void q_dot4_i8(const int8_t *w0, const int8_t *w1, const int8_t *w2, const int8_t *w3, const int8_t *x, int len, int32_t out[4])`**
  4-row register-tiled W8A8 dot product: loads each `x[i]` once and multiplies against 4 weight rows simultaneously, hiding ARM926EJ-S `LDRSB` 2-cycle load-use stalls (~2.56× faster than 4 calls to `q_dot_i8`).
- **`int32_t q_dot_i4_i8(const uint8_t *w_packed, const int8_t *x, int len)`**
  W4A8 dot product where each byte in `w_packed` packs two signed 4-bit weights (low nibble = even index, high nibble = odd index). Uses a 1 KB static LUT + ARMv5TE `SMLABB`/`SMLATB`.
- **`int32_t q_dot_i4_i8_ref(const uint8_t *w_packed, const int8_t *x, int len)`**
  Pure-C reference implementation of `q_dot_i4_i8`.
- **`int8_t q_requant(int32_t acc, int32_t mult, int8_t shift, int8_t zp)`**
  Computes `clamp(round((int64_t)acc * mult / 2^shift) + zp, -128, 127)` using exact 64-bit integer arithmetic.
- **`int8_t q_requant_clamp(int32_t acc, int32_t mult, int8_t shift, int8_t zp, int8_t act_min, int8_t act_max)`**
  Same exact 64-bit requantization as `q_requant`, clamped directly to `[act_min, act_max]` (used for zero-overhead fused ReLU/ReLU6).

---

### L2: Activations, LUT & Post-Processing

- **`void q_tensor_set_clamp(q_tensor_t *w, int8_t act_min, int8_t act_max)`**
  Sets the fused output clamp `[act_min, act_max]` on weight tensor descriptor `w` (e.g., ReLU6 or custom quantized clip) applied inside `q_conv2d_stream` and `q_linear_stream`.
- **`void q_tensor_set_relu(q_tensor_t *w, int8_t zp)`**
  Shorthand for `q_tensor_set_clamp(w, zp, 127)` — fuses ReLU directly into the layer's requantization step with zero extra memory pass.
- **`void q_relu_i8(int8_t *data, int len, int8_t zp)`**
  Fast in-place branchless standalone ReLU. Uses a 4-byte SWAR bitmask fast path when `zp == 0` (4 elements per word load/store, zero branches, zero LUT) and predicated compare for general `zp`.
- **`void q_leaky_relu_i8(int8_t *data, int len, int8_t zp, uint8_t neg_shift)`**
  Fast in-place shift-based LeakyReLU (`v < zp ? zp + ((v - zp) >> neg_shift) : v`, e.g., `neg_shift = 3` for slope `0.125`). Zero LUT, zero float.
- **`void q_lut_init_relu(int8_t lut[256], int8_t zp)`**
  Initializes a 256-byte lookup table mapping every `int8_t` value `< zp` to `zp` (reference LUT example).
- **`void q_lut_init_sigmoid / q_lut_init_tanh / q_lut_init_silu / q_lut_init_gelu(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp, int32_t out_scale_q16, int8_t out_zp)`**
  Pure-integer (zero-float, zero-`libm`) Q16.16 LUT initializers for `Sigmoid`, `Tanh`, `SiLU/Swish`, and `GELU` (`x * sigmoid(1.702 * x)`), accurate to `<= 1 LSB` across all 256 INT8 values.
- **`void q_lut_apply(int8_t *data, int len, const int8_t lut[256])`**
  Applies an arbitrary 256-byte elementwise LUT in-place (4× unrolled to hide ARM926EJ-S `LDRSB` latency).
- **`int q_argmax_i8(const int8_t *v, int len)`**
  Returns the index of the maximum `int8_t` element in `v[0..len-1]`.

---

### L3: Streaming Layers

All activations use **NHWC** layout (`[H, W, C]`); Conv2D weights use **OHWI** layout (`[Out, KH, KW, In]`).

- **`int q_linear_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b, const int8_t *in, int8_t *out)`**
  Fully-connected layer (`w->dims = [Out, In, 1, 1]`). Supports both `Q_DTYPE_I8` (using `q_dot4_i8` in 4-row tiles + tail) and `Q_DTYPE_I4` (block-interleaved `q_block_i4_t`, `group_size = 32`). `b` may be `NULL` for bias-free layers. Automatically fuses `[w->act_min, w->act_max]` clamping directly into requantization.
- **`int q_conv2d_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b, const int8_t *in, int in_h, int in_w, int8_t *out, int stride, int pad)`**
  2D convolution (`w->dims = [Out, KH, KW, In]`, `Q_DTYPE_I8`). Builds single-pixel `im2col` patches on the stack (with a branchless fast path for interior pixels) and computes 4 output channels at a time via `q_dot4_i8`. Maximum single-pixel patch size is `512` bytes (`KH * KW * In <= 512`). Automatically fuses `[w->act_min, w->act_max]` clamping directly into requantization.
- **`void q_maxpool2x2_nhwc(const int8_t *in, int in_h, int in_w, int ch, int8_t *out)`**
  2×2 stride-2 max pooling in NHWC layout (`out_h = in_h / 2`, `out_w = in_w / 2`).

---

## 2. Optional ExistOS Platform Header (`include/exist_nn_existos.h`)

Include this header only in ExistOS `.exp` targets.

### Constants & Tuning
- **`EXISTOS_FOBJ_SIZE` (`2560`)**: Safe static byte size for ExistOS2 LittleFS file objects (real hardware `ll_fs_get_fobj_sz()` reports `2,144 B`).
- **`void existos_perf_max(void)`**: Locks ExistOS2 DVFS to `Perf=0` (~134 MHz, highest frequency on HP 39gII) and waits 20 ms for clock stabilization.

### ExistNN Flash Adapter
- **`int q_existos_read_flash(void *fh, uint32_t offset, void *dst, uint32_t size)`**: `q_read_fn` callback backed by `ll_fs_seek` + `ll_fs_read`.
- **`void q_ctx_init_existos_flash(q_ctx_t *ctx, void *fobj, uint8_t *tile_buf, uint32_t tile_size)`**: Shorthand for `q_ctx_init_stream(ctx, fobj, q_existos_read_flash, tile_buf, tile_size)`.

### LLAPI & LittleFS SWI Bindings
Thin inline ARM `swi` wrappers for ExistOS2:
- System: `llapi_delay_ms`, `llapi_putc`, `llapi_get_ram_size`, `llapi_get_tick_ms`, `llapi_get_tick_us`, `llapi_disp_clean`, `llapi_disp_put_kstring`, `llapi_set_perf_level`, `llapi_exit`.
- Filesystem: `ll_fs_get_fobj_sz`, `ll_fs_open`, `ll_fs_close`, `ll_fs_read`, `ll_fs_seek`.

### Optional Bare-Metal CRT (`#define EXIST_NN_EXISTOS_CRT`)
Defining `EXIST_NN_EXISTOS_CRT` before `#include "exist_nn_existos.h"` provides:
- 4× word-aligned `memcpy` and `memset` (~9.7× faster than byte-loop fallbacks under `-nostdlib`).
- `_start` entry point that initializes `.data`/`.bss` and calls `static void app_main(void)`.

Omit `EXIST_NN_EXISTOS_CRT` when linking against `newlib` or an external ExistOS SDK runtime.
