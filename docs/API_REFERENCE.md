# ExistNN API Reference

ExistNN is split into four clean layers:

1. **Core Kernels & `.enn` Parser (`include/exist_nn.h`)** — Zero-malloc, C99 fixed-point kernels and binary tensor loader.
2. **Static Graph Executor (`include/exist_nn_graph.h`)** — Zero-malloc `ENN2` bytecode graph loader and runner.
3. **Platform Abstraction (`port/existnn_port.h`, `port/exist_nn_existos.h`)** — OS-specific file I/O, physical SRAM allocation, and timing.
4. **MicroPython Binding (`mpy/modexistnn.c`)** — Portable `existnn` module (`Model`, `Pack`, `F`) shared across ExistOS v2, ExistOS v3, and PC hosts.

---

## 1. Core Header (`include/exist_nn.h`)

### Error Codes & Data Types

| Constant | Value | Meaning |
| :--- | :---: | :--- |
| `Q_OK` | `0` | Success |
| `Q_ERR_MAGIC` | `-1` | Invalid `.enn` magic (`ENN2`) or unsupported version |
| `Q_ERR_IO` | `-2` | Streaming read callback failed or truncated |
| `Q_ERR_BUF` | `-3` | Caller-provided buffer/arena or tile buffer too small |
| `Q_ERR_ARG` | `-4` | Invalid argument (null pointer, unsupported dtype/layout) |

| Enum (`q_dtype_t`) | Value | Description |
| :--- | :---: | :--- |
| `Q_DTYPE_I8` | `0` | W8A8: per-tensor or per-channel `int8_t` weights |
| `Q_DTYPE_I4` | `1` | W4A8: block-interleaved 4-bit weights (`q_block_i4_t`, 20 B / 32 weights) |
| `Q_DTYPE_I32` | `2` | `int32_t` bias vector |

### Core Structs

- `q_quant_t`: `{ int32_t mult; int8_t shift; int8_t zp; uint16_t group_size; }`
- `q_block_i4_t`: `{ int16_t scale_q15; int8_t zp; uint8_t reserved; uint8_t qs[16]; }`
- `q_file_header_t`: 16-byte little-endian `ENN2` header (`magic[4]`, `version`, `tensor_count`, `op_count`, `slot_count`, `min_arena_bytes`).
- `q_tensor_t`: 32-byte pointer-free tensor metadata (`offset`, `byte_size`, `qparam_offset`, `dims[4]`, `dtype`, `per_channel`, `act_min`, `act_max`, `quant`).
- `q_ctx_t`: Zero-malloc execution context supporting either Flash-streaming (`read_weights` + `tile_buf`) or zero-copy RAM/VROM (`direct_base != NULL`).

### Context & Fusion Helpers (Inline)

```c
void q_ctx_init_stream(q_ctx_t *ctx, void *file_handle, q_read_fn read_fn,
                       uint8_t *tile_buf, uint32_t tile_size);
void q_ctx_init_ram(q_ctx_t *ctx, const uint8_t *model_base);
void q_tensor_set_clamp(q_tensor_t *t, int8_t min_val, int8_t max_val);
void q_tensor_set_relu(q_tensor_t *t, int8_t zp);
int  q_argmax_i8(const int8_t *v, int len);
```

### L4 `.enn` Parser

```c
int q_enn_read_header(q_ctx_t *ctx, q_file_header_t *hdr);
int q_enn_read_tensors(q_ctx_t *ctx, q_tensor_t *tensors,
                       uint16_t max_tensors, uint16_t *out_count);
```

### L1 Core Math Kernels

```c
int32_t q_dot_i8(const int8_t *w, const int8_t *x, int len);
int32_t q_dot_i8_ref(const int8_t *w, const int8_t *x, int len);

/* 4-row register-tiled W8A8 dot product (ARMv5TE SMLABB fast path on ARM926) */
void q_dot4_i8(const int8_t *w0, const int8_t *w1,
               const int8_t *w2, const int8_t *w3,
               const int8_t *x, int len, int32_t out[4]);

/* W4A8 block-interleaved INT4 x INT8 dot product (1 KB 256-entry nibble LUT) */
int32_t q_dot_i4_i8(const uint8_t *w_packed, const int8_t *x, int len);
int32_t q_dot_i4_i8_ref(const uint8_t *w_packed, const int8_t *x, int len);

/* 64-bit rounding requantizer: clamp(round((acc * mult) / 2^shift) + zp, min, max) */
int8_t q_requant(int32_t acc, int32_t mult, int8_t shift, int8_t zp);
int8_t q_requant_clamp(int32_t acc, int32_t mult, int8_t shift, int8_t zp,
                       int8_t min_val, int8_t max_val);
```

### L2 Activations & Zero-Float LUTs

```c
void q_relu_i8(int8_t *data, int len, int8_t zp);
void q_leaky_relu_i8(int8_t *data, int len, int8_t zp, uint8_t neg_shift);
void q_lut_apply(int8_t *data, int len, const int8_t lut[256]);

/* Pure-integer Q16.16 LUT initializers (zero float, zero libm) */
void q_lut_init_relu(int8_t lut[256], int8_t zp);
void q_lut_init_sigmoid(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                        int32_t out_scale_q16, int8_t out_zp);
void q_lut_init_tanh(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp);
void q_lut_init_silu(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp);
void q_lut_init_gelu(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp);
```

### L2 Elementwise, Normalization, Decoding & Update Kernels

```c
/* Residual add: out[i] = clamp((a[i] + b[i]) >> rshift, -128, 127) */
void q_add_i8(const int8_t *a, const int8_t *b, int8_t *out, int len, int rshift);

/* Elementwise gated multiply: out[i] = clamp((a[i] * b[i]) >> rshift, -128, 127) */
void q_mul_i8(const int8_t *a, const int8_t *b, int8_t *out, int len, int rshift);

/* Integer RMSNorm with optional INT8 gamma scale (Q7) */
void q_rmsnorm_i8(const int8_t *x, const int8_t *gamma, int8_t *out, int len);

/* Bitmask-filtered argmax / top-k decoding (bitmask == NULL disables masking) */
int  q_argmax_mask_i8(const int8_t *v, int len,
                      const uint8_t *bitmask, int bitmask_bytes);
int  q_topk_i8(const int8_t *v, int len, int k,
               const uint8_t *bitmask, int bitmask_bytes,
               int *out_idx, int8_t *out_val);

/* On-device INT8 SGD parameter update: w[i] = clamp(w[i] - (grad[i] >> lr_shift), -128, 127) */
void q_sgd_step_i8(int8_t *w, const int8_t *grad, int len, uint8_t lr_shift);
```

### L3 Streaming Layers

All 2D feature maps use **NHWC** layout; Conv2D weights use **OHWI** (`[Out, Kh, Kw, In]`) layout. Output requantization fuses the tensor's `[act_min, act_max]` clamp at zero extra cost.

```c
int  q_linear_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b,
                     const int8_t *in, int8_t *out);

int  q_conv2d_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b,
                     const int8_t *in, int in_h, int in_w,
                     int8_t *out, int stride, int pad);

void q_maxpool2x2_nhwc(const int8_t *in, int in_h, int in_w, int ch, int8_t *out);
```

---

## 2. Static Graph Executor (`include/exist_nn_graph.h`)

Executes pre-compiled `ENN2` static graphs with caller-owned metadata arrays and a single statically planned activation arena.

### Error Codes, Slots & Opcodes

- `Q_ERR_ABORT` (`-5`): Returned by `q_graph_run` when the optional `poll_cb` requests early termination.
- `Q_TENSOR_NONE` (`0xFFFF`): Sentinel for unused tensor indices (e.g., no bias or no gamma).
- `q_slot_kind_t`: `Q_SLOT_INPUT (0)`, `Q_SLOT_OUTPUT (1)`, `Q_SLOT_STATE (2)`.
- `q_op_type_t`: `Q_OP_NOP (0)`, `Q_OP_CONV2D (1)`, `Q_OP_MAXPOOL2X2 (2)`, `Q_OP_LINEAR (3)`, `Q_OP_RELU (4)`, `Q_OP_LEAKY_RELU (5)`, `Q_OP_LUT (6)`, `Q_OP_ADD (7)`, `Q_OP_MUL (8)`, `Q_OP_RMSNORM (9)`, `Q_OP_EMBED (10)`.

### Functions

```c
int q_graph_read_header(q_ctx_t *ctx, q_graph_header_t *hdr);

int q_graph_load(q_ctx_t *ctx, q_graph_t *g,
                 q_tensor_t *t_buf, uint16_t max_t,
                 q_slot_t   *s_buf, uint16_t max_s,
                 q_op_t     *op_buf, uint16_t max_op);

const q_slot_t *q_graph_find_slot(const q_graph_t *g, uint8_t kind, uint16_t index);

void q_graph_reset_states(const q_graph_t *g, uint8_t *arena, uint32_t arena_len);

int q_graph_run(const q_graph_t *g, uint8_t *arena, uint32_t arena_len,
                q_poll_fn poll_cb, void *poll_ctx);
```

---

## 3. Platform Abstraction (`port/`)

### `port/existnn_port.h`

Implemented per target (`port/existnn_port_v2.c`, `port/existnn_port_v3.c`, or host):

```c
enn_port_file_t *enn_port_file_open(const char *path, uint32_t *out_size);
int              enn_port_file_read(void *fh, uint32_t offset, void *dst, uint32_t size);
void             enn_port_file_close(enn_port_file_t *fh);

void    *enn_port_weight_alloc(uint32_t size, bool *out_is_scratch);
void     enn_port_weight_free(void *ptr, uint32_t size, bool is_scratch);
void    *enn_port_malloc(uint32_t size);
void     enn_port_free(void *ptr, uint32_t size);
uint32_t enn_port_tick_ms(void);
```

### `port/exist_nn_existos.h` (ExistOS v2 `.exp` Helper)

Provides ExistOS v2 LLAPI & LittleFS SWI bindings, `EXISTOS_FOBJ_SIZE` (`2560 B`), `existos_perf_max()`, `q_ctx_init_existos_flash()`, and opt-in `-nostdlib` bare-metal CRT (`#define EXIST_NN_EXISTOS_CRT`).

---

## 4. MicroPython Module (`import existnn as enn`)

Implemented in `mpy/modexistnn.c` and shared identically across ExistOS v2 and ExistOS v3.

### Module Functions & Constants

- `enn.version()` -> `(0, 2, 0)`
- `enn.tick_ms()` -> monotonic milliseconds (`int`)
- `enn.read_file(path, offset=0, size=-1)` -> `bytes`
- Constants: `DTYPE_I8`, `DTYPE_I4`, `DTYPE_I32`, `LUT_RELU`, `LUT_SIGMOID`, `LUT_TANH`, `LUT_SILU`, `LUT_GELU`

### `enn.Model(path, *, arena=None, ram=True, tile=4096)`

Static `ENN2` graph runner with zero-copy `memoryview` slot bindings and context-manager (`with`) support:

- `model.input(i)` / `model.output(i)` / `model.state(i)` -> writable `memoryview` (`'B'`) into the C arena
- `model.run()` -> executes the compiled graph in C (polls `MICROPY_EVENT_POLL_HOOK` between ops)
- `model.reset_states()` -> zeroes all `STATE` slots
- `model.info()` -> `(version, tensor_count, op_count, min_arena_bytes, is_ram)`
- `model.close()`

### `enn.Pack(path, *, ram=True, tile=4096)`

Low-level tensor pack reader (supports any `.enn` file, with `len(pack)` and `with` support):

- `pack.tensor_info(i)` -> `(dtype, (d0, d1, d2, d3), byte_size)`
- `pack.linear(w_idx, b_idx, x, out)` (`b_idx` may be `None`)
- `pack.conv2d(w_idx, b_idx, x, h, w, out, stride=1, pad=0)`
- `pack.close()`

### `enn.F` (Stateless Fixed-Point Kernels)

- `F.relu(buf, zp=0)`
- `F.leaky_relu(buf, zp=0, neg_shift=3)`
- `F.lut_init(kind, lut_buf, in_scale_q16=65536, in_zp=0, out_scale_q16=65536, out_zp=0)`
- `F.lut(buf, lut_buf)`
- `F.maxpool2x2(x, h, w, c, out)`
- `F.add(a, b, out, rshift=0)`
- `F.mul(a, b, out, rshift=7)`
- `F.rmsnorm(x, out, gamma=None)`
- `F.argmax(x, mask=None)` -> `(best_idx, best_val)`
- `F.topk(x, k, mask=None)` -> `[(idx, val), ...]` (`1 <= k <= 16`)
- `F.sgd_step(w, grad, lr_shift=3)`
