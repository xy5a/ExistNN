#ifndef EXIST_NN_H
#define EXIST_NN_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXIST_NN_VERSION_MAJOR 0
#define EXIST_NN_VERSION_MINOR 2
#define EXIST_NN_VERSION_PATCH 0

#define ENN_MAGIC_0 'E'
#define ENN_MAGIC_1 'N'
#define ENN_MAGIC_2 'N'
#define ENN_MAGIC_3 '2'
#define ENN_VERSION 2

#define Q_OK          0
#define Q_ERR_MAGIC  -1
#define Q_ERR_IO     -2
#define Q_ERR_BUF    -3
#define Q_ERR_ARG    -4

typedef enum {
    Q_DTYPE_I8  = 0,  /* W8A8: per-tensor or per-channel INT8 */
    Q_DTYPE_I4  = 1,  /* W4A8: block-interleaved Q4_0-style grouped INT4 */
    Q_DTYPE_I32 = 2   /* INT32 bias */
} q_dtype_t;

/* Fixed-point requantization: out = clamp(round((acc * mult) / 2^shift) + zp, -128, 127) */
typedef struct {
    int32_t  mult;       /* Q31 multiplier */
    int8_t   shift;      /* right shift (typically 20..40, applied to 64-bit product) */
    int8_t   zp;         /* output zero-point */
    uint16_t group_size; /* >0 for Q_DTYPE_I4 block size (e.g. 32) */
} q_quant_t;

/* Block-interleaved INT4 block (group_size = 32): 4B header + 16B weights = 20B (4B aligned) */
typedef struct {
    int16_t  scale_q15;  /* group scale in Q15 (or fixed-point scale factor) */
    int8_t   zp;         /* optional symmetric/asymmetric offset (0 for symmetric) */
    uint8_t  reserved;
    uint8_t  qs[16];     /* 32 signed 4-bit weights, low nibble = even idx, high = odd */
} q_block_i4_t;

/* On-disk .enn (ENN2) file header (16 bytes, little-endian).
 * Weight-only packs set op_count=0, slot_count=0, min_arena_bytes=0. */
typedef struct {
    uint8_t  magic[4];
    uint16_t version;
    uint16_t tensor_count;
    uint16_t op_count;
    uint16_t slot_count;
    uint32_t min_arena_bytes;
} q_file_header_t;

/* Tensor metadata in .enn directory (no RAM pointers, 4-byte aligned offsets, 32 bytes) */
typedef struct {
    uint32_t  offset;       /* weight payload offset in .enn */
    uint32_t  byte_size;    /* payload size in bytes */
    uint32_t  qparam_offset;/* 0 if per-tensor; otherwise offset to per-channel q_quant_t[] */
    uint16_t  dims[4];      /* Conv2D: [Out, H, W, In] (OHWI); Linear: [Out, In, 1, 1] */
    uint8_t   dtype;        /* q_dtype_t */
    uint8_t   per_channel;  /* 0 = per-tensor, 1 = per-channel */
    int8_t    act_min;      /* fused output clamp min (e.g. -128 linear, zp for ReLU) */
    int8_t    act_max;      /* fused output clamp max (e.g. 127 linear/ReLU, q6 for ReLU6) */
    q_quant_t quant;        /* default/per-tensor quant params */
} q_tensor_t;

/* Streaming read callback (implemented by ExistOS LittleFS / Flash driver) */
typedef int (*q_read_fn)(void *file_handle, uint32_t offset, void *dst, uint32_t size);

/* Zero-malloc inference context (set direct_base != NULL for zero-copy RAM/VROM mmap mode) */
typedef struct {
    void          *file_handle;
    q_read_fn      read_weights;
    uint8_t       *tile_buf;
    uint32_t       tile_buf_size;
    const uint8_t *direct_base; /* Optional: non-NULL enables zero-copy direct pointer access */
} q_ctx_t;

/* --- L4 .enn parser --- */
int q_enn_read_header(q_ctx_t *ctx, q_file_header_t *hdr);
int q_enn_read_tensors(q_ctx_t *ctx, q_tensor_t *tensors, uint16_t max_tensors, uint16_t *out_count);

/* --- L1 Core Kernels --- */
int32_t q_dot_i8(const int8_t *w, const int8_t *x, int len);
int32_t q_dot_i8_ref(const int8_t *w, const int8_t *x, int len);

/* 4-row register-tiled W8A8 dot product (loads x once for 4 output rows; 2.56x faster on ARM926) */
void    q_dot4_i8(const int8_t *w0, const int8_t *w1,
                  const int8_t *w2, const int8_t *w3,
                  const int8_t *x, int len, int32_t out[4]);

int32_t q_dot_i4_i8(const uint8_t *w_packed, const int8_t *x, int len);
int32_t q_dot_i4_i8_ref(const uint8_t *w_packed, const int8_t *x, int len);

int8_t  q_requant(int32_t acc, int32_t mult, int8_t shift, int8_t zp);
int8_t  q_requant_clamp(int32_t acc, int32_t mult, int8_t shift, int8_t zp,
                        int8_t min_val, int8_t max_val);

/* --- L2 Activations & LUT (zero-float, zero-libm) --- */
void q_relu_i8(int8_t *data, int len, int8_t zp);
void q_leaky_relu_i8(int8_t *data, int len, int8_t zp, uint8_t neg_shift);
void q_lut_apply(int8_t *data, int len, const int8_t lut[256]);
void q_lut_init_relu(int8_t lut[256], int8_t zp);
void q_lut_init_sigmoid(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                        int32_t out_scale_q16, int8_t out_zp);
void q_lut_init_tanh(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp);
void q_lut_init_silu(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp);
void q_lut_init_gelu(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp);

/* --- L2 Elementwise, Normalization, Decoding & Update Kernels --- */
void q_add_i8(const int8_t *a, const int8_t *b, int8_t *out, int len, int rshift);
void q_mul_i8(const int8_t *a, const int8_t *b, int8_t *out, int len, int rshift);
void q_rmsnorm_i8(const int8_t *x, const int8_t *gamma, int8_t *out, int len);
void q_rope_i8(const int8_t *in, int8_t *out, int n_heads, int head_dim,
               const int16_t *cos_sin_row, uint8_t flags);
int  q_attn_kv_i8(const int8_t *q, const int8_t *k_cache, const int8_t *v_cache,
                  int8_t *out, int pos, int n_heads, int n_kv_heads, int head_dim,
                  uint16_t qk_mult_q15);
int  q_argmax_mask_i8(const int8_t *v, int len, const uint8_t *bitmask, int bitmask_bytes);
int  q_topk_i8(const int8_t *v, int len, int k,
               const uint8_t *bitmask, int bitmask_bytes,
               int *out_idx, int8_t *out_val);
void q_sgd_step_i8(int8_t *w, const int8_t *grad, int len, uint8_t lr_shift);

/* --- L3 Streaming Layers (NHWC activations, OHWI conv weights) --- */
int q_linear_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b,
                    const int8_t *in, int8_t *out);

int q_conv2d_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b,
                    const int8_t *in, int in_h, int in_w,
                    int8_t *out, int stride, int pad);

void q_maxpool2x2_nhwc(const int8_t *in, int in_h, int in_w, int ch, int8_t *out);

/* --- Inline Context, Fusion & Post-processing Helpers --- */
static inline void q_ctx_init_stream(q_ctx_t *ctx, void *file_handle, q_read_fn read_fn,
                                     uint8_t *tile_buf, uint32_t tile_size) {
    ctx->file_handle   = file_handle;
    ctx->read_weights  = read_fn;
    ctx->tile_buf      = tile_buf;
    ctx->tile_buf_size = tile_size;
    ctx->direct_base   = NULL;
}

static inline void q_ctx_init_ram(q_ctx_t *ctx, const uint8_t *model_base) {
    ctx->file_handle   = NULL;
    ctx->read_weights  = NULL;
    ctx->tile_buf      = NULL;
    ctx->tile_buf_size = 0;
    ctx->direct_base   = model_base;
}

static inline void q_tensor_set_clamp(q_tensor_t *t, int8_t min_val, int8_t max_val) {
    t->act_min = min_val;
    t->act_max = max_val;
}

static inline void q_tensor_set_relu(q_tensor_t *t, int8_t zp) {
    t->act_min = zp;
    t->act_max = 127;
}

static inline int q_argmax_i8(const int8_t *v, int len) {
    int best = 0;
    for (int i = 1; i < len; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

#ifdef __cplusplus
}
#endif

#endif /* EXIST_NN_H */
