#include "exist_nn.h"
#include <string.h>

/* Auto-enable ARMv5TE DSP assembly on ARM926EJ-S unless EXIST_NN_NO_ASM is defined */
#if !defined(EXIST_NN_NO_ASM) && (defined(__ARM_ARCH_5TE__) || defined(__ARM_ARCH_5TEJ__))
#define EXIST_NN_ARMV5TE_ACTIVE 1
#else
#define EXIST_NN_ARMV5TE_ACTIVE 0
#endif

#if EXIST_NN_ARMV5TE_ACTIVE
/* Precomputed 1KB LUT mapping 1 byte (two signed int4s) -> packed (hi_i16 << 16 | lo_i16) */
static uint32_t g_i4_lut[256];
static int g_i4_lut_ready = 0;

static void q_ensure_i4_lut(void) {
    if (g_i4_lut_ready) return;
    for (int b = 0; b < 256; ++b) {
        int lo = b & 0x0F;
        int hi = (b >> 4) & 0x0F;
        if (lo >= 8) lo -= 16;
        if (hi >= 8) hi -= 16;
        uint16_t u_lo = (uint16_t)(int16_t)lo;
        uint16_t u_hi = (uint16_t)(int16_t)hi;
        g_i4_lut[b] = ((uint32_t)u_hi << 16) | (uint32_t)u_lo;
    }
    g_i4_lut_ready = 1;
}
#endif

/* Internal helper: read bytes via direct_base (zero-copy) or streaming callback */
static int q_ctx_read(q_ctx_t *ctx, uint32_t offset, void *dst, uint32_t size) {
    if (ctx->direct_base) {
        memcpy(dst, ctx->direct_base + offset, size);
        return 0;
    }
    if (!ctx->read_weights) return -1;
    return ctx->read_weights(ctx->file_handle, offset, dst, size);
}

/* --- L4 .enn parser --- */
int q_enn_read_header(q_ctx_t *ctx, q_file_header_t *hdr) {
    if (!ctx || (!ctx->direct_base && !ctx->read_weights) || !hdr) return Q_ERR_ARG;
    if (q_ctx_read(ctx, 0, hdr, sizeof(*hdr)) != 0) return Q_ERR_IO;
    if (hdr->magic[0] != ENN_MAGIC_0 || hdr->magic[1] != ENN_MAGIC_1 ||
        hdr->magic[2] != ENN_MAGIC_2 || hdr->magic[3] != ENN_MAGIC_3 ||
        hdr->version != ENN_VERSION) {
        return Q_ERR_MAGIC;
    }
    return Q_OK;
}

int q_enn_read_tensors(q_ctx_t *ctx, q_tensor_t *tensors, uint16_t max_tensors, uint16_t *out_count) {
    q_file_header_t hdr;
    int rc = q_enn_read_header(ctx, &hdr);
    if (rc != Q_OK) return rc;
    if (hdr.tensor_count > max_tensors) return Q_ERR_BUF;
    uint32_t dir_bytes = (uint32_t)hdr.tensor_count * (uint32_t)sizeof(q_tensor_t);
    if (q_ctx_read(ctx, sizeof(q_file_header_t), tensors, dir_bytes) != 0) {
        return Q_ERR_IO;
    }
    if (out_count) *out_count = hdr.tensor_count;
    return Q_OK;
}

/* --- L1 Pure C Reference Kernels --- */
int32_t q_dot_i8_ref(const int8_t *w, const int8_t *x, int len) {
    int32_t acc = 0;
    for (int i = 0; i < len; ++i) {
        acc += (int32_t)w[i] * (int32_t)x[i];
    }
    return acc;
}

int32_t q_dot_i4_i8_ref(const uint8_t *w_packed, const int8_t *x, int len) {
    int32_t acc = 0;
    int pairs = len >> 1;
    for (int i = 0; i < pairs; ++i) {
        uint8_t b = w_packed[i];
        int32_t lo = b & 0x0F;
        int32_t hi = (b >> 4) & 0x0F;
        if (lo >= 8) lo -= 16;
        if (hi >= 8) hi -= 16;
        acc += lo * (int32_t)x[2 * i] + hi * (int32_t)x[2 * i + 1];
    }
    if (len & 1) {
        int32_t lo = w_packed[pairs] & 0x0F;
        if (lo >= 8) lo -= 16;
        acc += lo * (int32_t)x[len - 1];
    }
    return acc;
}

/* --- L1 Accelerated Kernels (ARMv5TE SMLABB / SMLATB) --- */
int32_t q_dot_i8(const int8_t *w, const int8_t *x, int len) {
#if EXIST_NN_ARMV5TE_ACTIVE
    int32_t acc = 0;
    int n = len >> 2;
    if (n > 0) {
        int32_t w0, x0, w1, x1;
        __asm__ volatile (
            "1:\n\t"
            "ldrsb  %[w0], [%[w]], #1\n\t"
            "ldrsb  %[x0], [%[x]], #1\n\t"
            "ldrsb  %[w1], [%[w]], #1\n\t"
            "ldrsb  %[x1], [%[x]], #1\n\t"
            "smlabb %[acc], %[w0], %[x0], %[acc]\n\t"
            "ldrsb  %[w0], [%[w]], #1\n\t"
            "ldrsb  %[x0], [%[x]], #1\n\t"
            "smlabb %[acc], %[w1], %[x1], %[acc]\n\t"
            "ldrsb  %[w1], [%[w]], #1\n\t"
            "ldrsb  %[x1], [%[x]], #1\n\t"
            "smlabb %[acc], %[w0], %[x0], %[acc]\n\t"
            "subs   %[n], %[n], #1\n\t"
            "smlabb %[acc], %[w1], %[x1], %[acc]\n\t"
            "bne    1b\n\t"
            : [acc] "+r" (acc), [w] "+r" (w), [x] "+r" (x), [n] "+r" (n),
              [w0] "=&r" (w0), [x0] "=&r" (x0), [w1] "=&r" (w1), [x1] "=&r" (x1)
            :
            : "cc", "memory"
        );
    }
    int rem = len & 3;
    while (rem--) {
        acc += (int32_t)(*w++) * (int32_t)(*x++);
    }
    return acc;
#else
    return q_dot_i8_ref(w, x, len);
#endif
}

/*
 * 4-Row Register-Tiled W8A8 Dot Product:
 * Reuses each loaded x[i] across 4 output rows simultaneously and hides ARM926EJ-S
 * 2-cycle LDRSB load-use latency. Benchmarked at 41 MMAC/s (2.56x vs 1-row) on HP 39gII.
 */
void q_dot4_i8(const int8_t *w0, const int8_t *w1,
               const int8_t *w2, const int8_t *w3,
               const int8_t *x, int len, int32_t out[4]) {
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int i = 0;
#if EXIST_NN_ARMV5TE_ACTIVE
    for (; i <= len - 2; i += 2) {
        int32_t xv0 = x[i];
        int32_t xv1 = x[i + 1];
        int32_t w00 = w0[i],     w10 = w1[i],     w20 = w2[i],     w30 = w3[i];
        int32_t w01 = w0[i + 1], w11 = w1[i + 1], w21 = w2[i + 1], w31 = w3[i + 1];
        __asm__ volatile (
            "smlabb %0, %4, %8, %0\n\t"
            "smlabb %1, %5, %8, %1\n\t"
            "smlabb %2, %6, %8, %2\n\t"
            "smlabb %3, %7, %8, %3\n\t"
            : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
            : "r"(w00), "r"(w10), "r"(w20), "r"(w30), "r"(xv0)
        );
        __asm__ volatile (
            "smlabb %0, %4, %8, %0\n\t"
            "smlabb %1, %5, %8, %1\n\t"
            "smlabb %2, %6, %8, %2\n\t"
            "smlabb %3, %7, %8, %3\n\t"
            : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
            : "r"(w01), "r"(w11), "r"(w21), "r"(w31), "r"(xv1)
        );
    }
#endif
    for (; i < len; ++i) {
        int32_t xv = x[i];
        a0 += (int32_t)w0[i] * xv;
        a1 += (int32_t)w1[i] * xv;
        a2 += (int32_t)w2[i] * xv;
        a3 += (int32_t)w3[i] * xv;
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
}

int32_t q_dot_i4_i8(const uint8_t *w_packed, const int8_t *x, int len) {
#if EXIST_NN_ARMV5TE_ACTIVE
    q_ensure_i4_lut();
    int32_t acc = 0;
    int pairs = len >> 1;
    const uint32_t *lut = g_i4_lut;
    if (pairs > 0) {
        uint32_t b, wp;
        int32_t x0, x1;
        __asm__ volatile (
            "1:\n\t"
            "ldrb   %[b], [%[w]], #1\n\t"
            "ldrsb  %[x0], [%[x]], #1\n\t"
            "ldrsb  %[x1], [%[x]], #1\n\t"
            "ldr    %[wp], [%[lut], %[b], lsl #2]\n\t"
            "subs   %[n], %[n], #1\n\t"
            "smlabb %[acc], %[wp], %[x0], %[acc]\n\t"
            "smlatb %[acc], %[wp], %[x1], %[acc]\n\t"
            "bne    1b\n\t"
            : [acc] "+r" (acc), [w] "+r" (w_packed), [x] "+r" (x), [n] "+r" (pairs),
              [b] "=&r" (b), [wp] "=&r" (wp), [x0] "=&r" (x0), [x1] "=&r" (x1)
            : [lut] "r" (lut)
            : "cc", "memory"
        );
    }
    if (len & 1) {
        int32_t lo = w_packed[0] & 0x0F;
        if (lo >= 8) lo -= 16;
        acc += lo * (int32_t)x[0];
    }
    return acc;
#else
    return q_dot_i4_i8_ref(w_packed, x, len);
#endif
}

/* 64-bit intermediate fixed-point requantization with fused [min_val, max_val] clamp */
static inline int8_t q_requant_inline(int32_t acc, int32_t mult, int8_t shift, int8_t zp,
                                      int32_t min_val, int32_t max_val) {
    int64_t prod = (int64_t)acc * (int64_t)mult;
    int32_t res;
    if (shift > 0) {
        int64_t round = (int64_t)1 << (shift - 1);
        res = (int32_t)((prod + round) >> shift);
    } else if (shift < 0) {
        res = (int32_t)(prod << (-shift));
    } else {
        res = (int32_t)prod;
    }
    res += (int32_t)zp;
    if (res > max_val) res = max_val;
    if (res < min_val) res = min_val;
    return (int8_t)res;
}

int8_t q_requant_clamp(int32_t acc, int32_t mult, int8_t shift, int8_t zp,
                       int8_t min_val, int8_t max_val) {
    return q_requant_inline(acc, mult, shift, zp, (int32_t)min_val, (int32_t)max_val);
}

int8_t q_requant(int32_t acc, int32_t mult, int8_t shift, int8_t zp) {
    return q_requant_inline(acc, mult, shift, zp, -128, 127);
}


/* --- L2 Activations & LUT --- */
/* Fast branchless ReLU: 4-byte SWAR path for zp == 0, predicated cmp for general zp */
void q_relu_i8(int8_t *data, int len, int8_t zp) {
    int i = 0;
    if (zp == 0) {
        /* Align head to 4-byte boundary */
        while (i < len && (((uintptr_t)(data + i)) & 3u) != 0) {
            int8_t v = data[i];
            data[i] = (v < 0) ? 0 : v;
            ++i;
        }
        /* 4-byte SWAR: for each signed byte, clear byte if sign bit (0x80) is set.
         * s = w & 0x80808080; zero_mask = (s - (s >> 7)) | s (no cross-byte borrow). */
        uint32_t *wp = (uint32_t *)(data + i);
        int words = (len - i) >> 2;
        for (int k = 0; k < words; ++k) {
            uint32_t w = wp[k];
            uint32_t s = w & 0x80808080u;
            uint32_t m = (s - (s >> 7)) | s;
            wp[k] = w & ~m;
        }
        i += words << 2;
        for (; i < len; ++i) {
            int8_t v = data[i];
            data[i] = (v < 0) ? 0 : v;
        }
        return;
    }
    for (; i < len; ++i) {
        int8_t v = data[i];
        if (v < zp) data[i] = zp;
    }
}

/* Fast shift-based LeakyReLU: for v < zp, v = zp + ((v - zp) >> neg_shift) */
void q_leaky_relu_i8(int8_t *data, int len, int8_t zp, uint8_t neg_shift) {
    int32_t z = (int32_t)zp;
    for (int i = 0; i < len; ++i) {
        int32_t v = (int32_t)data[i];
        if (v < z) {
            data[i] = (int8_t)(z + ((v - z) >> neg_shift));
        }
    }
}

void q_lut_apply(int8_t *data, int len, const int8_t lut[256]) {
    int i = 0;
    for (; i <= len - 4; i += 4) {
        int8_t a = lut[(uint8_t)data[i + 0]];
        int8_t b = lut[(uint8_t)data[i + 1]];
        int8_t c = lut[(uint8_t)data[i + 2]];
        int8_t d = lut[(uint8_t)data[i + 3]];
        data[i + 0] = a;
        data[i + 1] = b;
        data[i + 2] = c;
        data[i + 3] = d;
    }
    for (; i < len; ++i) {
        data[i] = lut[(uint8_t)data[i]];
    }
}

void q_lut_init_relu(int8_t lut[256], int8_t zp) {
    for (int i = 0; i < 256; ++i) {
        int8_t v = (int8_t)(uint8_t)i;
        lut[i] = (v < zp) ? zp : v;
    }
}

/* Pure-integer Q16.16 exp(-x) for x >= 0 via ln(2) range reduction + 5-term Taylor */
static int32_t q_exp_neg_q16(int32_t x_q16) {
    if (x_q16 <= 0) return 65536;
    if (x_q16 >= 655360) return 0; /* exp(-10.0) ~ 4.5e-5 */
    const int32_t ln2_q16 = 45426; /* round(ln(2) * 65536) */
    int32_t k = x_q16 / ln2_q16;
    int32_t r = x_q16 - k * ln2_q16; /* r in [0, ln(2)) */

    int32_t r2 = (int32_t)(((int64_t)r  * r) >> 16);
    int32_t r3 = (int32_t)(((int64_t)r2 * r) >> 16);
    int32_t r4 = (int32_t)(((int64_t)r3 * r) >> 16);
    int32_t r5 = (int32_t)(((int64_t)r4 * r) >> 16);
    int32_t exp_neg_r = 65536 - r + (r2 >> 1) - (r3 / 6) + (r4 / 24) - (r5 / 120);
    if (exp_neg_r < 0) exp_neg_r = 0;
    return (k > 0) ? ((exp_neg_r + (1 << (k - 1))) >> k) : exp_neg_r;
}

/* Pure-integer Q16.16 sigmoid(x) via range-reduced exp(-x) Taylor series (zero-float, zero-libm) */
static int32_t q_sigmoid_q16(int32_t x_q16) {
    if (x_q16 >= 655360)  return 65536; /* x >= +10.0 */
    if (x_q16 <= -655360) return 0;     /* x <= -10.0 */
    if (x_q16 < 0) return 65536 - q_sigmoid_q16(-x_q16);

    int32_t exp_neg_x = q_exp_neg_q16(x_q16);
    uint32_t denom = (uint32_t)(65536 + exp_neg_x);
    return (int32_t)((((uint64_t)65536ULL * 65536ULL) + (denom >> 1)) / denom);
}

static inline int8_t q_quantize_q16(int32_t y_q16, int32_t out_scale_q16, int8_t out_zp) {
    if (out_scale_q16 <= 0) return out_zp;
    int32_t half = out_scale_q16 >> 1;
    int32_t q = (y_q16 >= 0) ? ((y_q16 + half) / out_scale_q16)
                             : ((y_q16 - half) / out_scale_q16);
    q += (int32_t)out_zp;
    if (q > 127)  q = 127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

void q_lut_init_sigmoid(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                        int32_t out_scale_q16, int8_t out_zp) {
    for (int i = 0; i < 256; ++i) {
        int32_t qv = (int32_t)(int8_t)(uint8_t)i;
        int32_t x_q16 = (qv - (int32_t)in_zp) * in_scale_q16;
        int32_t y_q16 = q_sigmoid_q16(x_q16);
        lut[i] = q_quantize_q16(y_q16, out_scale_q16, out_zp);
    }
}

void q_lut_init_tanh(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp) {
    for (int i = 0; i < 256; ++i) {
        int32_t qv = (int32_t)(int8_t)(uint8_t)i;
        int32_t x_q16 = (qv - (int32_t)in_zp) * in_scale_q16;
        int32_t y_q16 = 2 * q_sigmoid_q16(2 * x_q16) - 65536;
        lut[i] = q_quantize_q16(y_q16, out_scale_q16, out_zp);
    }
}

void q_lut_init_silu(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp) {
    for (int i = 0; i < 256; ++i) {
        int32_t qv = (int32_t)(int8_t)(uint8_t)i;
        int32_t x_q16 = (qv - (int32_t)in_zp) * in_scale_q16;
        int32_t sig   = q_sigmoid_q16(x_q16);
        int32_t y_q16 = (int32_t)(((int64_t)x_q16 * sig + 32768) >> 16);
        lut[i] = q_quantize_q16(y_q16, out_scale_q16, out_zp);
    }
}

void q_lut_init_gelu(int8_t lut[256], int32_t in_scale_q16, int8_t in_zp,
                     int32_t out_scale_q16, int8_t out_zp) {
    for (int i = 0; i < 256; ++i) {
        int32_t qv = (int32_t)(int8_t)(uint8_t)i;
        int32_t x_q16  = (qv - (int32_t)in_zp) * in_scale_q16;
        /* Fast GELU: x * sigmoid(1.702 * x), 1.702 * 65536 = 111542 */
        int32_t xs_q16 = (int32_t)(((int64_t)x_q16 * 111542LL) >> 16);
        int32_t sig    = q_sigmoid_q16(xs_q16);
        int32_t y_q16  = (int32_t)(((int64_t)x_q16 * sig + 32768) >> 16);
        lut[i] = q_quantize_q16(y_q16, out_scale_q16, out_zp);
    }
}

/* --- L2 Elementwise, Normalization, Decoding & Update Kernels --- */
static inline int8_t q_clamp_i8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

void q_add_i8(const int8_t *a, const int8_t *b, int8_t *out, int len, int rshift) {
    if (!a || !b || !out || len <= 0) return;
    if (rshift < 0) rshift = 0;
    int32_t rnd = (rshift > 0) ? (1 << (rshift - 1)) : 0;
    for (int i = 0; i < len; ++i) {
        int32_t s = (int32_t)a[i] + (int32_t)b[i];
        if (rshift > 0) s = (s + rnd) >> rshift;
        out[i] = q_clamp_i8(s);
    }
}

void q_mul_i8(const int8_t *a, const int8_t *b, int8_t *out, int len, int rshift) {
    if (!a || !b || !out || len <= 0) return;
    if (rshift < 0) rshift = 0;
    int32_t rnd = (rshift > 0) ? (1 << (rshift - 1)) : 0;
    for (int i = 0; i < len; ++i) {
        int32_t p = (int32_t)a[i] * (int32_t)b[i];
        if (rshift > 0) p = (p + rnd) >> rshift;
        out[i] = q_clamp_i8(p);
    }
}

/* Pure-integer 32-bit floor sqrt */
static uint32_t q_isqrt_u32(uint32_t n) {
    uint32_t x = n;
    uint32_t res = 0U;
    uint32_t bit = 1U << 30;
    while (bit > x) bit >>= 2;
    while (bit != 0U) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/* Pure-integer RMSNorm keeping output well-scaled in [-127, 127] with zero floating point. */
void q_rmsnorm_i8(const int8_t *x, const int8_t *gamma, int8_t *out, int len) {
    if (!x || !out || len <= 0) return;
    uint32_t sum_sq = 0U;
    for (int i = 0; i < len; ++i) {
        int32_t v = (int32_t)x[i];
        sum_sq += (uint32_t)(v * v);
    }
    uint32_t mean_sq_q8 = (uint32_t)(((uint64_t)sum_sq << 8) / (uint32_t)len);
    uint32_t rms_q4 = q_isqrt_u32(mean_sq_q8 + 16U);
    if (rms_q4 == 0U) rms_q4 = 1U;
    int32_t inv_rms_q8 = (int32_t)((64U << 12) / rms_q4);
    for (int i = 0; i < len; ++i) {
        int32_t y = ((int32_t)x[i] * inv_rms_q8 + 128) >> 8;
        if (gamma != NULL) {
            y = (y * (int32_t)gamma[i] + 64) >> 7;
        }
        out[i] = q_clamp_i8(y);
    }
}

void q_rope_i8(const int8_t *in, int8_t *out, int n_heads, int head_dim,
               const int16_t *cos_sin_row, uint8_t flags) {
    if (!in || !out || !cos_sin_row || n_heads <= 0 || head_dim <= 0 || (head_dim & 1)) return;
    int half = head_dim >> 1;
    int split_half = (flags & 1U) != 0U;
    for (int h = 0; h < n_heads; ++h) {
        const int8_t *ih = in  + h * head_dim;
        int8_t       *oh = out + h * head_dim;
        for (int i = 0; i < half; ++i) {
            int idx0 = split_half ? i : (2 * i);
            int idx1 = split_half ? (i + half) : (2 * i + 1);
            int32_t x0 = (int32_t)ih[idx0];
            int32_t x1 = (int32_t)ih[idx1];
            int32_t c  = (int32_t)cos_sin_row[2 * i + 0];
            int32_t s  = (int32_t)cos_sin_row[2 * i + 1];
            int32_t y0 = (x0 * c - x1 * s + 16384) >> 15;
            int32_t y1 = (x0 * s + x1 * c + 16384) >> 15;
            oh[idx0] = q_clamp_i8(y0);
            oh[idx1] = q_clamp_i8(y1);
        }
    }
}

#ifndef EXISTNN_ATTN_MAX_SEQ
#define EXISTNN_ATTN_MAX_SEQ 512
#endif

int q_attn_kv_i8(const int8_t *q, const int8_t *k_cache, const int8_t *v_cache,
                 int8_t *out, int pos, int n_heads, int n_kv_heads, int head_dim,
                 uint16_t qk_mult_q15) {
    if (!q || !k_cache || !v_cache || !out) return Q_ERR_ARG;
    if (pos < 0 || pos >= EXISTNN_ATTN_MAX_SEQ) return Q_ERR_ARG;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || (n_heads % n_kv_heads) != 0) {
        return Q_ERR_ARG;
    }

    int T = pos + 1;
    int kv_mul = n_heads / n_kv_heads;
    int kv_dim = n_kv_heads * head_dim;
    int16_t  scores_q8[EXISTNN_ATTN_MAX_SEQ];
    uint16_t probs_q15[EXISTNN_ATTN_MAX_SEQ];

    for (int h = 0; h < n_heads; ++h) {
        const int8_t *qh = q + h * head_dim;
        int kv_h = h / kv_mul;
        int kv_off = kv_h * head_dim;
        int8_t *oh = out + h * head_dim;

        int32_t max_sc = -0x7FFFFFFF;
        for (int t = 0; t < T; ++t) {
            const int8_t *kt = k_cache + t * kv_dim + kv_off;
            int32_t dot = q_dot_i8(qh, kt, head_dim);
            int32_t sc = (int32_t)(((int64_t)dot * (int64_t)qk_mult_q15 + 16384LL) >> 15);
            if (sc > 32767) sc = 32767;
            if (sc < -32768) sc = -32768;
            scores_q8[t] = (int16_t)sc;
            if (sc > max_sc) max_sc = sc;
        }

        uint32_t sum_w = 0U;
        for (int t = 0; t < T; ++t) {
            int32_t diff_q8 = max_sc - (int32_t)scores_q8[t]; /* >= 0 */
            int32_t w_q16 = q_exp_neg_q16(diff_q8 << 8);
            uint16_t w_q12 = (uint16_t)(w_q16 >> 4);
            probs_q15[t] = w_q12;
            sum_w += (uint32_t)w_q12;
        }
        if (sum_w == 0U) sum_w = 1U;
        for (int t = 0; t < T; ++t) {
            probs_q15[t] = (uint16_t)(((uint32_t)probs_q15[t] * 32768U + (sum_w >> 1)) / sum_w);
        }

        for (int d = 0; d < head_dim; ++d) {
            int32_t acc = 0;
            for (int t = 0; t < T; ++t) {
                acc += (int32_t)probs_q15[t] * (int32_t)v_cache[t * kv_dim + kv_off + d];
            }
            oh[d] = q_clamp_i8((acc + 16384) >> 15);
        }
    }
    return Q_OK;
}

static inline int q_mask_bit_allowed(const uint8_t *bitmask, int bitmask_bytes, int idx) {
    if (bitmask == NULL) return 1;
    int byte_i = idx >> 3;
    if (byte_i >= bitmask_bytes) return 0;
    return (bitmask[byte_i] >> (idx & 7)) & 1;
}

int q_argmax_mask_i8(const int8_t *v, int len, const uint8_t *bitmask, int bitmask_bytes) {
    if (!v || len <= 0) return -1;
    if (!bitmask) return q_argmax_i8(v, len);
    int best_idx = -1;
    int8_t best_val = -128;
    for (int i = 0; i < len; ++i) {
        if (!q_mask_bit_allowed(bitmask, bitmask_bytes, i)) continue;
        if (best_idx < 0 || v[i] > best_val) {
            best_val = v[i];
            best_idx = i;
        }
    }
    return best_idx;
}

int q_topk_i8(const int8_t *v, int len, int k,
              const uint8_t *bitmask, int bitmask_bytes,
              int *out_idx, int8_t *out_val) {
    if (!v || len <= 0 || k <= 0 || !out_idx || !out_val) return 0;
    int count = 0;
    for (int i = 0; i < len; ++i) {
        if (!q_mask_bit_allowed(bitmask, bitmask_bytes, i)) continue;
        int8_t val = v[i];
        int pos = count;
        if (pos < k) {
            count++;
        } else if (val <= out_val[k - 1]) {
            continue;
        } else {
            pos = k - 1;
        }
        while (pos > 0 && val > out_val[pos - 1]) {
            out_val[pos] = out_val[pos - 1];
            out_idx[pos] = out_idx[pos - 1];
            pos--;
        }
        out_val[pos] = val;
        out_idx[pos] = i;
    }
    return count;
}

void q_sgd_step_i8(int8_t *w, const int8_t *grad, int len, uint8_t lr_shift) {
    if (!w || !grad || len <= 0) return;
    for (int i = 0; i < len; ++i) {
        int32_t delta = (int32_t)grad[i] >> lr_shift;
        w[i] = q_clamp_i8((int32_t)w[i] - delta);
    }
}

/* Helper: load bias for a tile of output channels */
static int q_load_bias(q_ctx_t *ctx, const q_tensor_t *b, int ch_start, int ch_count, int32_t *dst) {
    if (!b) {
        memset(dst, 0, (size_t)ch_count * sizeof(int32_t));
        return Q_OK;
    }
    uint32_t off = b->offset + (uint32_t)ch_start * sizeof(int32_t);
    return ctx->read_weights(ctx->file_handle, off, dst, (uint32_t)ch_count * sizeof(int32_t)) == 0
               ? Q_OK : Q_ERR_IO;
}

/* Helper: load per-channel quant params for a tile */
static int q_load_qparams(q_ctx_t *ctx, const q_tensor_t *w, int ch_start, int ch_count, q_quant_t *dst) {
    if (!w->per_channel || w->qparam_offset == 0) {
        for (int i = 0; i < ch_count; ++i) dst[i] = w->quant;
        return Q_OK;
    }
    uint32_t off = w->qparam_offset + (uint32_t)ch_start * sizeof(q_quant_t);
    return ctx->read_weights(ctx->file_handle, off, dst, (uint32_t)ch_count * sizeof(q_quant_t)) == 0
               ? Q_OK : Q_ERR_IO;
}

/* Compute a contiguous chunk of Linear output rows (shared by zero-copy & streaming paths) */
static void q_linear_compute_i8(const uint8_t *w_base, uint32_t row_bytes,
                                const int32_t *b_ptr, const q_quant_t *q_ptr,
                                const q_quant_t *q_default, int per_ch,
                                int32_t act_min, int32_t act_max,
                                const int8_t *in, int in_ch, int chunk, int8_t *out) {
    int c = 0;
    for (; c + 3 < chunk; c += 4) {
        int32_t dots[4];
        q_dot4_i8((const int8_t *)(w_base + (uint32_t)(c + 0) * row_bytes),
                  (const int8_t *)(w_base + (uint32_t)(c + 1) * row_bytes),
                  (const int8_t *)(w_base + (uint32_t)(c + 2) * row_bytes),
                  (const int8_t *)(w_base + (uint32_t)(c + 3) * row_bytes),
                  in, in_ch, dots);
        for (int k = 0; k < 4; ++k) {
            int32_t acc = (b_ptr ? b_ptr[c + k] : 0) + dots[k];
            const q_quant_t *qp = per_ch ? &q_ptr[c + k] : q_default;
            out[c + k] = q_requant_inline(acc, qp->mult, qp->shift, qp->zp, act_min, act_max);
        }
    }
    for (; c < chunk; ++c) {
        const int8_t *w_row = (const int8_t *)(w_base + (uint32_t)c * row_bytes);
        int32_t acc = (b_ptr ? b_ptr[c] : 0) + q_dot_i8(w_row, in, in_ch);
        const q_quant_t *qp = per_ch ? &q_ptr[c] : q_default;
        out[c] = q_requant_inline(acc, qp->mult, qp->shift, qp->zp, act_min, act_max);
    }
}

/* --- L3 Streaming Linear (W8A8 & W4A8 Block-Interleaved, Zero-Copy Direct Fast Path) --- */
int q_linear_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b,
                    const int8_t *in, int8_t *out) {
    if (!ctx || !w || !in || !out) return Q_ERR_ARG;
    int out_ch = w->dims[0];
    int in_ch  = w->dims[1];
    int32_t act_min = (int32_t)w->act_min;
    int32_t act_max = (int32_t)w->act_max;

    uint32_t row_bytes = 0;
    int num_blocks = 0;
    if (w->dtype == Q_DTYPE_I8) {
        row_bytes = (uint32_t)((in_ch + 3) & ~3); /* 4-byte aligned rows */
    } else if (w->dtype == Q_DTYPE_I4) {
        int gs = w->quant.group_size ? w->quant.group_size : 32;
        if (gs != 32 || (in_ch % 32) != 0) return Q_ERR_ARG;
        num_blocks = in_ch / 32;
        row_bytes = (uint32_t)num_blocks * (uint32_t)sizeof(q_block_i4_t);
    } else {
        return Q_ERR_ARG;
    }

    /* Zero-copy RAM/VROM fast path: no tile buffer copies, no SWI overhead */
    if (ctx->direct_base) {
        const uint8_t *w_base = ctx->direct_base + w->offset;
        const int32_t *b_ptr  = b ? (const int32_t *)(ctx->direct_base + b->offset) : NULL;
        int per_ch = (w->per_channel && w->qparam_offset != 0);
        const q_quant_t *q_ptr = per_ch ? (const q_quant_t *)(ctx->direct_base + w->qparam_offset) : NULL;

        if (w->dtype == Q_DTYPE_I8) {
            q_linear_compute_i8(w_base, row_bytes, b_ptr, q_ptr, &w->quant, per_ch,
                                act_min, act_max, in, in_ch, out_ch, out);
        } else {
            for (int c = 0; c < out_ch; ++c) {
                int32_t acc = b_ptr ? b_ptr[c] : 0;
                const q_block_i4_t *blks = (const q_block_i4_t *)(w_base + (uint32_t)c * row_bytes);
                int64_t acc64 = (int64_t)acc << 15;
                for (int blk = 0; blk < num_blocks; ++blk) {
                    int32_t gdot = q_dot_i4_i8(blks[blk].qs, in + blk * 32, 32);
                    acc64 += (int64_t)gdot * (int64_t)blks[blk].scale_q15;
                }
                acc = (int32_t)((acc64 + (1LL << 14)) >> 15);
                const q_quant_t *qp = per_ch ? &q_ptr[c] : &w->quant;
                out[c] = q_requant_inline(acc, qp->mult, qp->shift, qp->zp, act_min, act_max);
            }
        }
        return Q_OK;
    }

    /* Streaming Flash path: partition tile_buf [weights_tile | bias_tile | qparam_tile] */
    uint32_t per_ch_meta = (uint32_t)sizeof(int32_t) + (uint32_t)sizeof(q_quant_t);
    uint32_t per_ch_total = row_bytes + per_ch_meta;
    if (ctx->tile_buf_size < per_ch_total) return Q_ERR_BUF;

    int max_tile_ch = (int)(ctx->tile_buf_size / per_ch_total);
    if (max_tile_ch > out_ch) max_tile_ch = out_ch;

    uint8_t   *w_buf = ctx->tile_buf;
    int32_t   *b_buf = (int32_t *)(w_buf + (uint32_t)max_tile_ch * row_bytes);
    q_quant_t *q_buf = (q_quant_t *)(b_buf + max_tile_ch);

    for (int oc = 0; oc < out_ch; oc += max_tile_ch) {
        int chunk = (oc + max_tile_ch <= out_ch) ? max_tile_ch : (out_ch - oc);
        uint32_t w_off = w->offset + (uint32_t)oc * row_bytes;
        if (ctx->read_weights(ctx->file_handle, w_off, w_buf, (uint32_t)chunk * row_bytes) != 0) {
            return Q_ERR_IO;
        }
        if (q_load_bias(ctx, b, oc, chunk, b_buf) != Q_OK) return Q_ERR_IO;
        if (q_load_qparams(ctx, w, oc, chunk, q_buf) != Q_OK) return Q_ERR_IO;

        if (w->dtype == Q_DTYPE_I8) {
            q_linear_compute_i8(w_buf, row_bytes, b_buf, q_buf, &w->quant, 1,
                                act_min, act_max, in, in_ch, chunk, out + oc);
        } else {
            for (int c = 0; c < chunk; ++c) {
                int32_t acc = b_buf[c];
                const q_block_i4_t *blks = (const q_block_i4_t *)(w_buf + (uint32_t)c * row_bytes);
                int64_t acc64 = (int64_t)acc << 15;
                for (int blk = 0; blk < num_blocks; ++blk) {
                    int32_t gdot = q_dot_i4_i8(blks[blk].qs, in + blk * 32, 32);
                    acc64 += (int64_t)gdot * (int64_t)blks[blk].scale_q15;
                }
                acc = (int32_t)((acc64 + (1LL << 14)) >> 15);
                out[oc + c] = q_requant_inline(acc, q_buf[c].mult, q_buf[c].shift, q_buf[c].zp, act_min, act_max);
            }
        }
    }
    return Q_OK;
}

/* Compute a single tile of Conv2D output channels across all pixels (4-row tiled + branchless interior im2col) */
static void q_conv2d_compute_tile(const uint8_t *w_base, uint32_t k_bytes,
                                  const int32_t *b_ptr, const q_quant_t *q_ptr,
                                  const q_quant_t *q_default, int per_ch,
                                  int32_t act_min, int32_t act_max,
                                  const int8_t *in, int in_h, int in_w, int in_ch,
                                  int kh, int kw, int out_h, int out_w, int out_ch,
                                  int oc, int chunk, int stride, int pad, int8_t *out) {
    int patch_len = kh * kw * in_ch;
    int row_copy_bytes = kw * in_ch;
    int in_row_stride = in_w * in_ch;
    int8_t patch_buf[512] __attribute__((aligned(4)));

    for (int oh = 0; oh < out_h; ++oh) {
        int ih0 = oh * stride - pad;
        int ih_inside = (ih0 >= 0 && ih0 + kh <= in_h);
        for (int ow = 0; ow < out_w; ++ow) {
            int iw0 = ow * stride - pad;
            int8_t *out_px = out + (oh * out_w + ow) * out_ch + oc;

            if (patch_len <= (int)sizeof(patch_buf)) {
                int8_t *dst = patch_buf;
                if (ih_inside && iw0 >= 0 && iw0 + kw <= in_w) {
                    /* Fast branchless interior path: kh contiguous row copies */
                    const int8_t *src = in + ih0 * in_row_stride + iw0 * in_ch;
                    for (int fh = 0; fh < kh; ++fh) {
                        memcpy(dst, src, (size_t)row_copy_bytes);
                        dst += row_copy_bytes;
                        src += in_row_stride;
                    }
                } else {
                    /* Border pixel path with zero padding */
                    for (int fh = 0; fh < kh; ++fh) {
                        int ih = ih0 + fh;
                        if (ih < 0 || ih >= in_h) {
                            memset(dst, 0, (size_t)row_copy_bytes);
                            dst += row_copy_bytes;
                            continue;
                        }
                        const int8_t *in_row = in + ih * in_row_stride;
                        for (int fw = 0; fw < kw; ++fw) {
                            int iw = iw0 + fw;
                            if (iw < 0 || iw >= in_w) {
                                memset(dst, 0, (size_t)in_ch);
                            } else {
                                memcpy(dst, in_row + iw * in_ch, (size_t)in_ch);
                            }
                            dst += in_ch;
                        }
                    }
                }
                /* 4-row register-tiled output channels with fused [act_min, act_max] */
                q_linear_compute_i8(w_base, k_bytes, b_ptr, q_ptr, q_default, per_ch,
                                    act_min, act_max, patch_buf, patch_len, chunk, out_px);
            } else {
                for (int c = 0; c < chunk; ++c) {
                    const int8_t *kern = (const int8_t *)(w_base + (uint32_t)c * k_bytes);
                    int32_t acc = b_ptr ? b_ptr[c] : 0;
                    for (int fh = 0; fh < kh; ++fh) {
                        int ih = ih0 + fh;
                        if (ih < 0 || ih >= in_h) continue;
                        for (int fw = 0; fw < kw; ++fw) {
                            int iw = iw0 + fw;
                            if (iw < 0 || iw >= in_w) continue;
                            const int8_t *in_px = in + (ih * in_w + iw) * in_ch;
                            const int8_t *k_px  = kern + (fh * kw + fw) * in_ch;
                            acc += q_dot_i8(k_px, in_px, in_ch);
                        }
                    }
                    const q_quant_t *qp = per_ch ? &q_ptr[c] : q_default;
                    out_px[c] = q_requant_inline(acc, qp->mult, qp->shift, qp->zp, act_min, act_max);
                }
            }
        }
    }
}

/* --- L3 Streaming Conv2D (NHWC activations, OHWI weights, W8A8) --- */
int q_conv2d_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b,
                    const int8_t *in, int in_h, int in_w,
                    int8_t *out, int stride, int pad) {
    if (!ctx || !w || !in || !out || w->dtype != Q_DTYPE_I8) return Q_ERR_ARG;

    int out_ch = w->dims[0];
    int kh     = w->dims[1];
    int kw     = w->dims[2];
    int in_ch  = w->dims[3];
    int32_t act_min = (int32_t)w->act_min;
    int32_t act_max = (int32_t)w->act_max;

    int out_h = (in_h + 2 * pad - kh) / stride + 1;
    int out_w = (in_w + 2 * pad - kw) / stride + 1;
    uint32_t k_bytes = (uint32_t)((kh * kw * in_ch + 3) & ~3);

    /* Zero-copy RAM/VROM fast path: process all out_ch in a single pass */
    if (ctx->direct_base) {
        const uint8_t *w_base = ctx->direct_base + w->offset;
        const int32_t *b_ptr  = b ? (const int32_t *)(ctx->direct_base + b->offset) : NULL;
        int per_ch = (w->per_channel && w->qparam_offset != 0);
        const q_quant_t *q_ptr = per_ch ? (const q_quant_t *)(ctx->direct_base + w->qparam_offset) : NULL;
        q_conv2d_compute_tile(w_base, k_bytes, b_ptr, q_ptr, &w->quant, per_ch,
                              act_min, act_max, in, in_h, in_w, in_ch, kh, kw,
                              out_h, out_w, out_ch, 0, out_ch, stride, pad, out);
        return Q_OK;
    }

    uint32_t per_ch_total = k_bytes + (uint32_t)sizeof(int32_t) + (uint32_t)sizeof(q_quant_t);
    if (ctx->tile_buf_size < per_ch_total) return Q_ERR_BUF;

    int max_tile_ch = (int)(ctx->tile_buf_size / per_ch_total);
    if (max_tile_ch > out_ch) max_tile_ch = out_ch;

    uint8_t   *w_buf = ctx->tile_buf;
    int32_t   *b_buf = (int32_t *)(w_buf + (uint32_t)max_tile_ch * k_bytes);
    q_quant_t *q_buf = (q_quant_t *)(b_buf + max_tile_ch);

    for (int oc = 0; oc < out_ch; oc += max_tile_ch) {
        int chunk = (oc + max_tile_ch <= out_ch) ? max_tile_ch : (out_ch - oc);
        uint32_t w_off = w->offset + (uint32_t)oc * k_bytes;
        if (ctx->read_weights(ctx->file_handle, w_off, w_buf, (uint32_t)chunk * k_bytes) != 0) {
            return Q_ERR_IO;
        }
        if (q_load_bias(ctx, b, oc, chunk, b_buf) != Q_OK) return Q_ERR_IO;
        if (q_load_qparams(ctx, w, oc, chunk, q_buf) != Q_OK) return Q_ERR_IO;

        q_conv2d_compute_tile(w_buf, k_bytes, b_buf, q_buf, &w->quant, 1,
                              act_min, act_max, in, in_h, in_w, in_ch, kh, kw,
                              out_h, out_w, out_ch, oc, chunk, stride, pad, out);
    }
    return Q_OK;
}

void q_maxpool2x2_nhwc(const int8_t *in, int in_h, int in_w, int ch, int8_t *out) {
    int out_h = in_h >> 1;
    int out_w = in_w >> 1;
    for (int oh = 0; oh < out_h; ++oh) {
        int ih = oh << 1;
        for (int ow = 0; ow < out_w; ++ow) {
            int iw = ow << 1;
            const int8_t *p00 = in + (ih * in_w + iw) * ch;
            const int8_t *p01 = p00 + ch;
            const int8_t *p10 = p00 + in_w * ch;
            const int8_t *p11 = p10 + ch;
            int8_t *dst = out + (oh * out_w + ow) * ch;
            for (int k = 0; k < ch; ++k) {
                int8_t m0 = (p00[k] > p01[k]) ? p00[k] : p01[k];
                int8_t m1 = (p10[k] > p11[k]) ? p10[k] : p11[k];
                dst[k] = (m0 > m1) ? m0 : m1;
            }
        }
    }
}
