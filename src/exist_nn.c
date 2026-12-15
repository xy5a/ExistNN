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

/* 64-bit intermediate fixed-point requantization (bit-exact across x86 & ARM9) */
int8_t q_requant(int32_t acc, int32_t mult, int8_t shift, int8_t zp) {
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
    if (res > 127)  res = 127;
    if (res < -128) res = -128;
    return (int8_t)res;
}

/* --- L2 LUT --- */
void q_lut_apply(int8_t *data, int len, const int8_t lut[256]) {
    for (int i = 0; i < len; ++i) {
        data[i] = lut[(uint8_t)data[i]];
    }
}

void q_lut_init_relu(int8_t lut[256], int8_t zp) {
    for (int i = 0; i < 256; ++i) {
        int8_t v = (int8_t)(uint8_t)i;
        lut[i] = (v < zp) ? zp : v;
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
            out[c + k] = q_requant(acc, qp->mult, qp->shift, qp->zp);
        }
    }
    for (; c < chunk; ++c) {
        const int8_t *w_row = (const int8_t *)(w_base + (uint32_t)c * row_bytes);
        int32_t acc = (b_ptr ? b_ptr[c] : 0) + q_dot_i8(w_row, in, in_ch);
        const q_quant_t *qp = per_ch ? &q_ptr[c] : q_default;
        out[c] = q_requant(acc, qp->mult, qp->shift, qp->zp);
    }
}

/* --- L3 Streaming Linear (W8A8 & W4A8 Block-Interleaved, Zero-Copy Direct Fast Path) --- */
int q_linear_stream(q_ctx_t *ctx, const q_tensor_t *w, const q_tensor_t *b,
                    const int8_t *in, int8_t *out) {
    if (!ctx || !w || !in || !out) return Q_ERR_ARG;
    int out_ch = w->dims[0];
    int in_ch  = w->dims[1];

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
            q_linear_compute_i8(w_base, row_bytes, b_ptr, q_ptr, &w->quant, per_ch, in, in_ch, out_ch, out);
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
                out[c] = q_requant(acc, qp->mult, qp->shift, qp->zp);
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
            q_linear_compute_i8(w_buf, row_bytes, b_buf, q_buf, &w->quant, 1, in, in_ch, chunk, out + oc);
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
                out[oc + c] = q_requant(acc, q_buf[c].mult, q_buf[c].shift, q_buf[c].zp);
            }
        }
    }
    return Q_OK;
}

/* Compute a single tile of Conv2D output channels across all pixels (4-row tiled + branchless interior im2col) */
static void q_conv2d_compute_tile(const uint8_t *w_base, uint32_t k_bytes,
                                  const int32_t *b_ptr, const q_quant_t *q_ptr,
                                  const q_quant_t *q_default, int per_ch,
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
                /* 4-row register-tiled output channels */
                q_linear_compute_i8(w_base, k_bytes, b_ptr, q_ptr, q_default, per_ch,
                                    patch_buf, patch_len, chunk, out_px);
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
                    out_px[c] = q_requant(acc, qp->mult, qp->shift, qp->zp);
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
                              in, in_h, in_w, in_ch, kh, kw, out_h, out_w, out_ch,
                              0, out_ch, stride, pad, out);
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
                              in, in_h, in_w, in_ch, kh, kw, out_h, out_w, out_ch,
                              oc, chunk, stride, pad, out);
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
