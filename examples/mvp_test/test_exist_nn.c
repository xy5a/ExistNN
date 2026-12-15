#include "exist_nn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Simulated NAND Flash image in static memory (zero malloc!) */
#define SIM_FLASH_SIZE (128 * 1024)
static uint8_t g_sim_flash[SIM_FLASH_SIZE];
static uint32_t g_flash_cursor = 0;

/* Static Arena: 2 x 16KB Ping-Pong + 4KB Tile Buffer (strictly within 256KB SRAM budget) */
static int8_t  g_arena_a[16384];
static int8_t  g_arena_b[16384];
static uint8_t g_tile_buf[4096];
static int8_t  g_relu_lut[256];

typedef struct {
    const uint8_t *base;
    uint32_t       size;
    uint32_t       read_calls;
    uint32_t       bytes_read;
} sim_flash_handle_t;

static int sim_flash_read(void *fh, uint32_t offset, void *dst, uint32_t size) {
    sim_flash_handle_t *h = (sim_flash_handle_t *)fh;
    if (offset + size > h->size) return -1;
    memcpy(dst, h->base + offset, size);
    h->read_calls++;
    h->bytes_read += size;
    return 0;
}

static uint32_t lcg_state = 0x12345678u;
static int8_t rand_i8(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (int8_t)((lcg_state >> 24) - 128);
}

static uint32_t flash_alloc(uint32_t bytes) {
    uint32_t aligned = (g_flash_cursor + 3u) & ~3u;
    uint32_t off = aligned;
    g_flash_cursor = aligned + bytes;
    return off;
}

static uint32_t fnv1a_hash(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

/* Build a valid .enn model in g_sim_flash:
 *  T0: Conv1 weights [8, 3, 3, 1]  I8 per-channel
 *  T1: Conv1 bias    [8]           I32
 *  T2: Conv2 weights [16, 3, 3, 8] I8 per-channel
 *  T3: Conv2 bias    [16]          I32
 *  T4: FC1   weights [32, 64]      I4 block-interleaved (W4A8!)
 *  T5: FC1   bias    [32]          I32
 *  T6: FC2   weights [10, 32]      I8 per-tensor
 *  T7: FC2   bias    [10]          I32
 */
static void build_demo_enn(void) {
    memset(g_sim_flash, 0, sizeof(g_sim_flash));
    g_flash_cursor = 0;

    q_file_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = ENN_MAGIC_0;
    hdr.magic[1] = ENN_MAGIC_1;
    hdr.magic[2] = ENN_MAGIC_2;
    hdr.magic[3] = ENN_MAGIC_3;
    hdr.version = ENN_VERSION;
    hdr.tensor_count = 8;

    uint32_t hdr_off = flash_alloc(sizeof(q_file_header_t));
    uint32_t dir_off = flash_alloc(8 * sizeof(q_tensor_t));
    q_tensor_t t[8];
    memset(t, 0, sizeof(t));

    /* T0: Conv1 [8, 3, 3, 1] */
    {
        int oc = 8, kh = 3, kw = 3, ic = 1;
        uint32_t row_b = (uint32_t)((kh * kw * ic + 3) & ~3);
        t[0].offset = flash_alloc(oc * row_b);
        t[0].byte_size = oc * row_b;
        t[0].qparam_offset = flash_alloc(oc * sizeof(q_quant_t));
        t[0].dims[0] = oc; t[0].dims[1] = kh; t[0].dims[2] = kw; t[0].dims[3] = ic;
        t[0].dtype = Q_DTYPE_I8; t[0].per_channel = 1;
        for (int c = 0; c < oc; ++c) {
            int8_t *dst = (int8_t *)(g_sim_flash + t[0].offset + c * row_b);
            for (int i = 0; i < kh * kw * ic; ++i) dst[i] = rand_i8();
            q_quant_t qp = { .mult = 12000000 + c * 500000, .shift = 30, .zp = 0, .group_size = 0 };
            memcpy(g_sim_flash + t[0].qparam_offset + c * sizeof(q_quant_t), &qp, sizeof(qp));
        }
    }
    /* T1: Conv1 bias [8] */
    {
        t[1].offset = flash_alloc(8 * sizeof(int32_t));
        t[1].byte_size = 8 * sizeof(int32_t);
        t[1].dims[0] = 8; t[1].dtype = Q_DTYPE_I32;
        int32_t *b = (int32_t *)(g_sim_flash + t[1].offset);
        for (int c = 0; c < 8; ++c) b[c] = (c - 4) * 17;
    }
    /* T2: Conv2 [16, 3, 3, 8] */
    {
        int oc = 16, kh = 3, kw = 3, ic = 8;
        uint32_t row_b = (uint32_t)((kh * kw * ic + 3) & ~3);
        t[2].offset = flash_alloc(oc * row_b);
        t[2].byte_size = oc * row_b;
        t[2].qparam_offset = flash_alloc(oc * sizeof(q_quant_t));
        t[2].dims[0] = oc; t[2].dims[1] = kh; t[2].dims[2] = kw; t[2].dims[3] = ic;
        t[2].dtype = Q_DTYPE_I8; t[2].per_channel = 1;
        for (int c = 0; c < oc; ++c) {
            int8_t *dst = (int8_t *)(g_sim_flash + t[2].offset + c * row_b);
            for (int i = 0; i < kh * kw * ic; ++i) dst[i] = rand_i8();
            q_quant_t qp = { .mult = 9000000 + c * 200000, .shift = 31, .zp = 0, .group_size = 0 };
            memcpy(g_sim_flash + t[2].qparam_offset + c * sizeof(q_quant_t), &qp, sizeof(qp));
        }
    }
    /* T3: Conv2 bias [16] */
    {
        t[3].offset = flash_alloc(16 * sizeof(int32_t));
        t[3].byte_size = 16 * sizeof(int32_t);
        t[3].dims[0] = 16; t[3].dtype = Q_DTYPE_I32;
        int32_t *b = (int32_t *)(g_sim_flash + t[3].offset);
        for (int c = 0; c < 16; ++c) b[c] = (c - 8) * 31;
    }
    /* T4: FC1 [32, 64] W4A8 block-interleaved (2 blocks/row) */
    {
        int oc = 32, ic = 64;
        uint32_t row_b = 2 * sizeof(q_block_i4_t);
        t[4].offset = flash_alloc(oc * row_b);
        t[4].byte_size = oc * row_b;
        t[4].dims[0] = oc; t[4].dims[1] = ic; t[4].dims[2] = 1; t[4].dims[3] = 1;
        t[4].dtype = Q_DTYPE_I4; t[4].per_channel = 0;
        t[4].quant = (q_quant_t){ .mult = 18000000, .shift = 30, .zp = 0, .group_size = 32 };
        for (int c = 0; c < oc; ++c) {
            q_block_i4_t *blks = (q_block_i4_t *)(g_sim_flash + t[4].offset + c * row_b);
            for (int blk = 0; blk < 2; ++blk) {
                blks[blk].scale_q15 = (int16_t)(16384 + (c * 137 + blk * 771) % 12000);
                blks[blk].zp = 0;
                blks[blk].reserved = 0;
                for (int k = 0; k < 16; ++k) blks[blk].qs[k] = (uint8_t)rand_i8();
            }
        }
    }
    /* T5: FC1 bias [32] */
    {
        t[5].offset = flash_alloc(32 * sizeof(int32_t));
        t[5].byte_size = 32 * sizeof(int32_t);
        t[5].dims[0] = 32; t[5].dtype = Q_DTYPE_I32;
        int32_t *b = (int32_t *)(g_sim_flash + t[5].offset);
        for (int c = 0; c < 32; ++c) b[c] = (c - 16) * 5;
    }
    /* T6: FC2 [10, 32] W8A8 */
    {
        int oc = 10, ic = 32;
        uint32_t row_b = (uint32_t)((ic + 3) & ~3);
        t[6].offset = flash_alloc(oc * row_b);
        t[6].byte_size = oc * row_b;
        t[6].dims[0] = oc; t[6].dims[1] = ic; t[6].dims[2] = 1; t[6].dims[3] = 1;
        t[6].dtype = Q_DTYPE_I8; t[6].per_channel = 0;
        t[6].quant = (q_quant_t){ .mult = 15000000, .shift = 30, .zp = 0, .group_size = 0 };
        for (int c = 0; c < oc; ++c) {
            int8_t *dst = (int8_t *)(g_sim_flash + t[6].offset + c * row_b);
            for (int i = 0; i < ic; ++i) dst[i] = rand_i8();
        }
    }
    /* T7: FC2 bias [10] */
    {
        t[7].offset = flash_alloc(10 * sizeof(int32_t));
        t[7].byte_size = 10 * sizeof(int32_t);
        t[7].dims[0] = 10; t[7].dtype = Q_DTYPE_I32;
        int32_t *b = (int32_t *)(g_sim_flash + t[7].offset);
        for (int c = 0; c < 10; ++c) b[c] = c * 11 - 50;
    }

    for (int i = 0; i < 8; ++i) {
        q_tensor_set_clamp(&t[i], -128, 127);
    }

    memcpy(g_sim_flash + hdr_off, &hdr, sizeof(hdr));
    memcpy(g_sim_flash + dir_off, t, sizeof(t));
}

static int test_kernel_parity(void) {
    static int8_t  w8[259], x8[259];
    static uint8_t w4[130];
    for (int i = 0; i < 259; ++i) {
        w8[i] = rand_i8();
        x8[i] = rand_i8();
    }
    for (int i = 0; i < 130; ++i) w4[i] = (uint8_t)rand_i8();

    int lengths[] = { 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 64, 127, 256, 259 };
    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
        int len = lengths[i];
        int32_t a8 = q_dot_i8(w8, x8, len);
        int32_t r8 = q_dot_i8_ref(w8, x8, len);
        if (a8 != r8) {
            printf("FAIL q_dot_i8 len=%d: got=%d ref=%d\n", len, a8, r8);
            return -1;
        }
        int32_t a4 = q_dot_i4_i8(w4, x8, len);
        int32_t r4 = q_dot_i4_i8_ref(w4, x8, len);
        if (a4 != r4) {
            printf("FAIL q_dot_i4_i8 len=%d: got=%d ref=%d\n", len, a4, r4);
            return -1;
        }
        int32_t d4[4];
        q_dot4_i8(w8, w8, w8, w8, x8, len, d4);
        if (d4[0] != r8 || d4[1] != r8 || d4[2] != r8 || d4[3] != r8) {
            printf("FAIL q_dot4_i8 len=%d\n", len);
            return -1;
        }
    }

    /* Verify q_relu_i8 (SWAR zp=0 & general zp, aligned & unaligned) against LUT */
    int8_t zps[] = { 0, -17, 23 };
    for (size_t z = 0; z < sizeof(zps); ++z) {
        int8_t lut[256];
        q_lut_init_relu(lut, zps[z]);
        for (int off = 0; off < 4; ++off) {
            int8_t a[259], b[259];
            for (int i = 0; i < 259; ++i) a[i] = b[i] = (int8_t)(i - 128);
            q_relu_i8(a + off, 259 - off, zps[z]);
            q_lut_apply(b + off, 259 - off, lut);
            if (memcmp(a, b, 259) != 0) {
                printf("FAIL q_relu_i8 zp=%d off=%d\n", (int)zps[z], off);
                return -1;
            }
        }
    }

    /* Verify q_leaky_relu_i8 (shift=3 -> slope 0.125) */
    {
        int8_t lr[256];
        for (int i = 0; i < 256; ++i) lr[i] = (int8_t)(i - 128);
        q_leaky_relu_i8(lr, 256, 0, 3);
        for (int i = 0; i < 256; ++i) {
            int v = i - 128;
            int exp_v = (v < 0) ? (v >> 3) : v;
            if (lr[i] != (int8_t)exp_v) {
                printf("FAIL q_leaky_relu_i8 i=%d got=%d exp=%d\n", i, (int)lr[i], exp_v);
                return -1;
            }
        }
    }

    /* Verify pure-integer Q16 LUT initializers (Sigmoid, Tanh, SiLU, GELU) <= 1 LSB vs FP64 */
    {
        int8_t lut_sig[256], lut_tanh[256], lut_silu[256], lut_gelu[256];
        int32_t s_in = 3096;   /* ~6.0 / 127.0 in Q16 */
        int32_t s_unit = 516;  /* ~1.0 / 127.0 in Q16 */
        q_lut_init_sigmoid(lut_sig, s_in, 0, s_unit, 0);
        q_lut_init_tanh(lut_tanh, s_in, 0, s_unit, 0);
        q_lut_init_silu(lut_silu, s_in, 0, s_in, 0);
        q_lut_init_gelu(lut_gelu, s_in, 0, s_in, 0);

        double ds_in = (double)s_in / 65536.0;
        double ds_u  = (double)s_unit / 65536.0;
        for (int i = 0; i < 256; ++i) {
            double x = (double)(int8_t)(uint8_t)i * ds_in;
            double ref_sig  = 1.0 / (1.0 + exp(-x));
            double ref_tanh = tanh(x);
            double ref_silu = x / (1.0 + exp(-x));
            double ref_gelu = x / (1.0 + exp(-1.702 * x));
            int q_sig  = (int)llround(ref_sig  / ds_u);  if (q_sig  > 127) q_sig  = 127; if (q_sig  < -128) q_sig  = -128;
            int q_tanh = (int)llround(ref_tanh / ds_u);  if (q_tanh > 127) q_tanh = 127; if (q_tanh < -128) q_tanh = -128;
            int q_silu = (int)llround(ref_silu / ds_in); if (q_silu > 127) q_silu = 127; if (q_silu < -128) q_silu = -128;
            int q_gelu = (int)llround(ref_gelu / ds_in); if (q_gelu > 127) q_gelu = 127; if (q_gelu < -128) q_gelu = -128;
            if (abs((int)lut_sig[i]  - q_sig)  > 1 ||
                abs((int)lut_tanh[i] - q_tanh) > 1 ||
                abs((int)lut_silu[i] - q_silu) > 1 ||
                abs((int)lut_gelu[i] - q_gelu) > 1) {
                printf("FAIL LUT accuracy idx=%d x=%.3f sig=%d/%d tanh=%d/%d silu=%d/%d gelu=%d/%d\n",
                       i, x, lut_sig[i], q_sig, lut_tanh[i], q_tanh, lut_silu[i], q_silu, lut_gelu[i], q_gelu);
                return -1;
            }
        }
    }
    return 0;
}

int main(void) {
#if defined(EXIST_NN_USE_ARMV5TE) && (defined(__ARM_ARCH_5TE__) || defined(__ARM_ARCH_5TEJ__))
    const char *backend = "ARMv5TE-SMLABB-ASM";
#else
    const char *backend = "PURE-C-REF";
#endif
    printf("=== ExistNN MVP Verification (%s) ===\n", backend);

    if (test_kernel_parity() != 0) return 1;
    printf("[PASS] L1 kernel parity (q_dot_i8, q_dot4_i8 & q_dot_i4_i8 across 14 lengths)\n");

    build_demo_enn();
    sim_flash_handle_t fh = { g_sim_flash, g_flash_cursor, 0, 0 };
    q_ctx_t ctx = { &fh, sim_flash_read, g_tile_buf, sizeof(g_tile_buf), NULL };

    q_tensor_t tensors[16];
    uint16_t tcount = 0;
    int rc = q_enn_read_tensors(&ctx, tensors, 16, &tcount);
    if (rc != Q_OK || tcount != 8) {
        printf("FAIL .enn parse rc=%d count=%u\n", rc, tcount);
        return 1;
    }

    q_lut_init_relu(g_relu_lut, 0);

    /* Input: 28x28x1 grayscale image (784B) in arena_a */
    static int8_t g_input_copy[28 * 28];
    for (int i = 0; i < 28 * 28; ++i) g_input_copy[i] = g_arena_a[i] = rand_i8();

    /* Conv1: 28x28x1 -> 14x14x8 (stride=2, pad=1, 1568B -> arena_b) */
    rc = q_conv2d_stream(&ctx, &tensors[0], &tensors[1], g_arena_a, 28, 28, g_arena_b, 2, 1);
    if (rc != Q_OK) { printf("FAIL Conv1 rc=%d\n", rc); return 1; }
    q_lut_apply(g_arena_b, 14 * 14 * 8, g_relu_lut);

    /* Conv2: 14x14x8 -> 7x7x16 (stride=2, pad=1, 784B -> arena_a) */
    rc = q_conv2d_stream(&ctx, &tensors[2], &tensors[3], g_arena_b, 14, 14, g_arena_a, 2, 1);
    if (rc != Q_OK) { printf("FAIL Conv2 rc=%d\n", rc); return 1; }
    q_lut_apply(g_arena_a, 7 * 7 * 16, g_relu_lut);

    /* Take first 64 features -> FC1 (W4A8: 64 -> 32 -> arena_b) */
    rc = q_linear_stream(&ctx, &tensors[4], &tensors[5], g_arena_a, g_arena_b);
    if (rc != Q_OK) { printf("FAIL FC1(W4A8) rc=%d\n", rc); return 1; }
    q_lut_apply(g_arena_b, 32, g_relu_lut);

    /* FC2 (W8A8: 32 -> 10 -> arena_a) */
    rc = q_linear_stream(&ctx, &tensors[6], &tensors[7], g_arena_b, g_arena_a);
    if (rc != Q_OK) { printf("FAIL FC2(W8A8) rc=%d\n", rc); return 1; }

    uint32_t out_hash = fnv1a_hash(g_arena_a, 10);
    printf("[PASS] End-to-End Streaming CNN+W4A8+W8A8 completed\n");
    printf("  .enn image size  : %u bytes\n", g_flash_cursor);
    printf("  Flash read calls : %u calls (%u bytes total)\n", fh.read_calls, fh.bytes_read);
    printf("  Output logits[10]:");
    for (int i = 0; i < 10; ++i) printf(" %d", (int)g_arena_a[i]);
    printf("\n  Output FNV-1a    : 0x%08X\n", out_hash);

    /* Verify v0.3.0 zero-copy direct_base + fused ReLU (act_min/act_max) parity */
    ctx.direct_base = g_sim_flash;
    q_tensor_set_relu(&tensors[0], 0);
    q_tensor_set_relu(&tensors[2], 0);
    q_tensor_set_relu(&tensors[4], 0);
    memcpy(g_arena_a, g_input_copy, sizeof(g_input_copy));
    q_conv2d_stream(&ctx, &tensors[0], &tensors[1], g_arena_a, 28, 28, g_arena_b, 2, 1);
    q_conv2d_stream(&ctx, &tensors[2], &tensors[3], g_arena_b, 14, 14, g_arena_a, 2, 1);
    q_linear_stream(&ctx, &tensors[4], &tensors[5], g_arena_a, g_arena_b);
    q_linear_stream(&ctx, &tensors[6], &tensors[7], g_arena_b, g_arena_a);
    uint32_t zc_hash = fnv1a_hash(g_arena_a, 10);
    if (zc_hash != out_hash) {
        printf("FAIL zero-copy + fused-ReLU hash mismatch: 0x%08X != 0x%08X\n", zc_hash, out_hash);
        return 1;
    }
    printf("[PASS] Zero-copy + fused-ReLU parity (FNV-1a: 0x%08X)\n", zc_hash);
    return 0;
}
