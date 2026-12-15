#define EXIST_NN_EXISTOS_CRT
#include "exist_nn_existos.h"
#include "../common/bench_util.h"

/* Static zero-malloc buffers (~198 KB total .bss, fits in 256 KB linker budget) */
static uint8_t g_fobj_model[EXISTOS_FOBJ_SIZE] __attribute__((aligned(8)));
static uint8_t g_fobj_data[EXISTOS_FOBJ_SIZE]  __attribute__((aligned(8)));
static int8_t  g_arena_a[14336]                __attribute__((aligned(8))); /* >= 28*28*16 = 12,544 B */
static int8_t  g_arena_b[14336]                __attribute__((aligned(8)));
static uint8_t g_tile_buf[8192]                __attribute__((aligned(8))); /* 8 KB tile -> multi-tile Conv3 & FC1 */
static uint8_t g_model_ram[160000]             __attribute__((aligned(8))); /* Holds W4A8 (~151 KB) in RAM ZeroCopy */
static int8_t  g_silu_lut[256]                 __attribute__((aligned(4))); /* Zero-float Q16 SiLU LUT for FC1 */

#define EMNIST_FC1_SILU_SCALE_Q16 5680

static const char *const k_layer_names[7] = { "C1", "P1", "C2", "P2", "C3", "FC1", "FC2" };

/* EMNIST Letters CNN:
 *   Conv1(3x3,1->16,s1,p1) -> ReLU -> Pool2x2 -> 14x14x16
 *   Conv2(3x3,16->32,s1,p1) -> ReLU -> Pool2x2 -> 7x7x32
 *   Conv3(3x3,32->48,s2,p1) -> ReLU -> 4x4x48 (768)
 *   FC1(768->256) -> ReLU
 *   FC2(256->26)
 */
static void run_emnist_timed(q_ctx_t *ctx, const q_tensor_t *t, uint32_t us[7]) {
    uint32_t t0, t1;

    /* ReLU is fused into Conv1/Conv2/Conv3/FC1 requantization via q_tensor_set_relu() */
    t0 = llapi_get_tick_us();
    q_conv2d_stream(ctx, &t[0], &t[1], g_arena_a, 28, 28, g_arena_b, 1, 1);
    t1 = llapi_get_tick_us(); if (us) us[0] = t1 - t0; t0 = t1;

    q_maxpool2x2_nhwc(g_arena_b, 28, 28, 16, g_arena_a);
    t1 = llapi_get_tick_us(); if (us) us[1] = t1 - t0; t0 = t1;

    q_conv2d_stream(ctx, &t[2], &t[3], g_arena_a, 14, 14, g_arena_b, 1, 1);
    t1 = llapi_get_tick_us(); if (us) us[2] = t1 - t0; t0 = t1;

    q_maxpool2x2_nhwc(g_arena_b, 14, 14, 32, g_arena_a);
    t1 = llapi_get_tick_us(); if (us) us[3] = t1 - t0; t0 = t1;

    q_conv2d_stream(ctx, &t[4], &t[5], g_arena_a, 7, 7, g_arena_b, 2, 1);
    t1 = llapi_get_tick_us(); if (us) us[4] = t1 - t0; t0 = t1;

    q_linear_stream(ctx, &t[6], &t[7], g_arena_b, g_arena_a);
    q_lut_apply(g_arena_a, 256, g_silu_lut);
    t1 = llapi_get_tick_us(); if (us) us[5] = t1 - t0; t0 = t1;

    q_linear_stream(ctx, &t[8], &t[9], g_arena_a, g_arena_b);
    t1 = llapi_get_tick_us(); if (us) us[6] = t1 - t0;
}

static uint32_t eval_dataset(const char *tag, q_ctx_t *ctx, const q_tensor_t *t,
                             uint32_t n, int *out_corr, uint32_t l_us[7]) {
    ll_fs_seek(g_fobj_data, 4, 0);
    int corr = 0;
    uint32_t t0 = llapi_get_tick_ms();
    for (uint32_t s = 0; s < n; ++s) {
        uint8_t label = 0;
        ll_fs_read(g_fobj_data, g_arena_a, 784);
        ll_fs_read(g_fobj_data, &label, 1);
        run_emnist_timed(ctx, t, (s == 0) ? l_us : NULL);
        int best = q_argmax_i8(g_arena_b, 26);
        if (best == (int)label) corr++;
        if (s == 0) {
            bench_puts(tag); bench_puts(" Sample[0] logits[:10]:");
            for (int k = 0; k < 10; ++k) { llapi_putc(' '); bench_put_i32(g_arena_b[k]); }
            bench_puts(" | pred="); llapi_putc((char)('A' + best));
            bench_puts(" label="); llapi_putc((char)('A' + label)); bench_puts("\n");
        }
    }
    uint32_t dt_ms = llapi_get_tick_ms() - t0;
    *out_corr = corr;
    bench_puts("["); bench_puts(tag); bench_puts("] "); bench_put_u32(n);
    bench_puts(" imgs: "); bench_put_u32(dt_ms);
    bench_puts(" ms ("); bench_put_u32(dt_ms / n); bench_puts(" ms/img) acc=");
    bench_put_i32(corr); bench_puts("/"); bench_put_u32(n); bench_puts("\n");
    bench_print_layers(tag, k_layer_names, l_us, 7);
    return dt_ms;
}

static void app_main(void) {
    existos_perf_max();
    q_lut_init_silu(g_silu_lut, EMNIST_FC1_SILU_SCALE_Q16, 0, EMNIST_FC1_SILU_SCALE_Q16, 0);

    llapi_disp_clean(255);
    bench_lcd_line(0, "ExistNN EMNIST A-Z");
    bench_lcd_line(1, "221K params / 26 cls");
    bench_lcd_line(2, "Running stress test..");

    bench_puts("\n=== ExistNN EMNIST Letters (26-class A-Z, 221K params, 1.44M MACs) ===\n");

    if (bench_open_compat(g_fobj_data, "/emnist100.bin", "emnist100.bin") != 0) {
        bench_puts("[FAIL] open emnist100.bin\n");
        llapi_exit();
        return;
    }
    uint32_t num_samples = 0;
    ll_fs_read(g_fobj_data, &num_samples, 4);
    if (num_samples == 0 || num_samples > 100) num_samples = 100;

    /* 1. W8A8 (~225 KB) pure Flash-Stream (100 images) */
    uint32_t w8_ms = 0, l_w8[7] = {0};
    int corr_w8 = 0;
    if (bench_open_compat(g_fobj_model, "/emnist_w8a8.enn", "emnist_w8a8.enn") == 0) {
        q_ctx_t ctx_w8;
        q_ctx_init_existos_flash(&ctx_w8, g_fobj_model, g_tile_buf, sizeof(g_tile_buf));
        q_tensor_t tw8[12];
        uint16_t tc = 0;
        if (q_enn_read_tensors(&ctx_w8, tw8, 12, &tc) == Q_OK && tc == 10) {
            w8_ms = eval_dataset("W8A8-Flash", &ctx_w8, tw8, num_samples, &corr_w8, l_w8);
        } else {
            bench_puts("[FAIL] parse emnist_w8a8.enn\n");
        }
        ll_fs_close(g_fobj_model);
    } else {
        bench_puts("[FAIL] open emnist_w8a8.enn\n");
    }
    llapi_delay_ms(40);

    /* 2. W4A8-FC1 (~151 KB) Flash-Stream + RAM ZeroCopy */
    uint32_t w4f_ms = 0, w4r_ms = 0, l_w4f[7] = {0}, l_w4r[7] = {0};
    int corr_w4f = 0, corr_w4r = 0;
    if (bench_open_compat(g_fobj_model, "/emnist_w4a8.enn", "emnist_w4a8.enn") == 0) {
        q_ctx_t ctx_w4f, ctx_w4r;
        q_ctx_init_existos_flash(&ctx_w4f, g_fobj_model, g_tile_buf, sizeof(g_tile_buf));
        q_tensor_t tw4[12];
        uint16_t tc = 0;
        if (q_enn_read_tensors(&ctx_w4f, tw4, 12, &tc) == Q_OK && tc == 10) {
            w4f_ms = eval_dataset("W4A8-Flash", &ctx_w4f, tw4, num_samples, &corr_w4f, l_w4f);

            ll_fs_seek(g_fobj_model, 0, 0);
            int rd = ll_fs_read(g_fobj_model, g_model_ram, sizeof(g_model_ram));
            bench_puts("Loaded W4A8 into RAM: "); bench_put_i32(rd); bench_puts(" B\n");
            q_ctx_init_ram(&ctx_w4r, g_model_ram);
            w4r_ms = eval_dataset("W4A8-RAM0C", &ctx_w4r, tw4, num_samples, &corr_w4r, l_w4r);
        } else {
            bench_puts("[FAIL] parse emnist_w4a8.enn\n");
        }
        ll_fs_close(g_fobj_model);
    } else {
        bench_puts("[FAIL] open emnist_w4a8.enn\n");
    }

    /* Render summary on HP 39gII LCD */
    bench_sbuf_t sb;
    llapi_disp_clean(255);
    bench_lcd_line(0, "EMNIST A-Z (221K/26c)");

    bench_sb_init(&sb); bench_sb_str(&sb, "W8 Flash: "); bench_sb_u32(&sb, w8_ms / num_samples);
    bench_sb_str(&sb, "ms "); bench_sb_u32(&sb, (uint32_t)corr_w8); bench_sb_str(&sb, "/100");
    bench_lcd_line(1, sb.buf);

    bench_sb_init(&sb); bench_sb_str(&sb, "W4 Flash: "); bench_sb_u32(&sb, w4f_ms / num_samples);
    bench_sb_str(&sb, "ms "); bench_sb_u32(&sb, (uint32_t)corr_w4f); bench_sb_str(&sb, "/100");
    bench_lcd_line(2, sb.buf);

    bench_sb_init(&sb); bench_sb_str(&sb, "W4 RAM0C: "); bench_sb_u32(&sb, w4r_ms / num_samples);
    bench_sb_str(&sb, "ms "); bench_sb_u32(&sb, (uint32_t)corr_w4r); bench_sb_str(&sb, "/100");
    bench_lcd_line(3, sb.buf);

    bench_lcd_line(4, "FC1 W8/W4F/W4R us:");

    bench_sb_init(&sb); bench_sb_u32(&sb, l_w8[5] / 1000u); bench_sb_str(&sb, "m / ");
    bench_sb_u32(&sb, l_w4f[5] / 1000u); bench_sb_str(&sb, "m / ");
    bench_sb_u32(&sb, l_w4r[5] / 1000u); bench_sb_str(&sb, "ms");
    bench_lcd_line(5, sb.buf);

    bench_lcd_line(6, "Status: EMNIST OK");

    bench_puts("=== EMNIST BENCHMARK COMPLETE ===\n");
    ll_fs_close(g_fobj_data);
    for (int i = 0; i < 40; ++i) llapi_delay_ms(100);
    llapi_exit();
}
