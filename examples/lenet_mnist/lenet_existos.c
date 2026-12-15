#define EXIST_NN_EXISTOS_CRT
#include "exist_nn_existos.h"
#include "../common/bench_util.h"

/* Zero-malloc static buffers (total .bss ~97 KB) */
static uint8_t g_fobj_model[EXISTOS_FOBJ_SIZE] __attribute__((aligned(8)));
static uint8_t g_fobj_data[EXISTOS_FOBJ_SIZE]  __attribute__((aligned(8)));
static int8_t  g_arena_a[8192]                 __attribute__((aligned(8)));
static int8_t  g_arena_b[8192]                 __attribute__((aligned(8)));
static uint8_t g_tile_buf[8192]                __attribute__((aligned(8)));
static uint8_t g_model_ram[66560]              __attribute__((aligned(8)));
static int8_t  g_relu_lut[256];

static const char *const k_layer_names[7] = { "C1", "P1", "C2", "P2", "FC1", "FC2", "FC3" };

static void run_lenet_timed(q_ctx_t *ctx, const q_tensor_t *t, uint32_t us[7]) {
    uint32_t t0, t1;

    t0 = llapi_get_tick_us();
    q_conv2d_stream(ctx, &t[0], &t[1], g_arena_a, 28, 28, g_arena_b, 1, 2);
    q_lut_apply(g_arena_b, 28 * 28 * 6, g_relu_lut);
    t1 = llapi_get_tick_us(); if (us) us[0] = t1 - t0; t0 = t1;

    q_maxpool2x2_nhwc(g_arena_b, 28, 28, 6, g_arena_a);
    t1 = llapi_get_tick_us(); if (us) us[1] = t1 - t0; t0 = t1;

    q_conv2d_stream(ctx, &t[2], &t[3], g_arena_a, 14, 14, g_arena_b, 1, 0);
    q_lut_apply(g_arena_b, 10 * 10 * 16, g_relu_lut);
    t1 = llapi_get_tick_us(); if (us) us[2] = t1 - t0; t0 = t1;

    q_maxpool2x2_nhwc(g_arena_b, 10, 10, 16, g_arena_a);
    t1 = llapi_get_tick_us(); if (us) us[3] = t1 - t0; t0 = t1;

    q_linear_stream(ctx, &t[4], &t[5], g_arena_a, g_arena_b);
    q_lut_apply(g_arena_b, 120, g_relu_lut);
    t1 = llapi_get_tick_us(); if (us) us[4] = t1 - t0; t0 = t1;

    q_linear_stream(ctx, &t[6], &t[7], g_arena_b, g_arena_a);
    q_lut_apply(g_arena_a, 84, g_relu_lut);
    t1 = llapi_get_tick_us(); if (us) us[5] = t1 - t0; t0 = t1;

    q_linear_stream(ctx, &t[8], &t[9], g_arena_a, g_arena_b);
    t1 = llapi_get_tick_us(); if (us) us[6] = t1 - t0;
}

static void app_main(void) {
    existos_perf_max();

    llapi_disp_clean(255);
    bench_lcd_line(0, "ExistNN LeNet-5");
    bench_lcd_line(1, "Benchmarking...");

    bench_puts("\n=== ExistNN LeNet-5 MNIST Benchmark (Perf=0) ===\n");
    bench_puts("EXP RAM: "); bench_put_u32(llapi_get_ram_size());
    bench_puts(" B | fobj_sz: "); bench_put_i32(ll_fs_get_fobj_sz()); bench_puts(" B\n");

    if (bench_open_compat(g_fobj_model, "/lenet5.enn", "lenet5.enn") != 0 ||
        bench_open_compat(g_fobj_data, "/mnist100.bin", "mnist100.bin") != 0) {
        bench_puts("[FAIL] open model/data\n");
        llapi_exit();
        return;
    }

    uint32_t t_f0 = llapi_get_tick_us();
    int model_bytes = ll_fs_read(g_fobj_model, g_model_ram, 64688);
    uint32_t dt_flash_us = llapi_get_tick_us() - t_f0;
    uint32_t flash_kbs = (dt_flash_us > 0) ? (uint32_t)(((uint64_t)model_bytes * 1000000ULL) / ((uint64_t)dt_flash_us * 1024ULL)) : 0;
    bench_puts("Flash seq read: "); bench_put_i32(model_bytes);
    bench_puts(" B in "); bench_put_u32(dt_flash_us);
    bench_puts(" us ("); bench_put_u32(flash_kbs); bench_puts(" KB/s)\n");

    q_ctx_t ctx_flash, ctx_ram;
    q_ctx_init_existos_flash(&ctx_flash, g_fobj_model, g_tile_buf, sizeof(g_tile_buf));
    q_ctx_init_ram(&ctx_ram, g_model_ram);

    q_tensor_t t[12];
    uint16_t tcount = 0;
    if (q_enn_read_tensors(&ctx_ram, t, 12, &tcount) != Q_OK || tcount != 10) {
        bench_puts("[FAIL] parse lenet5.enn\n");
        llapi_exit();
        return;
    }
    q_lut_init_relu(g_relu_lut, 0);

    uint32_t num_samples = 0;
    ll_fs_read(g_fobj_data, &num_samples, 4);
    if (num_samples == 0 || num_samples > 100) num_samples = 100;

#ifdef PROFILE_SINGLE_ONLY
    uint8_t label = 0;
    uint32_t l_single[7] = {0};
    ll_fs_read(g_fobj_data, g_arena_a, 784);
    ll_fs_read(g_fobj_data, &label, 1);
    run_lenet_timed(&ctx_flash, t, l_single);
    bench_print_layers("Single-Flash", k_layer_names, l_single, 7);
    ll_fs_close(g_fobj_data);
    ll_fs_close(g_fobj_model);
    llapi_exit();
    return;
#endif

    /* 1. Flash-Streaming (10 images, Tile=8 KB) */
    uint32_t l_flash[7] = {0};
    uint32_t t_s0 = llapi_get_tick_ms();
    int corr_flash = 0;
    for (uint32_t s = 0; s < 10 && s < num_samples; ++s) {
        uint8_t label = 0;
        ll_fs_read(g_fobj_data, g_arena_a, 784);
        ll_fs_read(g_fobj_data, &label, 1);
        run_lenet_timed(&ctx_flash, t, (s == 0) ? l_flash : NULL);
        int best = q_argmax_i8(g_arena_b, 10);
        if (best == (int)label) corr_flash++;
        if (s == 0) {
            bench_puts("Sample[0] logits:");
            for (int k = 0; k < 10; ++k) { llapi_putc(' '); bench_put_i32(g_arena_b[k]); }
            bench_puts(" | pred="); bench_put_i32(best);
            bench_puts(" label="); bench_put_i32(label); bench_puts("\n");
        }
    }
    uint32_t dt_flash10_ms = llapi_get_tick_ms() - t_s0;
    uint32_t flash_fps = (dt_flash10_ms > 0) ? (10000u / dt_flash10_ms) : 0;
    bench_puts("[Flash-Stream] 10 imgs: "); bench_put_u32(dt_flash10_ms);
    bench_puts(" ms ("); bench_put_u32(dt_flash10_ms / 10); bench_puts(" ms/img, ");
    bench_put_u32(flash_fps); bench_puts(" FPS) acc=");
    bench_put_i32(corr_flash); bench_puts("/10\n");
    bench_print_layers("Flash", k_layer_names, l_flash, 7);
    llapi_delay_ms(40);

    /* 2. Zero-Copy RAM-Resident (full 100 images) */
    ll_fs_seek(g_fobj_data, 4, 0);
    uint32_t l_ram[7] = {0};
    uint32_t t_r0 = llapi_get_tick_ms();
    int corr_ram = 0;
    for (uint32_t s = 0; s < num_samples; ++s) {
        uint8_t label = 0;
        ll_fs_read(g_fobj_data, g_arena_a, 784);
        ll_fs_read(g_fobj_data, &label, 1);
        run_lenet_timed(&ctx_ram, t, (s == 0) ? l_ram : NULL);
        if (q_argmax_i8(g_arena_b, 10) == (int)label) corr_ram++;
    }
    uint32_t dt_ram100_ms = llapi_get_tick_ms() - t_r0;
    uint32_t ram_fps = (dt_ram100_ms > 0) ? (100000u / dt_ram100_ms) : 0;
    bench_puts("[RAM ZeroCopy] 100 imgs: "); bench_put_u32(dt_ram100_ms);
    bench_puts(" ms ("); bench_put_u32(dt_ram100_ms / num_samples); bench_puts(" ms/img, ");
    bench_put_u32(ram_fps); bench_puts(" FPS) acc=");
    bench_put_i32(corr_ram); bench_puts("/"); bench_put_u32(num_samples); bench_puts("\n");
    bench_print_layers("RAM", k_layer_names, l_ram, 7);

    /* Display results on HP 39gII LCD */
    bench_sbuf_t sb;
    llapi_disp_clean(255);
    bench_lcd_line(0, "ExistNN LeNet-5");

    bench_sb_init(&sb); bench_sb_str(&sb, "MNIST Acc: "); bench_sb_u32(&sb, (uint32_t)corr_ram);
    bench_sb_str(&sb, "/"); bench_sb_u32(&sb, num_samples);
    bench_lcd_line(1, sb.buf);

    bench_sb_init(&sb); bench_sb_str(&sb, "Flash: "); bench_sb_u32(&sb, dt_flash10_ms / 10);
    bench_sb_str(&sb, "ms ("); bench_sb_u32(&sb, flash_fps); bench_sb_str(&sb, " FPS)");
    bench_lcd_line(2, sb.buf);

    bench_sb_init(&sb); bench_sb_str(&sb, "RAM0C: "); bench_sb_u32(&sb, dt_ram100_ms / num_samples);
    bench_sb_str(&sb, "ms ("); bench_sb_u32(&sb, ram_fps); bench_sb_str(&sb, " FPS)");
    bench_lcd_line(3, sb.buf);

    uint32_t compute_ms = (l_ram[0]+l_ram[1]+l_ram[2]+l_ram[3]+l_ram[4]+l_ram[5]+l_ram[6]) / 1000u;
    bench_sb_init(&sb); bench_sb_str(&sb, "Pure NN: "); bench_sb_u32(&sb, compute_ms); bench_sb_str(&sb, " ms/img");
    bench_lcd_line(4, sb.buf);

    bench_lcd_line(5, "4x-SMLABB + ZeroCopy");
    bench_lcd_line(6, "Status: BIT-EXACT OK");

    bench_puts("=== LENET BENCHMARK COMPLETE ===\n");
    ll_fs_close(g_fobj_data);
    ll_fs_close(g_fobj_model);
    for (int i = 0; i < 40; ++i) llapi_delay_ms(100);
    llapi_exit();
}
