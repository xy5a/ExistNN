#ifndef EXAMPLES_BENCH_UTIL_H
#define EXAMPLES_BENCH_UTIL_H

/*
 * Common output formatting, LCD display, and layer profiling utilities
 * for ExistNN ExistOS example applications.
 */

#include "exist_nn_existos.h"

static inline int bench_open_compat(void *fobj, const char *p1, const char *p2) {
    if (ll_fs_open(fobj, p1, 0) == 0) return 0;
    return ll_fs_open(fobj, p2, 0);
}

/* --- Serial Output Formatting --- */
static inline void bench_puts(const char *s) {
    while (*s) llapi_putc(*s++);
}

static inline void bench_put_u32(uint32_t u) {
    char buf[16];
    int i = 0;
    if (u == 0) { llapi_putc('0'); return; }
    while (u > 0) { buf[i++] = (char)('0' + (u % 10u)); u /= 10u; }
    while (i--) llapi_putc(buf[i]);
}

static inline void bench_put_i32(int32_t v) {
    if (v < 0) {
        llapi_putc('-');
        bench_put_u32((uint32_t)(-(v + 1)) + 1u);
    } else {
        bench_put_u32((uint32_t)v);
    }
}

/* --- LCD String Buffer & Line Helper --- */
typedef struct {
    char buf[48];
    int  len;
} bench_sbuf_t;

static inline void bench_sb_init(bench_sbuf_t *sb) {
    sb->len = 0;
    sb->buf[0] = 0;
}

static inline void bench_sb_putc(bench_sbuf_t *sb, char c) {
    if (sb->len < 46) {
        sb->buf[sb->len++] = c;
        sb->buf[sb->len] = 0;
    }
}

static inline void bench_sb_str(bench_sbuf_t *sb, const char *s) {
    while (*s && sb->len < 46) sb->buf[sb->len++] = *s++;
    sb->buf[sb->len] = 0;
}

static inline void bench_sb_u32(bench_sbuf_t *sb, uint32_t u) {
    char tmp[12];
    int i = 0;
    if (u == 0) { bench_sb_str(sb, "0"); return; }
    while (u > 0) { tmp[i++] = (char)('0' + (u % 10u)); u /= 10u; }
    while (i-- && sb->len < 46) sb->buf[sb->len++] = tmp[i];
    sb->buf[sb->len] = 0;
}

static inline void bench_sb_i32(bench_sbuf_t *sb, int32_t v) {
    if (v < 0) {
        bench_sb_putc(sb, '-');
        bench_sb_u32(sb, (uint32_t)(-(v + 1)) + 1u);
    } else {
        bench_sb_u32(sb, (uint32_t)v);
    }
}

static inline void bench_lcd_line(int row, const char *s) {
    llapi_disp_put_kstring(4, (uint32_t)(row * 16 + 4), s, 0, 255);
}

/* --- Layer Profiling Helper --- */
static inline void bench_print_layers(const char *tag, const char *const *names,
                                      const uint32_t *us, int count) {
    bench_puts("  Layers us ("); bench_puts(tag); bench_puts("):");
    for (int i = 0; i < count; ++i) {
        llapi_putc(' ');
        bench_puts(names[i]);
        llapi_putc('=');
        bench_put_u32(us[i]);
    }
    bench_puts("\n");
}

#endif /* EXAMPLES_BENCH_UTIL_H */
