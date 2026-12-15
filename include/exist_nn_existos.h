#ifndef EXIST_NN_EXISTOS_H
#define EXIST_NN_EXISTOS_H

/*
 * ExistNN Optional ExistOS Platform & System Tuning Header
 *
 * Provides ExistOS LLAPI / LittleFS SWI bindings, Flash-streaming adapter,
 * DVFS performance tuning, and optional bare-metal CRT (4x word memcpy/memset).
 *
 * Usage:
 *   #define EXIST_NN_EXISTOS_CRT   // optional: provide 4x-word memcpy/memset + _start -> app_main()
 *   #include "exist_nn_existos.h"
 */

#include "exist_nn.h"
#include <stdint.h>
#include <stddef.h>

/* ExistOS2 LittleFS fobj_sz is 2,144 B on real HP 39gII hardware; allocate >= 2560 B */
#define EXISTOS_FOBJ_SIZE 2560

/* --- ExistOS LLAPI SWI Bindings --- */
static inline void llapi_delay_ms(uint32_t ms) {
    register uint32_t r0 __asm__("r0") = ms;
    __asm__ volatile ("swi #0xD701" : "+r"(r0) :: "memory");
}
static inline void llapi_putc(char c) {
    register uint32_t r0 __asm__("r0") = (uint32_t)(uint8_t)c;
    __asm__ volatile ("swi #0xD702" : "+r"(r0) :: "memory");
}
static inline uint32_t llapi_get_ram_size(void) {
    register uint32_t r0 __asm__("r0") = 0;
    __asm__ volatile ("swi #0xD703" : "=r"(r0) :: "memory");
    return r0;
}
static inline uint32_t llapi_get_tick_ms(void) {
    register uint32_t r0 __asm__("r0") = 0;
    __asm__ volatile ("swi #0xD704" : "=r"(r0) :: "memory");
    return r0;
}
static inline uint32_t llapi_get_tick_us(void) {
    register uint32_t r0 __asm__("r0") = 0;
    __asm__ volatile ("swi #0xD705" : "=r"(r0) :: "memory");
    return r0;
}
static inline void llapi_disp_clean(uint8_t color) {
    register uint32_t r0 __asm__("r0") = color;
    __asm__ volatile ("swi #0xD70F" : "+r"(r0) :: "memory");
}
static inline void llapi_disp_put_kstring(uint32_t x, uint32_t y, const char *s, uint8_t fg, uint8_t bg) {
    register uint32_t r0 __asm__("r0") = x;
    register uint32_t r1 __asm__("r1") = y;
    register uint32_t r2 __asm__("r2") = (uint32_t)s;
    register uint32_t r3 __asm__("r3") = ((uint32_t)fg << 16) | (uint32_t)bg;
    __asm__ volatile ("swi #0xD70E" : "+r"(r0) : "r"(r1), "r"(r2), "r"(r3) : "memory");
}
static inline void llapi_set_perf_level(uint32_t lvl) {
    register uint32_t r0 __asm__("r0") = lvl;
    __asm__ volatile ("swi #0xD7AA" : "+r"(r0) :: "memory");
}
static inline void llapi_exit(void) {
    __asm__ volatile ("swi #0xD7A1" ::: "memory");
}

/* --- ExistOS LittleFS SWI Bindings --- */
static inline int ll_fs_get_fobj_sz(void) {
    register uint32_t r0 __asm__("r0") = 0;
    __asm__ volatile ("swi #0xEE8E" : "=r"(r0) :: "memory");
    return (int)r0;
}
static inline int ll_fs_open(void *fobj, const char *path, int flags) {
    register uint32_t r0 __asm__("r0") = (uint32_t)fobj;
    register uint32_t r1 __asm__("r1") = (uint32_t)path;
    register uint32_t r2 __asm__("r2") = (uint32_t)flags;
    __asm__ volatile ("swi #0xEE7B" : "+r"(r0) : "r"(r1), "r"(r2) : "memory");
    return (int)r0;
}
static inline int ll_fs_close(void *fobj) {
    register uint32_t r0 __asm__("r0") = (uint32_t)fobj;
    __asm__ volatile ("swi #0xEE7C" : "+r"(r0) :: "memory");
    return (int)r0;
}
static inline int ll_fs_read(void *fobj, void *dst, uint32_t size) {
    register uint32_t r0 __asm__("r0") = (uint32_t)fobj;
    register uint32_t r1 __asm__("r1") = (uint32_t)dst;
    register uint32_t r2 __asm__("r2") = size;
    __asm__ volatile ("swi #0xEE7E" : "+r"(r0) : "r"(r1), "r"(r2) : "memory");
    return (int)r0;
}
static inline int ll_fs_seek(void *fobj, int offset, int whence) {
    register uint32_t r0 __asm__("r0") = (uint32_t)fobj;
    register uint32_t r1 __asm__("r1") = (uint32_t)offset;
    register uint32_t r2 __asm__("r2") = (uint32_t)whence;
    __asm__ volatile ("swi #0xEE80" : "+r"(r0) : "r"(r1), "r"(r2) : "memory");
    return (int)r0;
}

/* --- ExistOS System Tuning & Flash-Streaming Adapter --- */
static inline void existos_perf_max(void) {
    /* On HP 39gII ExistOS2, level 0 locks highest CPU clock (~134 MHz) */
    llapi_set_perf_level(0);
    llapi_delay_ms(20);
}

static inline int q_existos_read_flash(void *fh, uint32_t offset, void *dst, uint32_t size) {
    if (ll_fs_seek(fh, (int)offset, 0) < 0) return -1;
    return (ll_fs_read(fh, dst, size) == (int)size) ? 0 : -1;
}

static inline void q_ctx_init_existos_flash(q_ctx_t *ctx, void *fobj,
                                            uint8_t *tile_buf, uint32_t tile_size) {
    q_ctx_init_stream(ctx, fobj, q_existos_read_flash, tile_buf, tile_size);
}

/* --- Optional Bare-Metal CRT (-nostdlib): 4x Word memcpy/memset + _start --- */
#ifdef EXIST_NN_EXISTOS_CRT
extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss;
static void app_main(void);

void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    uint32_t v = (uint8_t)c;
    v |= v << 8; v |= v << 16;
    while (n >= 4 && ((uintptr_t)p & 3) == 0) { *(uint32_t *)p = v; p += 4; n -= 4; }
    while (n--) *p++ = (uint8_t)c;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if ((((uintptr_t)d | (uintptr_t)s) & 3) == 0) {
        while (n >= 16) {
            uint32_t *dw = (uint32_t *)d;
            const uint32_t *sw = (const uint32_t *)s;
            dw[0] = sw[0]; dw[1] = sw[1]; dw[2] = sw[2]; dw[3] = sw[3];
            d += 16; s += 16; n -= 16;
        }
        while (n >= 4) { *(uint32_t *)d = *(const uint32_t *)s; d += 4; s += 4; n -= 4; }
    }
    while (n--) *d++ = *s++;
    return dst;
}

__attribute__((section(".text.startup")))
void _start(void) {
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    for (uint32_t *p = &_sbss; p < &_ebss; ++p) *p = 0;
    app_main();
    for (;;) {}
}
#endif /* EXIST_NN_EXISTOS_CRT */

#endif /* EXIST_NN_EXISTOS_H */
