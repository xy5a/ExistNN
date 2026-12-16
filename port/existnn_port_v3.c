/*
 * ExistNN Platform Port for ExistOS v3 (HP 39gII, ExistOS.sys / FreeRTOS)
 *
 * - File IO         : FatFs (f_open / f_read / f_lseek / f_close)
 * - Weight buffers  : Prefer OSLoader 96 KB physical SRAM scratchpad
 *                     (ll_mem_scratch_acquire / ll_mem_scratch_release) for
 *                     zero ZRAM / zero swap overhead; fall back to ZRAM-safe
 *                     malloc only when physical & virtual headroom >= 48 KB;
 *                     otherwise return NULL so caller falls back to Flash-Stream.
 * - General free    : ll_mem_discard() on full 1 KB interior pages + zero edges
 *                     before free() to avoid ZRAM leaks.
 * - Timing          : ll_get_time_ms()
 */

#include "existnn_port.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ff.h"
#include "sys_llapi.h"

extern size_t   getTotalHeapCapacity(void);
extern uint32_t getHeapAllocateSize(void);

#define V3_ZRAM_SAFETY_MARGIN (48U * 1024U)

struct enn_port_file {
    FIL      fp;
    uint32_t cur_pos;
    uint32_t file_size;
    uint8_t  is_open;
};

static bool g_v3_scratch_in_use = false;

static void v3_zram_discard_free(void *ptr, size_t sz) {
    if (!ptr) return;
    if (sz > 0U) {
        uintptr_t p = (uintptr_t)ptr;
        uint32_t disc = ll_mem_discard((uint32_t)p, (uint32_t)sz);
        if (disc == (uint32_t)-1) {
            memset(ptr, 0, sz);
        } else {
            uintptr_t start_pg = (p + 1023U) & ~(uintptr_t)1023U;
            uintptr_t end_pg   = (p + sz) & ~(uintptr_t)1023U;
            if (start_pg >= end_pg) {
                memset(ptr, 0, sz);
            } else {
                if (start_pg > p) memset((void *)p, 0, start_pg - p);
                if ((p + sz) > end_pg) memset((void *)end_pg, 0, (p + sz) - end_pg);
            }
        }
    }
    free(ptr);
}

static bool v3_can_alloc_zram_weights(uint32_t size) {
    if (size == 0U) return false;
    size_t cap = getTotalHeapCapacity();
    uint32_t used = getHeapAllocateSize();
    uint32_t vfree = (cap > (size_t)used) ? (uint32_t)(cap - (size_t)used) : 0U;
    if (vfree < size + V3_ZRAM_SAFETY_MARGIN) return false;

    uint32_t phy_free = 0U, phy_total = 0U;
    (void)ll_mem_phy_info(&phy_free, &phy_total);
    return (phy_free >= size + V3_ZRAM_SAFETY_MARGIN);
}

enn_port_file_t *enn_port_file_open(const char *path, uint32_t *out_size) {
    if (!path) return NULL;
    enn_port_file_t *fh = (enn_port_file_t *)malloc(sizeof(enn_port_file_t));
    if (!fh) return NULL;
    memset(fh, 0, sizeof(*fh));
    if (f_open(&fh->fp, path, FA_READ) != FR_OK) {
        free(fh);
        return NULL;
    }
    fh->file_size = (uint32_t)f_size(&fh->fp);
    fh->cur_pos   = 0U;
    fh->is_open   = 1U;
    if (out_size) *out_size = fh->file_size;
    return fh;
}

int enn_port_file_read(void *vfh, uint32_t offset, void *dst, uint32_t size) {
    enn_port_file_t *fh = (enn_port_file_t *)vfh;
    if (!fh || !fh->is_open || !dst) return Q_ERR_ARG;
    if (size == 0U) return Q_OK;
    if (offset != fh->cur_pos) {
        if (f_lseek(&fh->fp, (FSIZE_t)offset) != FR_OK) return Q_ERR_IO;
        fh->cur_pos = offset;
    }
    uint8_t *out = (uint8_t *)dst;
    uint32_t rem = size;
    while (rem > 0U) {
        uint32_t chunk = (rem > 4096U) ? 4096U : rem;
        UINT br = 0U;
        if (f_read(&fh->fp, out, (UINT)chunk, &br) != FR_OK || br == 0U) {
            return Q_ERR_IO;
        }
        out += (uint32_t)br;
        rem -= (uint32_t)br;
        fh->cur_pos += (uint32_t)br;
    }
    return Q_OK;
}

void enn_port_file_close(enn_port_file_t *fh) {
    if (!fh) return;
    if (fh->is_open) {
        (void)f_close(&fh->fp);
        fh->is_open = 0U;
    }
    free(fh);
}

void *enn_port_weight_alloc(uint32_t size, bool *out_is_scratch) {
    if (out_is_scratch) *out_is_scratch = false;
    if (size == 0U) return NULL;

    /* 1. Try OSLoader physical SRAM scratchpad (up to 96 KB, zero ZRAM cost) */
    if (!g_v3_scratch_in_use) {
        uint32_t granted = 0U;
        uint32_t va = ll_mem_scratch_acquire(size, &granted);
        if (va != 0U && va != (uint32_t)-1 && granted >= size) {
            g_v3_scratch_in_use = true;
            if (out_is_scratch) *out_is_scratch = true;
            return (void *)(uintptr_t)va;
        }
        if (va != 0U && va != (uint32_t)-1) {
            (void)ll_mem_scratch_release();
        }
    }

    /* 2. Fall back to ZRAM-checked system heap only when plenty of headroom exists */
    if (!v3_can_alloc_zram_weights(size)) {
        return NULL; /* Caller cleanly falls back to Flash-Stream */
    }
    return malloc(size);
}

void enn_port_weight_free(void *ptr, uint32_t size, bool is_scratch) {
    if (!ptr) return;
    if (is_scratch) {
        if (g_v3_scratch_in_use) {
            (void)ll_mem_scratch_release();
            g_v3_scratch_in_use = false;
        }
        return;
    }
    v3_zram_discard_free(ptr, size);
}

void *enn_port_malloc(uint32_t size) {
    return (size > 0U) ? malloc(size) : NULL;
}

void enn_port_free(void *ptr, uint32_t size) {
    v3_zram_discard_free(ptr, size);
}

uint32_t enn_port_tick_ms(void) {
    return ll_get_time_ms();
}
