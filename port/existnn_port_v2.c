/*
 * ExistNN Platform Port for ExistOS v2 (.exp bare-metal ARM926EJ-S)
 *
 * Uses ExistOS v2 LittleFS SWI (0xEE7B..0xEE8E) and direct physical SRAM heap.
 */

#include "existnn_port.h"
#include "exist_nn_existos.h"
#include <stdlib.h>
#include <string.h>

struct enn_port_file {
    uint8_t  fobj[EXISTOS_FOBJ_SIZE];
    uint32_t cur_pos;
    uint32_t file_size;
    uint8_t  is_open;
};

enn_port_file_t *enn_port_file_open(const char *path, uint32_t *out_size) {
    if (!path) return NULL;
    enn_port_file_t *fh = (enn_port_file_t *)malloc(sizeof(enn_port_file_t));
    if (!fh) return NULL;
    memset(fh, 0, sizeof(*fh));
    /* ExistOS2 LittleFS O_RDONLY = 1 */
    if (ll_fs_open(fh->fobj, path, 1) < 0) {
        free(fh);
        return NULL;
    }
    int sz = ll_fs_seek(fh->fobj, 0, 2); /* SEEK_END */
    if (sz < 0) {
        (void)ll_fs_close(fh->fobj);
        free(fh);
        return NULL;
    }
    (void)ll_fs_seek(fh->fobj, 0, 0); /* SEEK_SET */
    fh->file_size = (uint32_t)sz;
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
        if (ll_fs_seek(fh->fobj, (int)offset, 0) < 0) return Q_ERR_IO;
        fh->cur_pos = offset;
    }
    uint8_t *out = (uint8_t *)dst;
    uint32_t rem = size;
    while (rem > 0U) {
        int r = ll_fs_read(fh->fobj, out, rem);
        if (r <= 0) return Q_ERR_IO;
        out += (uint32_t)r;
        rem -= (uint32_t)r;
        fh->cur_pos += (uint32_t)r;
    }
    return Q_OK;
}

void enn_port_file_close(enn_port_file_t *fh) {
    if (!fh) return;
    if (fh->is_open) {
        (void)ll_fs_close(fh->fobj);
        fh->is_open = 0U;
    }
    free(fh);
}

void *enn_port_weight_alloc(uint32_t size, bool *out_is_scratch) {
    if (out_is_scratch) *out_is_scratch = false;
    if (size == 0U) return NULL;
    /* On ExistOS v2, the entire .exp heap IS direct contiguous physical SRAM. */
    void *p = malloc(size);
    if (p && out_is_scratch) *out_is_scratch = true;
    return p;
}

void enn_port_weight_free(void *ptr, uint32_t size, bool is_scratch) {
    (void)size;
    (void)is_scratch;
    free(ptr);
}

void *enn_port_malloc(uint32_t size) {
    return (size > 0U) ? malloc(size) : NULL;
}

void enn_port_free(void *ptr, uint32_t size) {
    (void)size;
    free(ptr);
}

uint32_t enn_port_tick_ms(void) {
    return llapi_get_tick_ms();
}
