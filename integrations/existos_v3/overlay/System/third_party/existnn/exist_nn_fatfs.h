#ifndef EXIST_NN_FATFS_H
#define EXIST_NN_FATFS_H

/*
 * ExistNN FatFS Adapter for ExistOS v3 (HP 39gII)
 *
 * Provides zero-copy RAM loading and Flash-Stream callback helpers backed by
 * ExistOS v3's FatFS storage layer.
 */

#include "exist_nn.h"
#include "ff.h"

#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    FIL      fp;
    uint32_t file_size;
    uint32_t cur_pos;
    uint8_t  is_open;
} q_fatfs_handle_t;

static inline int q_fatfs_read_cb(void *file_handle, uint32_t offset, void *dst, uint32_t size) {
    q_fatfs_handle_t *h = (q_fatfs_handle_t *)file_handle;
    if (h == NULL || !h->is_open || dst == NULL) return Q_ERR_ARG;
    if (size == 0U) return Q_OK;

    if (h->cur_pos != offset) {
        if (f_lseek(&h->fp, (FSIZE_t)offset) != FR_OK) {
            return Q_ERR_IO;
        }
        h->cur_pos = offset;
    }

    UINT br = 0U;
    if (f_read(&h->fp, dst, (UINT)size, &br) != FR_OK || br != (UINT)size) {
        h->cur_pos = (uint32_t)f_tell(&h->fp);
        return Q_ERR_IO;
    }
    h->cur_pos += (uint32_t)br;
    return Q_OK;
}

/* Open a .enn file in Flash-Stream mode (uses caller-supplied tile buffer). */
static inline int q_fatfs_open_stream(const char *path, q_fatfs_handle_t *h,
                                      q_ctx_t *ctx, uint8_t *tile_buf, uint32_t tile_size) {
    if (path == NULL || h == NULL || ctx == NULL || tile_buf == NULL || tile_size == 0U) {
        return Q_ERR_ARG;
    }
    memset(h, 0, sizeof(*h));
    if (f_open(&h->fp, path, FA_READ) != FR_OK) {
        return Q_ERR_IO;
    }
    h->file_size = (uint32_t)f_size(&h->fp);
    h->cur_pos = 0U;
    h->is_open = 1U;
    q_ctx_init_stream(ctx, h, q_fatfs_read_cb, tile_buf, tile_size);
    return Q_OK;
}

static inline void q_fatfs_close_stream(q_fatfs_handle_t *h) {
    if (h != NULL && h->is_open) {
        (void)f_close(&h->fp);
        h->is_open = 0U;
        h->file_size = 0U;
        h->cur_pos = 0U;
    }
}

/* Load an entire .enn file into heap RAM and initialize a zero-copy context. */
static inline int q_fatfs_load_ram(const char *path, uint8_t **out_buf,
                                   uint32_t *out_size, q_ctx_t *ctx) {
    if (path == NULL || out_buf == NULL || ctx == NULL) return Q_ERR_ARG;
    *out_buf = NULL;
    if (out_size != NULL) *out_size = 0U;

    FIL *fp = (FIL *)malloc(sizeof(FIL));
    if (fp == NULL) return Q_ERR_BUF;

    if (f_open(fp, path, FA_READ) != FR_OK) {
        free(fp);
        return Q_ERR_IO;
    }

    uint32_t fsz = (uint32_t)f_size(fp);
    if (fsz < sizeof(q_file_header_t)) {
        (void)f_close(fp);
        free(fp);
        return Q_ERR_MAGIC;
    }

    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (buf == NULL) {
        (void)f_close(fp);
        free(fp);
        return Q_ERR_BUF;
    }

    UINT br = 0U;
    FRESULT fr = f_read(fp, buf, (UINT)fsz, &br);
    (void)f_close(fp);
    free(fp);

    if (fr != FR_OK || br != (UINT)fsz) {
        free(buf);
        return Q_ERR_IO;
    }

    *out_buf = buf;
    if (out_size != NULL) *out_size = fsz;
    q_ctx_init_ram(ctx, buf);
    return Q_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* EXIST_NN_FATFS_H */
