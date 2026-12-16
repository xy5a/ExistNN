#ifndef EXISTNN_PORT_H
#define EXISTNN_PORT_H

/*
 * ExistNN Portable Platform Abstraction Layer
 *
 * Isolates all OS-specific file IO, physical scratchpad allocation, and timing
 * so that core ExistNN (exist_nn.c, exist_nn_graph.c) and the MicroPython
 * binding (mpy/modexistnn.c) compile unchanged across:
 *   - EXISTNN_PORT_V2   : ExistOS v2 (.exp bare-metal ARM926EJ-S, LittleFS SWI)
 *   - EXISTNN_PORT_V3   : ExistOS v3 (ExistOS.sys, FatFs + OSLoader 96KB SRAM scratchpad)
 *   - EXISTNN_PORT_HOST : Desktop Linux/macOS (POSIX stdio + malloc)
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "exist_nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct enn_port_file enn_port_file_t;

/* File IO (used by Model / Pack for streaming or loading weights) */
enn_port_file_t *enn_port_file_open(const char *path, uint32_t *out_size);
int              enn_port_file_read(void *fh, uint32_t offset, void *dst, uint32_t size);
void             enn_port_file_close(enn_port_file_t *fh);

/* Physical SRAM / model weight buffer allocation.
 * On ExistOS v2: allocates directly from the .exp physical SRAM pool.
 * On ExistOS v3: tries ll_mem_scratch_acquire() first, then falls back to malloc().
 * On Host      : malloc(). */
void *enn_port_weight_alloc(uint32_t size, bool *out_is_scratch);
void  enn_port_weight_free(void *ptr, uint32_t size, bool is_scratch);

/* General small heap allocation (for structs / tile buffers) */
void *enn_port_malloc(uint32_t size);
void  enn_port_free(void *ptr, uint32_t size);

/* Millisecond monotonic clock */
uint32_t enn_port_tick_ms(void);

#ifdef __cplusplus
}
#endif

#endif /* EXISTNN_PORT_H */
