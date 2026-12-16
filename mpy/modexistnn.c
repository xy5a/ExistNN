/*
 * Portable MicroPython C module `existnn` (ExistNN v2: Model + Pack + F)
 *
 * 100% OS-independent: relies only on exist_nn.h, exist_nn_graph.h, and
 * port/existnn_port.h so the exact same module builds on ExistOS v2 (.exp),
 * ExistOS v3 (ExistOS.sys), and desktop hosts.
 *
 * Two-layer API:
 *   - High-level static graph:
 *       net = existnn.Model(path, *, arena=None, ram=True, tile=4096)
 *       x = net.input(0)      # zero-copy memoryview into arena
 *       y = net.output(0)     # zero-copy memoryview into arena
 *       h = net.state(0)      # zero-copy memoryview into arena
 *       net.run()             # runs entire ENN2 graph in C
 *       net.reset_states()
 *       net.info()            # (version, tensors, ops, min_arena, is_ram)
 *       net.close()
 *   - Read-only weight pack (ENN2):
 *       pack = existnn.Pack(path, *, ram=True, tile=4096)
 *       pack.linear(w_idx, b_idx, x, out)
 *       pack.conv2d(w_idx, b_idx, x, h, w, out, stride=1, pad=0)
 *       pack.tensor_info(i) / len(pack) / pack.close()
 *   - Stateless fixed-point ops (`existnn.F`):
 *       F.relu / F.leaky_relu / F.lut_init / F.lut / F.maxpool2x2
 *       F.add / F.mul / F.rmsnorm / F.argmax(x, mask=None) / F.topk(x, k, mask=None)
 *       F.sgd_step(w, grad, lr_shift=3)
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "py/obj.h"
#include "py/objarray.h"
#include "py/runtime.h"

#include "exist_nn.h"
#include "exist_nn_graph.h"
#include "existnn_port.h"

#define EXISTNN_MPY_MAX_TENSORS 192U
#define EXISTNN_MPY_MAX_SLOTS    32U
#define EXISTNN_MPY_MAX_OPS     256U
#define EXISTNN_MPY_MAX_HANDLES   8U

enum {
    EXISTNN_LUT_RELU    = 0,
    EXISTNN_LUT_SIGMOID = 1,
    EXISTNN_LUT_TANH    = 2,
    EXISTNN_LUT_SILU    = 3,
    EXISTNN_LUT_GELU    = 4,
};

/* ============================================================================
 * Shared Backing Loader (ENN2, RAM ZeroCopy or Flash-Stream)
 * ============================================================================ */

typedef struct {
    q_ctx_t          ctx;
    enn_port_file_t *fh;
    uint8_t         *ram_buf;
    uint32_t         ram_size;
    uint8_t         *tile_buf;
    uint32_t         tile_size;
    uint8_t          is_open;
    uint8_t          is_ram;
    uint8_t          is_scratch;
} enn_backing_t;

static void backing_close(enn_backing_t *b) {
    if (!b || !b->is_open) return;
    if (b->fh) {
        enn_port_file_close(b->fh);
        b->fh = NULL;
    }
    if (b->ram_buf) {
        enn_port_weight_free(b->ram_buf, b->ram_size, b->is_scratch != 0U);
        b->ram_buf = NULL;
        b->ram_size = 0U;
    }
    if (b->tile_buf) {
        enn_port_free(b->tile_buf, b->tile_size);
        b->tile_buf = NULL;
        b->tile_size = 0U;
    }
    b->is_open = 0U;
    b->is_ram = 0U;
    b->is_scratch = 0U;
}

static bool backing_open(enn_backing_t *b, const char *path, bool try_ram, uint32_t tile_bytes) {
    memset(b, 0, sizeof(*b));
    uint32_t fsz = 0U;
    enn_port_file_t *fh = enn_port_file_open(path, &fsz);
    if (!fh || fsz < 16U) {
        if (fh) enn_port_file_close(fh);
        return false;
    }

    if (try_ram) {
        bool is_sc = false;
        uint8_t *buf = (uint8_t *)enn_port_weight_alloc(fsz, &is_sc);
        if (buf != NULL) {
            if (enn_port_file_read(fh, 0U, buf, fsz) == Q_OK) {
                enn_port_file_close(fh);
                b->ram_buf = buf;
                b->ram_size = fsz;
                b->is_ram = 1U;
                b->is_scratch = is_sc ? 1U : 0U;
                b->is_open = 1U;
                q_ctx_init_ram(&b->ctx, buf);
                return true;
            }
            enn_port_weight_free(buf, fsz, is_sc);
        }
    }

    if (tile_bytes < 512U) tile_bytes = 512U;
    uint8_t *tbuf = (uint8_t *)enn_port_malloc(tile_bytes);
    if (!tbuf) {
        enn_port_file_close(fh);
        return false;
    }
    b->fh = fh;
    b->tile_buf = tbuf;
    b->tile_size = tile_bytes;
    b->is_open = 1U;
    q_ctx_init_stream(&b->ctx, fh, enn_port_file_read, tbuf, tile_bytes);
    return true;
}

/* ============================================================================
 * Deterministic Cleanup Registry (prevents leaks across VM restarts)
 * ============================================================================ */

typedef void (*cleanup_fn_t)(void *obj);
static struct {
    void        *obj;
    cleanup_fn_t fn;
} g_open_handles[EXISTNN_MPY_MAX_HANDLES];

static void registry_add(void *obj, cleanup_fn_t fn) {
    for (size_t i = 0; i < EXISTNN_MPY_MAX_HANDLES; ++i) {
        if (g_open_handles[i].obj == NULL) {
            g_open_handles[i].obj = obj;
            g_open_handles[i].fn  = fn;
            return;
        }
    }
}

static void registry_remove(void *obj) {
    for (size_t i = 0; i < EXISTNN_MPY_MAX_HANDLES; ++i) {
        if (g_open_handles[i].obj == obj) {
            g_open_handles[i].obj = NULL;
            g_open_handles[i].fn  = NULL;
            return;
        }
    }
}

void existnn_mpy_cleanup_all(void) {
    for (size_t i = 0; i < EXISTNN_MPY_MAX_HANDLES; ++i) {
        if (g_open_handles[i].obj != NULL && g_open_handles[i].fn != NULL) {
            void *o = g_open_handles[i].obj;
            cleanup_fn_t f = g_open_handles[i].fn;
            g_open_handles[i].obj = NULL;
            g_open_handles[i].fn  = NULL;
            f(o);
        }
    }
}

/* ============================================================================
 * High-Level Static Graph Class: existnn.Model (ENN2)
 * ============================================================================ */

typedef struct _existnn_model_obj_t {
    mp_obj_base_t base;
    enn_backing_t back;
    q_graph_t     graph;
    q_tensor_t   *tensors;
    q_slot_t     *slots;
    q_op_t       *ops;
    mp_obj_t      arena_obj;    /* keeps user bytearray alive across GC */
    uint8_t      *arena_ptr;
    uint32_t      arena_len;
    uint8_t      *kv_ptr;
    uint32_t      kv_len;
    uint8_t       owns_arena;
    uint8_t       arena_is_scratch;
} existnn_model_obj_t;

static void model_release(void *vself) {
    existnn_model_obj_t *self = (existnn_model_obj_t *)vself;
    if (!self) return;
    registry_remove(self);
    backing_close(&self->back);
    if (self->tensors) {
        enn_port_free(self->tensors, EXISTNN_MPY_MAX_TENSORS * sizeof(q_tensor_t));
        self->tensors = NULL;
    }
    if (self->slots) {
        enn_port_free(self->slots, EXISTNN_MPY_MAX_SLOTS * sizeof(q_slot_t));
        self->slots = NULL;
    }
    if (self->ops) {
        enn_port_free(self->ops, EXISTNN_MPY_MAX_OPS * sizeof(q_op_t));
        self->ops = NULL;
    }
    if (self->kv_ptr) {
        enn_port_free(self->kv_ptr, self->kv_len);
        self->kv_ptr = NULL;
        self->kv_len = 0U;
        self->graph.kv_cache = NULL;
    }
    if (self->owns_arena && self->arena_ptr) {
        if (self->arena_is_scratch) {
            enn_port_weight_free(self->arena_ptr, self->arena_len, true);
        } else {
            enn_port_free(self->arena_ptr, self->arena_len);
        }
    }
    self->arena_ptr = NULL;
    self->arena_len = 0U;
    self->owns_arena = 0U;
    self->arena_is_scratch = 0U;
    self->arena_obj = mp_const_none;
}

static void model_require_open(const existnn_model_obj_t *self) {
    if (!self->back.is_open) {
        mp_raise_ValueError(MP_ERROR_TEXT("model is closed"));
    }
}

static mp_obj_t model_make_slot_view(existnn_model_obj_t *self, uint8_t kind, mp_int_t idx) {
    model_require_open(self);
    if (idx < 0) {
        mp_raise_ValueError(MP_ERROR_TEXT("slot index out of range"));
    }
    const q_slot_t *s = q_graph_find_slot(&self->graph, kind, (uint16_t)idx);
    if (!s || s->arena_offset > self->arena_len || s->byte_size > self->arena_len - s->arena_offset) {
        mp_raise_ValueError(MP_ERROR_TEXT("slot not found"));
    }
    /* Unsigned byte ('B') read/write memoryview so x[:] = bytes works seamlessly */
    return mp_obj_new_memoryview('B' | MP_OBJ_ARRAY_TYPECODE_FLAG_RW,
                                 s->byte_size,
                                 self->arena_ptr + s->arena_offset);
}

static mp_obj_t model_input(mp_obj_t self_in, mp_obj_t idx_in) {
    return model_make_slot_view(MP_OBJ_TO_PTR(self_in), Q_SLOT_INPUT, mp_obj_get_int(idx_in));
}
static MP_DEFINE_CONST_FUN_OBJ_2(model_input_obj, model_input);

static mp_obj_t model_output(mp_obj_t self_in, mp_obj_t idx_in) {
    return model_make_slot_view(MP_OBJ_TO_PTR(self_in), Q_SLOT_OUTPUT, mp_obj_get_int(idx_in));
}
static MP_DEFINE_CONST_FUN_OBJ_2(model_output_obj, model_output);

static mp_obj_t model_state(mp_obj_t self_in, mp_obj_t idx_in) {
    return model_make_slot_view(MP_OBJ_TO_PTR(self_in), Q_SLOT_STATE, mp_obj_get_int(idx_in));
}
static MP_DEFINE_CONST_FUN_OBJ_2(model_state_obj, model_state);

static int mpy_graph_poll(void *ctx) {
    (void)ctx;
    MICROPY_EVENT_POLL_HOOK
    return 0;
}

static mp_obj_t model_run(mp_obj_t self_in) {
    existnn_model_obj_t *self = MP_OBJ_TO_PTR(self_in);
    model_require_open(self);
    int rc = q_graph_run(&self->graph, self->arena_ptr, self->arena_len, mpy_graph_poll, NULL);
    if (rc != Q_OK) {
        mp_raise_msg(&mp_type_RuntimeError, MP_ERROR_TEXT("graph execution failed"));
    }
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_1(model_run_obj, model_run);

static mp_obj_t model_reset_states(mp_obj_t self_in) {
    existnn_model_obj_t *self = MP_OBJ_TO_PTR(self_in);
    model_require_open(self);
    q_graph_reset_states(&self->graph, self->arena_ptr, self->arena_len);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_1(model_reset_states_obj, model_reset_states);

static mp_obj_t model_info(mp_obj_t self_in) {
    existnn_model_obj_t *self = MP_OBJ_TO_PTR(self_in);
    model_require_open(self);
    mp_obj_t items[5] = {
        MP_OBJ_NEW_SMALL_INT(ENN2_VERSION),
        MP_OBJ_NEW_SMALL_INT(self->graph.tensor_count),
        MP_OBJ_NEW_SMALL_INT(self->graph.op_count),
        mp_obj_new_int_from_uint(self->graph.min_arena_bytes),
        mp_obj_new_bool(self->back.is_ram != 0U),
    };
    return mp_obj_new_tuple(5, items);
}
static MP_DEFINE_CONST_FUN_OBJ_1(model_info_obj, model_info);

static mp_obj_t model_close(mp_obj_t self_in) {
    model_release(MP_OBJ_TO_PTR(self_in));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_1(model_close_obj, model_close);

static mp_obj_t model_enter(mp_obj_t self_in) {
    model_require_open(MP_OBJ_TO_PTR(self_in));
    return self_in;
}
static MP_DEFINE_CONST_FUN_OBJ_1(model_enter_obj, model_enter);

static mp_obj_t model_exit(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    model_release(MP_OBJ_TO_PTR(args[0]));
    return mp_const_false;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(model_exit_obj, 4, 4, model_exit);

static mp_obj_t model_make_new(const mp_obj_type_t *type, size_t n_args, size_t n_kw, const mp_obj_t *all_args) {
    enum { ARG_path, ARG_arena, ARG_ram, ARG_tile };
    static const mp_arg_t allowed[] = {
        { MP_QSTR_path,  MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_arena, MP_ARG_KW_ONLY  | MP_ARG_OBJ, {.u_obj = mp_const_none} },
        { MP_QSTR_ram,   MP_ARG_KW_ONLY  | MP_ARG_BOOL, {.u_bool = true} },
        { MP_QSTR_tile,  MP_ARG_KW_ONLY  | MP_ARG_INT, {.u_int = 4096} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed)];
    mp_arg_parse_all_kw_array(n_args, n_kw, all_args, MP_ARRAY_SIZE(allowed), allowed, args);

    const char *path = mp_obj_str_get_str(args[ARG_path].u_obj);
    bool try_ram = args[ARG_ram].u_bool;
    uint32_t tile = (args[ARG_tile].u_int > 0) ? (uint32_t)args[ARG_tile].u_int : 4096U;

    existnn_model_obj_t *self = mp_obj_malloc_with_finaliser(existnn_model_obj_t, type);
    memset(&self->back, 0, sizeof(self->back));
    memset(&self->graph, 0, sizeof(self->graph));
    self->tensors = NULL;
    self->slots = NULL;
    self->ops = NULL;
    self->arena_obj = mp_const_none;
    self->arena_ptr = NULL;
    self->arena_len = 0U;
    self->kv_ptr = NULL;
    self->kv_len = 0U;
    self->owns_arena = 0U;
    self->arena_is_scratch = 0U;

    if (!backing_open(&self->back, path, try_ram, tile)) {
        mp_raise_OSError(2); /* ENOENT / IO */
    }

    self->tensors = (q_tensor_t *)enn_port_malloc(EXISTNN_MPY_MAX_TENSORS * sizeof(q_tensor_t));
    self->slots   = (q_slot_t *)enn_port_malloc(EXISTNN_MPY_MAX_SLOTS * sizeof(q_slot_t));
    self->ops     = (q_op_t *)enn_port_malloc(EXISTNN_MPY_MAX_OPS * sizeof(q_op_t));
    if (!self->tensors || !self->slots || !self->ops) {
        model_release(self);
        mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("model metadata OOM"));
    }

    int rc = q_graph_load(&self->back.ctx, &self->graph,
                          self->tensors, EXISTNN_MPY_MAX_TENSORS,
                          self->slots,   EXISTNN_MPY_MAX_SLOTS,
                          self->ops,     EXISTNN_MPY_MAX_OPS);
    if (rc != Q_OK) {
        model_release(self);
        mp_raise_ValueError(MP_ERROR_TEXT("invalid ENN2 model"));
    }

    uint32_t arena_need = self->graph.min_arena_bytes;
    if (arena_need == 0U) arena_need = 64U;
    arena_need = (arena_need + 3U) & ~3U;

    if (args[ARG_arena].u_obj != mp_const_none) {
        mp_buffer_info_t abuf;
        mp_get_buffer_raise(args[ARG_arena].u_obj, &abuf, MP_BUFFER_RW);
        if ((uint32_t)abuf.len < self->graph.min_arena_bytes) {
            model_release(self);
            mp_raise_ValueError(MP_ERROR_TEXT("arena too small"));
        }
        self->arena_obj  = args[ARG_arena].u_obj;
        self->arena_ptr  = (uint8_t *)abuf.buf;
        self->arena_len  = (uint32_t)abuf.len;
        self->owns_arena = 0U;
    } else {
        /* When weights are Flash-streamed, the 96 KB physical SRAM scratchpad is idle:
         * 1) If arena + kv_cache fits in physical SRAM scratchpad, pack both there (zero ZRAM).
         * 2) Otherwise, keep hot arena in physical SRAM and spill kv_cache to ZRAM/swap malloc. */
        if (!self->back.is_ram && self->graph.kv_cache_bytes > 0U) {
            uint32_t total = arena_need + self->graph.kv_cache_bytes;
            if (total >= arena_need) {
                bool is_sc = false;
                uint8_t *comb = (uint8_t *)enn_port_weight_alloc(total, &is_sc);
                if (comb != NULL) {
                    if (is_sc) {
                        self->arena_ptr        = comb;
                        self->arena_len        = arena_need;
                        self->owns_arena       = 1U;
                        self->arena_is_scratch = 1U;
                        self->graph.kv_cache   = comb + arena_need;
                        /* kv_ptr stays NULL: scratchpad release frees both arena and kv_cache */
                        memset(comb, 0, total);
                    } else {
                        enn_port_weight_free(comb, total, false);
                    }
                }
            }
        }
        if (!self->arena_ptr) {
            if (!self->back.is_ram) {
                bool is_sc = false;
                uint8_t *abuf = (uint8_t *)enn_port_weight_alloc(arena_need, &is_sc);
                if (abuf != NULL) {
                    self->arena_ptr        = abuf;
                    self->arena_len        = arena_need;
                    self->owns_arena       = 1U;
                    self->arena_is_scratch = is_sc ? 1U : 0U;
                }
            }
            if (!self->arena_ptr) {
                self->arena_ptr = (uint8_t *)enn_port_malloc(arena_need);
                if (!self->arena_ptr) {
                    model_release(self);
                    mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("arena OOM"));
                }
                self->arena_len        = arena_need;
                self->owns_arena       = 1U;
                self->arena_is_scratch = 0U;
            }
            memset(self->arena_ptr, 0, arena_need);
        }
    }

    if (self->graph.kv_cache_bytes > 0U && self->graph.kv_cache == NULL) {
        self->kv_ptr = (uint8_t *)enn_port_malloc(self->graph.kv_cache_bytes);
        if (!self->kv_ptr) {
            model_release(self);
            mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("kv cache OOM"));
        }
        memset(self->kv_ptr, 0, self->graph.kv_cache_bytes);
        self->kv_len = self->graph.kv_cache_bytes;
        self->graph.kv_cache = self->kv_ptr;
    }

    registry_add(self, model_release);
    return MP_OBJ_FROM_PTR(self);
}

static const mp_rom_map_elem_t model_locals_dict_table[] = {
    { MP_ROM_QSTR(MP_QSTR_input),        MP_ROM_PTR(&model_input_obj) },
    { MP_ROM_QSTR(MP_QSTR_output),       MP_ROM_PTR(&model_output_obj) },
    { MP_ROM_QSTR(MP_QSTR_state),        MP_ROM_PTR(&model_state_obj) },
    { MP_ROM_QSTR(MP_QSTR_run),          MP_ROM_PTR(&model_run_obj) },
    { MP_ROM_QSTR(MP_QSTR_reset_states), MP_ROM_PTR(&model_reset_states_obj) },
    { MP_ROM_QSTR(MP_QSTR_info),         MP_ROM_PTR(&model_info_obj) },
    { MP_ROM_QSTR(MP_QSTR_close),        MP_ROM_PTR(&model_close_obj) },
    { MP_ROM_QSTR(MP_QSTR___del__),      MP_ROM_PTR(&model_close_obj) },
    { MP_ROM_QSTR(MP_QSTR___enter__),    MP_ROM_PTR(&model_enter_obj) },
    { MP_ROM_QSTR(MP_QSTR___exit__),     MP_ROM_PTR(&model_exit_obj) },
};
static MP_DEFINE_CONST_DICT(model_locals_dict, model_locals_dict_table);

static MP_DEFINE_CONST_OBJ_TYPE(
    existnn_model_type,
    MP_QSTR_Model,
    MP_TYPE_FLAG_NONE,
    make_new, model_make_new,
    locals_dict, &model_locals_dict
);

/* ============================================================================
 * Weight Pack Class: existnn.Pack (ENN2 weight pack / static graph tensors)
 * ============================================================================ */

typedef struct _existnn_pack_obj_t {
    mp_obj_base_t base;
    enn_backing_t back;
    q_tensor_t   *tensors;
    uint16_t      tensor_count;
} existnn_pack_obj_t;

static void pack_release(void *vself) {
    existnn_pack_obj_t *self = (existnn_pack_obj_t *)vself;
    if (!self) return;
    registry_remove(self);
    backing_close(&self->back);
    if (self->tensors) {
        enn_port_free(self->tensors, EXISTNN_MPY_MAX_TENSORS * sizeof(q_tensor_t));
        self->tensors = NULL;
    }
    self->tensor_count = 0U;
}

static const q_tensor_t *pack_get_tensor(const existnn_pack_obj_t *self, mp_obj_t idx_obj, bool allow_none) {
    if (idx_obj == mp_const_none) {
        if (allow_none) return NULL;
        mp_raise_ValueError(MP_ERROR_TEXT("tensor index required"));
    }
    mp_int_t idx = mp_obj_get_int(idx_obj);
    if (idx < 0 || (uint32_t)idx >= self->tensor_count) {
        mp_raise_ValueError(MP_ERROR_TEXT("tensor index out of range"));
    }
    return &self->tensors[idx];
}

static mp_obj_t pack_tensor_info(mp_obj_t self_in, mp_obj_t idx_in) {
    existnn_pack_obj_t *self = MP_OBJ_TO_PTR(self_in);
    if (!self->back.is_open) mp_raise_ValueError(MP_ERROR_TEXT("pack is closed"));
    const q_tensor_t *t = pack_get_tensor(self, idx_in, false);
    mp_obj_t dims[4] = {
        MP_OBJ_NEW_SMALL_INT(t->dims[0]),
        MP_OBJ_NEW_SMALL_INT(t->dims[1]),
        MP_OBJ_NEW_SMALL_INT(t->dims[2]),
        MP_OBJ_NEW_SMALL_INT(t->dims[3]),
    };
    mp_obj_t items[3] = {
        MP_OBJ_NEW_SMALL_INT(t->dtype),
        mp_obj_new_tuple(4, dims),
        mp_obj_new_int_from_uint(t->byte_size),
    };
    return mp_obj_new_tuple(3, items);
}
static MP_DEFINE_CONST_FUN_OBJ_2(pack_tensor_info_obj, pack_tensor_info);

static mp_obj_t pack_linear(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    existnn_pack_obj_t *self = MP_OBJ_TO_PTR(args[0]);
    if (!self->back.is_open) mp_raise_ValueError(MP_ERROR_TEXT("pack is closed"));
    const q_tensor_t *wt = pack_get_tensor(self, args[1], false);
    const q_tensor_t *bt = pack_get_tensor(self, args[2], true);
    mp_buffer_info_t xbuf, obuf;
    mp_get_buffer_raise(args[3], &xbuf, MP_BUFFER_READ);
    mp_get_buffer_raise(args[4], &obuf, MP_BUFFER_WRITE);
    int rc = q_linear_stream(&self->back.ctx, wt, bt, (const int8_t *)xbuf.buf, (int8_t *)obuf.buf);
    if (rc != Q_OK) mp_raise_msg(&mp_type_RuntimeError, MP_ERROR_TEXT("linear failed"));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(pack_linear_obj, 5, 5, pack_linear);

static mp_obj_t pack_conv2d(size_t n_args, const mp_obj_t *args) {
    existnn_pack_obj_t *self = MP_OBJ_TO_PTR(args[0]);
    if (!self->back.is_open) mp_raise_ValueError(MP_ERROR_TEXT("pack is closed"));
    const q_tensor_t *wt = pack_get_tensor(self, args[1], false);
    const q_tensor_t *bt = pack_get_tensor(self, args[2], true);
    mp_buffer_info_t xbuf, obuf;
    mp_get_buffer_raise(args[3], &xbuf, MP_BUFFER_READ);
    int in_h = (int)mp_obj_get_int(args[4]);
    int in_w = (int)mp_obj_get_int(args[5]);
    mp_get_buffer_raise(args[6], &obuf, MP_BUFFER_WRITE);
    int stride = (n_args >= 8) ? (int)mp_obj_get_int(args[7]) : 1;
    int pad    = (n_args >= 9) ? (int)mp_obj_get_int(args[8]) : 0;
    int rc = q_conv2d_stream(&self->back.ctx, wt, bt,
                             (const int8_t *)xbuf.buf, in_h, in_w,
                             (int8_t *)obuf.buf, stride, pad);
    if (rc != Q_OK) mp_raise_msg(&mp_type_RuntimeError, MP_ERROR_TEXT("conv2d failed"));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(pack_conv2d_obj, 7, 9, pack_conv2d);

static mp_obj_t pack_close(mp_obj_t self_in) {
    pack_release(MP_OBJ_TO_PTR(self_in));
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_1(pack_close_obj, pack_close);

static mp_obj_t pack_enter(mp_obj_t self_in) {
    return self_in;
}
static MP_DEFINE_CONST_FUN_OBJ_1(pack_enter_obj, pack_enter);

static mp_obj_t pack_exit(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    pack_release(MP_OBJ_TO_PTR(args[0]));
    return mp_const_false;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(pack_exit_obj, 4, 4, pack_exit);

static mp_obj_t pack_unary_op(mp_unary_op_t op, mp_obj_t self_in) {
    existnn_pack_obj_t *self = MP_OBJ_TO_PTR(self_in);
    if (op == MP_UNARY_OP_LEN) {
        return MP_OBJ_NEW_SMALL_INT(self->tensor_count);
    }
    return MP_OBJ_NULL;
}

static mp_obj_t pack_make_new(const mp_obj_type_t *type, size_t n_args, size_t n_kw, const mp_obj_t *all_args) {
    enum { ARG_path, ARG_ram, ARG_tile };
    static const mp_arg_t allowed[] = {
        { MP_QSTR_path, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_ram,  MP_ARG_KW_ONLY  | MP_ARG_BOOL, {.u_bool = true} },
        { MP_QSTR_tile, MP_ARG_KW_ONLY  | MP_ARG_INT, {.u_int = 4096} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed)];
    mp_arg_parse_all_kw_array(n_args, n_kw, all_args, MP_ARRAY_SIZE(allowed), allowed, args);

    const char *path = mp_obj_str_get_str(args[ARG_path].u_obj);
    bool try_ram = args[ARG_ram].u_bool;
    uint32_t tile = (args[ARG_tile].u_int > 0) ? (uint32_t)args[ARG_tile].u_int : 4096U;

    existnn_pack_obj_t *self = mp_obj_malloc_with_finaliser(existnn_pack_obj_t, type);
    memset(&self->back, 0, sizeof(self->back));
    self->tensors = NULL;
    self->tensor_count = 0U;

    if (!backing_open(&self->back, path, try_ram, tile)) {
        mp_raise_OSError(2);
    }
    self->tensors = (q_tensor_t *)enn_port_malloc(EXISTNN_MPY_MAX_TENSORS * sizeof(q_tensor_t));
    if (!self->tensors) {
        pack_release(self);
        mp_raise_msg(&mp_type_MemoryError, MP_ERROR_TEXT("pack OOM"));
    }

    /* Read ENN2 tensor directory (works for both static graphs and weight-only packs) */
    uint16_t count = 0U;
    int rc = q_enn_read_tensors(&self->back.ctx, self->tensors, EXISTNN_MPY_MAX_TENSORS, &count);
    if (rc != Q_OK) {
        pack_release(self);
        mp_raise_ValueError(MP_ERROR_TEXT("invalid ENN2 file"));
    }
    self->tensor_count = count;
    registry_add(self, pack_release);
    return MP_OBJ_FROM_PTR(self);
}

static const mp_rom_map_elem_t pack_locals_dict_table[] = {
    { MP_ROM_QSTR(MP_QSTR_tensor_info), MP_ROM_PTR(&pack_tensor_info_obj) },
    { MP_ROM_QSTR(MP_QSTR_linear),      MP_ROM_PTR(&pack_linear_obj) },
    { MP_ROM_QSTR(MP_QSTR_conv2d),      MP_ROM_PTR(&pack_conv2d_obj) },
    { MP_ROM_QSTR(MP_QSTR_close),       MP_ROM_PTR(&pack_close_obj) },
    { MP_ROM_QSTR(MP_QSTR___del__),     MP_ROM_PTR(&pack_close_obj) },
    { MP_ROM_QSTR(MP_QSTR___enter__),   MP_ROM_PTR(&pack_enter_obj) },
    { MP_ROM_QSTR(MP_QSTR___exit__),    MP_ROM_PTR(&pack_exit_obj) },
};
static MP_DEFINE_CONST_DICT(pack_locals_dict, pack_locals_dict_table);

static MP_DEFINE_CONST_OBJ_TYPE(
    existnn_pack_type,
    MP_QSTR_Pack,
    MP_TYPE_FLAG_NONE,
    make_new, pack_make_new,
    unary_op, pack_unary_op,
    locals_dict, &pack_locals_dict
);

/* ============================================================================
 * Stateless Fixed-Point Ops Namespace: existnn.F
 * ============================================================================ */

static mp_obj_t f_relu(size_t n_args, const mp_obj_t *args) {
    mp_buffer_info_t buf;
    mp_get_buffer_raise(args[0], &buf, MP_BUFFER_RW);
    int8_t zp = (n_args >= 2) ? (int8_t)mp_obj_get_int(args[1]) : 0;
    q_relu_i8((int8_t *)buf.buf, (int)buf.len, zp);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_relu_obj, 1, 2, f_relu);

static mp_obj_t f_leaky_relu(size_t n_args, const mp_obj_t *args) {
    mp_buffer_info_t buf;
    mp_get_buffer_raise(args[0], &buf, MP_BUFFER_RW);
    int8_t zp = (n_args >= 2) ? (int8_t)mp_obj_get_int(args[1]) : 0;
    uint8_t shift = (n_args >= 3) ? (uint8_t)mp_obj_get_int(args[2]) : 3U;
    q_leaky_relu_i8((int8_t *)buf.buf, (int)buf.len, zp, shift);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_leaky_relu_obj, 1, 3, f_leaky_relu);

static mp_obj_t f_lut_init(size_t n_args, const mp_obj_t *args) {
    int kind = (int)mp_obj_get_int(args[0]);
    mp_buffer_info_t lbuf;
    mp_get_buffer_raise(args[1], &lbuf, MP_BUFFER_WRITE);
    if (lbuf.len < 256U) mp_raise_ValueError(MP_ERROR_TEXT("lut needs 256 bytes"));
    int32_t in_sc  = (n_args >= 3) ? (int32_t)mp_obj_get_int(args[2]) : 65536;
    int8_t  in_zp  = (n_args >= 4) ? (int8_t)mp_obj_get_int(args[3])  : 0;
    int32_t out_sc = (n_args >= 5) ? (int32_t)mp_obj_get_int(args[4]) : 65536;
    int8_t  out_zp = (n_args >= 6) ? (int8_t)mp_obj_get_int(args[5])  : 0;
    int8_t *lut = (int8_t *)lbuf.buf;
    switch (kind) {
        case EXISTNN_LUT_RELU:    q_lut_init_relu(lut, out_zp); break;
        case EXISTNN_LUT_SIGMOID: q_lut_init_sigmoid(lut, in_sc, in_zp, out_sc, out_zp); break;
        case EXISTNN_LUT_TANH:    q_lut_init_tanh(lut, in_sc, in_zp, out_sc, out_zp); break;
        case EXISTNN_LUT_SILU:    q_lut_init_silu(lut, in_sc, in_zp, out_sc, out_zp); break;
        case EXISTNN_LUT_GELU:    q_lut_init_gelu(lut, in_sc, in_zp, out_sc, out_zp); break;
        default: mp_raise_ValueError(MP_ERROR_TEXT("unknown lut kind"));
    }
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_lut_init_obj, 2, 6, f_lut_init);

static mp_obj_t f_lut(mp_obj_t data_in, mp_obj_t lut_in) {
    mp_buffer_info_t dbuf, lbuf;
    mp_get_buffer_raise(data_in, &dbuf, MP_BUFFER_RW);
    mp_get_buffer_raise(lut_in, &lbuf, MP_BUFFER_READ);
    if (lbuf.len < 256U) mp_raise_ValueError(MP_ERROR_TEXT("lut needs 256 bytes"));
    q_lut_apply((int8_t *)dbuf.buf, (int)dbuf.len, (const int8_t *)lbuf.buf);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_2(f_lut_obj, f_lut);

static mp_obj_t f_maxpool2x2(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    mp_buffer_info_t xbuf, obuf;
    mp_get_buffer_raise(args[0], &xbuf, MP_BUFFER_READ);
    int h = (int)mp_obj_get_int(args[1]);
    int w = (int)mp_obj_get_int(args[2]);
    int c = (int)mp_obj_get_int(args[3]);
    mp_get_buffer_raise(args[4], &obuf, MP_BUFFER_WRITE);
    q_maxpool2x2_nhwc((const int8_t *)xbuf.buf, h, w, c, (int8_t *)obuf.buf);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_maxpool2x2_obj, 5, 5, f_maxpool2x2);

static mp_obj_t f_add(size_t n_args, const mp_obj_t *args) {
    mp_buffer_info_t a, b, o;
    mp_get_buffer_raise(args[0], &a, MP_BUFFER_READ);
    mp_get_buffer_raise(args[1], &b, MP_BUFFER_READ);
    mp_get_buffer_raise(args[2], &o, MP_BUFFER_WRITE);
    int rshift = (n_args >= 4) ? (int)mp_obj_get_int(args[3]) : 0;
    size_t n = a.len;
    if (b.len < n) n = b.len;
    if (o.len < n) n = o.len;
    q_add_i8((const int8_t *)a.buf, (const int8_t *)b.buf, (int8_t *)o.buf, (int)n, rshift);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_add_obj, 3, 4, f_add);

static mp_obj_t f_mul(size_t n_args, const mp_obj_t *args) {
    mp_buffer_info_t a, b, o;
    mp_get_buffer_raise(args[0], &a, MP_BUFFER_READ);
    mp_get_buffer_raise(args[1], &b, MP_BUFFER_READ);
    mp_get_buffer_raise(args[2], &o, MP_BUFFER_WRITE);
    int rshift = (n_args >= 4) ? (int)mp_obj_get_int(args[3]) : 7;
    size_t n = a.len;
    if (b.len < n) n = b.len;
    if (o.len < n) n = o.len;
    q_mul_i8((const int8_t *)a.buf, (const int8_t *)b.buf, (int8_t *)o.buf, (int)n, rshift);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_mul_obj, 3, 4, f_mul);

static mp_obj_t f_rmsnorm(size_t n_args, const mp_obj_t *args) {
    mp_buffer_info_t x, o, g;
    mp_get_buffer_raise(args[0], &x, MP_BUFFER_READ);
    mp_get_buffer_raise(args[1], &o, MP_BUFFER_WRITE);
    const int8_t *gamma = NULL;
    if (n_args >= 3 && args[2] != mp_const_none) {
        mp_get_buffer_raise(args[2], &g, MP_BUFFER_READ);
        if (g.len >= x.len) gamma = (const int8_t *)g.buf;
    }
    size_t n = (x.len < o.len) ? x.len : o.len;
    q_rmsnorm_i8((const int8_t *)x.buf, gamma, (int8_t *)o.buf, (int)n);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_rmsnorm_obj, 2, 3, f_rmsnorm);

/* F.argmax(x, mask=None) -> (best_idx, best_val) */
static mp_obj_t f_argmax(size_t n_args, const mp_obj_t *pos_args, mp_map_t *kw_args) {
    enum { ARG_x, ARG_mask };
    static const mp_arg_t allowed[] = {
        { MP_QSTR_x,    MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_mask, MP_ARG_OBJ,                   {.u_obj = mp_const_none} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed)];
    mp_arg_parse_all(n_args, pos_args, kw_args, MP_ARRAY_SIZE(allowed), allowed, args);

    mp_buffer_info_t xbuf;
    mp_get_buffer_raise(args[ARG_x].u_obj, &xbuf, MP_BUFFER_READ);
    if (xbuf.len == 0U) mp_raise_ValueError(MP_ERROR_TEXT("empty buffer"));

    const uint8_t *mptr = NULL;
    int mlen = 0;
    if (args[ARG_mask].u_obj != mp_const_none) {
        mp_buffer_info_t mbuf;
        mp_get_buffer_raise(args[ARG_mask].u_obj, &mbuf, MP_BUFFER_READ);
        mptr = (const uint8_t *)mbuf.buf;
        mlen = (int)mbuf.len;
    }
    const int8_t *v = (const int8_t *)xbuf.buf;
    int best = q_argmax_mask_i8(v, (int)xbuf.len, mptr, mlen);
    mp_obj_t items[2] = {
        MP_OBJ_NEW_SMALL_INT(best),
        MP_OBJ_NEW_SMALL_INT((best >= 0) ? v[best] : -128),
    };
    return mp_obj_new_tuple(2, items);
}
static MP_DEFINE_CONST_FUN_OBJ_KW(f_argmax_obj, 1, f_argmax);

/* F.topk(x, k, mask=None) -> [(idx, val), ...] */
static mp_obj_t f_topk(size_t n_args, const mp_obj_t *pos_args, mp_map_t *kw_args) {
    enum { ARG_x, ARG_k, ARG_mask };
    static const mp_arg_t allowed[] = {
        { MP_QSTR_x,    MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_k,    MP_ARG_REQUIRED | MP_ARG_INT, {.u_int = 1} },
        { MP_QSTR_mask, MP_ARG_OBJ,                   {.u_obj = mp_const_none} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed)];
    mp_arg_parse_all(n_args, pos_args, kw_args, MP_ARRAY_SIZE(allowed), allowed, args);

    mp_buffer_info_t xbuf;
    mp_get_buffer_raise(args[ARG_x].u_obj, &xbuf, MP_BUFFER_READ);
    int k = (int)args[ARG_k].u_int;
    if (k <= 0 || k > 16) mp_raise_ValueError(MP_ERROR_TEXT("k must be 1..16"));

    const uint8_t *mptr = NULL;
    int mlen = 0;
    if (args[ARG_mask].u_obj != mp_const_none) {
        mp_buffer_info_t mbuf;
        mp_get_buffer_raise(args[ARG_mask].u_obj, &mbuf, MP_BUFFER_READ);
        mptr = (const uint8_t *)mbuf.buf;
        mlen = (int)mbuf.len;
    }

    int idxs[16];
    int8_t vals[16];
    int got = q_topk_i8((const int8_t *)xbuf.buf, (int)xbuf.len, k, mptr, mlen, idxs, vals);
    mp_obj_t list = mp_obj_new_list(0, NULL);
    for (int i = 0; i < got; ++i) {
        mp_obj_t pair[2] = { MP_OBJ_NEW_SMALL_INT(idxs[i]), MP_OBJ_NEW_SMALL_INT(vals[i]) };
        mp_obj_list_append(list, mp_obj_new_tuple(2, pair));
    }
    return list;
}
static MP_DEFINE_CONST_FUN_OBJ_KW(f_topk_obj, 2, f_topk);

static mp_obj_t f_sgd_step(size_t n_args, const mp_obj_t *args) {
    mp_buffer_info_t w, g;
    mp_get_buffer_raise(args[0], &w, MP_BUFFER_RW);
    mp_get_buffer_raise(args[1], &g, MP_BUFFER_READ);
    uint8_t lr_shift = (n_args >= 3) ? (uint8_t)mp_obj_get_int(args[2]) : 3U;
    size_t n = (w.len < g.len) ? w.len : g.len;
    q_sgd_step_i8((int8_t *)w.buf, (const int8_t *)g.buf, (int)n, lr_shift);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(f_sgd_step_obj, 2, 3, f_sgd_step);

static const mp_rom_map_elem_t existnn_f_globals_table[] = {
    { MP_ROM_QSTR(MP_QSTR___name__),   MP_ROM_QSTR(MP_QSTR_F) },
    { MP_ROM_QSTR(MP_QSTR_relu),       MP_ROM_PTR(&f_relu_obj) },
    { MP_ROM_QSTR(MP_QSTR_leaky_relu), MP_ROM_PTR(&f_leaky_relu_obj) },
    { MP_ROM_QSTR(MP_QSTR_lut_init),   MP_ROM_PTR(&f_lut_init_obj) },
    { MP_ROM_QSTR(MP_QSTR_lut),        MP_ROM_PTR(&f_lut_obj) },
    { MP_ROM_QSTR(MP_QSTR_maxpool2x2), MP_ROM_PTR(&f_maxpool2x2_obj) },
    { MP_ROM_QSTR(MP_QSTR_add),        MP_ROM_PTR(&f_add_obj) },
    { MP_ROM_QSTR(MP_QSTR_mul),        MP_ROM_PTR(&f_mul_obj) },
    { MP_ROM_QSTR(MP_QSTR_rmsnorm),    MP_ROM_PTR(&f_rmsnorm_obj) },
    { MP_ROM_QSTR(MP_QSTR_argmax),     MP_ROM_PTR(&f_argmax_obj) },
    { MP_ROM_QSTR(MP_QSTR_topk),       MP_ROM_PTR(&f_topk_obj) },
    { MP_ROM_QSTR(MP_QSTR_sgd_step),   MP_ROM_PTR(&f_sgd_step_obj) },
};
static MP_DEFINE_CONST_DICT(existnn_f_globals, existnn_f_globals_table);

static const mp_obj_module_t existnn_f_module = {
    .base = { &mp_type_module },
    .globals = (mp_obj_dict_t *)&existnn_f_globals,
};

/* ============================================================================
 * Top-Level Module: existnn
 * ============================================================================ */

static mp_obj_t mod_version(void) {
    mp_obj_t items[3] = {
        MP_OBJ_NEW_SMALL_INT(EXIST_NN_VERSION_MAJOR),
        MP_OBJ_NEW_SMALL_INT(2), /* ENN v2 runtime */
        MP_OBJ_NEW_SMALL_INT(EXIST_NN_VERSION_PATCH),
    };
    return mp_obj_new_tuple(3, items);
}
static MP_DEFINE_CONST_FUN_OBJ_0(mod_version_obj, mod_version);

static mp_obj_t mod_tick_ms(void) {
    return mp_obj_new_int_from_uint(enn_port_tick_ms());
}
static MP_DEFINE_CONST_FUN_OBJ_0(mod_tick_ms_obj, mod_tick_ms);

/* Simple read_file(path, offset=0, size=-1) helper for scripts on no-VFS ports */
static mp_obj_t mod_read_file(size_t n_args, const mp_obj_t *args) {
    const char *path = mp_obj_str_get_str(args[0]);
    uint32_t offset = (n_args >= 2) ? (uint32_t)mp_obj_get_int(args[1]) : 0U;
    mp_int_t req    = (n_args >= 3) ? mp_obj_get_int(args[2]) : -1;
    uint32_t fsz = 0U;
    enn_port_file_t *fh = enn_port_file_open(path, &fsz);
    if (!fh) mp_raise_OSError(2);
    if (offset > fsz) offset = fsz;
    uint32_t avail = fsz - offset;
    uint32_t n = (req < 0 || (uint32_t)req > avail) ? avail : (uint32_t)req;
    vstr_t vstr;
    vstr_init_len(&vstr, n);
    int rc = (n > 0U) ? enn_port_file_read(fh, offset, vstr.buf, n) : Q_OK;
    enn_port_file_close(fh);
    if (rc != Q_OK) {
        vstr_clear(&vstr);
        mp_raise_OSError(5);
    }
    return mp_obj_new_bytes_from_vstr(&vstr);
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(mod_read_file_obj, 1, 3, mod_read_file);

static const mp_rom_map_elem_t existnn_module_globals_table[] = {
    { MP_ROM_QSTR(MP_QSTR___name__),    MP_ROM_QSTR(MP_QSTR_existnn) },
    { MP_ROM_QSTR(MP_QSTR_version),     MP_ROM_PTR(&mod_version_obj) },
    { MP_ROM_QSTR(MP_QSTR_tick_ms),     MP_ROM_PTR(&mod_tick_ms_obj) },
    { MP_ROM_QSTR(MP_QSTR_read_file),   MP_ROM_PTR(&mod_read_file_obj) },
    { MP_ROM_QSTR(MP_QSTR_Model),       MP_ROM_PTR(&existnn_model_type) },
    { MP_ROM_QSTR(MP_QSTR_Pack),        MP_ROM_PTR(&existnn_pack_type) },
    { MP_ROM_QSTR(MP_QSTR_F),           MP_ROM_PTR(&existnn_f_module) },
    { MP_ROM_QSTR(MP_QSTR_DTYPE_I8),    MP_ROM_INT(Q_DTYPE_I8) },
    { MP_ROM_QSTR(MP_QSTR_DTYPE_I4),    MP_ROM_INT(Q_DTYPE_I4) },
    { MP_ROM_QSTR(MP_QSTR_DTYPE_I32),   MP_ROM_INT(Q_DTYPE_I32) },
    { MP_ROM_QSTR(MP_QSTR_LUT_RELU),    MP_ROM_INT(EXISTNN_LUT_RELU) },
    { MP_ROM_QSTR(MP_QSTR_LUT_SIGMOID), MP_ROM_INT(EXISTNN_LUT_SIGMOID) },
    { MP_ROM_QSTR(MP_QSTR_LUT_TANH),    MP_ROM_INT(EXISTNN_LUT_TANH) },
    { MP_ROM_QSTR(MP_QSTR_LUT_SILU),    MP_ROM_INT(EXISTNN_LUT_SILU) },
    { MP_ROM_QSTR(MP_QSTR_LUT_GELU),    MP_ROM_INT(EXISTNN_LUT_GELU) },
};
static MP_DEFINE_CONST_DICT(existnn_module_globals, existnn_module_globals_table);

const mp_obj_module_t mp_module_existnn = {
    .base = { &mp_type_module },
    .globals = (mp_obj_dict_t *)&existnn_module_globals,
};

MP_REGISTER_MODULE(MP_QSTR_existnn, mp_module_existnn);
