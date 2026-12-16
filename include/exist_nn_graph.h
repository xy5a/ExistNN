#ifndef EXIST_NN_GRAPH_H
#define EXIST_NN_GRAPH_H

/*
 * ExistNN v2 (ENN2) Static Graph Executor & Stateless Fixed-Point Ops
 *
 * 100% portable C99 (zero malloc, zero stdio, zero OS headers).
 * Works identically on ExistOS v2 (.exp), ExistOS v3 (ExistOS.sys), and PC hosts.
 *
 * ENN2 binary layout (little-endian, 4-byte aligned):
 *   [0 .. 15]   q_graph_header_t ("ENN2", version=2, tensor_count, op_count, slot_count, min_arena_bytes)
 *   [16 .. ]    q_tensor_t[tensor_count]   (32 B each)
 *               q_slot_t[slot_count]       (16 B each: INPUT / OUTPUT / STATE slices in arena)
 *               q_op_t[op_count]           (24 B each: static graph bytecode ops)
 *               weight/qparam/LUT payload  (4-byte aligned)
 */

#include "exist_nn.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ENN2_MAGIC_0 'E'
#define ENN2_MAGIC_1 'N'
#define ENN2_MAGIC_2 'N'
#define ENN2_MAGIC_3 '2'
#define ENN2_VERSION 2U

#define Q_TENSOR_NONE 0xFFFFU

/* Slot kinds for Model.input(i) / Model.output(i) / Model.state(i) / swap KV */
typedef enum {
    Q_SLOT_INPUT  = 0,
    Q_SLOT_OUTPUT = 1,
    Q_SLOT_STATE  = 2,
    Q_SLOT_KV     = 3   /* Swap-backed KV cache slot (allocated outside 96KB SRAM arena) */
} q_slot_kind_t;

/* Static graph opcodes */
typedef enum {
    Q_OP_NOP        = 0,
    Q_OP_CONV2D     = 1,  /* w_tensor, b_tensor, in_off, out_off, p0=in_h, p1=in_w, p2=(stride<<4)|pad */
    Q_OP_MAXPOOL2X2 = 2,  /* in_off, out_off, p0=in_h, p1=in_w, p2=ch */
    Q_OP_LINEAR     = 3,  /* w_tensor, b_tensor, in_off, out_off */
    Q_OP_RELU       = 4,  /* in_off, out_off, p0=len, p1=(uint16_t)(int8_t)zp */
    Q_OP_LEAKY_RELU = 5,  /* in_off, out_off, p0=len, p1=zp, p2=neg_shift */
    Q_OP_LUT        = 6,  /* w_tensor=256B LUT tensor, in_off, out_off, p0=len */
    Q_OP_ADD        = 7,  /* in_off=a, aux_off=b, out_off=out, p0=len, p1=rshift */
    Q_OP_MUL        = 8,  /* in_off=a, aux_off=b, out_off=out, p0=len, p1=rshift */
    Q_OP_RMSNORM    = 9,  /* w_tensor=opt gamma (or Q_TENSOR_NONE), in_off, out_off, p0=len */
    Q_OP_EMBED      = 10, /* w_tensor=[vocab, dim], in_off=u8/u16 token_id, out_off, p0=dim */
    Q_OP_ROPE       = 11, /* w_tensor=cos_sin Q15[max_seq,hd], in_off, out_off, aux_off=u16 pos, p0=n_heads, p1=hd, p2=max_seq, flags&1=split_half */
    Q_OP_KV_WRITE   = 12, /* w_tensor=kv_slot_idx, in_off=k_or_v, aux_off=u16 pos, p0=kv_dim, p1=max_seq, flags&1=is_v */
    Q_OP_ATTN       = 13  /* w_tensor=kv_slot_idx, b_tensor=max_seq, in_off=q, out_off=out, aux_off=u16 pos, p0=n_heads, p1=(n_kv_heads<<8)|hd, p2=qk_mult_q15 */
} q_op_type_t;

/* 16-byte ENN2 header (unified with q_file_header_t) */
typedef q_file_header_t q_graph_header_t;

/* 16-byte I/O or persistent state slot descriptor */
typedef struct {
    uint8_t  kind;         /* q_slot_kind_t */
    uint8_t  dtype;        /* q_dtype_t */
    uint8_t  flags;
    uint8_t  reserved;
    uint16_t shape[2];     /* e.g. [28, 28] or [10, 1] */
    uint32_t arena_offset; /* byte offset inside arena */
    uint32_t byte_size;    /* length in bytes */
} q_slot_t;

/* 24-byte static graph instruction */
typedef struct {
    uint8_t  op_type;      /* q_op_type_t */
    uint8_t  flags;
    uint16_t w_tensor;     /* tensor index or Q_TENSOR_NONE */
    uint16_t b_tensor;     /* bias tensor index or Q_TENSOR_NONE */
    uint16_t p0;
    uint32_t in_offset;
    uint32_t out_offset;
    uint32_t aux_offset;
    uint16_t p1;
    uint16_t p2;
} q_op_t;

/* Optional per-op poll hook (e.g. MicroPython MICROPY_EVENT_POLL_HOOK / key interrupt).
 * Return non-zero to abort execution early with Q_ERR_ABORT. */
#define Q_ERR_ABORT (-5)
typedef int (*q_poll_fn)(void *user_ctx);

/* Zero-malloc static graph handle (caller owns backing arrays) */
typedef struct {
    q_ctx_t     *ctx;
    q_tensor_t  *tensors;
    q_slot_t    *slots;
    q_op_t      *ops;
    uint16_t     tensor_count;
    uint16_t     slot_count;
    uint16_t     op_count;
    uint32_t     min_arena_bytes;
    uint8_t     *kv_cache;
    uint32_t     kv_cache_bytes;
} q_graph_t;

/* --- Graph Loader & Executor --- */
int q_graph_read_header(q_ctx_t *ctx, q_graph_header_t *hdr);
int q_graph_load(q_ctx_t *ctx, q_graph_t *g,
                 q_tensor_t *t_buf, uint16_t max_t,
                 q_slot_t   *s_buf, uint16_t max_s,
                 q_op_t     *op_buf, uint16_t max_op);
const q_slot_t *q_graph_find_slot(const q_graph_t *g, uint8_t kind, uint16_t index);
void q_graph_reset_states(const q_graph_t *g, uint8_t *arena, uint32_t arena_len);
int q_graph_run(const q_graph_t *g, uint8_t *arena, uint32_t arena_len,
                q_poll_fn poll_cb, void *poll_ctx);

#ifdef __cplusplus
}
#endif

#endif /* EXIST_NN_GRAPH_H */
