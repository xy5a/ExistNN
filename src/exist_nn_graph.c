#include "exist_nn_graph.h"
#include <string.h>

static int ctx_read_bytes(q_ctx_t *ctx, uint32_t offset, void *dst, uint32_t size) {
    if (!ctx || !dst) return Q_ERR_ARG;
    if (size == 0U) return Q_OK;
    if (ctx->direct_base != NULL) {
        memcpy(dst, ctx->direct_base + offset, size);
        return Q_OK;
    }
    if (!ctx->read_weights) return Q_ERR_IO;
    return ctx->read_weights(ctx->file_handle, offset, dst, size);
}

/* ============================================================================
 * ENN2 Static Graph Loader & Executor
 * ============================================================================ */

int q_graph_read_header(q_ctx_t *ctx, q_graph_header_t *hdr) {
    if (!ctx || !hdr) return Q_ERR_ARG;
    int rc = ctx_read_bytes(ctx, 0U, hdr, (uint32_t)sizeof(q_graph_header_t));
    if (rc != Q_OK) return rc;
    if (hdr->magic[0] != ENN2_MAGIC_0 || hdr->magic[1] != ENN2_MAGIC_1 ||
        hdr->magic[2] != ENN2_MAGIC_2 || hdr->magic[3] != ENN2_MAGIC_3 ||
        hdr->version != ENN2_VERSION) {
        return Q_ERR_MAGIC;
    }
    return Q_OK;
}

int q_graph_load(q_ctx_t *ctx, q_graph_t *g,
                 q_tensor_t *t_buf, uint16_t max_t,
                 q_slot_t   *s_buf, uint16_t max_s,
                 q_op_t     *op_buf, uint16_t max_op) {
    if (!ctx || !g || !t_buf || !s_buf || !op_buf) return Q_ERR_ARG;
    q_graph_header_t hdr;
    int rc = q_graph_read_header(ctx, &hdr);
    if (rc != Q_OK) return rc;
    if (hdr.tensor_count > max_t || hdr.slot_count > max_s || hdr.op_count > max_op) {
        return Q_ERR_BUF;
    }

    uint32_t off = (uint32_t)sizeof(q_graph_header_t);
    if (hdr.tensor_count > 0U) {
        uint32_t sz = (uint32_t)hdr.tensor_count * (uint32_t)sizeof(q_tensor_t);
        rc = ctx_read_bytes(ctx, off, t_buf, sz);
        if (rc != Q_OK) return rc;
        off += sz;
    }
    if (hdr.slot_count > 0U) {
        uint32_t sz = (uint32_t)hdr.slot_count * (uint32_t)sizeof(q_slot_t);
        rc = ctx_read_bytes(ctx, off, s_buf, sz);
        if (rc != Q_OK) return rc;
        off += sz;
    }
    if (hdr.op_count > 0U) {
        uint32_t sz = (uint32_t)hdr.op_count * (uint32_t)sizeof(q_op_t);
        rc = ctx_read_bytes(ctx, off, op_buf, sz);
        if (rc != Q_OK) return rc;
    }

    g->ctx             = ctx;
    g->tensors         = t_buf;
    g->slots           = s_buf;
    g->ops             = op_buf;
    g->tensor_count    = hdr.tensor_count;
    g->slot_count      = hdr.slot_count;
    g->op_count        = hdr.op_count;
    g->min_arena_bytes = hdr.min_arena_bytes;
    g->kv_cache        = NULL;
    g->kv_cache_bytes  = 0U;
    for (uint16_t i = 0; i < g->slot_count; ++i) {
        if (g->slots[i].kind == Q_SLOT_KV) {
            uint32_t end = g->slots[i].arena_offset + g->slots[i].byte_size;
            if (end > g->kv_cache_bytes) g->kv_cache_bytes = end;
        }
    }
    return Q_OK;
}

const q_slot_t *q_graph_find_slot(const q_graph_t *g, uint8_t kind, uint16_t index) {
    if (!g || !g->slots) return NULL;
    uint16_t seen = 0U;
    for (uint16_t i = 0; i < g->slot_count; ++i) {
        if (g->slots[i].kind == kind) {
            if (seen == index) return &g->slots[i];
            seen++;
        }
    }
    return NULL;
}

void q_graph_reset_states(const q_graph_t *g, uint8_t *arena, uint32_t arena_len) {
    if (!g || !g->slots) return;
    if (arena) {
        for (uint16_t i = 0; i < g->slot_count; ++i) {
            const q_slot_t *s = &g->slots[i];
            if (s->kind == Q_SLOT_STATE &&
                s->arena_offset <= arena_len &&
                s->byte_size <= arena_len - s->arena_offset) {
                memset(arena + s->arena_offset, 0, s->byte_size);
            }
        }
    }
    if (g->kv_cache != NULL && g->kv_cache_bytes > 0U) {
        memset(g->kv_cache, 0, g->kv_cache_bytes);
    }
}

int q_graph_run(const q_graph_t *g, uint8_t *arena, uint32_t arena_len,
                q_poll_fn poll_cb, void *poll_ctx) {
    if (!g || !g->ctx || !g->ops || !arena) return Q_ERR_ARG;
    if (arena_len < g->min_arena_bytes) return Q_ERR_BUF;

    for (uint16_t i = 0; i < g->op_count; ++i) {
        if (poll_cb != NULL && poll_cb(poll_ctx) != 0) {
            return Q_ERR_ABORT;
        }
        const q_op_t *op = &g->ops[i];
        const q_tensor_t *wt = (op->w_tensor < g->tensor_count) ? &g->tensors[op->w_tensor] : NULL;
        const q_tensor_t *bt = (op->b_tensor < g->tensor_count) ? &g->tensors[op->b_tensor] : NULL;
        const int8_t *in_ptr  = (const int8_t *)(arena + op->in_offset);
        int8_t       *out_ptr = (int8_t *)(arena + op->out_offset);
        const int8_t *aux_ptr = (const int8_t *)(arena + op->aux_offset);

        switch (op->op_type) {
        case Q_OP_NOP:
            break;

        case Q_OP_CONV2D: {
            if (!wt) return Q_ERR_ARG;
            int stride = (int)((op->p2 >> 4) & 0x0FU);
            int pad    = (int)(op->p2 & 0x0FU);
            if (stride <= 0) stride = 1;
            int rc = q_conv2d_stream(g->ctx, wt, bt, in_ptr,
                                     (int)op->p0, (int)op->p1,
                                     out_ptr, stride, pad);
            if (rc != Q_OK) return rc;
            break;
        }

        case Q_OP_MAXPOOL2X2:
            q_maxpool2x2_nhwc(in_ptr, (int)op->p0, (int)op->p1, (int)op->p2, out_ptr);
            break;

        case Q_OP_LINEAR: {
            if (!wt) return Q_ERR_ARG;
            int rc = q_linear_stream(g->ctx, wt, bt, in_ptr, out_ptr);
            if (rc != Q_OK) return rc;
            break;
        }

        case Q_OP_RELU:
            if (out_ptr != in_ptr) memcpy(out_ptr, in_ptr, op->p0);
            q_relu_i8(out_ptr, (int)op->p0, (int8_t)(op->p1 & 0xFFU));
            break;

        case Q_OP_LEAKY_RELU:
            if (out_ptr != in_ptr) memcpy(out_ptr, in_ptr, op->p0);
            q_leaky_relu_i8(out_ptr, (int)op->p0,
                            (int8_t)(op->p1 & 0xFFU), (uint8_t)(op->p2 & 0xFFU));
            break;

        case Q_OP_LUT: {
            if (!wt || wt->byte_size < 256U) return Q_ERR_ARG;
            int8_t lut[256];
            int rc = ctx_read_bytes(g->ctx, wt->offset, lut, 256U);
            if (rc != Q_OK) return rc;
            if (out_ptr != in_ptr) memcpy(out_ptr, in_ptr, op->p0);
            q_lut_apply(out_ptr, (int)op->p0, lut);
            break;
        }

        case Q_OP_ADD:
            q_add_i8(in_ptr, aux_ptr, out_ptr, (int)op->p0, (int)op->p1);
            break;

        case Q_OP_MUL:
            q_mul_i8(in_ptr, aux_ptr, out_ptr, (int)op->p0, (int)op->p1);
            break;

        case Q_OP_RMSNORM: {
            const int8_t *gamma = NULL;
            if (wt != NULL) {
                if (g->ctx->direct_base != NULL) {
                    gamma = (const int8_t *)(g->ctx->direct_base + wt->offset);
                } else if (g->ctx->tile_buf != NULL && wt->byte_size <= g->ctx->tile_buf_size) {
                    int rc = ctx_read_bytes(g->ctx, wt->offset, g->ctx->tile_buf, wt->byte_size);
                    if (rc != Q_OK) return rc;
                    gamma = (const int8_t *)g->ctx->tile_buf;
                }
            }
            q_rmsnorm_i8(in_ptr, gamma, out_ptr, (int)op->p0);
            break;
        }

        case Q_OP_EMBED: {
            if (!wt) return Q_ERR_ARG;
            uint32_t tok = (op->flags & 1U)
                ? (uint32_t)(*(const uint16_t *)(const void *)in_ptr)
                : (uint32_t)(*(const uint8_t *)(const void *)in_ptr);
            uint32_t dim = (uint32_t)op->p0;
            uint32_t row_off = tok * dim;
            if (row_off + dim > wt->byte_size) return Q_ERR_ARG;
            int rc = ctx_read_bytes(g->ctx, wt->offset + row_off, out_ptr, dim);
            if (rc != Q_OK) return rc;
            break;
        }

        case Q_OP_ROPE: {
            if (!wt) return Q_ERR_ARG;
            uint16_t pos = *(const uint16_t *)(const void *)aux_ptr;
            uint16_t n_heads = op->p0;
            uint16_t head_dim = op->p1;
            uint16_t max_seq = op->p2;
            if (pos >= max_seq || head_dim == 0U || head_dim > 128U) return Q_ERR_ARG;
            uint32_t row_bytes = (uint32_t)head_dim * 2U;
            uint32_t row_off = (uint32_t)pos * row_bytes;
            if (row_off + row_bytes > wt->byte_size) return Q_ERR_ARG;
            int16_t cs_row[128];
            int rc = ctx_read_bytes(g->ctx, wt->offset + row_off, cs_row, row_bytes);
            if (rc != Q_OK) return rc;
            q_rope_i8(in_ptr, out_ptr, (int)n_heads, (int)head_dim, cs_row, op->flags);
            break;
        }

        case Q_OP_KV_WRITE: {
            if (!g->kv_cache || op->w_tensor >= g->slot_count) return Q_ERR_ARG;
            const q_slot_t *kv_s = &g->slots[op->w_tensor];
            if (kv_s->kind != Q_SLOT_KV) return Q_ERR_ARG;
            uint16_t pos = *(const uint16_t *)(const void *)aux_ptr;
            uint32_t kv_dim = (uint32_t)op->p0;
            uint32_t max_seq = (uint32_t)op->p1;
            if (pos >= max_seq) return Q_ERR_ARG;
            uint32_t half_sz = max_seq * kv_dim;
            uint32_t rel = ((op->flags & 1U) ? half_sz : 0U) + (uint32_t)pos * kv_dim;
            if (rel + kv_dim > kv_s->byte_size ||
                kv_s->arena_offset + rel + kv_dim > g->kv_cache_bytes) {
                return Q_ERR_BUF;
            }
            memcpy(g->kv_cache + kv_s->arena_offset + rel, in_ptr, kv_dim);
            break;
        }

        case Q_OP_ATTN: {
            if (!g->kv_cache || op->w_tensor >= g->slot_count) return Q_ERR_ARG;
            const q_slot_t *kv_s = &g->slots[op->w_tensor];
            if (kv_s->kind != Q_SLOT_KV) return Q_ERR_ARG;
            uint16_t pos = *(const uint16_t *)(const void *)aux_ptr;
            int n_heads    = (int)op->p0;
            int n_kv_heads = (int)((op->p1 >> 8) & 0xFFU);
            int head_dim   = (int)(op->p1 & 0xFFU);
            uint32_t max_seq = (uint32_t)op->b_tensor;
            uint32_t kv_dim  = (uint32_t)(n_kv_heads * head_dim);
            uint32_t half_sz = max_seq * kv_dim;
            if (pos >= max_seq || kv_s->arena_offset + 2U * half_sz > g->kv_cache_bytes) {
                return Q_ERR_BUF;
            }
            const int8_t *k_cache = (const int8_t *)(g->kv_cache + kv_s->arena_offset);
            const int8_t *v_cache = k_cache + half_sz;
            int rc = q_attn_kv_i8(in_ptr, k_cache, v_cache, out_ptr,
                                  (int)pos, n_heads, n_kv_heads, head_dim, op->p2);
            if (rc != Q_OK) return rc;
            break;
        }

        default:
            return Q_ERR_ARG;
        }
    }
    return Q_OK;
}
