#ifndef EXISTNN_CHESS_ENGINE_H
#define EXISTNN_CHESS_ENGINE_H

#include "exist_nn.h"
#include <stdint.h>
#include <string.h>

/*
 * ExistNN Chess Engine (Pure C, zero-malloc, zero-libc, zero-float)
 *
 * Board layout: sq = rank * 8 + file (0 = a8 .. 63 = h1).
 * Pieces: 0 = empty, +1..+6 = White P,N,B,R,Q,K, -1..-6 = Black P,N,B,R,Q,K.
 * Evaluation: 100% neural via ExistNN 768->32->16->1 INT8 NNUE-lite (.enn),
 *             with fused ReLU in FC1/FC2 and signed centipawn regression in FC3.
 */

#define CHESS_INF   30000
#define CHESS_MATE  29000

typedef struct {
    int8_t sq[64];
    int    side; /* +1 = White to move, -1 = Black to move */
} chess_pos_t;

/* Move encoding: bits 0..5 = from, bits 6..11 = to, bits 12..15 = promo piece (0 or 5=Q) */
typedef uint16_t chess_move_t;

static inline chess_move_t chess_mk_move(int from, int to, int promo) {
    return (chess_move_t)((from & 63) | ((to & 63) << 6) | ((promo & 15) << 12));
}
static inline int chess_m_from(chess_move_t m)  { return (int)(m & 63u); }
static inline int chess_m_to(chess_move_t m)    { return (int)((m >> 6) & 63u); }
static inline int chess_m_promo(chess_move_t m) { return (int)((m >> 12) & 15u); }

#define CHESS_MAX_PLY    8
#define CHESS_MAX_QPLY   6
#define CHESS_MAX_MOVES  218
#define CHESS_MAX_QMOVES 96

typedef struct {
    q_ctx_t          *nn_ctx;
    const q_tensor_t *nn_tensors; /* 6 tensors: w1,b1, w2,b2, w3,b3 */
    uint32_t          nodes;
    uint32_t          nn_evals;
    int8_t            feat[768] __attribute__((aligned(4)));
    int8_t            h1[32]    __attribute__((aligned(4)));
    int8_t            h2[16]    __attribute__((aligned(4)));
    int8_t            out[4]    __attribute__((aligned(4)));
    /* Heap-backed move lists (keeps UICore FreeRTOS stack usage < 400 B) */
    chess_move_t      ab_moves[CHESS_MAX_PLY][CHESS_MAX_MOVES];
    chess_move_t      q_moves[CHESS_MAX_QPLY][CHESS_MAX_QMOVES];
    chess_move_t      ui_moves[CHESS_MAX_MOVES];
} chess_search_t;

typedef struct {
    const char *name;
    const char *fen;
    const char *expected_uci;
} chess_puzzle_t;

static const chess_puzzle_t k_chess_puzzles[6] = {
    { "Back-Rank Mate", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",                             "d1d8"  },
    { "Queen Mate-in-1","6k1/5p1p/5BpQ/8/8/8/5PPP/6K1 w - - 0 1",                             "h6g7"  },
    { "Mate-in-2 (d3)", "r5k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - - 0 1",                           "d2d8"  },
    { "Free Queen",     "r1b1kbnr/pppp1ppp/2n5/4q3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",  "f3e5"  },
    { "Royal Fork",     "q3k3/8/8/1N6/8/8/8/4K3 w - - 0 1",                                   "b5c7"  },
    { "Promotion",      "7k/4P3/8/8/8/8/8/4K3 w - - 0 1",                                     "e7e8q" },
};

static inline void chess_move_to_uci(chess_move_t m, char out[6]) {
    int f = chess_m_from(m);
    int t = chess_m_to(m);
    out[0] = (char)('a' + (f & 7));
    out[1] = (char)('8' - (f >> 3));
    out[2] = (char)('a' + (t & 7));
    out[3] = (char)('8' - (t >> 3));
    if (chess_m_promo(m)) {
        out[4] = 'q';
        out[5] = '\0';
    } else {
        out[4] = '\0';
    }
}

static inline int chess_str_eq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a != *b) return 0;
        ++a; ++b;
    }
    return *a == *b;
}

static void chess_from_fen(chess_pos_t *pos, const char *fen) {
    memset(pos->sq, 0, sizeof(pos->sq));
    pos->side = 1;
    int sq = 0;
    const char *p = fen;
    while (*p && *p != ' ' && sq < 64) {
        char c = *p++;
        if (c == '/') continue;
        if (c >= '1' && c <= '8') {
            sq += (c - '0');
            continue;
        }
        int8_t pc = 0;
        switch (c) {
            case 'P': pc =  1; break; case 'N': pc =  2; break; case 'B': pc =  3; break;
            case 'R': pc =  4; break; case 'Q': pc =  5; break; case 'K': pc =  6; break;
            case 'p': pc = -1; break; case 'n': pc = -2; break; case 'b': pc = -3; break;
            case 'r': pc = -4; break; case 'q': pc = -5; break; case 'k': pc = -6; break;
            default: break;
        }
        pos->sq[sq++] = pc;
    }
    while (*p == ' ') ++p;
    if (*p == 'b') pos->side = -1;
}

/* Check if square `sq` is attacked by side `attacker` (+1 or -1) */
static int chess_is_attacked(const chess_pos_t *pos, int sq, int attacker) {
    int r = sq >> 3, f = sq & 7;

    /* Pawn attacks */
    int pr = r + attacker; /* White (+1) pawns attack upwards (from r+1); Black (-1) from r-1 */
    if (pr >= 0 && pr < 8) {
        int8_t pawn = (int8_t)attacker;
        if (f > 0 && pos->sq[pr * 8 + (f - 1)] == pawn) return 1;
        if (f < 7 && pos->sq[pr * 8 + (f + 1)] == pawn) return 1;
    }

    /* Knight attacks */
    static const int8_t k_dr[8] = { -2,-2,-1,-1, 1, 1, 2, 2 };
    static const int8_t k_df[8] = { -1, 1,-2, 2,-2, 2,-1, 1 };
    int8_t knight = (int8_t)(2 * attacker);
    for (int i = 0; i < 8; ++i) {
        int nr = r + k_dr[i], nf = f + k_df[i];
        if ((unsigned)nr < 8u && (unsigned)nf < 8u && pos->sq[nr * 8 + nf] == knight) return 1;
    }

    /* King attacks */
    int8_t king = (int8_t)(6 * attacker);
    for (int dr = -1; dr <= 1; ++dr) {
        for (int df = -1; df <= 1; ++df) {
            if (dr == 0 && df == 0) continue;
            int nr = r + dr, nf = f + df;
            if ((unsigned)nr < 8u && (unsigned)nf < 8u && pos->sq[nr * 8 + nf] == king) return 1;
        }
    }

    /* Diagonal rays (Bishop / Queen) */
    static const int8_t d_dr[4] = { -1, -1,  1,  1 };
    static const int8_t d_df[4] = { -1,  1, -1,  1 };
    int8_t bishop = (int8_t)(3 * attacker);
    int8_t queen  = (int8_t)(5 * attacker);
    for (int d = 0; d < 4; ++d) {
        int nr = r + d_dr[d], nf = f + d_df[d];
        while ((unsigned)nr < 8u && (unsigned)nf < 8u) {
            int8_t pc = pos->sq[nr * 8 + nf];
            if (pc != 0) {
                if (pc == bishop || pc == queen) return 1;
                break;
            }
            nr += d_dr[d]; nf += d_df[d];
        }
    }

    /* Orthogonal rays (Rook / Queen) */
    static const int8_t o_dr[4] = { -1, 1,  0, 0 };
    static const int8_t o_df[4] = {  0, 0, -1, 1 };
    int8_t rook = (int8_t)(4 * attacker);
    for (int d = 0; d < 4; ++d) {
        int nr = r + o_dr[d], nf = f + o_df[d];
        while ((unsigned)nr < 8u && (unsigned)nf < 8u) {
            int8_t pc = pos->sq[nr * 8 + nf];
            if (pc != 0) {
                if (pc == rook || pc == queen) return 1;
                break;
            }
            nr += o_dr[d]; nf += o_df[d];
        }
    }
    return 0;
}

static int chess_in_check(const chess_pos_t *pos, int side) {
    int8_t king = (int8_t)(6 * side);
    for (int sq = 0; sq < 64; ++sq) {
        if (pos->sq[sq] == king) {
            return chess_is_attacked(pos, sq, -side);
        }
    }
    return 1; /* King missing */
}

static inline int8_t chess_make_move(chess_pos_t *pos, chess_move_t m) {
    int from = chess_m_from(m);
    int to   = chess_m_to(m);
    int8_t cap = pos->sq[to];
    int8_t pc  = pos->sq[from];
    pos->sq[from] = 0;
    if (chess_m_promo(m)) {
        pos->sq[to] = (int8_t)(5 * pos->side); /* Promote to Queen */
    } else {
        pos->sq[to] = pc;
    }
    pos->side = -pos->side;
    return cap;
}

static inline void chess_unmake_move(chess_pos_t *pos, chess_move_t m, int8_t cap) {
    pos->side = -pos->side;
    int from = chess_m_from(m);
    int to   = chess_m_to(m);
    if (chess_m_promo(m)) {
        pos->sq[from] = (int8_t)(1 * pos->side); /* Restore Pawn */
    } else {
        pos->sq[from] = pos->sq[to];
    }
    pos->sq[to] = cap;
}

/* Generate pseudo-legal moves (or captures+promotions only if captures_only != 0) */
static int chess_gen_moves(const chess_pos_t *pos, chess_move_t *moves, int max_moves, int captures_only) {
    int n = 0;
    int side = pos->side;

    static const int8_t k_dr[8] = { -2,-2,-1,-1, 1, 1, 2, 2 };
    static const int8_t k_df[8] = { -1, 1,-2, 2,-2, 2,-1, 1 };
    static const int8_t s_dr[8] = { -1,-1, 1, 1,-1, 1, 0, 0 };
    static const int8_t s_df[8] = { -1, 1,-1, 1, 0, 0,-1, 1 };

#define CHESS_PUSH_MOVE(mv) do { if (n < max_moves) moves[n++] = (mv); } while (0)

    for (int sq = 0; sq < 64 && n < max_moves; ++sq) {
        int8_t pc = pos->sq[sq];
        if (pc == 0 || (pc > 0 ? 1 : -1) != side) continue;
        int pt = (pc > 0) ? pc : -pc;
        int r = sq >> 3, f = sq & 7;

        if (pt == 1) {
            /* Pawn */
            int dir = -side; /* White moves rank -1, Black moves rank +1 */
            int promo_rank = (side == 1) ? 0 : 7;
            int start_rank = (side == 1) ? 6 : 1;
            int nr = r + dir;
            if ((unsigned)nr < 8u) {
                int to = nr * 8 + f;
                if (pos->sq[to] == 0) {
                    if (nr == promo_rank) {
                        CHESS_PUSH_MOVE(chess_mk_move(sq, to, 5));
                    } else if (!captures_only) {
                        CHESS_PUSH_MOVE(chess_mk_move(sq, to, 0));
                        if (r == start_rank) {
                            int to2 = (r + 2 * dir) * 8 + f;
                            if (pos->sq[to2] == 0) CHESS_PUSH_MOVE(chess_mk_move(sq, to2, 0));
                        }
                    }
                }
                for (int df = -1; df <= 1; df += 2) {
                    int nf = f + df;
                    if ((unsigned)nf < 8u) {
                        int cto = nr * 8 + nf;
                        int8_t target = pos->sq[cto];
                        if (target != 0 && (target > 0 ? 1 : -1) == -side) {
                            CHESS_PUSH_MOVE(chess_mk_move(sq, cto, (nr == promo_rank) ? 5 : 0));
                        }
                    }
                }
            }
        } else if (pt == 2) {
            /* Knight */
            for (int i = 0; i < 8; ++i) {
                int nr = r + k_dr[i], nf = f + k_df[i];
                if ((unsigned)nr >= 8u || (unsigned)nf >= 8u) continue;
                int to = nr * 8 + nf;
                int8_t target = pos->sq[to];
                if (target != 0 && (target > 0 ? 1 : -1) == side) continue;
                if (captures_only && target == 0) continue;
                CHESS_PUSH_MOVE(chess_mk_move(sq, to, 0));
            }
        } else if (pt == 6) {
            /* King */
            for (int i = 0; i < 8; ++i) {
                int nr = r + s_dr[i], nf = f + s_df[i];
                if ((unsigned)nr >= 8u || (unsigned)nf >= 8u) continue;
                int to = nr * 8 + nf;
                int8_t target = pos->sq[to];
                if (target != 0 && (target > 0 ? 1 : -1) == side) continue;
                if (captures_only && target == 0) continue;
                CHESS_PUSH_MOVE(chess_mk_move(sq, to, 0));
            }
        } else {
            /* Sliding pieces: B=0..3, R=4..7, Q=0..7 */
            int d0 = (pt == 4) ? 4 : 0;
            int d1 = (pt == 3) ? 4 : 8;
            for (int d = d0; d < d1; ++d) {
                int nr = r + s_dr[d], nf = f + s_df[d];
                while ((unsigned)nr < 8u && (unsigned)nf < 8u) {
                    int to = nr * 8 + nf;
                    int8_t target = pos->sq[to];
                    if (target == 0) {
                        if (!captures_only) CHESS_PUSH_MOVE(chess_mk_move(sq, to, 0));
                    } else {
                        if ((target > 0 ? 1 : -1) == -side) CHESS_PUSH_MOVE(chess_mk_move(sq, to, 0));
                        break;
                    }
                    nr += s_dr[d]; nf += s_df[d];
                }
            }
        }
    }
#undef CHESS_PUSH_MOVE
    return n;
}

/* MVV-LVA move scoring for alpha-beta pruning efficiency */
static inline int chess_move_score(const chess_pos_t *pos, chess_move_t m) {
    static const int val[7] = { 0, 100, 320, 330, 500, 900, 20000 };
    int s = 0;
    int8_t cap = pos->sq[chess_m_to(m)];
    if (cap != 0) {
        int8_t att = pos->sq[chess_m_from(m)];
        int v_cap = val[cap > 0 ? cap : -cap];
        int v_att = val[att > 0 ? att : -att];
        s += 10000 + v_cap * 10 - v_att;
    }
    if (chess_m_promo(m)) s += 9000;
    return s;
}

static inline void chess_pick_best(const chess_pos_t *pos, chess_move_t *moves, int n, int idx) {
    int best_i = idx;
    int best_s = chess_move_score(pos, moves[idx]);
    for (int i = idx + 1; i < n; ++i) {
        int s = chess_move_score(pos, moves[i]);
        if (s > best_s) {
            best_s = s;
            best_i = i;
        }
    }
    if (best_i != idx) {
        chess_move_t tmp = moves[idx];
        moves[idx] = moves[best_i];
        moves[best_i] = tmp;
    }
}

/* Neural Evaluation via ExistNN 768->32->16->1 (returns raw INT8 score in [-128, 127]) */
static int8_t chess_nn_eval_raw(chess_search_t *st, const chess_pos_t *pos) {
    memset(st->feat, 0, sizeof(st->feat));
    int side = pos->side;
    for (int sq = 0; sq < 64; ++sq) {
        int8_t pc = pos->sq[sq];
        if (pc == 0) continue;
        int pt = (pc > 0 ? pc : -pc) - 1; /* 0..5 */
        int is_stm = ((pc > 0 ? 1 : -1) == side);
        int plane = is_stm ? pt : (pt + 6);
        int mapped_sq = (side == 1) ? sq : (sq ^ 56);
        st->feat[plane * 64 + mapped_sq] = 1;
    }
    /* Fused ReLU on FC1/FC2 and signed regression on FC3 are self-described in .enn */
    q_linear_stream(st->nn_ctx, &st->nn_tensors[0], &st->nn_tensors[1], st->feat, st->h1);
    q_linear_stream(st->nn_ctx, &st->nn_tensors[2], &st->nn_tensors[3], st->h1,   st->h2);
    q_linear_stream(st->nn_ctx, &st->nn_tensors[4], &st->nn_tensors[5], st->h2,   st->out);
    st->nn_evals++;
    return st->out[0];
}

static inline int chess_nn_eval_cp(chess_search_t *st, const chess_pos_t *pos) {
    return (int)chess_nn_eval_raw(st, pos) * 8;
}

static int chess_quiesce(chess_search_t *st, chess_pos_t *pos, int alpha, int beta, int qply) {
    st->nodes++;
    int stand_pat = chess_nn_eval_cp(st, pos);
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;
    if (qply >= 4 || qply >= CHESS_MAX_QPLY) return alpha;

    chess_move_t *moves = st->q_moves[qply];
    int n = chess_gen_moves(pos, moves, CHESS_MAX_QMOVES, 1);
    for (int i = 0; i < n; ++i) {
        chess_pick_best(pos, moves, n, i);
        int8_t cap = chess_make_move(pos, moves[i]);
        if (chess_in_check(pos, -pos->side)) {
            chess_unmake_move(pos, moves[i], cap);
            continue;
        }
        int score = -chess_quiesce(st, pos, -beta, -alpha, qply + 1);
        chess_unmake_move(pos, moves[i], cap);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

static int chess_alphabeta(chess_search_t *st, chess_pos_t *pos,
                           int depth, int ply, int alpha, int beta,
                           chess_move_t *best_move_out) {
    /* Check extension: never drop into quiescence while in check (resolves mate-in-2 at depth 3) */
    if (depth <= 0 && ply < 5 && chess_in_check(pos, pos->side)) {
        depth = 1;
    }
    if (depth <= 0 || ply >= CHESS_MAX_PLY) {
        return chess_quiesce(st, pos, alpha, beta, 0);
    }
    st->nodes++;

    chess_move_t *moves = st->ab_moves[ply];
    int n = chess_gen_moves(pos, moves, CHESS_MAX_MOVES, 0);
    int legal = 0;
    chess_move_t local_best = 0;

    for (int i = 0; i < n; ++i) {
        chess_pick_best(pos, moves, n, i);
        int8_t cap = chess_make_move(pos, moves[i]);
        if (chess_in_check(pos, -pos->side)) {
            chess_unmake_move(pos, moves[i], cap);
            continue;
        }
        legal++;
        int score = -chess_alphabeta(st, pos, depth - 1, ply + 1, -beta, -alpha, NULL);
        chess_unmake_move(pos, moves[i], cap);

        if (score > alpha) {
            alpha = score;
            local_best = moves[i];
            if (alpha >= beta) break;
        }
    }

    if (legal == 0) {
        if (chess_in_check(pos, pos->side)) {
            return -(CHESS_MATE - ply);
        }
        return 0; /* Stalemate */
    }
    if (best_move_out) *best_move_out = local_best;
    return alpha;
}

static int chess_search_best(chess_search_t *st, chess_pos_t *pos, int depth, chess_move_t *out_move) {
    st->nodes = 0;
    st->nn_evals = 0;
    *out_move = 0;
    return chess_alphabeta(st, pos, depth, 0, -CHESS_INF, CHESS_INF, out_move);
}

#endif /* EXISTNN_CHESS_ENGINE_H */
