#include "chess_engine.h"
#include <stdio.h>
#include <time.h>

static uint8_t g_model_ram[32768] __attribute__((aligned(8)));

int main(void) {
    FILE *f = fopen("examples/chess_ai/chess_nnue.enn", "rb");
    if (!f) f = fopen("chess_nnue.enn", "rb");
    if (!f) {
        printf("[FAIL] cannot open chess_nnue.enn\n");
        return 1;
    }
    size_t sz = fread(g_model_ram, 1, sizeof(g_model_ram), f);
    fclose(f);

    q_ctx_t ctx;
    q_ctx_init_ram(&ctx, g_model_ram);
    q_tensor_t tensors[8];
    uint16_t tcount = 0;
    if (q_enn_read_tensors(&ctx, tensors, 8, &tcount) != Q_OK || tcount != 6) {
        printf("[FAIL] parse chess_nnue.enn (count=%u)\n", tcount);
        return 1;
    }

    chess_search_t st;
    memset(&st, 0, sizeof(st));
    st.nn_ctx = &ctx;
    st.nn_tensors = tensors;

    printf("=== ExistNN Chess AI (NNUE-lite 768->32->16->1, %zu B) ===\n", sz);

    /* 1. Bit-exact parity check against Python INT8 reference probes */
    struct { const char *name; const char *fen; int8_t expected; } probes[4] = {
        { "Startpos (White)", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  0 },
        { "White up a Queen", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 126 },
        { "Black up a Rook",  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1",  -60 },
        { "White +1 Pawn",    "rnbqkbnr/ppp1pppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", 14 },
    };
    for (int i = 0; i < 4; ++i) {
        chess_pos_t pos;
        chess_from_fen(&pos, probes[i].fen);
        int8_t got = chess_nn_eval_raw(&st, &pos);
        if (got != probes[i].expected) {
            printf("[FAIL] Parity %s: got=%d expected=%d\n", probes[i].name, (int)got, (int)probes[i].expected);
            return 1;
        }
    }
    printf("[PASS] Bit-exact NNUE-lite parity (4/4 canonical positions match Python)\n");

    /* 2. 6-Puzzle Tactical Suite (Depth-3 Alpha-Beta + Quiescence) */
    int solved = 0;
    uint32_t total_nodes = 0, total_evals = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int i = 0; i < 6; ++i) {
        chess_pos_t pos;
        chess_from_fen(&pos, k_chess_puzzles[i].fen);
        chess_move_t best = 0;
        int score = chess_search_best(&st, &pos, 3, &best);
        char uci[6];
        chess_move_to_uci(best, uci);
        int ok = chess_str_eq(uci, k_chess_puzzles[i].expected_uci);
        if (ok) solved++;
        total_nodes += st.nodes;
        total_evals += st.nn_evals;
        printf("  [%s] %-16s -> %-5s (exp %-5s) score=%+6d cp | nodes=%5u evals=%5u\n",
               ok ? "PASS" : "FAIL", k_chess_puzzles[i].name, uci,
               k_chess_puzzles[i].expected_uci, score, st.nodes, st.nn_evals);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("[SUMMARY] Solved %d/6 | total_nodes=%u | total_evals=%u | %.1f ms (%.0f NPS)\n",
           solved, total_nodes, total_evals, dt_ms, (double)total_nodes / (dt_ms / 1000.0));
    return (solved == 6) ? 0 : 1;
}
