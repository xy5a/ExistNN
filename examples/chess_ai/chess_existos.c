#define EXIST_NN_EXISTOS_CRT
#include "exist_nn_existos.h"
#include "../common/bench_util.h"
#include "chess_engine.h"

/* Static zero-malloc buffers (~36 KB total .bss) */
static uint8_t        g_fobj_model[EXISTOS_FOBJ_SIZE] __attribute__((aligned(8)));
static uint8_t        g_model_ram[32768]              __attribute__((aligned(8)));
static chess_search_t g_search;

static char piece_to_char(int8_t pc) {
    static const char map[14] = "kqrbnp.PNBRQK";
    return map[pc + 6];
}

/* Render 8x8 chessboard on left + live AI telemetry on right of HP 39gII 256x127 LCD */
static void lcd_draw_board(const chess_pos_t *pos, const char *title,
                           const char *move_str, int score_cp,
                           uint32_t nodes, uint32_t ms, uint32_t nps, int solved) {
    bench_sbuf_t sb;
    llapi_disp_clean(255);
    for (int r = 0; r < 8; ++r) {
        bench_sb_init(&sb);
        bench_sb_putc(&sb, (char)('8' - r));
        bench_sb_putc(&sb, ' ');
        for (int f = 0; f < 8; ++f) {
            bench_sb_putc(&sb, piece_to_char(pos->sq[r * 8 + f]));
            bench_sb_putc(&sb, ' ');
        }
        bench_sb_str(&sb, "| ");
        if (r == 0) {
            bench_sb_str(&sb, title);
        } else if (r == 1) {
            bench_sb_str(&sb, "Move: ");
            bench_sb_str(&sb, move_str);
        } else if (r == 2) {
            bench_sb_str(&sb, "Eval: ");
            if (score_cp > 28000) bench_sb_str(&sb, "+MATE");
            else if (score_cp < -28000) bench_sb_str(&sb, "-MATE");
            else {
                if (score_cp >= 0) bench_sb_putc(&sb, '+');
                bench_sb_i32(&sb, score_cp);
                bench_sb_str(&sb, "cp");
            }
        } else if (r == 3) {
            bench_sb_str(&sb, "Nodes:");
            bench_sb_u32(&sb, nodes);
        } else if (r == 4) {
            bench_sb_str(&sb, "Time: ");
            bench_sb_u32(&sb, ms);
            bench_sb_str(&sb, "ms");
        } else if (r == 5) {
            bench_sb_str(&sb, "NPS:  ");
            bench_sb_u32(&sb, nps);
        } else if (r == 6) {
            bench_sb_str(&sb, "Puz:  ");
            bench_sb_i32(&sb, solved);
            bench_sb_str(&sb, "/6 OK");
        } else {
            bench_sb_str(&sb, "NNUE 25KB");
        }
        bench_lcd_line(r, sb.buf);
    }
}

static void app_main(void) {
    existos_perf_max();

    llapi_disp_clean(255);
    bench_lcd_line(0, "ExistNN Chess AI");
    bench_lcd_line(1, "NNUE 768->32->16->1");
    bench_lcd_line(2, "Loading model...");

    bench_puts("\n=== ExistNN Chess AI (NNUE-lite 768->32->16->1, Perf=0) ===\n");

    if (bench_open_compat(g_fobj_model, "/chess_nnue.enn", "chess_nnue.enn") != 0) {
        bench_puts("[FAIL] open chess_nnue.enn\n");
        llapi_exit();
        return;
    }
    int mbytes = ll_fs_read(g_fobj_model, g_model_ram, sizeof(g_model_ram));
    ll_fs_close(g_fobj_model);
    bench_puts("Loaded chess_nnue.enn: "); bench_put_i32(mbytes); bench_puts(" B\n");

    q_ctx_t ctx;
    q_ctx_init_ram(&ctx, g_model_ram);
    q_tensor_t tensors[8];
    uint16_t tcount = 0;
    if (q_enn_read_tensors(&ctx, tensors, 8, &tcount) != Q_OK || tcount != 6) {
        bench_puts("[FAIL] parse chess_nnue.enn\n");
        llapi_exit();
        return;
    }

    memset(&g_search, 0, sizeof(g_search));
    g_search.nn_ctx = &ctx;
    g_search.nn_tensors = tensors;

    /* 1. Pure NN eval micro-benchmark (100 consecutive evals) */
    chess_pos_t start_pos;
    chess_from_fen(&start_pos, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    uint32_t te0 = llapi_get_tick_us();
    int8_t raw0 = 0;
    for (int i = 0; i < 100; ++i) raw0 = chess_nn_eval_raw(&g_search, &start_pos);
    uint32_t te_us = llapi_get_tick_us() - te0;
    bench_puts("NN Eval (100x): "); bench_put_u32(te_us);
    bench_puts(" us ("); bench_put_u32(te_us / 100u);
    bench_puts(" us/eval, start_raw="); bench_put_i32(raw0); bench_puts(")\n");

    /* 2. 6-Puzzle Tactical Suite (Depth-3 Alpha-Beta + Quiescence) */
    int solved = 0;
    uint32_t total_nodes = 0, total_evals = 0;
    uint32_t tp0 = llapi_get_tick_ms();

    for (int i = 0; i < 6; ++i) {
        chess_pos_t pos;
        chess_from_fen(&pos, k_chess_puzzles[i].fen);
        uint32_t t0 = llapi_get_tick_ms();
        chess_move_t best = 0;
        int score = chess_search_best(&g_search, &pos, 3, &best);
        uint32_t dt = llapi_get_tick_ms() - t0;
        char uci[6];
        chess_move_to_uci(best, uci);
        int ok = chess_str_eq(uci, k_chess_puzzles[i].expected_uci);
        if (ok) solved++;
        total_nodes += g_search.nodes;
        total_evals += g_search.nn_evals;

        bench_puts(ok ? "  [PASS] " : "  [FAIL] ");
        bench_puts(k_chess_puzzles[i].name);
        bench_puts(" -> "); bench_puts(uci);
        bench_puts(" (score="); bench_put_i32(score);
        bench_puts(" cp, nodes="); bench_put_u32(g_search.nodes);
        bench_puts(", "); bench_put_u32(dt); bench_puts(" ms)\n");
    }

    uint32_t tp_ms = llapi_get_tick_ms() - tp0;
    uint32_t nps = (tp_ms > 0) ? (uint32_t)(((uint64_t)total_nodes * 1000ULL) / tp_ms) : 0;
    bench_puts("[Puzzles] Solved "); bench_put_i32(solved);
    bench_puts("/6 | nodes="); bench_put_u32(total_nodes);
    bench_puts(" | evals="); bench_put_u32(total_evals);
    bench_puts(" | "); bench_put_u32(tp_ms);
    bench_puts(" ms ("); bench_put_u32(nps); bench_puts(" NPS)\n");

    /* 3. Live 4-ply AI vs AI Showcase rendered on HP 39gII LCD */
    chess_pos_t game;
    chess_from_fen(&game, "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3");
    bench_puts("[AI Self-Play] 4 plies (depth=3) from Open Game:\n");
    for (int ply = 0; ply < 4; ++ply) {
        uint32_t t0 = llapi_get_tick_ms();
        chess_move_t mv = 0;
        int sc = chess_search_best(&g_search, &game, 3, &mv);
        uint32_t dt = llapi_get_tick_ms() - t0;
        uint32_t mnps = (dt > 0) ? (uint32_t)(((uint64_t)g_search.nodes * 1000ULL) / dt) : 0;
        if (mv == 0) break;
        char uci[6];
        chess_move_to_uci(mv, uci);
        chess_make_move(&game, mv);

        bench_puts("  Ply "); bench_put_i32(ply + 1);
        bench_puts(": "); bench_puts(uci);
        bench_puts(" eval="); bench_put_i32(sc);
        bench_puts(" cp ("); bench_put_u32(g_search.nodes);
        bench_puts(" nodes, "); bench_put_u32(dt); bench_puts(" ms, ");
        bench_put_u32(mnps); bench_puts(" NPS)\n");

        lcd_draw_board(&game, "ExistNN Chess", uci, sc, g_search.nodes, dt, mnps, solved);
        llapi_delay_ms(400);
    }

    bench_puts("=== CHESS AI BENCHMARK COMPLETE ===\n");
    for (int i = 0; i < 40; ++i) llapi_delay_ms(100);
    llapi_exit();
}
