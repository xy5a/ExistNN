/*
 * ExistNN Native Application for ExistOS v3 (HP 39gII, ARM926EJ-S @ 432 MHz)
 *
 * Zero permanent RAM footprint: all buffers (chess search state, model weights,
 * CNN activation arenas, FatFS handles) are allocated on-demand on entry and
 * completely freed on exit.
 */

#include "ExistNNApp.h"

#include "FreeRTOS.h"
#include "task.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "UI_Config.h"
#include "SystemUI.h"
#include "UICore.h"
#include "SystemFs.h"
#include "keyboard_gii39.h"
#include "sys_llapi.h"
#include "ff.h"

#include "exist_nn.h"
#include "exist_nn_graph.h"
#include "exist_nn_fatfs.h"
#include "chess_engine.h"

extern "C" {
void SystemNotifyUserActivity(void);
bool SystemCheckAutoPowerOff(void);
size_t getTotalHeapCapacity(void);
uint32_t getHeapAllocateSize(void);
void *SystemTryBorrowCasBuffer(size_t bytes);
void SystemReleaseCasStack(void);
}

namespace {

enum TabMode {
    TAB_CHESS  = 0,
    TAB_MNIST  = 1,
    TAB_EMNIST = 2
};

struct ExistNNState {
    UI_Display *disp;
    int         tab;
    int         shift;

    /* Chess state */
    bool        chess_ready;
    bool        chess_in_scratch;
    uint8_t    *chess_ram;
    uint32_t    chess_ram_sz;
    q_ctx_t     chess_ctx;
    q_tensor_t  chess_tensors[8];
    chess_search_t *chess_st;
    chess_pos_t pos;
    int         cur_sq;      /* 0..63 cursor */
    int         sel_sq;      /* -1 or selected source square */
    int         last_from;
    int         last_to;
    char        chess_move_str[12];
    char        chess_status[28];
    int         chess_eval_cp;
    uint32_t    chess_ms;
    uint32_t    chess_nodes;
    uint32_t    chess_nps;
    int         chess_puz_solved;
    uint32_t    chess_puz_ms;
    uint32_t    chess_puz_nps;

    /* Vision benchmark preview & telemetry */
    int8_t      preview_img[784];
    bool        preview_valid;
    char        preview_pred;
    char        preview_truth;

    /* MNIST telemetry */
    bool        mnist_done;
    char        mnist_mode[16];
    int         mnist_corr;
    int         mnist_total;
    uint32_t    mnist_ms;
    uint32_t    mnist_fps;
    char        mnist_msg[32];

    /* EMNIST telemetry */
    bool        emnist_done;
    char        emnist_mode[16];
    int         emnist_corr;
    int         emnist_total;
    uint32_t    emnist_ms;
    uint32_t    emnist_fps;
    char        emnist_msg[32];
};

static void drainKeys(void) {
    while (ll_vm_pop_key() != 0xFFFFFFFFU) {
    }
}

static uint32_t getFreeHeapBytes(void) {
    size_t cap = getTotalHeapCapacity();
    uint32_t used = getHeapAllocateSize();
    return (cap > (size_t)used) ? (uint32_t)(cap - (size_t)used) : 0U;
}

/* Quantized INT4/INT8 weights are high-entropy and incompressible in ZRAM.
 * Check BOTH virtual heap AND physical RAM (ll_mem_phy_info) so loading a
 * model never exhausts the physical ZRAM pool and triggers OSLoader OOM panic. */
/* Discard complete 1 KB interior pages in OSLoader (O(n) with zero page faults),
 * and zero only partial edge bytes (or full buffer on legacy OSLoader) before free(). */
static void zramZeroFree(void *ptr, size_t sz) {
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

/* Borrow contiguous uncompressed physical SRAM from OSLoader VROM L1 cache
 * and read an entire .enn model into it (zero ZRAM / zero swap overhead). */
static bool loadModelIntoScratch(const char *path, uint32_t file_sz,
                                 uint8_t **out_buf, uint32_t *out_sz, q_ctx_t *ctx) {
    if (!path || file_sz == 0U || !out_buf || !ctx) return false;
    uint32_t granted = 0U;
    uint32_t va = ll_mem_scratch_acquire(file_sz, &granted);
    if (va == 0U || va == (uint32_t)-1 || granted < file_sz) {
        if (va != 0U && va != (uint32_t)-1) (void)ll_mem_scratch_release();
        return false;
    }
    FIL *fp = (FIL *)malloc(sizeof(FIL));
    if (!fp || f_open(fp, path, FA_READ) != FR_OK) {
        free(fp);
        (void)ll_mem_scratch_release();
        return false;
    }
    uint8_t *dst = (uint8_t *)(uintptr_t)va;
    uint32_t total = 0U;
    bool ok = true;
    while (total < file_sz) {
        uint32_t chunk = file_sz - total;
        if (chunk > 4096U) chunk = 4096U;
        UINT br = 0U;
        if (f_read(fp, dst + total, chunk, &br) != FR_OK || br == 0U) {
            ok = false;
            break;
        }
        total += (uint32_t)br;
    }
    (void)f_close(fp);
    free(fp);
    if (!ok || total != file_sz) {
        (void)ll_mem_scratch_release();
        return false;
    }
    *out_buf = dst;
    if (out_sz) *out_sz = file_sz;
    q_ctx_init_ram(ctx, dst);
    return true;
}

static bool canLoadModelToRam(uint32_t model_sz, uint32_t margin_bytes) {
    if (model_sz == 0U) return false;
    if (getFreeHeapBytes() < model_sz + margin_bytes) return false;
    uint32_t phy_free = 0U, phy_total = 0U;
    (void)ll_mem_phy_info(&phy_free, &phy_total);
    return (phy_free >= model_sz + margin_bytes);
}

/* Search common locations on the ExistOS FAT drive, optionally returning file size */
static bool findFilePath(const char *name, char *out_path, size_t out_sz, uint32_t *out_size = NULL) {
    static const char *const kPrefixes[3] = { "/", "/models/", "/existnn/" };
    FILINFO *fno = (FILINFO *)malloc(sizeof(FILINFO));
    if (!fno) return false;
    bool found = false;
    for (int i = 0; i < 3; ++i) {
        snprintf(out_path, out_sz, "%s%s", kPrefixes[i], name);
        if (f_stat(out_path, fno) == FR_OK && (fno->fattrib & AM_DIR) == 0) {
            if (out_size) *out_size = (uint32_t)fno->fsize;
            found = true;
            break;
        }
    }
    free(fno);
    return found;
}

static char pieceChar(int8_t pc) {
    static const char map[14] = "kqrbnp.PNBRQK";
    if (pc < -6 || pc > 6) return '.';
    return map[pc + 6];
}

/* ============================================================================
 * UI Chrome: Top Bar & Softkeys
 * ============================================================================ */

static void drawTopBar(ExistNNState *st) {
    UI_Display *d = st->disp;
    d->draw_box(0, 0, LCD_PIX_W - 1, UI_TOPBAR_H - 1, -1, UI_COL_INK);

    const char *title = (st->tab == TAB_CHESS)  ? "ExistNN: Chess AI" :
                        (st->tab == TAB_MNIST)  ? "ExistNN: MNIST LeNet" :
                                                  "ExistNN: EMNIST A-Z";
    d->draw_text_raw(5, 0, 12, UI_COL_WHITE, -1, title);

    char freq[16];
    snprintf(freq, sizeof(freq), "%luMHz", (unsigned long)ll_get_cur_freq());
    int fw = d->measure_text_px(freq, 8);
    d->draw_text_raw(LCD_PIX_W - 5 - fw, 3, 8, UI_COL_PILL_BG, -1, freq);
}

static void drawSoftkeys(ExistNNState *st) {
    UI_Display *d = st->disp;
    const char *labels[6];
    labels[0] = "Chess";
    labels[1] = "MNIST";
    labels[2] = "EMNIST";
    if (st->tab == TAB_CHESS) {
        labels[3] = "Bench";
        labels[4] = "New";
    } else if (st->tab == TAB_MNIST) {
        labels[3] = "RAM";
        labels[4] = "Flash";
    } else {
        labels[3] = "Run";
        labels[4] = "Flash";
    }
    labels[5] = "Exit";

    d->draw_hline(0, LCD_PIX_W - 1, UI_SOFTKEY_Y, UI_COL_BORDER);
    for (int i = 0; i < 6; ++i) {
        int x0 = (i * LCD_PIX_W) / 6;
        int x1 = ((i + 1) * LCD_PIX_W) / 6 - 1;
        int w = x1 - x0 + 1;
        bool active = (i == st->tab);
        if (active) {
            d->draw_box((uint32_t)x0, UI_SOFTKEY_Y, (uint32_t)x1, LCD_PIX_H - 1, -1, UI_COL_INK);
        } else {
            d->draw_box((uint32_t)x0, UI_SOFTKEY_Y + 1, (uint32_t)x1, LCD_PIX_H - 1, -1, UI_COL_SURFACE);
            if (i + 1 < 6 && (i + 1) != st->tab) {
                d->draw_vline(x1, UI_SOFTKEY_Y + 2, LCD_PIX_H - 2, UI_COL_BORDER);
            }
        }
        d->draw_text_centered(x0 + 1, UI_SOFTKEY_Y + 1, w - 2, 12,
                              active ? UI_COL_WHITE : UI_COL_TEXT, -1, labels[i]);
    }
}

/* ============================================================================
 * Tab 0: Chess AI (NNUE-lite)
 * ============================================================================ */

static void chessResetGame(ExistNNState *st) {
    chess_from_fen(&st->pos, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    st->cur_sq = 52; /* e2 */
    st->sel_sq = -1;
    st->last_from = -1;
    st->last_to = -1;
    snprintf(st->chess_move_str, sizeof(st->chess_move_str), "-");
    snprintf(st->chess_status, sizeof(st->chess_status),
             st->chess_ready ? "Your turn (White)" : "Need chess_nnue.enn");
    st->chess_eval_cp = 0;
    st->chess_ms = 0;
    st->chess_nodes = 0;
    st->chess_nps = 0;
}

static bool chessInit(ExistNNState *st) {
    if (st->chess_ready) return true;
    char path[48];
    uint32_t file_sz = 0;
    if (!findFilePath("chess_nnue.enn", path, sizeof(path), &file_sz)) {
        snprintf(st->chess_status, sizeof(st->chess_status), "Copy chess_nnue.enn");
        return false;
    }
    uint32_t fsz = 0;
    st->chess_in_scratch = false;
    if (loadModelIntoScratch(path, file_sz, &st->chess_ram, &fsz, &st->chess_ctx)) {
        st->chess_in_scratch = true;
    } else {
        if (!canLoadModelToRam(file_sz, 20480U)) {
            uint32_t pf = 0, pt = 0;
            (void)ll_mem_phy_info(&pf, &pt);
            snprintf(st->chess_status, sizeof(st->chess_status), "Low PhyRAM (%luKB)",
                     (unsigned long)(pf / 1024U));
            return false;
        }
        if (q_fatfs_load_ram(path, &st->chess_ram, &fsz, &st->chess_ctx) != Q_OK) {
            snprintf(st->chess_status, sizeof(st->chess_status), "Load error / OOM");
            return false;
        }
    }
    st->chess_ram_sz = fsz;

    uint16_t tcount = 0;
    if (q_enn_read_tensors(&st->chess_ctx, st->chess_tensors, 8, &tcount) != Q_OK || tcount != 6) {
        if (st->chess_in_scratch) (void)ll_mem_scratch_release();
        else zramZeroFree(st->chess_ram, st->chess_ram_sz);
        st->chess_ram = NULL;
        st->chess_ram_sz = 0U;
        st->chess_in_scratch = false;
        snprintf(st->chess_status, sizeof(st->chess_status), "Bad chess_nnue.enn");
        return false;
    }

    st->chess_st = (chess_search_t *)calloc(1, sizeof(chess_search_t));
    if (!st->chess_st) {
        if (st->chess_in_scratch) (void)ll_mem_scratch_release();
        else zramZeroFree(st->chess_ram, st->chess_ram_sz);
        st->chess_ram = NULL;
        st->chess_ram_sz = 0U;
        st->chess_in_scratch = false;
        snprintf(st->chess_status, sizeof(st->chess_status), "Search OOM");
        return false;
    }

    st->chess_st->nn_ctx = &st->chess_ctx;
    st->chess_st->nn_tensors = st->chess_tensors;
    st->chess_ready = true;
    chessResetGame(st);
    return true;
}

static void chessFree(ExistNNState *st) {
    zramZeroFree(st->chess_st, sizeof(chess_search_t));
    st->chess_st = NULL;
    if (st->chess_in_scratch) {
        (void)ll_mem_scratch_release();
    } else {
        zramZeroFree(st->chess_ram, st->chess_ram_sz);
    }
    st->chess_ram = NULL;
    st->chess_ram_sz = 0U;
    st->chess_in_scratch = false;
    st->chess_ready = false;
}

static void drawChessTab(ExistNNState *st) {
    UI_Display *d = st->disp;
    d->draw_box(0, UI_CONTENT_Y, LCD_PIX_W - 1, UI_CONTENT_Y + UI_CONTENT_H - 1, -1, UI_COL_WHITE);

    /* 8x8 board on left: 12x12 px per square = 96x96 px at (4, 15) */
    const int bx0 = 4;
    const int by0 = 15;
    const int sq_px = 12;

    d->draw_rect(bx0 - 1, by0 - 1, 8 * sq_px + 2, 8 * sq_px + 2, UI_COL_INK, -1);

    for (int r = 0; r < 8; ++r) {
        for (int f = 0; f < 8; ++f) {
            int sq = r * 8 + f;
            int sx = bx0 + f * sq_px;
            int sy = by0 + r * sq_px;
            bool dark = ((r + f) & 1) != 0;
            bool is_sel = (sq == st->sel_sq);
            bool is_cur = (sq == st->cur_sq);
            bool is_last = (sq == st->last_from || sq == st->last_to);

            uint8_t bg = is_sel ? UI_COL_INK : (dark ? UI_COL_PILL_BG : UI_COL_WHITE);
            d->draw_rect(sx, sy, sq_px, sq_px, -1, bg);

            if (is_last && !is_sel) {
                d->draw_rect(sx + 1, sy + 1, 2, 2, -1, UI_COL_MUTED);
            }
            if (is_cur) {
                uint8_t border = is_sel ? UI_COL_WHITE : UI_COL_INK;
                d->draw_rect(sx, sy, sq_px, sq_px, border, -1);
                d->draw_rect(sx + 1, sy + 1, sq_px - 2, sq_px - 2, border, -1);
            }

            int8_t pc = st->pos.sq[sq];
            if (pc != 0) {
                char ch[2] = { pieceChar(pc), '\0' };
                uint8_t fg = is_sel ? UI_COL_WHITE : ((pc > 0) ? UI_COL_INK : UI_COL_TEXT);
                d->draw_text_raw(sx + 3, sy + 2, 8, fg, -1, ch);
                if (pc > 0 && !is_sel) {
                    /* Subtle double-strike for White pieces to distinguish at a glance */
                    d->draw_hline(sx + 3, sx + 8, sy + 10, UI_COL_INK);
                }
            }
        }
    }

    /* Right telemetry panel (x = 106..252) */
    int rx = 106;
    char buf[40];

    d->draw_text_clipped(rx, 16, 146, 8, UI_COL_INK, -1, st->chess_status);
    d->draw_hline(rx, 250, 26, UI_COL_BORDER);

    snprintf(buf, sizeof(buf), "Move: %s", st->chess_move_str);
    d->draw_text_clipped(rx, 29, 146, 8, UI_COL_TEXT, -1, buf);

    if (st->chess_eval_cp > 28000) {
        snprintf(buf, sizeof(buf), "Eval: +MATE");
    } else if (st->chess_eval_cp < -28000) {
        snprintf(buf, sizeof(buf), "Eval: -MATE");
    } else {
        snprintf(buf, sizeof(buf), "Eval: %+d cp", st->chess_eval_cp);
    }
    d->draw_text_clipped(rx, 39, 146, 8, UI_COL_TEXT, -1, buf);

    snprintf(buf, sizeof(buf), "Time: %lu ms", (unsigned long)st->chess_ms);
    d->draw_text_clipped(rx, 49, 146, 8, UI_COL_MUTED, -1, buf);

    snprintf(buf, sizeof(buf), "NPS:  %lu (%lu n)",
             (unsigned long)st->chess_nps, (unsigned long)st->chess_nodes);
    d->draw_text_clipped(rx, 59, 146, 8, UI_COL_MUTED, -1, buf);

    d->draw_hline(rx, 250, 70, UI_COL_BORDER);

    if (st->chess_puz_ms > 0) {
        snprintf(buf, sizeof(buf), "Puz: %d/6 %lums",
                 st->chess_puz_solved, (unsigned long)st->chess_puz_ms);
        d->draw_text_clipped(rx, 73, 146, 8, UI_COL_INK, -1, buf);
        snprintf(buf, sizeof(buf), "Bench: %lu NPS", (unsigned long)st->chess_puz_nps);
        d->draw_text_clipped(rx, 83, 146, 8, UI_COL_MUTED, -1, buf);
    } else {
        d->draw_text_clipped(rx, 73, 146, 8, UI_COL_MUTED, -1, "Arrows: cursor");
        d->draw_text_clipped(rx, 83, 146, 8, UI_COL_MUTED, -1, "ENTER: pick/move");
    }

    d->draw_text_clipped(rx, 97, 146, 8, UI_COL_MUTED, -1, "F4:6-Puz  F5:New");
}

static void renderAll(ExistNNState *st);

static void chessRunPuzzles(ExistNNState *st) {
    if (!st->chess_ready && !chessInit(st)) {
        renderAll(st);
        return;
    }

    snprintf(st->chess_status, sizeof(st->chess_status), "Running 6 puzzles...");
    renderAll(st);

    int solved = 0;
    uint32_t total_nodes = 0;
    uint32_t t0 = ll_get_time_ms();

    for (int i = 0; i < 6; ++i) {
        chess_pos_t p;
        chess_from_fen(&p, k_chess_puzzles[i].fen);
        chess_move_t best = 0;
        (void)chess_search_best(st->chess_st, &p, 3, &best);
        char uci[6];
        chess_move_to_uci(best, uci);
        if (chess_str_eq(uci, k_chess_puzzles[i].expected_uci)) solved++;
        total_nodes += st->chess_st->nodes;
    }

    uint32_t dt = ll_get_time_ms() - t0;
    st->chess_puz_solved = solved;
    st->chess_puz_ms = (dt > 0) ? dt : 1;
    st->chess_puz_nps = (uint32_t)(((uint64_t)total_nodes * 1000ULL) / st->chess_puz_ms);
    snprintf(st->chess_status, sizeof(st->chess_status), "Puzzles: %d/6 OK", solved);
    renderAll(st);
}

static void chessHandleEnter(ExistNNState *st) {
    if (!st->chess_ready && !chessInit(st)) {
        renderAll(st);
        return;
    }
    if (st->pos.side != 1) return;

    if (st->sel_sq < 0) {
        if (st->pos.sq[st->cur_sq] > 0) {
            st->sel_sq = st->cur_sq;
            snprintf(st->chess_status, sizeof(st->chess_status), "Select target sq");
        }
        renderAll(st);
        return;
    }

    if (st->sel_sq == st->cur_sq) {
        st->sel_sq = -1;
        snprintf(st->chess_status, sizeof(st->chess_status), "Your turn (White)");
        renderAll(st);
        return;
    }

    /* Validate human move against legal move generator (uses heap-backed ui_moves) */
    chess_move_t *moves = st->chess_st->ui_moves;
    int n = chess_gen_moves(&st->pos, moves, CHESS_MAX_MOVES, 0);
    chess_move_t chosen = 0;
    for (int i = 0; i < n; ++i) {
        if (chess_m_from(moves[i]) == st->sel_sq && chess_m_to(moves[i]) == st->cur_sq) {
            chess_pos_t tmp = st->pos;
            chess_make_move(&tmp, moves[i]);
            if (!chess_in_check(&tmp, 1)) {
                chosen = moves[i];
                break;
            }
        }
    }

    if (chosen == 0) {
        /* If clicking another White piece, switch selection */
        if (st->pos.sq[st->cur_sq] > 0) {
            st->sel_sq = st->cur_sq;
        } else {
            snprintf(st->chess_status, sizeof(st->chess_status), "Illegal move");
            st->sel_sq = -1;
        }
        renderAll(st);
        return;
    }

    /* Apply human move */
    chess_make_move(&st->pos, chosen);
    st->last_from = chess_m_from(chosen);
    st->last_to = chess_m_to(chosen);
    st->sel_sq = -1;
    snprintf(st->chess_status, sizeof(st->chess_status), "AI thinking...");
    renderAll(st);

    /* AI reply (Depth-3 NNUE-lite) */
    uint32_t t0 = ll_get_time_ms();
    chess_move_t ai_mv = 0;
    int score = chess_search_best(st->chess_st, &st->pos, 3, &ai_mv);
    uint32_t dt = ll_get_time_ms() - t0;
    if (dt == 0) dt = 1;

    st->chess_ms = dt;
    st->chess_nodes = st->chess_st->nodes;
    st->chess_nps = (uint32_t)(((uint64_t)st->chess_nodes * 1000ULL) / dt);
    st->chess_eval_cp = -score; /* From White's perspective */

    if (ai_mv == 0) {
        snprintf(st->chess_move_str, sizeof(st->chess_move_str), "NONE");
        snprintf(st->chess_status, sizeof(st->chess_status),
                 chess_in_check(&st->pos, -1) ? "Checkmate! You win" : "Stalemate!");
    } else {
        char uci[6];
        chess_move_to_uci(ai_mv, uci);
        snprintf(st->chess_move_str, sizeof(st->chess_move_str), "%s", uci);
        chess_make_move(&st->pos, ai_mv);
        st->last_from = chess_m_from(ai_mv);
        st->last_to = chess_m_to(ai_mv);

        /* Check if human has any legal reply */
        int hn = chess_gen_moves(&st->pos, moves, CHESS_MAX_MOVES, 0);
        int hlegal = 0;
        for (int i = 0; i < hn; ++i) {
            chess_pos_t tmp = st->pos;
            chess_make_move(&tmp, moves[i]);
            if (!chess_in_check(&tmp, 1)) { hlegal = 1; break; }
        }
        if (!hlegal) {
            snprintf(st->chess_status, sizeof(st->chess_status),
                     chess_in_check(&st->pos, 1) ? "Checkmate! AI wins" : "Stalemate!");
        } else {
            snprintf(st->chess_status, sizeof(st->chess_status),
                     chess_in_check(&st->pos, 1) ? "Check! Your turn" : "Your turn (White)");
        }
    }
    renderAll(st);
}

/* ============================================================================
 * Vision Preview Helper (28x28 -> 56x56 16-level grayscale)
 * ============================================================================ */

static void drawDigitPreview(UI_Display *d, int x0, int y0,
                             const int8_t *img, bool valid,
                             char pred, char truth) {
    d->draw_rect(x0 - 1, y0 - 1, 58, 58, UI_COL_INK, UI_COL_WHITE);
    if (valid) {
        for (int r = 0; r < 28; ++r) {
            for (int c = 0; c < 28; ++c) {
                int v = (int)img[r * 28 + c];
                if (v < 0) v = 0;
                if (v > 127) v = 127;
                /* White background (255), black ink (0) */
                uint8_t col = (uint8_t)(255 - (v * 2));
                d->draw_rect(x0 + c * 2, y0 + r * 2, 2, 2, -1, col);
            }
        }
        char cap[24];
        snprintf(cap, sizeof(cap), "P:%c T:%c", pred, truth);
        d->draw_text_centered(x0 - 2, y0 + 60, 60, 8, UI_COL_INK, -1, cap);
    } else {
        d->draw_text_centered(x0, y0 + 24, 56, 8, UI_COL_MUTED, -1, "28x28");
    }
}

/* ============================================================================
 * Tab 1: MNIST LeNet-5 Benchmark
 * ============================================================================ */

static void drawVisionTab(ExistNNState *st, bool is_emnist) {
    UI_Display *d = st->disp;
    d->draw_box(0, UI_CONTENT_Y, LCD_PIX_W - 1, UI_CONTENT_Y + UI_CONTENT_H - 1, -1, UI_COL_WHITE);

    drawDigitPreview(d, 10, 22, st->preview_img, st->preview_valid,
                     st->preview_pred, st->preview_truth);

    int rx = 78;
    char buf[40];
    bool done = is_emnist ? st->emnist_done : st->mnist_done;
    const char *mode = is_emnist ? st->emnist_mode : st->mnist_mode;
    const char *msg  = is_emnist ? st->emnist_msg  : st->mnist_msg;
    int corr  = is_emnist ? st->emnist_corr  : st->mnist_corr;
    int total = is_emnist ? st->emnist_total : st->mnist_total;
    uint32_t ms  = is_emnist ? st->emnist_ms  : st->mnist_ms;
    uint32_t fps = is_emnist ? st->emnist_fps : st->mnist_fps;

    d->draw_text_clipped(rx, 18, 174, 12, UI_COL_INK, -1,
                         is_emnist ? "EMNIST A-Z (SiLU)" : "MNIST LeNet-5");
    d->draw_hline(rx, 250, 32, UI_COL_BORDER);

    d->draw_text_clipped(rx, 36, 174, 8, UI_COL_TEXT, -1, msg);

    if (done && total > 0) {
        snprintf(buf, sizeof(buf), "Mode: %s", mode);
        d->draw_text_clipped(rx, 48, 174, 8, UI_COL_MUTED, -1, buf);

        snprintf(buf, sizeof(buf), "Acc:  %d/%d (%d%%)", corr, total, (corr * 100) / total);
        d->draw_text_clipped(rx, 59, 174, 8, UI_COL_INK, -1, buf);

        uint32_t ms_img = ms / (uint32_t)total;
        uint32_t ms_dec = ((ms % (uint32_t)total) * 10U) / (uint32_t)total;
        snprintf(buf, sizeof(buf), "Lat:  %lu.%lu ms/img",
                 (unsigned long)ms_img, (unsigned long)ms_dec);
        d->draw_text_clipped(rx, 70, 174, 8, UI_COL_TEXT, -1, buf);

        snprintf(buf, sizeof(buf), "Rate: %lu FPS (%lums)",
                 (unsigned long)fps, (unsigned long)ms);
        d->draw_text_clipped(rx, 81, 174, 8, UI_COL_TEXT, -1, buf);
    } else {
        d->draw_text_clipped(rx, 50, 174, 8, UI_COL_MUTED, -1,
                             is_emnist ? "221K params, 26 cls" : "62K params, 10 cls");
        d->draw_text_clipped(rx, 62, 174, 8, UI_COL_MUTED, -1,
                             is_emnist ? "Conv ReLU + FC1 SiLU" : "4x-SMLABB + Fused ReLU");
    }

    d->draw_text_clipped(rx, 97, 174, 8, UI_COL_MUTED, -1,
                         is_emnist ? "ENTER/F4:Run  F5:Flash" : "ENTER/F4:RAM  F5:Flash");
}

static void runMnistBench(ExistNNState *st, bool use_ram) {
    /* Temporarily free chess buffers to maximize contiguous heap headroom */
    bool had_chess = st->chess_ready;
    if (had_chess) chessFree(st);

    char mpath[48], dpath[48];
    uint32_t model_sz = 0;
    if (!findFilePath("lenet5.enn", mpath, sizeof(mpath), &model_sz) ||
        !findFilePath("mnist100.bin", dpath, sizeof(dpath))) {
        snprintf(st->mnist_msg, sizeof(st->mnist_msg), "Need lenet5.enn+mnist100");
        st->mnist_done = false;
        renderAll(st);
        if (had_chess) chessInit(st);
        return;
    }

    /* Prefer borrowing idle 28 KB CAS stack for ENN2 static graph arena (zero heap cost) */
    const uint32_t kArenaCap = 16384U;
    void *cas_scratch = SystemTryBorrowCasBuffer(kArenaCap);
    bool borrowed_cas = (cas_scratch != NULL);
    uint8_t *arena   = borrowed_cas ? (uint8_t *)cas_scratch : (uint8_t *)malloc(kArenaCap);
    FIL     *fdata   = (FIL *)malloc(sizeof(FIL));
    uint8_t *ram_buf = NULL;
    uint8_t *tile_buf = NULL;
    q_fatfs_handle_t *fh = NULL;

    if (!arena || !fdata || f_open(fdata, dpath, FA_READ) != FR_OK) {
        snprintf(st->mnist_msg, sizeof(st->mnist_msg), "Open/OOM error");
        if (borrowed_cas) SystemReleaseCasStack();
        else free(arena);
        free(fdata);
        renderAll(st);
        if (had_chess) chessInit(st);
        return;
    }

    q_ctx_t ctx;
    uint32_t ram_sz = 0U;
    bool in_scratch = false;
    int rc = Q_ERR_BUF;
    /* Prefer direct physical SRAM scratchpad (zero ZRAM cost); fall back to heap or Flash-Stream */
    if (use_ram) {
        if (loadModelIntoScratch(mpath, model_sz, &ram_buf, &ram_sz, &ctx)) {
            in_scratch = true;
            rc = Q_OK;
        } else if (canLoadModelToRam(model_sz, 49152U)) {
            rc = q_fatfs_load_ram(mpath, &ram_buf, &ram_sz, &ctx);
            if (rc != Q_OK) use_ram = false;
        } else {
            use_ram = false;
        }
    }
    if (!use_ram) {
        fh = (q_fatfs_handle_t *)malloc(sizeof(q_fatfs_handle_t));
        tile_buf = (uint8_t *)malloc(8192);
        rc = (fh && tile_buf) ? q_fatfs_open_stream(mpath, fh, &ctx, tile_buf, 8192) : Q_ERR_BUF;
    }

    q_tensor_t t[16];
    q_slot_t   slots[8];
    q_op_t     ops[16];
    q_graph_t  g;
    const q_slot_t *in_slot = NULL;
    const q_slot_t *out_slot = NULL;
    if (rc == Q_OK) {
        rc = q_graph_load(&ctx, &g, t, 16, slots, 8, ops, 16);
        if (rc == Q_OK) {
            in_slot  = q_graph_find_slot(&g, Q_SLOT_INPUT, 0);
            out_slot = q_graph_find_slot(&g, Q_SLOT_OUTPUT, 0);
        }
    }
    if (rc != Q_OK || g.op_count == 0U || g.min_arena_bytes > kArenaCap ||
        !in_slot || !out_slot || in_slot->byte_size < 784U || out_slot->byte_size < 10U) {
        snprintf(st->mnist_msg, sizeof(st->mnist_msg), "Bad lenet5.enn");
        (void)f_close(fdata);
        if (fh) { q_fatfs_close_stream(fh); free(fh); }
        zramZeroFree(tile_buf, 8192U);
        if (in_scratch) (void)ll_mem_scratch_release();
        else zramZeroFree(ram_buf, ram_sz);
        if (borrowed_cas) SystemReleaseCasStack();
        else zramZeroFree(arena, kArenaCap);
        free(fdata);
        renderAll(st);
        if (had_chess) chessInit(st);
        return;
    }

    uint32_t num_samples = 0;
    UINT br = 0;
    (void)f_read(fdata, &num_samples, 4, &br);
    if (num_samples == 0 || num_samples > 100) num_samples = 100;
    uint32_t run_n = use_ram ? num_samples : (num_samples < 20 ? num_samples : 20);

    snprintf(st->mnist_mode, sizeof(st->mnist_mode),
             in_scratch ? "SRAM ZeroCopy" : (use_ram ? "RAM ZeroCopy" : "Flash-Stream"));
    snprintf(st->mnist_msg, sizeof(st->mnist_msg), "Running %lu imgs...", (unsigned long)run_n);
    st->mnist_done = false;
    renderAll(st);

    int8_t *in_ptr  = (int8_t *)(arena + in_slot->arena_offset);
    int8_t *out_ptr = (int8_t *)(arena + out_slot->arena_offset);
    int corr = 0;
    uint32_t t0 = ll_get_time_ms();
    for (uint32_t s = 0; s < run_n; ++s) {
        uint8_t label = 0;
        (void)f_read(fdata, in_ptr, 784, &br);
        (void)f_read(fdata, &label, 1, &br);

        if (s == 0 || (s % 10U) == 9U || s + 1U == run_n) {
            memcpy(st->preview_img, in_ptr, 784);
        }

        (void)q_graph_run(&g, arena, kArenaCap, NULL, NULL);

        int pred = q_argmax_i8(out_ptr, 10);
        if (pred == (int)label) corr++;

        if (s == 0 || (s % 10U) == 9U || s + 1U == run_n) {
            st->preview_valid = true;
            st->preview_pred  = (char)('0' + pred);
            st->preview_truth = (char)('0' + label);
            snprintf(st->mnist_msg, sizeof(st->mnist_msg), "Img %lu/%lu (%d OK)",
                     (unsigned long)(s + 1U), (unsigned long)run_n, corr);
            renderAll(st);
        }
    }
    uint32_t dt = ll_get_time_ms() - t0;
    if (dt == 0) dt = 1;

    st->mnist_done  = true;
    st->mnist_corr  = corr;
    st->mnist_total = (int)run_n;
    st->mnist_ms    = dt;
    st->mnist_fps   = (uint32_t)(((uint64_t)run_n * 1000ULL) / dt);
    snprintf(st->mnist_msg, sizeof(st->mnist_msg), "Done! %s", st->mnist_mode);

    (void)f_close(fdata);
    if (fh) { q_fatfs_close_stream(fh); free(fh); }
    zramZeroFree(tile_buf, 8192U);
    if (in_scratch) (void)ll_mem_scratch_release();
    else zramZeroFree(ram_buf, ram_sz);
    if (borrowed_cas) {
        memset(cas_scratch, 0, kArenaCap);
        SystemReleaseCasStack();
    } else {
        zramZeroFree(arena, kArenaCap);
    }
    free(fdata);

    renderAll(st);
    if (had_chess) chessInit(st);
}

/* ============================================================================
 * Tab 2: EMNIST Letters A-Z (SiLU LUT) Benchmark
 * ============================================================================ */

static void runEmnistBench(ExistNNState *st, bool try_ram) {
    bool had_chess = st->chess_ready;
    if (had_chess) chessFree(st);

    char mpath[48], dpath[48];
    uint32_t model_sz = 0;
    bool is_w4 = findFilePath("emnist_w4a8.enn", mpath, sizeof(mpath), &model_sz);
    if (!is_w4) {
        if (!findFilePath("emnist_w8a8.enn", mpath, sizeof(mpath), &model_sz)) {
            snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Need emnist_w4a8.enn");
            st->emnist_done = false;
            renderAll(st);
            if (had_chess) chessInit(st);
            return;
        }
    }
    if (!findFilePath("emnist100.bin", dpath, sizeof(dpath))) {
        snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Need emnist100.bin");
        st->emnist_done = false;
        renderAll(st);
        if (had_chess) chessInit(st);
        return;
    }

    /* Borrow idle 28 KB static CAS stack for ENN2 static graph arena (min_arena=15,680 B) */
    const uint32_t kArenaCap = 28672U;
    void *cas_scratch = SystemTryBorrowCasBuffer(kArenaCap);
    bool borrowed_cas = (cas_scratch != NULL);
    uint8_t *arena   = borrowed_cas ? (uint8_t *)cas_scratch : (uint8_t *)malloc(kArenaCap);
    FIL     *fdata   = (FIL *)malloc(sizeof(FIL));
    uint8_t *ram_buf = NULL;
    uint8_t *tile_buf = NULL;
    q_fatfs_handle_t *fh = NULL;

    if (!arena || !fdata || f_open(fdata, dpath, FA_READ) != FR_OK) {
        snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Open/OOM error");
        if (borrowed_cas) SystemReleaseCasStack();
        else free(arena);
        free(fdata);
        renderAll(st);
        if (had_chess) chessInit(st);
        return;
    }

    q_ctx_t ctx;
    uint32_t ram_sz = 0U;
    bool using_ram = false;
    int rc = Q_ERR_BUF;
    /* Pre-check virtual + physical ZRAM headroom (48 KB margin for incompressible INT4 weights) */
    if (try_ram && is_w4 && canLoadModelToRam(model_sz, 49152U)) {
        rc = q_fatfs_load_ram(mpath, &ram_buf, &ram_sz, &ctx);
        if (rc == Q_OK) using_ram = true;
    }
    if (!using_ram) {
        fh = (q_fatfs_handle_t *)malloc(sizeof(q_fatfs_handle_t));
        tile_buf = (uint8_t *)malloc(8192);
        rc = (fh && tile_buf) ? q_fatfs_open_stream(mpath, fh, &ctx, tile_buf, 8192) : Q_ERR_BUF;
    }

    q_tensor_t t[16];
    q_slot_t   slots[8];
    q_op_t     ops[16];
    q_graph_t  g;
    const q_slot_t *in_slot = NULL;
    const q_slot_t *out_slot = NULL;
    if (rc == Q_OK) {
        rc = q_graph_load(&ctx, &g, t, 16, slots, 8, ops, 16);
        if (rc == Q_OK) {
            in_slot  = q_graph_find_slot(&g, Q_SLOT_INPUT, 0);
            out_slot = q_graph_find_slot(&g, Q_SLOT_OUTPUT, 0);
        }
    }
    if (rc != Q_OK || g.op_count == 0U || g.min_arena_bytes > kArenaCap ||
        !in_slot || !out_slot || in_slot->byte_size < 784U || out_slot->byte_size < 26U) {
        snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Bad emnist .enn");
        (void)f_close(fdata);
        if (fh) { q_fatfs_close_stream(fh); free(fh); }
        zramZeroFree(tile_buf, 8192U);
        zramZeroFree(ram_buf, ram_sz);
        if (borrowed_cas) SystemReleaseCasStack();
        else zramZeroFree(arena, kArenaCap);
        free(fdata);
        renderAll(st);
        if (had_chess) chessInit(st);
        return;
    }

    uint32_t num_samples = 0;
    UINT br = 0;
    (void)f_read(fdata, &num_samples, 4, &br);
    if (num_samples == 0 || num_samples > 100) num_samples = 100;
    uint32_t run_n = using_ram ? num_samples : (num_samples < 20 ? num_samples : 20);

    snprintf(st->emnist_mode, sizeof(st->emnist_mode), "%s %s",
             is_w4 ? "W4A8" : "W8A8", using_ram ? "RAM0C" : "Flash");
    snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Running %lu imgs...", (unsigned long)run_n);
    st->emnist_done = false;
    renderAll(st);

    int8_t *in_ptr  = (int8_t *)(arena + in_slot->arena_offset);
    int8_t *out_ptr = (int8_t *)(arena + out_slot->arena_offset);
    int corr = 0;
    uint32_t t0 = ll_get_time_ms();
    for (uint32_t s = 0; s < run_n; ++s) {
        uint8_t label = 0;
        (void)f_read(fdata, in_ptr, 784, &br);
        (void)f_read(fdata, &label, 1, &br);

        if (s == 0 || (s % 5U) == 4U || s + 1U == run_n) {
            memcpy(st->preview_img, in_ptr, 784);
        }

        (void)q_graph_run(&g, arena, kArenaCap, NULL, NULL);

        int pred = q_argmax_i8(out_ptr, 26);
        if (pred == (int)label) corr++;

        if (s == 0 || (s % 5U) == 4U || s + 1U == run_n) {
            st->preview_valid = true;
            st->preview_pred  = (char)('A' + pred);
            st->preview_truth = (char)('A' + label);
            snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Img %lu/%lu (%d OK)",
                     (unsigned long)(s + 1U), (unsigned long)run_n, corr);
            renderAll(st);
        }
    }
    uint32_t dt = ll_get_time_ms() - t0;
    if (dt == 0) dt = 1;

    st->emnist_done  = true;
    st->emnist_corr  = corr;
    st->emnist_total = (int)run_n;
    st->emnist_ms    = dt;
    st->emnist_fps   = (uint32_t)(((uint64_t)run_n * 1000ULL) / dt);
    snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Done! %s", st->emnist_mode);

    (void)f_close(fdata);
    if (fh) { q_fatfs_close_stream(fh); free(fh); }
    zramZeroFree(tile_buf, 8192U);
    zramZeroFree(ram_buf, ram_sz);
    if (borrowed_cas) {
        memset(cas_scratch, 0, kArenaCap);
        SystemReleaseCasStack();
    } else {
        zramZeroFree(arena, kArenaCap);
    }
    free(fdata);

    renderAll(st);
    if (had_chess) chessInit(st);
}

static void renderAll(ExistNNState *st) {
    if (!st || !st->disp || !st->disp->hasBuffer()) return;
    st->disp->beginFrame();
    drawTopBar(st);
    if (st->tab == TAB_CHESS) {
        drawChessTab(st);
    } else if (st->tab == TAB_MNIST) {
        drawVisionTab(st, false);
    } else {
        drawVisionTab(st, true);
    }
    drawSoftkeys(st);
    st->disp->endFrame();
}

} /* anonymous namespace */

int RunExistNNApp(UI_Display *display) {
    if (!display) return EXISTNN_HOME;

    ExistNNState *st = (ExistNNState *)calloc(1, sizeof(ExistNNState));
    if (!st) return EXISTNN_HOME;

    st->disp = display;
    st->tab = TAB_CHESS;
    snprintf(st->mnist_msg, sizeof(st->mnist_msg), "Press ENTER to run");
    snprintf(st->emnist_msg, sizeof(st->emnist_msg), "Press ENTER to run");

    chessResetGame(st);
    if (SystemFSIsMounted()) {
        (void)chessInit(st);
    }

    drainKeys();
    renderAll(st);

    int exit_code = EXISTNN_HOME;
    bool running = true;
    uint32_t last_sec = ll_rtc_get_sec();

    while (running) {
        SystemUICheckSuspendPoint();

        uint32_t ev = ll_vm_pop_key();
        if (ev != 0xFFFFFFFFU) {
            uint32_t press = ev >> 16;
            uint32_t key = ev & 0xFFFFU;
            if (press != 0U) {
                SystemNotifyUserActivity();

                if (key == KEY_SHIFT) {
                    st->shift = st->shift ? 0 : 1;
                    continue;
                }
                if (key == KEY_ON && st->shift != 0) {
                    exit_code = EXISTNN_SHUTDOWN;
                    running = false;
                    break;
                }
                st->shift = 0;

                if (key == KEY_APPS) {
                    exit_code = EXISTNN_CALC;
                    running = false;
                    break;
                }
                if (key == KEY_HOME || key == KEY_VIEWS || key == KEY_F6) {
                    exit_code = EXISTNN_HOME;
                    running = false;
                    break;
                }

                if (key == KEY_F1) {
                    st->tab = TAB_CHESS;
                    if (!st->chess_ready && SystemFSIsMounted()) (void)chessInit(st);
                    renderAll(st);
                } else if (key == KEY_F2) {
                    st->tab = TAB_MNIST;
                    st->preview_valid = false;
                    renderAll(st);
                } else if (key == KEY_F3) {
                    st->tab = TAB_EMNIST;
                    st->preview_valid = false;
                    renderAll(st);
                } else if (st->tab == TAB_CHESS) {
                    int r = st->cur_sq >> 3;
                    int f = st->cur_sq & 7;
                    if (key == KEY_UP && r > 0)        { st->cur_sq = (r - 1) * 8 + f; renderAll(st); }
                    else if (key == KEY_DOWN && r < 7) { st->cur_sq = (r + 1) * 8 + f; renderAll(st); }
                    else if (key == KEY_LEFT && f > 0) { st->cur_sq = r * 8 + (f - 1); renderAll(st); }
                    else if (key == KEY_RIGHT && f < 7){ st->cur_sq = r * 8 + (f + 1); renderAll(st); }
                    else if (key == KEY_ENTER)         { chessHandleEnter(st); }
                    else if (key == KEY_F4)            { chessRunPuzzles(st); }
                    else if (key == KEY_F5)            { chessResetGame(st); renderAll(st); }
                } else if (st->tab == TAB_MNIST) {
                    if (key == KEY_ENTER || key == KEY_F4) runMnistBench(st, true);
                    else if (key == KEY_F5)                runMnistBench(st, false);
                } else if (st->tab == TAB_EMNIST) {
                    if (key == KEY_ENTER || key == KEY_F4) runEmnistBench(st, true);
                    else if (key == KEY_F5)                runEmnistBench(st, false);
                }
            }
        }

        uint32_t sec = ll_rtc_get_sec();
        if (sec != last_sec) {
            last_sec = sec;
            if (SystemCheckAutoPowerOff()) {
                exit_code = EXISTNN_SHUTDOWN;
                running = false;
                break;
            }
        }

        vTaskDelay(pdMS_TO_TICKS(15));
    }

    chessFree(st);
    free(st);
    drainKeys();
    return exit_code;
}
