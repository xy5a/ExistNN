/*
 * ExistOS v2 (.exp) MicroPython + ExistNN v2 Runtime Entry
 *
 * Bare-metal ARM926EJ-S entry at 0x08000020 (ARM mode), 256 KB physical SRAM
 * at 0x02080000..0x020C0000:
 *   - .data / .bss      : ~1 KB
 *   - C malloc heap     : [_ebss .. _heap_limit) (~190 KB physical SRAM for weights/models)
 *   - MicroPython GC    : 48 KB static/allocated pool
 *   - Stack             : 16 KB at top of RAM (0x020C0000)
 *
 * Loads and executes /main.py (or main.py) from ExistOS v2 LittleFS via SWI.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include <sys/stat.h>

#include "exist_nn_existos.h"
#include "existnn_port.h"

#include "py/compile.h"
#include "py/gc.h"
#include "py/runtime.h"
#include "py/cstack.h"
#include "shared/runtime/gchelper.h"

extern void existnn_mpy_cleanup_all(void);

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss;

#define EXP_RAM_TOP        0x020C0000u
#define EXP_STACK_RESERVE  (16u * 1024u)
#define EXP_HEAP_LIMIT     (EXP_RAM_TOP - EXP_STACK_RESERVE)
#define MPY_GC_HEAP_BYTES  (48u * 1024u)
#define MPY_STACK_LIMIT    (12u * 1024u)

static uint8_t g_gc_heap[MPY_GC_HEAP_BYTES] __attribute__((aligned(8)));
static uint8_t *g_brk = NULL;

/* ============================================================================
 * Newlib-nano Minimal Syscall Stubs
 * ============================================================================ */

void *_sbrk(ptrdiff_t incr) {
    if (g_brk == NULL) {
        uintptr_t start = ((uintptr_t)&_ebss + 7u) & ~7u;
        g_brk = (uint8_t *)start;
    }
    uint8_t *prev = g_brk;
    uintptr_t next = (uintptr_t)g_brk + (uintptr_t)incr;
    if (next > (uintptr_t)EXP_HEAP_LIMIT || next < (uintptr_t)&_ebss) {
        errno = ENOMEM;
        return (void *)-1;
    }
    g_brk = (uint8_t *)next;
    return prev;
}

int _write(int fd, const char *buf, int len) {
    (void)fd;
    for (int i = 0; i < len; ++i) {
        llapi_putc(buf[i]);
    }
    return len;
}

int _read(int fd, char *buf, int len) { (void)fd; (void)buf; (void)len; return 0; }
int _close(int fd) { (void)fd; return -1; }
int _lseek(int fd, int ptr, int dir) { (void)fd; (void)ptr; (void)dir; return 0; }
int _fstat(int fd, struct stat *st) { (void)fd; if (st) { memset(st, 0, sizeof(*st)); st->st_mode = S_IFCHR; } return 0; }
int _isatty(int fd) { (void)fd; return 1; }
int _kill(int pid, int sig) { (void)pid; (void)sig; errno = EINVAL; return -1; }
int _getpid(void) { return 1; }
void _exit(int status) { (void)status; llapi_exit(); for (;;) {} }

/* ============================================================================
 * MicroPython Port Hooks
 * ============================================================================ */

static void puts_raw(const char *s) {
    while (*s) llapi_putc(*s++);
}

void mp_hal_stdout_tx_strn_cooked(const char *str, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        llapi_putc(str[i]);
    }
}

void existos_v2_mpy_poll(void) {
    /* Hook for future key interrupt / abort on hardware */
}

void gc_collect(void) {
    gc_collect_start();
    gc_helper_collect_regs_and_stack();
    gc_collect_end();
}

void nlr_jump_fail(void *val) {
    (void)val;
    puts_raw("\n[FATAL] MicroPython nlr_jump_fail\n");
    llapi_exit();
    for (;;) {}
}

/* ============================================================================
 * Script Loader & Runner
 * ============================================================================ */

static int run_python_script(const char *src, size_t len) {
    int stack_top;
    nlr_buf_t nlr;
    memset(&mp_state_ctx, 0, sizeof(mp_state_ctx));
    mp_cstack_init_with_top(&stack_top, MPY_STACK_LIMIT);
    gc_init(g_gc_heap, g_gc_heap + sizeof(g_gc_heap));

    int result = 0;
    if (nlr_push(&nlr) == 0) {
        mp_init();
        MP_STATE_VM(nlr_abort) = &nlr;
        mp_lexer_t *lex = mp_lexer_new_from_str_len(MP_QSTR__lt_stdin_gt_, src, len, 0);
        qstr source_name = lex->source_name;
        mp_parse_tree_t tree = mp_parse(lex, MP_PARSE_FILE_INPUT);
        mp_call_function_0(mp_compile(&tree, source_name, false));
        mp_deinit();
        nlr_pop();
        result = 0;
    } else {
        mp_obj_print_exception(&mp_plat_print, MP_OBJ_FROM_PTR(nlr.ret_val));
        mp_deinit();
        result = 1;
    }
    existnn_mpy_cleanup_all();
    return result;
}

static void app_main(void) {
    existos_perf_max();
    puts_raw("=== ExistOS v2 MicroPython + ExistNN v2 ===\n");

    uint32_t fsz = 0;
    enn_port_file_t *fh = enn_port_file_open("/main.py", &fsz);
    if (!fh) {
        fh = enn_port_file_open("main.py", &fsz);
    }
    if (!fh || fsz == 0) {
        if (fh) enn_port_file_close(fh);
        puts_raw("[ERR] /main.py not found\n");
        llapi_exit();
        return;
    }

    char *src = (char *)malloc(fsz + 1u);
    if (!src) {
        enn_port_file_close(fh);
        puts_raw("[ERR] OOM loading /main.py\n");
        llapi_exit();
        return;
    }
    if (enn_port_file_read(fh, 0u, src, fsz) != Q_OK) {
        free(src);
        enn_port_file_close(fh);
        puts_raw("[ERR] read /main.py failed\n");
        llapi_exit();
        return;
    }
    src[fsz] = '\0';
    enn_port_file_close(fh);

    int rc = run_python_script(src, fsz);
    free(src);

    if (rc == 0) {
        puts_raw("=== MPY EXIT OK ===\n");
    } else {
        puts_raw("=== MPY EXIT ERR ===\n");
    }
    llapi_exit();
}

__attribute__((section(".text.startup"), naked, target("arm")))
void _start(void) {
    __asm__ volatile (
        "ldr sp, =0x020C0000\n"
        "bl  _c_entry\n"
        "1: b 1b\n"
    );
}

__attribute__((used))
void _c_entry(void) {
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    for (uint32_t *p = &_sbss; p < &_ebss; ++p) *p = 0;
    app_main();
}
