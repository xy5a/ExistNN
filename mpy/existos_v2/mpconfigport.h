/* MicroPython v1.28.0 configuration for ExistOS v2 (.exp, ARM926EJ-S) */
#ifndef EXISTOS_V2_MPCONFIGPORT_H
#define EXISTOS_V2_MPCONFIGPORT_H

#include <port/mpconfigport_common.h>

#define MICROPY_CONFIG_ROM_LEVEL            (MICROPY_CONFIG_ROM_LEVEL_MINIMUM)
#define MICROPY_PY_BUILTINS_BYTEARRAY       (1)
#define MICROPY_PY_BUILTINS_MEMORYVIEW      (1)
#define MICROPY_PY_BUILTINS_SLICE           (1)
#define MICROPY_PY_ARRAY_SLICE_ASSIGN       (1)
#define MICROPY_ENABLE_COMPILER             (1)
#define MICROPY_ENABLE_GC                   (1)
#define MICROPY_PY_GC                       (1)
#define MICROPY_PY_SYS                      (0)
#define MICROPY_FLOAT_IMPL                  (MICROPY_FLOAT_IMPL_DOUBLE)
#define MICROPY_PY_MATH                     (1)
#define MICROPY_PY_MATH_SPECIAL_FUNCTIONS   (0)
#define MICROPY_LONGINT_IMPL                (MICROPY_LONGINT_IMPL_MPZ)
#define MICROPY_STACK_CHECK                 (1)
#define MICROPY_ENABLE_SOURCE_LINE          (1)
#define MICROPY_KBD_EXCEPTION               (0)
#define MICROPY_ENABLE_VM_ABORT             (1)
#define MICROPY_ENABLE_EXTERNAL_IMPORT      (0)
#define MICROPY_READER_POSIX                (0)
#define MICROPY_READER_VFS                  (0)
#define MICROPY_PERSISTENT_CODE_LOAD        (0)
#define MICROPY_PY_BUILTINS_OPEN            (0)
#define MICROPY_PY_BUILTINS_INPUT           (0)
#define MICROPY_GCREGS_SETJMP               (1)

/* Optional per-op / VM loop poll hook (portable across v2 & v3) */
extern void existos_v2_mpy_poll(void);
#define hp39_mpy_checkpoint()               existos_v2_mpy_poll()
#define MICROPY_EVENT_POLL_HOOK             existos_v2_mpy_poll();
#define MICROPY_VM_HOOK_INIT                existos_v2_mpy_poll();
#define MICROPY_VM_HOOK_LOOP                existos_v2_mpy_poll();

#endif /* EXISTOS_V2_MPCONFIGPORT_H */
