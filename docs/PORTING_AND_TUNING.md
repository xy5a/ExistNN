# Porting & Performance Tuning Guide

This guide covers hardware-verified constraints, OS porting, and tuning practices for running ExistNN on **HP 39gII** (STMP3770, ARM926EJ-S) under both **ExistOS v2** (`.exp`) and **ExistOS v3** (`ExistOS.sys`).

---

## 1. Platform Porting (`port/`)

ExistNN keeps `include/` and `src/` 100% OS-agnostic. Platform-specific file I/O, weight buffer allocation, and timing live in `port/existnn_port.h`:

| Target | Port Implementation | File I/O | Weight Buffer Strategy |
| :--- | :--- | :--- | :--- |
| **ExistOS v2 (`.exp`)** | `port/existnn_port_v2.c` + `port/exist_nn_existos.h` | LittleFS SWI (`ll_fs_*`) | Direct physical EXP SRAM pool (`~367 KB` usable) |
| **ExistOS v3 (`ExistOS.sys`)** | `port/existnn_port_v3.c` | FatFs (`f_open`/`f_read`) | 1) OSLoader `96 KiB` physical SRAM scratchpad (`ll_mem_scratch_acquire`) -> 2) ZRAM-checked heap (`>= 48 KiB` free margin) -> 3) Flash-Stream fallback |
| **Host (Linux / macOS)** | POSIX `stdio` + `malloc` | `fopen`/`fread` | `malloc` |

---

## 2. ExistOS v2 (`.exp`) Constraints

- **Toolchain**: `arm-none-eabi-gcc` targeting `-mcpu=arm926ej-s -marm -mfloat-abi=soft -O3`.
- **Linker Script**: Uses bundled `tools/existos_exp.ld` by default (override via `EXISTOS_LD=...`).
- **LittleFS File Object Size (`EXISTOS_FOBJ_SIZE`)**: On real HP 39gII ExistOS v2 firmware, `ll_fs_get_fobj_sz()` returns `2,144 B`. Always allocate at least `EXISTOS_FOBJ_SIZE` (`2,560 B`) per open file handle.
- **DVFS Frequency Lock**: Lower `LLAPI_SET_PERF_LEVEL` numbers mean higher clocks (`Perf=0` = ~134 MHz). Call `existos_perf_max()` before inference bursts.

---

## 3. ExistOS v3 (`ExistOS.sys`) Constraints & ZRAM Safety

ExistOS v3 runs on a virtual-memory kernel with **68 KiB resident VRAM + 112 KiB compressed ZRAM** (MiniLZO). Quantized INT4/INT8 model weights are high-entropy and **incompressible**—naive `malloc()` of a 100–200 KB model will spill directly into ZRAM and trigger OOM.

`port/existnn_port_v3.c` and the OSLoader scratchpad patch (`integrations/existos_v3/patches/0001-osloader-sram-scratchpad.patch`) solve this in three ways:

1. **96 KiB Physical SRAM Scratchpad (`ll_mem_scratch_acquire` / `ll_mem_scratch_release`)**:
   - Models `<= 96 KiB` (such as MNIST LeNet-5 at `47 KB` or Chess NNUE at `26 KB`) are loaded straight into unswapped physical SRAM at zero ZRAM cost.
   - Only one scratchpad consumer may hold the region at a time; always call `model.close()` / `pack.close()` (or use `with enn.Model(...) as net:`) before loading another model.
2. **Automatic Flash-Stream Fallback**:
   - Models larger than `96 KiB` (such as EMNIST Letters W4A8 at `151 KB`) are checked against `ll_mem_phy_info()` with a `48 KiB` safety margin (`V3_ZRAM_SAFETY_MARGIN`). When physical ZRAM headroom is insufficient, `enn_port_weight_alloc()` returns `NULL` and ExistNN seamlessly falls back to tile-buffered FatFs Flash-streaming.
3. **ZRAM Discard Guard (`ll_mem_discard`)**:
   - When freeing arenas or heap-backed weight buffers, `port/existnn_port_v3.c` calls `ll_mem_discard()` on interior 1 KiB pages and zeroes boundary edges before `free()`. This immediately reclaims compressed ZRAM slots instead of leaving stale high-entropy pages behind.

---

## 4. Static Arena Planning (`ENN2`)

- `tools/export_enn.py` performs static liveness analysis (interval-graph offset packing) at compile time and writes `min_arena_bytes` into the 16-byte `ENN2` header.
- `STATE` slots are pinned at the start of the arena and preserved across `q_graph_run()` calls until `q_graph_reset_states()`.
- Scratch activations share overlapping offsets whenever their lifetimes do not intersect, typically shrinking RAM usage by 30–50% compared to naive ping-pong buffers.

---

## 5. ARM926EJ-S Performance Tuning Checklist

- **ARMv5TE Assembly**: Enabled automatically when `__ARM_ARCH_5TE__` or `__ARM_ARCH_5TEJ__` is defined. Define `-DEXIST_NN_NO_ASM` to force pure C for bit-exact parity debugging.
- **Align Output Channels to Multiples of 4**: `q_dot4_i8` loads each input vector once and computes 4 output rows in parallel via `SMLABB` (`2.56x` faster than scalar dot products, peaking at `~41 MMAC/s`).
- **Tile Buffer Size (`4–12 KB`)**: Real-silicon NAND Flash sequential reads run at `4.2–4.3 MB/s`. Keeping `tile_buf` at `4–12 KB` stays inside the 16 KB D-Cache while avoiding repeated Conv2D `im2col` tile splits.
- **Use W4A8 (`Q_DTYPE_I4`) for Large Linear Layers**: Large FC layers in Flash-stream mode are >90% NAND I/O bound. Group-32 INT4 weights shrink payload size by `~37.5%` (20 B per 32 weights) and cut Flash-stream latency proportionally (e.g., EMNIST `FC1` drops from `75.6 ms` to `49.8 ms` at identical accuracy).
- **Prefer Fused Clamps & Precomputed LUTs**: Embed ReLU/ReLU6 bounds in `q_tensor_t.act_min`/`act_max` (zero extra pass) and embed 256-byte SiLU/GELU/Sigmoid/Tanh LUT tensors directly in `ENN2` graphs (`Q_OP_LUT`).
