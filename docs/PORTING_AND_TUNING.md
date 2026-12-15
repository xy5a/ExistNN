# ExistOS Porting & Performance Tuning Guide

This guide summarizes hardware-verified constraints and tuning practices for running ExistNN on **HP 39gII / ExistOS2** (STMP3770, ARM926EJ-S).

---

## 1. Build & Linker Setup

- **Toolchain**: `arm-none-eabi-gcc` targeting `-mcpu=arm926ej-s -marm -mfloat-abi=soft -O3`.
- **Linker Script**: ExistNN bundles a minimal ExistOS `EXP1` linker script at `tools/existos_exp.ld` (used by default). You can override it with your own SDK linker script via `EXISTOS_LD`:
  ```bash
  make exp-lenet
  # or with a custom linker script:
  make exp-lenet EXISTOS_LD=/path/to/custom_exp.ld
  ```
- **ARMv5TE Assembly**: Enabled automatically whenever `__ARM_ARCH_5TE__` or `__ARM_ARCH_5TEJ__` is defined. To force pure C (e.g., for parity debugging), compile with `-DEXIST_NN_NO_ASM`.

---

## 2. Memory & Filesystem Constraints

1. **LittleFS File Object Size (`EXISTOS_FOBJ_SIZE`)**:
   On real HP 39gII ExistOS2 firmware, `ll_fs_get_fobj_sz()` returns **`2,144 B`**. Always allocate at least `EXISTOS_FOBJ_SIZE` (`2,560 B`) per open file handle to prevent `.bss` corruption.
2. **Static Ping-Pong Arenas**:
   ExistNN allocates zero heap memory. Size `g_arena_a` and `g_arena_b` to at least the largest single intermediate NHWC tensor (e.g., `8 KB` for LeNet-5, `14 KB` for 26-class EMNIST Letters).
3. **EXP RAM Budget**:
   Real HP 39gII ExistOS2 provides `375,808 B` (~367 KB) of EXP RAM (keep `.bss` within your linker script's RAM length, typically `256 KB`).

---

## 3. Performance Tuning Checklist

### Lock Highest DVFS Frequency
On HP 39gII ExistOS2, lower `LLAPI_SET_PERF_LEVEL` numbers correspond to higher clocks (`Perf=0` is fastest at ~134 MHz; `Perf=1..4` step down to 66 / 88 / 66 / 52 MHz). Call `existos_perf_max()` before inference bursts.

### Choose Tile Buffer Size (`8–12 KB`)
- Real-silicon NAND Flash sequential read speed via LittleFS + APBH DMA is flat at **`4.2–4.3 MB/s`** across 512 B–64 KB reads.
- However, **too-small tile buffers hurt Conv2D**: if a convolution layer's weights cannot fit in one tile, `q_conv2d_stream` must split output channels across multiple passes and recompute `im2col` each pass. Keeping `tile_buf` at **8–12 KB** fits inside the 16 KB D-Cache (~480 MB/s) while minimizing Conv2D tile splits.

### Prefer RAM Zero-Copy When the Model Fits
- If the `.enn` model fits in static RAM (or is `mmap`'d into VROM), initialize the context with `q_ctx_init_ram(&ctx, model_ptr)`.
- Eliminating Flash DMA waits and tile copies yields **2.0–2.5×** end-to-end speedups (e.g., LeNet-5 jumps from `38.2 ms` to **`17.6 ms` / 56.8 FPS**, with `FC1` dropping `4.7×`).

### Use W4A8 (`Q_DTYPE_I4`) for Large Fully-Connected Layers
- Once `q_dot4_i8` accelerates compute to `41 MMAC/s`, large FC layers in Flash-stream mode become **>90% NAND I/O bound**.
- Quantizing large FC layers to `Q_DTYPE_I4` shrinks weight bytes by **~37.5%** (20 B per 32 weights) and cuts Flash-stream FC latency proportionally with negligible accuracy loss (verified on EMNIST Letters: `FC1` dropped from `75.6 ms` to `49.8 ms` at identical `95/100` accuracy, and the smaller `151 KB` model also unlocked RAM zero-copy at `48.0 ms` / `20.9 FPS`).

### Align Output Channels to Multiples of 4
`q_dot4_i8` processes 4 output rows per pass. Designing layer output channel counts as multiples of 4 maximizes register-tiling utilization (non-multiples of 4 are handled cleanly by the tail loop).
