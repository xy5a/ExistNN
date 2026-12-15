# ExistNN

**ExistNN** is a minimalist, pure-C fixed-point neural network inference engine built for **HP 39gII** graphing calculators running **ExistOS** (Freescale/SigmaTel STMP3770, ARM926EJ-S / ARMv5TEJ, no FPU, 16 KB I$/D$, 512 KB SRAM, 128 MB non-XIP NAND Flash).

It requires **zero `malloc`**, **zero `libc`**, and **zero floating-point instructions**, supports both **NAND Flash tile-streaming** and **zero-copy RAM/VROM execution**, and maintains **bit-exact parity** between PC reference builds and real ARM926EJ-S silicon.

## Key Features

- **ARMv5TE Register-Tiled Assembly (`q_dot4_i8`)**: Loads each activation element once across 4 output rows to hide ARM926EJ-S `LDRSB` load-use stalls, reaching **41 MMAC/s** (~3.26 cycles/MAC) on real 134 MHz silicon (**2.56×** faster than 1-row dot products). Enabled automatically on `__ARM_ARCH_5TE__` / `__ARM_ARCH_5TEJ__` (pass `-DEXIST_NN_NO_ASM` for pure-C reference).
- **W8A8 & W4A8 Quantization**: Supports per-channel INT8 (`Q_DTYPE_I8`) and 32-weight block-interleaved INT4 (`Q_DTYPE_I4`, `q_block_i4_t`) with 64-bit fixed-point requantization (`q_requant`).
- **Streaming-First & Zero-Copy Dual Path**: Stream large models from LittleFS NAND Flash using a static 8 KB tile buffer, or set `ctx->direct_base` for zero-copy pointer access when weights reside in RAM or `mmap`'d VROM.
- **Clean 3-Layer Separation**:
  - `include/exist_nn.h` + `src/exist_nn.c`: Platform-agnostic inference engine and ARM926EJ-S kernels.
  - `include/exist_nn_existos.h`: Optional ExistOS LLAPI/LittleFS bindings, DVFS tuning, Flash adapter, and opt-in bare-metal CRT (`4×` word-aligned `memcpy`/`memset`).
  - `examples/common/bench_util.h`: Example-only serial/LCD formatting and per-layer profiling helpers.

## Repository Layout

```text
ExistNN/
├── README.md
├── CHANGELOG.md
├── Makefile
├── include/
│   ├── exist_nn.h                         # Core NN API, ARM9 kernels, .enn v1 parser
│   └── exist_nn_existos.h                 # Optional ExistOS system bindings, DVFS/Flash tuning & CRT
├── src/
│   └── exist_nn.c                         # Pure-C reference + ARMv5TE SMLABB inline assembly
├── docs/
│   ├── API_REFERENCE.md                   # Complete API reference for core & ExistOS headers
│   ├── ENN_FORMAT.md                      # .enn v1 binary format & quantization specification
│   └── PORTING_AND_TUNING.md              # ExistOS integration, memory budget & tuning guide
├── examples/
│   ├── common/
│   │   └── bench_util.h                   # Serial/LCD formatting & layer profiling helpers
│   ├── mvp_test/
│   │   └── test_exist_nn.c                # Host/QEMU bit-exact unit & end-to-end parity test
│   ├── lenet_mnist/
│   │   ├── lenet_existos.c                # HP 39gII / EXPEmulator MNIST LeNet-5 benchmark
│   │   ├── train_export_lenet.py          # NumPy trainer + per-channel INT8 PTQ -> .enn
│   │   └── lenet5.enn                     # Verified MNIST LeNet-5 INT8 model (64.7 KB)
│   └── emnist_letters/
│       ├── emnist_existos.c               # HP 39gII 26-class A-Z benchmark (W8A8 + W4A8)
│       ├── train_export_emnist.py         # NumPy 26-class CNN trainer + W8A8/W4A8 -> .enn
│       ├── emnist_w8a8.enn                # Verified EMNIST A-Z W8A8 model (226.8 KB)
│       └── emnist_w4a8.enn                # Verified EMNIST A-Z mixed W4A8 model (151.0 KB)
└── tools/
    ├── profile_expemu.py                  # Unicorn-based per-layer ARM926EJ-S instruction profiler
    └── run_expemu_headless.py             # Headless EXPEmulator runner
```

## Quick Start

### 1. Host Bit-Exact Verification
```bash
make test-pc
```
Runs L1 kernel parity (`q_dot_i8`, `q_dot4_i8`, `q_dot_i4_i8`), streaming CNN+W4A8+W8A8 inference, and `direct_base` zero-copy parity checks (`FNV-1a: 0xDE191F18`).

### 2. Cross-Compile ExistOS `.exp` Examples
Requires `arm-none-eabi-gcc` and an ExistOS application linker script passed via `EXISTOS_LD` (defaults to `../sdk/existos_exp.ld`):
```bash
make exp-lenet  EXISTOS_LD=/path/to/existos_exp.ld
make exp-emnist EXISTOS_LD=/path/to/existos_exp.ld
```

## HP 39gII Real-Hardware Benchmarks

Measured on real HP 39gII silicon (STMP3770 ARM926EJ-S, ExistOS2, `existos_perf_max()` / `Perf=0` ~134 MHz, `arm-none-eabi-gcc 15.3.1 -O3`):

| Benchmark | Model Size / Workload | Execution Mode | Latency / Throughput | Real Accuracy |
| :--- | :--- | :--- | :---: | :---: |
| **MNIST LeNet-5 (10-class)** | 61.7K params / 0.42M MACs (`64.7 KB`) | RAM Zero-Copy | **`17.6 ms/img` (56.8 FPS)** | `98/100` |
| **MNIST LeNet-5 (10-class)** | 61.7K params / 0.42M MACs (`64.7 KB`) | Flash-Stream (8 KB tile) | **`38.2 ms/img` (26.2 FPS)** | `10/10` |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`226.8 KB`) | W8A8 Flash-Stream (8 KB tile) | **`122.2 ms/img` (8.2 FPS)** | `95/100` |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`151.0 KB`) | W4A8-FC1 Flash-Stream (8 KB tile) | **`96.1 ms/img` (10.4 FPS)** | `95/100` |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`151.0 KB`) | W4A8-FC1 RAM Zero-Copy | **`48.0 ms/img` (20.9 FPS)** | `95/100` |

## Documentation

- [API Reference](docs/API_REFERENCE.md)
- [`.enn` v1 Binary Format Specification](docs/ENN_FORMAT.md)
- [ExistOS Porting & Performance Tuning Guide](docs/PORTING_AND_TUNING.md)
