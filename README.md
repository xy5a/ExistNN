# ExistNN

**ExistNN** is a minimalist, pure-C fixed-point neural network inference engine built for **HP 39gII** graphing calculators running **ExistOS** (Freescale/SigmaTel STMP3770, ARM926EJ-S / ARMv5TEJ, no FPU, 16 KB I$/D$, 512 KB SRAM, 128 MB non-XIP NAND Flash).

It requires **zero `malloc`**, **zero `libc`**, and **zero floating-point instructions**, supports both **NAND Flash tile-streaming** and **zero-copy RAM/VROM execution**, and maintains **bit-exact parity** between PC reference builds and real ARM926EJ-S silicon.

## Key Features

- **ARMv5TE Register-Tiled Assembly (`q_dot4_i8`)**: Loads each activation element once across 4 output rows to hide ARM926EJ-S `LDRSB` load-use stalls, reaching **41 MMAC/s** (~3.26 cycles/MAC) on real 134 MHz silicon (**2.56×** faster than 1-row dot products). Enabled automatically on `__ARM_ARCH_5TE__` / `__ARM_ARCH_5TEJ__` (pass `-DEXIST_NN_NO_ASM` for pure-C reference).
- **W8A8, W4A8 & Zero-Overhead Fused Activations**: Supports per-channel INT8 (`Q_DTYPE_I8`) and 32-weight block-interleaved INT4 (`Q_DTYPE_I4`, `q_block_i4_t`) with 64-bit fixed-point requantization (`q_requant_clamp`) and self-describing `.enn` fused `[act_min, act_max]` clamping (zero extra pass for ReLU/ReLU6).
- **Zero-Float Activation Library**: Includes 4-byte SWAR `q_relu_i8`, shift-based `q_leaky_relu_i8`, and pure-integer Q16.16 256-byte LUT initializers (`Sigmoid`, `Tanh`, `SiLU/Swish`, `GELU`) with 4× unrolled `q_lut_apply` — zero FPU, zero `libm`.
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
│   ├── PYTORCH_EXPORT.md                  # PyTorch PTQ -> .enn conversion & C header guide
│   └── PORTING_AND_TUNING.md              # ExistOS integration, memory budget & tuning guide
├── examples/
│   ├── common/
│   │   └── bench_util.h                   # Serial/LCD formatting & layer profiling helpers
│   ├── mvp_test/
│   │   └── test_exist_nn.c                # Host/QEMU bit-exact unit & end-to-end parity test
│   ├── lenet_mnist/
│   │   ├── lenet_existos.c                # HP 39gII / EXPEmulator MNIST LeNet-5 benchmark
│   │   ├── train_export_lenet.py          # NumPy trainer + per-channel INT8 PTQ -> .enn
│   │   ├── lenet5.enn                     # Verified MNIST LeNet-5 INT8 model (64.7 KB)
│   │   └── mnist100.bin                   # 100 real MNIST test samples (78.5 KB)
│   ├── emnist_letters/
│   │   ├── emnist_existos.c               # HP 39gII 26-class A-Z (Conv fused ReLU + FC1 SiLU LUT)
│   │   ├── train_export_emnist.py         # NumPy 26-class CNN trainer + W8A8/W4A8 -> .enn
│   │   ├── emnist_w8a8.enn                # Verified EMNIST A-Z W8A8 model (226.8 KB)
│   │   ├── emnist_w4a8.enn                # Verified EMNIST A-Z mixed W4A8 model (151.0 KB)
│   │   └── emnist100.bin                  # 100 shuffled EMNIST A-Z test samples (78.5 KB)
│   └── chess_ai/
│       ├── chess_engine.h                 # Zero-malloc pure-C chess engine + NNUE-lite eval
│       ├── chess_existos.c                # HP 39gII tactical puzzle suite + live LCD chessboard
│       ├── chess_pc.c                     # Host bit-exact parity & tactical puzzle runner
│       ├── train_export_chess.py          # PeSTO-distilled 768->32->16->1 NNUE-lite trainer
│       └── chess_nnue.enn                 # Quantized INT8 Chess NNUE-lite model (25.9 KB)
└── tools/
    ├── existos_exp.ld                     # Minimal ExistOS EXP1 linker script (ROM/RAM layout)
    ├── export_pytorch.py                  # PyTorch PTQ -> .enn v1 exporter, C header gen & inspector
    ├── profile_expemu.py                  # Unicorn-based per-layer ARM926EJ-S instruction profiler
    └── run_expemu_headless.py             # Headless EXPEmulator runner
```

## Quick Start

### 1. Host Bit-Exact Verification
```bash
make test-pc
make test-chess
```
Runs L1 kernel parity (`q_dot_i8`, `q_dot4_i8`, `q_dot_i4_i8`), activation accuracy tests (`q_relu_i8`, `q_leaky_relu_i8`, zero-float Q16 `Sigmoid`/`Tanh`/`SiLU`/`GELU` LUTs <= 1 LSB vs FP64), streaming vs zero-copy + fused-ReLU parity (`FNV-1a: 0xDE191F18`), and the 6-puzzle Chess AI NNUE-lite verification suite.

### 2. Cross-Compile ExistOS `.exp` Examples
Requires `arm-none-eabi-gcc` (uses the bundled `tools/existos_exp.ld` by default; override with `EXISTOS_LD=/path/to/custom.ld` if needed):
```bash
make exp-lenet
make exp-emnist
make exp-chess
```
Copy the corresponding `.enn` model and `.bin` test set (e.g., `lenet5.enn` + `mnist100.bin`, or `emnist_w4a8.enn` + `emnist100.bin`) alongside the built `.exp` into the calculator's LittleFS root.

## HP 39gII Real-Hardware Benchmarks

Measured on real HP 39gII silicon (STMP3770 ARM926EJ-S, ExistOS2, `existos_perf_max()` / `Perf=0` ~134 MHz, `arm-none-eabi-gcc 15.3.1 -O3`):

| Benchmark | Model Size / Workload | Execution Mode | Latency / Throughput | Real Accuracy / Result |
| :--- | :--- | :--- | :---: | :---: |
| **MNIST LeNet-5 (10-class)** | 61.7K params / 0.42M MACs (`64.7 KB`) | RAM Zero-Copy (Fused ReLU) | **`17.0 ms/img` (58.7 FPS)** | `98/100` |
| **MNIST LeNet-5 (10-class)** | 61.7K params / 0.42M MACs (`64.7 KB`) | Flash-Stream (8 KB tile) | **`37.7 ms/img` (26.5 FPS)** | `10/10` |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`226.8 KB`) | W8A8 Flash-Stream (Conv ReLU + FC1 SiLU) | **`120.7 ms/img` (8.3 FPS)** | `94/100` (`93.6%` 2k val) |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`151.0 KB`) | W4A8-FC1 Flash-Stream (Conv ReLU + FC1 SiLU) | **`94.9 ms/img` (10.5 FPS)** | `94/100` (`93.6%` 2k val) |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`151.0 KB`) | W4A8-FC1 RAM Zero-Copy (Conv ReLU + FC1 SiLU) | **`46.9 ms/img` (21.3 FPS)** | `94/100` (`93.6%` 2k val) |
| **Chess AI (NNUE-lite 768→32→16→1)** | 25.1K params / 25.1K MACs (`25.9 KB`) | RAM Zero-Copy + Alpha-Beta (d=3+Q) | **`657 μs/eval` (`1,727 NPS`)** | `6/6` tactics solved |

## Documentation

- [API Reference](docs/API_REFERENCE.md)
- [`.enn` v1 Binary Format Specification](docs/ENN_FORMAT.md)
- [PyTorch to `.enn` Export Guide](docs/PYTORCH_EXPORT.md)
- [ExistOS Porting & Performance Tuning Guide](docs/PORTING_AND_TUNING.md)
