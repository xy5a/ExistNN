# ExistNN

**ExistNN** is a minimalist, pure-C fixed-point neural network inference engine built for **HP 39gII** graphing calculators running **ExistOS** (Freescale/SigmaTel STMP3770, ARM926EJ-S / ARMv5TEJ, no FPU, 16 KB I$/D$, 512 KB SRAM, 128 MB non-XIP NAND Flash).

It serves as the **Single Source of Truth (SSOT)** shared by both **ExistOS v2 (`.exp`)** and **ExistOS v3 (`ExistOS.sys`)**, requires **zero `malloc`** in the core engine, **zero floating-point instructions**, and maintains **bit-exact parity** between PC reference builds, Unicorn ARM926 emulation, and real ARM926EJ-S silicon.

## Key Features

- **Unified `ENN2` Binary Format**: One compact format for both **static computation graphs** (`enn.Model`: pre-planned SRAM arena offsets, zero-copy `input`/`output`/`state` slots, bytecode op schedule) and **weight-only packs** (`enn.Pack`: `op_count = 0, slot_count = 0`, 0 extra bytes).
- **Two-Layer MicroPython API (`import existnn as enn`)**:
  - **`enn.Model(path, *, arena=None, ram=True, tile=4096)`**: Static graph runtime with zero-GC-allocation `net.run()`, zero-copy `memoryview` slots (`.input(i)`, `.output(i)`, `.state(i)`), `.reset_states()`, and `MICROPY_EVENT_POLL_HOOK` abort support.
  - **`enn.Pack(path)` + `enn.F`**: Read-only weight packs and stateless fixed-point glue ops (`argmax`/`topk` with bitmask decoding, `add`, `mul`, `rmsnorm`, `sgd_step`).
- **ARMv5TE Register-Tiled Assembly (`q_dot4_i8`)**: Loads each activation once across 4 output rows to hide ARM926EJ-S `LDRSB` stalls, reaching **41 MMAC/s** (~3.26 cycles/MAC) on real 134 MHz silicon (**2.56×** faster than 1-row dot products). Pass `-DEXIST_NN_NO_ASM` for pure-C reference.
- **W8A8, W4A8 & Zero-Float Activations**: Per-channel INT8 (`Q_DTYPE_I8`), 32-weight block-interleaved INT4 (`Q_DTYPE_I4`), fused `[act_min, act_max]` ReLU/ReLU6, shift-based LeakyReLU, pure-integer RMSNorm, and bit-exact Q16.16 256-byte LUTs (`Sigmoid`, `Tanh`, `SiLU`, `GELU`).
- **PC Compiler & PyTorch PTQ Frontend (`tools/export_enn.py`, `tools/export_pytorch.py`)**: Interval-graph static arena planner with SRAM budget verification, BatchNorm folding, automatic `OIHW->OHWI` & `CHW->HWC` layout conversion, W4A8 packing, and `.enn` binary inspection.
- **Portable OS Abstraction (`port/`) & Clean ExistOS v3 Integration (`integrations/existos_v3/`)**: ExistOS v3 port automatically acquires the OSLoader **96 KB physical SRAM scratchpad** (`ll_mem_scratch_acquire/release`) and falls back to Flash-Streaming for larger models without touching ZRAM.

## Repository Layout

```text
ExistNN/
├── include/
│   ├── exist_nn.h                # L1/L2/L3 fixed-point kernels, unified ENN2 header & tensor directory
│   └── exist_nn_graph.h          # ENN2 static graph executor & Slot/Op structs
├── src/
│   ├── exist_nn.c                # Pure-C reference + ARMv5TE SMLABB inline assembly
│   └── exist_nn_graph.c          # Static graph loader & bytecode interpreter
├── port/
│   ├── existnn_port.h            # OS port abstraction (I/O, alloc, SRAM scratchpad, tick_ms)
│   ├── exist_nn_existos.h        # ExistOS v2 native C LLAPI/LittleFS bindings & bare-metal CRT
│   ├── existnn_port_v2.c         # ExistOS v2 port
│   └── existnn_port_v3.c         # ExistOS v3 port (FatFs + 96KB SRAM scratchpad + ZRAM guard)
├── mpy/
│   ├── modexistnn.c              # Portable MicroPython `existnn` module (v2 & v3 shared)
│   └── existos_v2/               # Standalone ExistOS v2 MicroPython `.exp` host
├── cmake/
│   └── existnn_core.cmake        # Shared CMake source list for downstream firmware builds
├── integrations/
│   └── existos_v3/               # Layered patches + overlay + apply_to_existos.sh for ExistOS v3
├── tools/
│   ├── export_enn.py             # ENN2 graph compiler, static arena planner, LUT builder & inspector
│   ├── export_pytorch.py         # PyTorch PTQ -> ENN2 static graph compiler
│   ├── gen_mpy_qstrs.py          # MicroPython QSTR override generator
│   ├── run_exp_unicorn.py        # Unicorn ARM926EJ-S emulator for ExistOS v2 `.exp`
│   └── existos_exp.ld            # ExistOS EXP1 linker script
├── examples/
│   ├── mvp_test/                 # Host bit-exact C unit & E2E parity test
│   ├── mpy_v2/                   # MicroPython ENN2 E2E test suite (LeNet5/EMNIST/Chess/AR/F)
│   ├── lenet_mnist/              # MNIST LeNet-5 (ENN2 static graph, min_arena=5,880 B)
│   ├── emnist_letters/           # EMNIST A-Z W8A8/W4A8 + SiLU LUT (min_arena=15,680 B)
│   └── chess_ai/                 # Chess NNUE-lite 768->32->16->1 (ENN2 weight pack, 25.9 KB)
├── docs/                         # Format, API, PyTorch export & porting guides
└── Makefile
```

## Quick Start

### 1. Host Verification
```bash
make test-pc
make test-chess
```

### 2. Build & Emulate ExistOS v2 MicroPython `.exp`
```bash
make -j8 exp-mpy MPY_VENDOR=/path/to/micropython/vendor
python3 tools/run_exp_unicorn.py build/existnn_mpy.exp --rootfs build/mpy_rootfs
```

### 3. Export a PyTorch Model to `ENN2`
```python
from tools.export_pytorch import export_pytorch_model

report = export_pytorch_model(
    model,
    calib_data=x_calib,        # NCHW, (N, F), token IDs, or DataLoader
    out_enn="model.enn",
    input_scale=1.0 / 127.0,
    w4_layers={"fc1"},         # optional grouped W4A8 linear layers
    budget_bytes=16384,        # compile-time SRAM arena budget check
)
```
Inspect any `.enn` file (header, tensors, slots, op schedule, planned arena):
```bash
python3 tools/export_enn.py inspect examples/lenet_mnist/lenet5.enn
```

### 4. Integrate with ExistOS v3 (`ExistOS-For-HP39GII`)
```bash
./integrations/existos_v3/apply_to_existos.sh /path/to/ExistOS-For-HP39GII
cmake -S /path/to/ExistOS-For-HP39GII -B /path/to/ExistOS-For-HP39GII/build \
  -DEXISTNN_ROOT="$(pwd)"
cmake --build /path/to/ExistOS-For-HP39GII/build -j8 --target sys.elf ExistOS.sys
```

## HP 39gII Real-Hardware Benchmarks

Measured on real HP 39gII silicon (STMP3770 ARM926EJ-S, `Perf=0` ~134 MHz, `arm-none-eabi-gcc -O3`):

| Benchmark | Model Size / Workload | Execution Mode | Latency / Throughput | Accuracy / Result |
| :--- | :--- | :--- | :---: | :---: |
| **MNIST LeNet-5 (10-class)** | 61.7K params / 0.42M MACs (`64.9 KB`) | RAM Zero-Copy (Fused ReLU) | **`17.0 ms/img` (58.7 FPS)** | `98/100` |
| **MNIST LeNet-5 (10-class)** | 61.7K params / 0.42M MACs (`64.9 KB`) | Flash-Stream (8 KB tile) | **`37.7 ms/img` (26.5 FPS)** | `10/10` |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`227.3 KB`) | W8A8 Flash-Stream (Conv ReLU + FC1 SiLU) | **`120.7 ms/img` (8.3 FPS)** | `94/100` (`93.6%` 2k val) |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`151.5 KB`) | W4A8-FC1 Flash-Stream (Conv ReLU + FC1 SiLU) | **`94.9 ms/img` (10.5 FPS)** | `94/100` (`93.6%` 2k val) |
| **EMNIST Letters (26-class A–Z)** | 221.8K params / 1.44M MACs (`151.5 KB`) | W4A8-FC1 RAM Zero-Copy (Conv ReLU + FC1 SiLU) | **`46.9 ms/img` (21.3 FPS)** | `94/100` (`93.6%` 2k val) |
| **Chess AI (NNUE-lite 768→32→16→1)** | 25.1K params / 25.1K MACs (`25.9 KB`) | RAM Zero-Copy + Alpha-Beta (d=3+Q) | **`657 μs/eval` (`1,727 NPS`)** | `6/6` tactics solved |

## Documentation

- [ExistOS v3 Integration Guide](integrations/existos_v3/README.md)
- [API Reference](docs/API_REFERENCE.md)
- [`.enn` Binary Format Specification](docs/ENN_FORMAT.md)
- [PyTorch to `.enn` Export Guide](docs/PYTORCH_EXPORT.md)
- [ExistOS Porting & Performance Tuning Guide](docs/PORTING_AND_TUNING.md)
