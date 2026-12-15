# Changelog

All notable changes to ExistNN will be documented in this file.

## [Unreleased] - 0.1.0-dev

### Added
- **Core Fixed-Point Inference Engine (`include/exist_nn.h`, `src/exist_nn.c`)**:
  - `.enn` v1 binary model loader (`q_enn_read_header`, `q_enn_read_tensors`) with 4-byte aligned, pointer-free tensor directory.
  - L1 kernels: `q_dot_i8`, 4-row register-tiled ARMv5TE `SMLABB` kernel `q_dot4_i8` (auto-enabled on ARMv5TE/ARMv5TEJ, disable via `-DEXIST_NN_NO_ASM`), 1 KB LUT W4A8 kernel `q_dot_i4_i8`, and 64-bit rounding requantizer `q_requant`.
  - L2/L3 operators: `q_lut_init_relu`, `q_lut_apply`, `q_linear_stream`, `q_conv2d_stream` (single-pixel stack `im2col` with branchless interior fast path), `q_maxpool2x2_nhwc`, and `q_argmax_i8`.
  - Dual execution modes via `q_ctx_init_stream` (static tile-buffered NAND Flash streaming) and `q_ctx_init_ram` (`direct_base` zero-copy pointer access).
- **Optional ExistOS Platform Header (`include/exist_nn_existos.h`)**:
  - ExistOS LLAPI and LittleFS SWI bindings, `EXISTOS_FOBJ_SIZE` (`2560 B`), `existos_perf_max()`, `q_ctx_init_existos_flash()`, and opt-in `EXIST_NN_EXISTOS_CRT` (4× word-aligned `memcpy`/`memset` and `_start`).
- **Examples & Tools**:
  - `examples/mvp_test`: Host/QEMU bit-exact unit and end-to-end streaming vs zero-copy parity suite.
  - `examples/lenet_mnist`: Real MNIST LeNet-5 trainer, INT8 `.enn` model, and HP 39gII benchmark (**56.8 FPS** RAM zero-copy / **26.2 FPS** Flash-stream, `98/100` accuracy).
  - `examples/emnist_letters`: 26-class A–Z handwritten letter CNN (221.8K params, 1.44M MACs) in both W8A8 (`226.8 KB`) and mixed W4A8-FC1 (`151.0 KB`), verified on HP 39gII (**20.9 FPS** W4A8 RAM zero-copy / **10.4 FPS** W4A8 Flash-stream, `95/100` accuracy).
  - `tools/`: Unicorn-based ARM926EJ-S instruction profiler (`profile_expemu.py`) and headless EXPEmulator launcher (`run_expemu_headless.py`).
- **Documentation (`docs/`)**: API reference, `.enn` v1 binary specification, and ExistOS porting/tuning guide.
