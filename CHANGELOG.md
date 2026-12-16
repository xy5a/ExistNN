# Changelog

All notable changes to ExistNN will be documented in this file.

## [Unreleased] - 0.2.0-dev

### Added
- **Pure Platform-Agnostic Core (`include/exist_nn.h`, `src/exist_nn.c`)**:
  - `ENN2` binary header and pointer-free 32-byte tensor directory loader (`q_enn_read_header`, `q_enn_read_tensors`) with fused `[act_min, act_max]` activation clamp metadata.
  - L1 kernels: `q_dot_i8`, 4-row register-tiled ARMv5TE `SMLABB` kernel `q_dot4_i8` (auto-enabled on ARMv5TE/ARMv5TEJ, disable via `-DEXIST_NN_NO_ASM`), 1 KB LUT W4A8 kernel `q_dot_i4_i8`, and 64-bit rounding requantizers `q_requant` / `q_requant_clamp`.
  - L2 activations & zero-float LUTs: 4-byte SWAR `q_relu_i8`, `q_leaky_relu_i8`, pure-integer Q16.16 LUT initializers (`q_lut_init_relu`, `q_lut_init_sigmoid`, `q_lut_init_tanh`, `q_lut_init_silu`, `q_lut_init_gelu`), and 4× unrolled `q_lut_apply`.
  - L2 elementwise, normalization, decoding & update kernels: `q_add_i8`, `q_mul_i8`, `q_rmsnorm_i8`, `q_argmax_i8`, `q_argmax_mask_i8`, `q_topk_i8`, and `q_sgd_step_i8`.
  - L3 streaming layers: `q_linear_stream`, `q_conv2d_stream` (single-pixel stack `im2col` with branchless interior fast path and fused output clamp), and `q_maxpool2x2_nhwc`.
  - Dual execution modes via `q_ctx_init_stream` (static tile-buffered Flash streaming) and `q_ctx_init_ram` (`direct_base` zero-copy pointer access).
- **Static Graph Executor (`include/exist_nn_graph.h`, `src/exist_nn_graph.c`)**:
  - Zero-malloc `ENN2` static graph IR (`q_slot_t`, `q_op_t`, `q_graph_t`) supporting `CONV2D`, `MAXPOOL2X2`, `LINEAR`, `RELU`, `LEAKY_RELU`, `LUT`, `ADD`, `MUL`, `RMSNORM`, and `EMBED`.
  - Graph lifecycle API (`q_graph_read_header`, `q_graph_load`, `q_graph_find_slot`, `q_graph_reset_states`, `q_graph_run`) with persistent `STATE` slots and optional per-op poll/abort hook (`Q_ERR_ABORT`).
- **OS Port Layer (`port/`)**:
  - `port/existnn_port.h`: Common platform abstraction for file I/O, physical SRAM / weight allocation, and monotonic timing.
  - `port/exist_nn_existos.h` & `port/existnn_port_v2.c`: ExistOS v2 (`.exp`) LittleFS SWI bindings, `EXISTOS_FOBJ_SIZE` (`2560 B`), `existos_perf_max()`, and opt-in `-nostdlib` CRT.
  - `port/existnn_port_v3.c`: ExistOS v3 (`ExistOS.sys`) FatFs adapter, `96 KiB` OSLoader physical SRAM scratchpad integration (`ll_mem_scratch_acquire`/`release`), `48 KiB` ZRAM safety guard, and `ll_mem_discard()` page-reclaim free path.
- **Portable MicroPython Binding (`mpy/`)**:
  - `mpy/modexistnn.c`: Shared `existnn` module exposing `Model` (static graph + zero-copy `memoryview` I/O/state slots), `Pack` (low-level tensor pack), and `F` (stateless fixed-point ops), plus deterministic handle cleanup registry (`existnn_mpy_cleanup_all`).
  - `mpy/existos_v2/`: Standalone ExistOS v2 `.exp` MicroPython + ExistNN target.
- **PC Compiler & PyTorch PTQ Frontend (`tools/`)**:
  - `tools/export_enn.py`: `ENN2Graph` builder, static interval-graph arena planner, LUT generator, `inspect`, and `demo-ar` CLI.
  - `tools/export_pytorch.py`: PyTorch FX/sequential PTQ calibration & `ENN2` exporter supporting W8A8 and mixed W4A8 quantization.
  - `tools/gen_mpy_qstrs.py`, `tools/run_exp_unicorn.py`, and `tools/existos_exp.ld`.
- **Examples (`examples/`)**:
  - `examples/mvp_test`: Host/ARM unit test suite covering core kernels, LUT accuracy (`<= 1 LSB` vs FP64), streaming vs RAM zero-copy parity, and `ENN2` static graph execution.
  - `examples/mpy_v2`: MicroPython `existnn` smoke & benchmark script.
  - `examples/lenet_mnist`: PyTorch MNIST LeNet-5 trainer/exporter and HP 39gII benchmark (**58.7 FPS** RAM zero-copy / **26.5 FPS** Flash-stream, `98/100` accuracy).
  - `examples/emnist_letters`: PyTorch 26-class EMNIST Letters CNN trainer/exporter (Conv1–3 fused ReLU + FC1 SiLU LUT, W8A8 and mixed W4A8-FC1) and HP 39gII benchmark (**21.3 FPS** W4A8 RAM zero-copy / **10.5 FPS** W4A8 Flash-stream).
  - `examples/chess_ai`: PyTorch PeSTO-distilled `768->32->16->1` INT8 NNUE-lite trainer/exporter paired with a zero-malloc Negamax Alpha-Beta + Quiescence chess engine (**`657 us/eval`**, **`1,727 NPS`**, `6/6` tactical puzzles).
- **ExistOS v3 Integration (`integrations/existos_v3/`)**:
  - Clean layered patches (OSLoader `96 KiB` SRAM scratchpad + `ll_mem_discard` ZRAM discard LLAPI, System MicroPython/UI hook, optional macOS `sbtools` patch), `ExistNNApp` (running MNIST and EMNIST via `q_graph_load`/`q_graph_run` + Chess NNUE), Unicorn ARM926 E2E suites (`existnn_mpy_v3.py`, `existnn_emu.py`), and `apply_to_existos.sh`.
- **Documentation (`docs/`)**: API reference, `ENN2` binary specification, PyTorch export guide, and ExistOS v2/v3 porting & tuning guide.
