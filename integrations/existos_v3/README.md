# ExistOS v3 Integration (`ExistOS-For-HP39GII`)

This directory keeps all `ExistOS-For-HP39GII` integration changes cleanly separated from the core `ExistNN` library (Single Source of Truth) using **minimal patches + overlay files**.

- **Verified Upstream Base Commit**: `d5ba5f4` (`Merge pull request #138 from 1538zhangziye/refactor/hardening`)

## Contents

### `patches/`
1. **`0001-osloader-sram-scratchpad.patch`** — Kernel physical SRAM scratchpad (`96 KiB`, `ll_mem_scratch_acquire` / `ll_mem_scratch_release`), `ll_mem_discard` (ZRAM page-reclaim guard), and `ll_mem_phy_info` LLAPI. Self-contained and suitable for upstream PR.
2. **`0002-system-existnn-mpy-hook.patch`** — Minimal hooks (~60 lines) in `System/CMakeLists.txt`, `UICore.cpp`, and `System/third_party/micropython/` to register the `existnn` MicroPython module (referencing `ExistNN/mpy/modexistnn.c` directly) and mount `ExistNNApp` on `[4]`.
3. **`0003-macos-sbtools-build.patch`** *(optional)* — macOS host build fix for `tools/sbtools/crypto.cpp` (CommonCrypto).

### `overlay/`
New files copied directly into `ExistOS-For-HP39GII`:
- `System/third_party/existnn/` — `CMakeLists.txt` (includes `ExistNN/cmake/existnn_core.cmake`) and `exist_nn_fatfs.h`
- `System/applications/user/existnn/` — Native C++ `ExistNNApp` UI demo (MNIST & EMNIST via `ENN2` static graph `q_graph_load`/`q_graph_run`, plus Chess NNUE)
- `examples/python/existnn_demo.py` — MicroPython `ENN2` demo script
- `tests/arm/existnn_mpy_v3.py`, `tests/arm/existnn_emu.py` — Unicorn ARM926 E2E test suites

## Apply & Build

```bash
# 1. Dry-run check on a clean ExistOS-For-HP39GII checkout
./integrations/existos_v3/apply_to_existos.sh /path/to/ExistOS-For-HP39GII --check

# 2. Apply patches, copy overlay, and generate MicroPython QSTR override
./integrations/existos_v3/apply_to_existos.sh /path/to/ExistOS-For-HP39GII
# (On macOS hosts, add --with-macos-sbtools if needed)

# 3. Configure and build OSLoader & ExistOS.sys (pointing to this ExistNN repo)
cmake -S /path/to/ExistOS-For-HP39GII -B /path/to/ExistOS-For-HP39GII/build \
  -DEXISTNN_ROOT=/path/to/ExistNN
cmake --build /path/to/ExistOS-For-HP39GII/build -j8 --target OSLoader.elf sys.elf
```

### Packaging Signed Firmware (`OSLoader.sb` & `ExistOS.sys`)

Build the host packagers (`tools/sbtools/elftosb` and `tools/sysigner` from `tools/sys_signer/*.c`) if not already present, then run the `OSLoader.sb` and `ExistOS.sys` CMake targets:

```bash
cmake --build /path/to/ExistOS-For-HP39GII/build -j8 --target OSLoader.sb ExistOS.sys
```

> **macOS note**: When compiling `tools/sbtools/elftosb` with `0003-macos-sbtools-build.patch`, link the object files directly without `-lcryptopp` (`g++ -o elftosb elftosb.o crc.o crypto.o elf.o dbparser.o misc.o sb.o`).

### Flashing to HP 39gII (`edb`)

Flash the two images to their respective NAND pages (each page is 2 KiB; `b` writes the boot-header partition for `OSLoader.sb`):

```bash
./edb -f OSLoader.sb 1408 b
./edb -f ExistOS.sys 1984
```
