#!/usr/bin/env bash
# Apply ExistNN v2 integration (patches + overlay + MicroPython QSTRs)
# onto a clean ExistOS-For-HP39GII checkout.
#
# Usage:
#   ./integrations/existos_v3/apply_to_existos.sh <path/to/ExistOS-For-HP39GII> [--with-macos-sbtools] [--check]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXISTNN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

WITH_MACOS_SBTOOLS=0
CHECK_ONLY=0
TARGET=""

for arg in "$@"; do
    case "$arg" in
        --with-macos-sbtools) WITH_MACOS_SBTOOLS=1 ;;
        --check) CHECK_ONLY=1 ;;
        -h|--help)
            echo "Usage: $0 <path/to/ExistOS-For-HP39GII> [--with-macos-sbtools] [--check]"
            exit 0
            ;;
        *)
            if [[ -z "$TARGET" ]]; then
                TARGET="$arg"
            else
                echo "Error: unexpected argument: $arg" >&2
                exit 2
            fi
            ;;
    esac
done

if [[ -z "$TARGET" || ! -d "$TARGET" ]]; then
    echo "Error: target ExistOS-For-HP39GII directory is required." >&2
    echo "Usage: $0 <path/to/ExistOS-For-HP39GII> [--with-macos-sbtools] [--check]" >&2
    exit 2
fi

TARGET="$(cd "$TARGET" && pwd)"

PATCHES=(
    "${SCRIPT_DIR}/patches/0001-osloader-sram-scratchpad.patch"
    "${SCRIPT_DIR}/patches/0002-system-existnn-mpy-hook.patch"
)
if [[ "$WITH_MACOS_SBTOOLS" -eq 1 ]]; then
    PATCHES+=("${SCRIPT_DIR}/patches/0003-macos-sbtools-build.patch")
fi

echo "[ExistNN] Target ExistOS repo : ${TARGET}"
echo "[ExistNN] ExistNN SSOT root   : ${EXISTNN_ROOT}"

for p in "${PATCHES[@]}"; do
    echo "[ExistNN] Checking $(basename "$p")..."
    git -C "$TARGET" apply --check "$p"
done

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "[ExistNN] Dry-run check passed (all patches apply cleanly)."
    exit 0
fi

for p in "${PATCHES[@]}"; do
    echo "[ExistNN] Applying $(basename "$p")..."
    git -C "$TARGET" apply "$p"
done

echo "[ExistNN] Copying overlay files..."
cp -R "${SCRIPT_DIR}/overlay/." "${TARGET}/"

echo "[ExistNN] Generating MicroPython QSTR override..."
mkdir -p "${TARGET}/System/third_party/micropython/genhdr_override/genhdr"
python3 "${EXISTNN_ROOT}/tools/gen_mpy_qstrs.py" \
    --base "${TARGET}/System/third_party/micropython/vendor/genhdr/qstrdefs.generated.h" \
    --mod  "${EXISTNN_ROOT}/mpy/modexistnn.c" \
    --out  "${TARGET}/System/third_party/micropython/genhdr_override/genhdr/qstrdefs.generated.h"

echo ""
echo "[ExistNN] Integration applied successfully!"
echo "Build ExistOS.sys with:"
echo "  cmake -S \"${TARGET}\" -B \"${TARGET}/build\" -DEXISTNN_ROOT=\"${EXISTNN_ROOT}\""
echo "  cmake --build \"${TARGET}/build\" -j8 --target sys.elf ExistOS.sys"
