# ExistNN fixed-point neural network inference library for HP 39gII (ARM926EJ-S)
# Consumes ExistNN core directly (Single Source of Truth) + ExistOS v3 port.
# Compiled in ARM mode (-marm -O3) to unlock ARMv5TE SMLABB inline assembly.

set(EXISTNN_ROOT "${CMAKE_SOURCE_DIR}/../ExistNN" CACHE PATH "Path to ExistNN core repository")
include("${EXISTNN_ROOT}/cmake/existnn_core.cmake")

add_library(existnn_hp39 STATIC
    ${EXISTNN_CORE_SOURCES}
    ${EXISTNN_PORT_V3_SOURCE}
)

target_include_directories(existnn_hp39 PUBLIC
    ${EXISTNN_INCLUDE_DIRS}
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/System/filesystem/fatfs"
    "${CMAKE_SOURCE_DIR}/System/core"
    "${CMAKE_SOURCE_DIR}/System/utils"
    "${CMAKE_SOURCE_DIR}/System/third_party/freertos/include"
    "${CMAKE_SOURCE_DIR}/System/kernel/scheduler/freertos/port"
)

target_compile_options(existnn_hp39 PRIVATE
    -std=gnu99
    -O3
    -marm
    -mthumb-interwork
    -mtune=arm926ej-s
    -mcpu=arm926ej-s
    -mlittle-endian
    -mfloat-abi=soft
    --specs=nano.specs
    -fomit-frame-pointer
    -ffunction-sections
    -fdata-sections
    -Wall
    -Wextra
)
