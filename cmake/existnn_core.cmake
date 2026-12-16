# Reusable ExistNN Core CMake module (Single Source of Truth)
#
# Sets:
#   EXISTNN_CORE_SOURCES    : OS-independent C99 inference & ENN2 static graph core
#   EXISTNN_PORT_V2_SOURCE  : ExistOS v2 (.exp) platform port
#   EXISTNN_PORT_V3_SOURCE  : ExistOS v3 (ExistOS.sys) platform port
#   EXISTNN_MPY_SOURCE      : OS-independent MicroPython `existnn` C module
#   EXISTNN_INCLUDE_DIRS    : Public include paths (include/ + port/)

get_filename_component(EXISTNN_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

set(EXISTNN_INCLUDE_DIRS
    "${EXISTNN_ROOT}/include"
    "${EXISTNN_ROOT}/port"
)

set(EXISTNN_CORE_SOURCES
    "${EXISTNN_ROOT}/src/exist_nn.c"
    "${EXISTNN_ROOT}/src/exist_nn_graph.c"
)

set(EXISTNN_PORT_V2_SOURCE "${EXISTNN_ROOT}/port/existnn_port_v2.c")
set(EXISTNN_PORT_V3_SOURCE "${EXISTNN_ROOT}/port/existnn_port_v3.c")
set(EXISTNN_MPY_SOURCE     "${EXISTNN_ROOT}/mpy/modexistnn.c")
