CC          ?= gcc
ARM_CC      ?= arm-linux-gnueabi-gcc
BARE_CC     ?= arm-none-eabi-gcc
OBJCOPY     ?= arm-none-eabi-objcopy
SIZE        ?= arm-none-eabi-size
QEMU        ?= qemu-arm
EXISTOS_LD  ?= tools/existos_exp.ld

CFLAGS_COMMON = -O3 -Wall -Wextra -Iinclude
ARM9_FLAGS    = -mcpu=arm926ej-s -marm -mfloat-abi=soft
BARE_FLAGS    = $(ARM9_FLAGS) -O3 -Wall -Wextra -Iinclude -Iport -ffreestanding -fno-builtin -T $(EXISTOS_LD) -nostartfiles -nostdlib

.PHONY: all test-pc test-arm9 test-chess exp-lenet exp-emnist exp-chess exp-mpy check-mpy-vendor clean

all: test-pc

build:
	mkdir -p build

test-pc: build
	$(CC) $(CFLAGS_COMMON) src/exist_nn.c src/exist_nn_graph.c examples/mvp_test/test_exist_nn.c -lm -o build/test_x86
	./build/test_x86

test-arm9: build
	$(ARM_CC) $(ARM9_FLAGS) $(CFLAGS_COMMON) -DEXIST_NN_NO_ASM -static src/exist_nn.c examples/mvp_test/test_exist_nn.c -o build/test_arm9_c
	$(QEMU) -cpu arm926 ./build/test_arm9_c
	$(ARM_CC) $(ARM9_FLAGS) $(CFLAGS_COMMON) -static src/exist_nn.c examples/mvp_test/test_exist_nn.c -o build/test_arm9_asm
	$(QEMU) -cpu arm926 ./build/test_arm9_asm

exp-lenet: build
	$(BARE_CC) $(BARE_FLAGS) examples/lenet_mnist/lenet_existos.c src/exist_nn.c -lgcc -o build/lenet_existos.elf
	$(OBJCOPY) -O binary build/lenet_existos.elf build/lenet_existos.exp
	$(BARE_CC) $(BARE_FLAGS) -DPROFILE_SINGLE_ONLY examples/lenet_mnist/lenet_existos.c src/exist_nn.c -lgcc -o build/lenet_single.elf
	$(OBJCOPY) -O binary build/lenet_single.elf build/lenet_single.exp
	$(SIZE) build/lenet_existos.elf

exp-emnist: build
	$(BARE_CC) $(BARE_FLAGS) examples/emnist_letters/emnist_existos.c src/exist_nn.c -lgcc -o build/emnist_existos.elf
	$(OBJCOPY) -O binary build/emnist_existos.elf build/emnist_existos.exp
	$(SIZE) build/emnist_existos.elf

test-chess: build
	$(CC) $(CFLAGS_COMMON) src/exist_nn.c examples/chess_ai/chess_pc.c -o build/chess_pc
	./build/chess_pc

exp-chess: build
	$(BARE_CC) $(BARE_FLAGS) examples/chess_ai/chess_existos.c src/exist_nn.c -lgcc -o build/chess_existos.elf
	$(OBJCOPY) -O binary build/chess_existos.elf build/chess_existos.exp
	$(SIZE) build/chess_existos.elf

MPY_VENDOR ?=
MPY_INC    = -Impy/existos_v2 -I$(MPY_VENDOR) -Iinclude -Iport
MPY_THUMB  = -std=gnu99 -Os -mcpu=arm926ej-s -mthumb -mthumb-interwork -mlittle-endian -mfloat-abi=soft --specs=nano.specs -DNDEBUG -fomit-frame-pointer -ffunction-sections -fdata-sections $(MPY_INC)
MPY_ARM    = -std=gnu99 -O3 -mcpu=arm926ej-s -marm -mthumb-interwork -mlittle-endian -mfloat-abi=soft --specs=nano.specs -DNDEBUG -ffunction-sections -fdata-sections $(MPY_INC)
MPY_PY_SRCS = $(if $(MPY_VENDOR),$(wildcard $(MPY_VENDOR)/py/*.c) $(MPY_VENDOR)/shared/runtime/gchelper_generic.c)
MPY_PY_OBJS = $(patsubst %.c,build/mpy_obj/%.o,$(notdir $(MPY_PY_SRCS)))
EXISTNN_HDRS = include/exist_nn.h include/exist_nn_graph.h port/existnn_port.h

check-mpy-vendor:
	@if [ -z "$(MPY_VENDOR)" ] || [ ! -f "$(MPY_VENDOR)/py/runtime.h" ]; then \
		echo "Error: MPY_VENDOR must point to a MicroPython source tree (containing py/runtime.h)."; \
		echo "Usage: make -j8 exp-mpy MPY_VENDOR=/path/to/micropython/vendor"; \
		exit 1; \
	fi

build/mpy_obj: check-mpy-vendor
	mkdir -p build/mpy_obj

build/mpy_obj/%.o: $(MPY_VENDOR)/py/%.c | build/mpy_obj
	$(BARE_CC) $(MPY_THUMB) -c $< -o $@

build/mpy_obj/gchelper_generic.o: $(MPY_VENDOR)/shared/runtime/gchelper_generic.c | build/mpy_obj
	$(BARE_CC) $(MPY_THUMB) -c $< -o $@

build/mpy_obj/modexistnn.o: mpy/modexistnn.c $(EXISTNN_HDRS) | build/mpy_obj
	$(BARE_CC) $(MPY_THUMB) -Wall -Wextra -c $< -o $@

build/mpy_obj/exist_nn.o: src/exist_nn.c $(EXISTNN_HDRS) | build/mpy_obj
	$(BARE_CC) $(MPY_ARM) -Wall -Wextra -c $< -o $@

build/mpy_obj/exist_nn_graph.o: src/exist_nn_graph.c $(EXISTNN_HDRS) | build/mpy_obj
	$(BARE_CC) $(MPY_ARM) -Wall -Wextra -c $< -o $@

build/mpy_obj/existnn_port_v2.o: port/existnn_port_v2.c $(EXISTNN_HDRS) | build/mpy_obj
	$(BARE_CC) $(MPY_ARM) -Wall -Wextra -c $< -o $@

build/mpy_obj/mpy_v2_main.o: mpy/existos_v2/mpy_v2_main.c $(EXISTNN_HDRS) | build/mpy_obj
	$(BARE_CC) $(MPY_ARM) -Wall -Wextra -c $< -o $@

exp-mpy: check-mpy-vendor build $(MPY_PY_OBJS) build/mpy_obj/modexistnn.o build/mpy_obj/exist_nn.o build/mpy_obj/exist_nn_graph.o build/mpy_obj/existnn_port_v2.o build/mpy_obj/mpy_v2_main.o
	$(BARE_CC) -mcpu=arm926ej-s -marm -mthumb-interwork -mlittle-endian -mfloat-abi=soft --specs=nano.specs -T $(EXISTOS_LD) -nostartfiles -Wl,--gc-sections -Wl,-Map=build/existnn_mpy.map \
		$(MPY_PY_OBJS) build/mpy_obj/modexistnn.o build/mpy_obj/exist_nn.o build/mpy_obj/exist_nn_graph.o build/mpy_obj/existnn_port_v2.o build/mpy_obj/mpy_v2_main.o \
		-lc_nano -lm -lgcc -o build/existnn_mpy.elf
	$(OBJCOPY) -O binary build/existnn_mpy.elf build/existnn_mpy.exp
	$(SIZE) build/existnn_mpy.elf

clean:
	rm -rf build
