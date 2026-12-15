CC          ?= gcc
ARM_CC      ?= arm-linux-gnueabi-gcc
BARE_CC     ?= arm-none-eabi-gcc
OBJCOPY     ?= arm-none-eabi-objcopy
SIZE        ?= arm-none-eabi-size
QEMU        ?= qemu-arm
EXISTOS_LD  ?= ../sdk/existos_exp.ld

CFLAGS_COMMON = -O3 -Wall -Wextra -Iinclude
ARM9_FLAGS    = -mcpu=arm926ej-s -marm -mfloat-abi=soft
BARE_FLAGS    = $(ARM9_FLAGS) -O3 -Wall -Wextra -Iinclude -ffreestanding -fno-builtin -T $(EXISTOS_LD) -nostartfiles -nostdlib

.PHONY: all test-pc test-arm9 test-chess exp-lenet exp-emnist exp-chess clean

all: test-pc

build:
	mkdir -p build

test-pc: build
	$(CC) $(CFLAGS_COMMON) src/exist_nn.c examples/mvp_test/test_exist_nn.c -lm -o build/test_x86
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

clean:
	rm -rf build
