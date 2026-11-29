# arm/: AArch64 NEON + dotprod port of the engine (T79 spike). Does not touch the x86 kernel build.
#   make                  host build (macOS arm64 or Linux aarch64): test_matmul, rzfwd
#   make android          cross build with the NDK: NDK=/path/to/android-ndk (clang -target aarch64-linux-android24)
#   make x86-ref          on an x86-64 Linux box with nasm: x86 engine objects + test_matmul_x86 + x86_logits
#   make NODOT=1          for cores without dotprod (Jetson Xavier Carmel, A53/A72): sdot emulated, same numbers
CC      ?= clang
ifeq ($(NODOT),1)
ARCH    := -march=armv8.2-a -DRZ_NODOT
B       ?= build-nodot
else
ARCH    := -march=armv8.2-a+dotprod
endif
CFLAGS  := -O2 -ffp-contract=off -Wall -Wno-unused-result $(ARCH)
ASM     := matmul.S math.S
OBJ     := $(ASM:.S=.o) ref.o pool.o xmath.o
B       ?= build

all: $(B)/test_matmul $(B)/rzfwd

$(B)/%.o: %.S asm.h
	@mkdir -p $(B)
	$(CC) $(ARCH) -c -o $@ $<
$(B)/%.o: %.c rz.h
	@mkdir -p $(B)
	$(CC) $(CFLAGS) -c -o $@ $<
$(B)/test_matmul: $(addprefix $(B)/,$(OBJ)) test_matmul.c
	$(CC) $(CFLAGS) -o $@ $^ -lpthread -lm
$(B)/rzfwd: $(addprefix $(B)/,$(OBJ)) rzfwd.c
	$(CC) $(CFLAGS) -o $@ $^ -lpthread -lm

NDK_CC = $(firstword $(wildcard $(NDK)/toolchains/llvm/prebuilt/*/bin/clang))
android:
	$(MAKE) B=build-android CC="$(NDK_CC) -target aarch64-linux-android24" all

ENG := math matmul tokenizer transformer prefill cpu smp
x86-ref:
	@mkdir -p build-x86
	for f in $(ENG); do nasm -f elf64 -DBARE_METAL -DFAST_Q8=1 -DQWEN35=1 -DKV_F16 -I../engine/ \
	  -o build-x86/$$f.o ../engine/$$f.asm || exit 1; done
	cc -O2 -ffp-contract=off -no-pie -o build-x86/test_matmul_x86 test_matmul.c ref.c build-x86/matmul.o -lm
	cc -O2 -no-pie -o build-x86/x86_logits ref/x86_logits.c $(addprefix build-x86/,$(addsuffix .o,$(ENG)))

clean:
	rm -rf build build-android build-x86
.PHONY: all android x86-ref clean
