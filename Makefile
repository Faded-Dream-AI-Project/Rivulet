# rivulet - C17, no external deps
CC      ?= gcc
CSTD    := -std=c17
WARN    := -Wall -Wextra -Wno-unused-parameter
OPT     ?= -O2
SIMD    := -mavx2 -mfma -mf16c
CFLAGS  := $(CSTD) $(WARN) $(OPT) $(SIMD) -D_GNU_SOURCE -Isrc
LDFLAGS := -lm -lpthread
AR      := ar

SRC := src/rv_log.c src/rv_gguf.c src/rv_quants.c src/rv_pool.c \
       src/rv_stream.c src/rv_tokenizer.c src/rv_model.c src/rv_mm.c

# optional Vulkan backend; builds against a user-local ~/vk-root tree if
# the system has no vulkan package. Runtime is optional: rv_vk_create
# returns NULL and the engine falls back to CPU.
VK_CFLAGS := $(shell pkg-config --cflags vulkan 2>/dev/null || echo -I$(HOME)/vk-root/usr/include)
VK_LIBS   := $(shell pkg-config --libs vulkan 2>/dev/null || echo -L$(HOME)/vk-root/usr/lib/x86_64-linux-gnu -lvulkan)
VK_DEFS   := -DRV_HAVE_VK
VK_SRC    := src/rv_vk.c
BIN := build/rivulet

all: $(BIN)

build:
	mkdir -p build

build/rivulet: $(SRC) $(VK_SRC) src/rivulet.c src/rv_vk_spv.h | build
	$(CC) $(CFLAGS) $(VK_DEFS) $(VK_CFLAGS) -o $@ $(SRC) $(VK_SRC) src/rivulet.c $(LDFLAGS) $(VK_LIBS)

build/test_vk: tests/test_vk.c $(SRC) $(VK_SRC) src/rv_vk_spv.h | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ tests/test_vk.c $(SRC) $(VK_SRC) $(LDFLAGS) $(VK_LIBS)

build/test_quants: tests/test_quants.c $(SRC) | build
	$(CC) $(CFLAGS) -o $@ tests/test_quants.c $(SRC) $(LDFLAGS)

build/test_gguf: tests/test_gguf.c $(SRC) | build
	$(CC) $(CFLAGS) -o $@ tests/test_gguf.c $(SRC) $(LDFLAGS)

build/test_tokenizer: tests/test_tokenizer.c $(SRC) | build
	$(CC) $(CFLAGS) -o $@ tests/test_tokenizer.c $(SRC) $(LDFLAGS)

build/test_special: tests/test_special.c $(SRC) | build
	$(CC) $(CFLAGS) -o $@ tests/test_special.c $(SRC) $(LDFLAGS)

test: build/test_quants build/test_gguf build/test_tokenizer build/test_special
	./build/test_quants
	./build/test_gguf
	./build/test_tokenizer
	./build/test_special

clean:
	rm -rf build

.PHONY: all test clean
