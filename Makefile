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
       src/rv_stream.c src/rv_tokenizer.c src/rv_chat.c src/rv_model.c src/rv_mm.c

# ---- optional Vulkan backend -------------------------------------------
# Build-time optional, first match wins:
#   1. VK_ROOT=<dir> make ...     (tree with include/ and lib*/)
#   2. system Vulkan (pkg-config vulkan)
#   3. a user-local ~/vk-root tree (extracted loader + headers)
# Without any of these the build is CPU-only and --vk just warns at
# runtime. rv_vk.c is replaced by rv_vk_stub.c so the rest of the code
# compiles unchanged (no #ifdef litter in the sources).
VK_DIRS := $(VK_ROOT) $(HOME)/vk-root
VK_DIR  := $(firstword $(foreach d,$(VK_DIRS),$(if $(wildcard $(d)/include/vulkan/vulkan.h),$(d),)))
ifneq ($(VK_DIR),)
  VK_LIBDIR := $(firstword $(foreach d,$(VK_DIR)/lib/x86_64-linux-gnu $(VK_DIR)/lib,$(if $(wildcard $(d)/libvulkan.so*),$(d),)))
  VK_CFLAGS := -DRV_HAVE_VK -I$(VK_DIR)/include
  VK_LIBS   := -L$(VK_LIBDIR) -lvulkan
  VK_SRC    := src/rv_vk.c
  $(info rivulet: Vulkan backend enabled ($(VK_DIR)))
else ifneq ($(shell pkg-config --exists vulkan 2>/dev/null && echo yes),)
  VK_CFLAGS := -DRV_HAVE_VK $(shell pkg-config --cflags vulkan)
  VK_LIBS   := $(shell pkg-config --libs vulkan)
  VK_SRC    := src/rv_vk.c
  $(info rivulet: Vulkan backend enabled (system pkg-config))
else
  VK_CFLAGS :=
  VK_LIBS   :=
  VK_SRC    := src/rv_vk_stub.c
  $(info rivulet: no Vulkan headers found - building CPU-only (that is fine))
endif

SPV_HEADERS := src/rv_vk_spv.h
# every shader is a prerequisite: editing any .comp must regenerate the
# embedded bundle (a stale bundle caused the q3_k/q6_k false alarms)
SPV_SRC := $(wildcard shaders/*.comp)

BIN := build/rivulet

all: $(BIN)

# rebuild the embedded SPIR-V bundle when any shader changes.
# requires glslc (vulkan shaderc); if missing, the checked-in header is used.
src/rv_vk_spv.h: $(SPV_SRC) scripts/spv_bundle.py
	python3 scripts/spv_bundle.py $@ $(SPV_SRC)

build:
	mkdir -p build

build/rivulet: $(SRC) $(VK_SRC) src/rivulet.c src/rv_vk_spv.h | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ $(SRC) $(VK_SRC) src/rivulet.c $(LDFLAGS) $(VK_LIBS)

build/test_vk: tests/test_vk.c $(SRC) $(VK_SRC) src/rv_vk_spv.h | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ tests/test_vk.c $(SRC) $(VK_SRC) $(LDFLAGS) $(VK_LIBS)

build/test_quants: tests/test_quants.c $(SRC) $(VK_SRC) | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ tests/test_quants.c $(SRC) $(VK_SRC) $(LDFLAGS) $(VK_LIBS)

build/test_gguf: tests/test_gguf.c $(SRC) $(VK_SRC) | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ tests/test_gguf.c $(SRC) $(VK_SRC) $(LDFLAGS) $(VK_LIBS)

build/test_tokenizer: tests/test_tokenizer.c $(SRC) $(VK_SRC) | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ tests/test_tokenizer.c $(SRC) $(VK_SRC) $(LDFLAGS) $(VK_LIBS)

build/test_special: tests/test_special.c $(SRC) $(VK_SRC) | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ tests/test_special.c $(SRC) $(VK_SRC) $(LDFLAGS) $(VK_LIBS)

build/test_chat: tests/test_chat.c $(SRC) $(VK_SRC) | build
	$(CC) $(CFLAGS) $(VK_CFLAGS) -o $@ tests/test_chat.c $(SRC) $(VK_SRC) $(LDFLAGS) $(VK_LIBS)

# Device tests need a Vulkan device; run manually: ./build/test_vk
test: build/test_quants build/test_gguf build/test_tokenizer build/test_special build/test_chat
	./build/test_quants
	./build/test_gguf
	./build/test_tokenizer
	./build/test_special
	./build/test_chat

clean:
	rm -rf build

.PHONY: all test clean
