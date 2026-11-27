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
       src/rv_stream.c src/rv_tokenizer.c src/rv_model.c
BIN := build/rivulet

all: $(BIN)

build:
	mkdir -p build

build/rivulet: $(SRC) src/rivulet.c | build
	$(CC) $(CFLAGS) -o $@ $(SRC) src/rivulet.c $(LDFLAGS)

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
