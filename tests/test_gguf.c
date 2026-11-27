/* gguf parser smoke test against the real model file */
#include "../src/rv_gguf.h"
#include <stdio.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: " __VA_ARGS__); printf("\n"); failures++; } } while (0)

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/z/my-project/models/qwen2.5-0.5b-instruct-q8_0.gguf";
    rv_gguf g;
    CHECK(rv_gguf_open(&g, path) == 0, "open failed");
    if (failures) return 1;
    CHECK(g.version >= 2, "version");
    CHECK(g.n_tensors == 291, "n_tensors = %llu", (unsigned long long)g.n_tensors);
    CHECK(strcmp(rv_gguf_get_str(&g, "general.architecture", "?"), "qwen2") == 0, "arch");
    CHECK(rv_gguf_get_u32(&g, "qwen2.block_count", 0) == 24, "block_count");
    CHECK(rv_gguf_get_u32(&g, "qwen2.attention.head_count", 0) == 14, "heads");
    CHECK(rv_gguf_get_u32(&g, "qwen2.attention.head_count_kv", 0) == 2, "kv heads");
    const rv_tensor_info *t = rv_gguf_tensor(&g, "blk.0.attn_q.weight");
    CHECK(t != NULL, "blk.0.attn_q.weight present");
    if (t) {
        CHECK(t->type == RV_TENSOR_Q8_0, "type %u", t->type);
        CHECK(t->n_dims == 2 && t->dim[0] == 896 && t->dim[1] == 896, "dims %llu x %llu",
              (unsigned long long)t->dim[0], (unsigned long long)t->dim[1]);
        CHECK(t->nbytes == (896ull * 896 / 32) * 34, "nbytes %llu", (unsigned long long)t->nbytes);
    }
    const char **toks; uint64_t n;
    CHECK(rv_gguf_get_str_array(&g, "tokenizer.ggml.tokens", &toks, &n) && n == 151936, "tokens n=%llu", (unsigned long long)n);
    CHECK(rv_gguf_tensor(&g, "output.weight") != NULL, "output.weight");
    printf(failures ? "TEST_GGUF: %d FAILURES\n" : "TEST_GGUF: OK\n", failures);
    rv_gguf_close(&g);
    return failures ? 1 : 0;
}
