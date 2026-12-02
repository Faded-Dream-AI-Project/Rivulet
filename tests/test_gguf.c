/* gguf parser smoke test against a real model file.
 *
 * Usage: ./build/test_gguf [model.gguf]
 *        RIVULET_MODEL=/path/model.gguf make test
 * With no model available the test prints SKIP and succeeds, so `make test`
 * works in a fresh checkout without multi-GB downloads.
 */
#include "../src/rv_gguf.h"
#include <stdio.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: " __VA_ARGS__); printf("\n"); failures++; } } while (0)

static const char *find_model(int argc, char **argv) {
    if (argc > 1)
        return argv[1];
    const char *env = getenv("RIVULET_MODEL");
    if (env && *env)
        return env;
    static const char *candidates[] = {
        "models/qwen2.5-0.5b-instruct-q8_0.gguf",
        "models/model.gguf",
        NULL,
    };
    for (int i = 0; candidates[i]; i++) {
        FILE *f = fopen(candidates[i], "rb");
        if (f) { fclose(f); return candidates[i]; }
    }
    return NULL;
}

int main(int argc, char **argv) {
    const char *path = find_model(argc, argv);
    if (!path) {
        printf("TEST_GGUF: SKIP (no model; set RIVULET_MODEL or pass a path)\n");
        return 0;
    }
    rv_gguf g;
    if (rv_gguf_open(&g, path) != 0) {
        printf("FAIL: open %s\n", path);
        return 1;
    }
    const char *arch = rv_gguf_get_str(&g, "general.architecture", "?");
    printf("model: %s (arch=%s, %llu tensors, %llu KV)\n", path, arch,
           (unsigned long long)g.n_tensors, (unsigned long long)g.n_kv);
    CHECK(g.version >= 2 && g.version <= 3, "version %u", g.version);
    CHECK(g.n_tensors > 10, "n_tensors = %llu", (unsigned long long)g.n_tensors);
    CHECK(strcmp(arch, "?") != 0, "architecture metadata present");
    /* every supported architecture names its block count "<arch>.block_count" */
    char bkey[96];
    snprintf(bkey, sizeof bkey, "%s.block_count", arch);
    uint32_t n_blocks = rv_gguf_get_u32(&g, bkey,
                          rv_gguf_get_u32(&g, "qwen2.block_count",
                          rv_gguf_get_u32(&g, "llama.block_count", 0)));
    CHECK(n_blocks > 0, "block_count > 0");

    const rv_tensor_info *te = rv_gguf_tensor(&g, "token_embd.weight");
    CHECK(te != NULL, "token_embd.weight present");
    /* qwen35's block 0 is a linear-attention layer, so its fused
     * projection replaces the usual separate Q projection. */
    const int is_hybrid = strcmp(arch, "qwen35") == 0;
    const char *attn_name = is_hybrid ? "blk.0.attn_qkv.weight"
                                      : "blk.0.attn_q.weight";
    const rv_tensor_info *t = rv_gguf_tensor(&g, attn_name);
    CHECK(t != NULL, "%s present", attn_name);
    if (t) {
        CHECK(t->n_dims == 2, "attn_q n_dims %u", t->n_dims);
        CHECK(t->nbytes > 0, "attn_q nbytes");
        /* the phase-1 oracle file was qwen2 q8_0: verify the block layout
         * when that exact type is present, otherwise just the metadata. */
        if (t->type == RV_TENSOR_Q8_0) {
            CHECK(t->dim[0] == 896 && t->dim[1] == 896, "dims %llu x %llu",
                  (unsigned long long)t->dim[0], (unsigned long long)t->dim[1]);
            CHECK(t->nbytes == (896ull * 896 / 32) * 34, "nbytes %llu",
                  (unsigned long long)t->nbytes);
        }
    }
    const char **toks; uint64_t n;
    CHECK(rv_gguf_get_str_array(&g, "tokenizer.ggml.tokens", &toks, &n) && n > 1000,
          "tokens n=%llu", (unsigned long long)n);
    CHECK(rv_gguf_tensor(&g, "output_norm.weight") != NULL, "output_norm.weight");
    printf(failures ? "TEST_GGUF: %d FAILURES\n" : "TEST_GGUF: OK\n", failures);
    rv_gguf_close(&g);
    return failures ? 1 : 0;
}
