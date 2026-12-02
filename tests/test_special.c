/* verify special-token encode matches oracle:
 * oracle: <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n ->
 *         151644 872 198 13048 151645 198 151644 77091 198 */
#include "../src/rv_tokenizer.h"
#include "../src/rv_gguf.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : getenv("RIVULET_MODEL");
    if (!path || !*path) {
        printf("TEST_SPECIAL: SKIP (no model; set RIVULET_MODEL or pass a path)\n");
        return 0;
    }
    rv_gguf g;
    if (rv_gguf_open(&g, path) != 0) { printf("FAIL open\n"); return 1; }
    rv_tokenizer *t;
    if (rv_tokenizer_init(&t, &g) != 0) { printf("FAIL init\n"); return 1; }
    if (rv_tokenizer_find_token(t, "<|im_start|>") < 0) {
        printf("TEST_SPECIAL: SKIP (model has no ChatML tokens)\n");
        rv_tokenizer_free(t);
        rv_gguf_close(&g);
        return 0;
    }

    const char *chat = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    int32_t im_start = rv_tokenizer_find_token(t, "<|im_start|>");
    int32_t im_end = rv_tokenizer_find_token(t, "<|im_end|>");
    int32_t *ids; uint64_t n;
    rv_tokenizer_encode_ex(t, chat, true, &ids, &n);

    printf("got   (%llu):", (unsigned long long)n);
    for (uint64_t i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\n");

    int fail = 0;
    if (im_start == 151644) {
        /* exact ids from the Qwen2.5 oracle run (kept as a regression) */
        int32_t expect[] = {151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198};
        printf("expect (9) :");
        for (int i = 0; i < 9; i++) printf(" %d", expect[i]);
        printf("\n");
        if (n != 9) fail = 1;
        else for (int i = 0; i < 9; i++) if (ids[i] != expect[i]) fail = 1;
    } else {
        /* Any other ChatML model (Qwen3.5 has a different id space): check
         * the structural invariants instead - the special tokens are single
         * atomic tokens at the expected positions and the text round-trips. */
        if (n != 9) fail = 1;
        else if (ids[0] != im_start || ids[4] != im_end || ids[6] != im_start) fail = 1;
        char *back = rv_tokenizer_decode(t, ids, n);
        if (!back || strcmp(back, chat) != 0) {
            printf("roundtrip mismatch: '%s'\n", back ? back : "(null)");
            fail = 1;
        }
        free(back);
    }
    printf(fail ? "TEST_SPECIAL: FAIL\n" : "TEST_SPECIAL: OK\n");
    free(ids);
    rv_tokenizer_free(t);
    rv_gguf_close(&g);
    return fail;
}
