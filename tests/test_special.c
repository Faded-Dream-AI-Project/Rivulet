/* verify special-token encode matches oracle:
 * oracle: <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n ->
 *         151644 872 198 13048 151645 198 151644 77091 198 */
#include "../src/rv_tokenizer.h"
#include "../src/rv_gguf.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/z/my-project/models/qwen2.5-0.5b-instruct-q8_0.gguf";
    rv_gguf g;
    if (rv_gguf_open(&g, path) != 0) { printf("FAIL open\n"); return 1; }
    rv_tokenizer *t;
    if (rv_tokenizer_init(&t, &g) != 0) { printf("FAIL init\n"); return 1; }

    const char *chat = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    int32_t expect[] = {151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198};
    int32_t *ids; uint64_t n;
    rv_tokenizer_encode_ex(t, chat, true, &ids, &n);

    printf("got   (%llu):", (unsigned long long)n);
    for (uint64_t i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\nexpect (9) :");
    for (int i = 0; i < 9; i++) printf(" %d", expect[i]);
    printf("\n");

    int fail = 0;
    if (n != 9) fail = 1;
    else for (int i = 0; i < 9; i++) if (ids[i] != expect[i]) fail = 1;
    printf(fail ? "TEST_SPECIAL: FAIL\n" : "TEST_SPECIAL: OK\n");
    free(ids);
    rv_tokenizer_free(t);
    rv_gguf_close(&g);
    return fail;
}
