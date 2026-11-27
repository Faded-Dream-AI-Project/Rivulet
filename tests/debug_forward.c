/* debug: forward one token, inspect hidden state + logits */
#include "../src/rv_model.h"
#include "../src/rv_quants.h"
#include <stdio.h>
#include <math.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/z/my-project/models/qwen2.5-0.5b-instruct-q8_0.gguf";
    rv_model_cfg cfg = {.path = path, .nthreads = 2, .resident_layers = 4, .max_ctx = 512, .verbose = 0};
    rv_model *m = NULL;
    if (rv_model_load(&m, &cfg) != 0) { printf("load failed\n"); return 1; }
    const rv_tokenizer *tok = rv_model_tokenizer(m);
    const rv_hparams *hp = rv_model_hparams(m);

    /* tokens for "The capital of France is" */
    int32_t ids[] = {785, 6722, 315, 9625, 374};
    uint64_t n = sizeof ids / sizeof ids[0];

    const float *logits = NULL;
    for (uint64_t i = 0; i < n; i++) {
        logits = rv_model_forward(m, ids[i], i);
        if (!logits) { printf("forward %llu failed\n", (unsigned long long)i); return 1; }
        /* stats */
        float mx = logits[0], mn = logits[0]; int32_t argmx = 0;
        bool any_nan = false;
        for (uint32_t j = 0; j < hp->vocab; j++) {
            if (isnan(logits[j])) { any_nan = true; continue; }
            if (logits[j] > mx) { mx = logits[j]; argmx = (int32_t)j; }
            if (logits[j] < mn) mn = logits[j];
        }
        char *tokstr = rv_tokenizer_decode(tok, &argmx, 1);
        printf("pos %llu: argmax=%d '%s'  max=%.4f min=%.4f nan=%d\n",
               (unsigned long long)i, argmx, tokstr, mx, mn, (int)any_nan);
        free(tokstr);
    }
    /* top-5 after last token */
    float *lbuf = malloc(hp->vocab * sizeof(float));
    memcpy(lbuf, logits, hp->vocab * sizeof(float));
    printf("top5 after last: ");
    for (int k = 0; k < 5; k++) {
        int32_t best = -1;
        float bv = -1e30f;
        for (uint32_t j = 0; j < hp->vocab; j++) {
            if (lbuf[j] > bv) {
                bv = lbuf[j];
                best = (int32_t)j;
            }
        }
        char *tokstr = rv_tokenizer_decode(tok, &best, 1);
        printf("[%d '%s' %.3f] ", best, tokstr, bv);
        free(tokstr);
        lbuf[best] = -1e30f; /* mask */
    }
    printf("\n");
    free(lbuf);
    return 0;
}
