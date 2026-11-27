/* test rv_vk matvec against CPU reference on random data */
#include "../src/rv_vk.h"
#include "../src/rv_quants.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

int main(void) {
    rv_vk *vk = rv_vk_create(1);
    if (!vk) {
        printf("TEST_VK: SKIP (no device)\n");
        return 0;
    }
    printf("device: %s\n", rv_vk_device_name(vk));

    srand(42);
    int fails = 0;
    /* a few shapes incl. real model shapes (896x896, 4864x896) and n>1 */
    uint64_t shapes[][2] = {{896, 896}, {4864, 896}, {151936, 896}, {64, 64}, {1000, 333}};
    for (unsigned s = 0; s < 5; s++) {
        uint64_t rows = shapes[s][0], cols = shapes[s][1];
        float *W = malloc(rows * cols * sizeof(float));
        float *x = malloc(cols * sizeof(float));
        float *ref = malloc(rows * sizeof(float));
        float *out = malloc(rows * sizeof(float));
        for (uint64_t i = 0; i < rows * cols; i++) W[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t i = 0; i < cols; i++) x[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < rows; r++) {
            float acc = 0;
            for (uint64_t c = 0; c < cols; c++) acc += W[r * cols + c] * x[c];
            ref[r] = acc;
        }
        if (rv_vk_matvec(vk, W, rows, cols, x, out) != 0) {
            printf("shape %llux%llu: call failed\n", (unsigned long long)rows,
                   (unsigned long long)cols);
            fails++;
            free(W); free(x); free(ref); free(out);
            continue;
        }
        /* tolerance: fp32 dot over <=4864 terms, values in [-1,1] */
        double maxerr = 0;
        for (uint64_t r = 0; r < rows; r++) {
            double err = fabs((double)out[r] - (double)ref[r]);
            if (err > maxerr) maxerr = err;
        }
        int ok = maxerr < 1e-2;
        printf("shape %llux%llu: maxerr %.6g %s\n", (unsigned long long)rows,
               (unsigned long long)cols, maxerr, ok ? "OK" : "FAIL");
        if (!ok) fails++;
        free(W); free(x); free(ref); free(out);
    }

    /* matvec_many: n=3 vectors */
    {
        uint64_t rows = 896, cols = 896, n = 3;
        float *W = malloc(rows * cols * sizeof(float));
        float *xs = malloc(n * cols * sizeof(float));
        float *ref = malloc(n * rows * sizeof(float));
        float *out = malloc(n * rows * sizeof(float));
        for (uint64_t i = 0; i < rows * cols; i++) W[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t i = 0; i < n * cols; i++) xs[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t k = 0; k < n; k++)
            for (uint64_t r = 0; r < rows; r++) {
                float acc = 0;
                for (uint64_t c = 0; c < cols; c++) acc += W[r * cols + c] * xs[k * cols + c];
                ref[k * rows + r] = acc;
            }
        if (rv_vk_matvec_many(vk, W, rows, cols, xs, out, n) != 0) {
            printf("matvec_many: call failed\n");
            fails++;
        } else {
            double maxerr = 0;
            for (uint64_t i = 0; i < n * rows; i++) {
                double err = fabs((double)out[i] - (double)ref[i]);
                if (err > maxerr) maxerr = err;
            }
            int ok = maxerr < 1e-2;
            printf("matvec_many 3x%llux%llu: maxerr %.6g %s\n",
                   (unsigned long long)rows, (unsigned long long)cols, maxerr,
                   ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
        free(W); free(xs); free(ref); free(out);
    }

    rv_vk_destroy(vk);
    printf(fails ? "TEST_VK: FAIL\n" : "TEST_VK: OK\n");
    return fails ? 1 : 0;
}
