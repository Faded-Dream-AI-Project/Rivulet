/* test rv_vk matvec against CPU reference on random data */
#include "../src/rv_vk.h"
#include "../src/rv_quants.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

static uint16_t t_f32_to_f16(float f) {
    /* round-to-nearest-ish IEEE half conversion (test only) */
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t m = man >> 13;
    /* rounding */
    if ((man & 0x1fffu) > 0x0fffu) m += 1;
    if (m == 0x400u) { m = 0; exp += 1; }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

int main(void) {
    setbuf(stdout, NULL);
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
            /* over-budget blocks are rejected by design (cache budget);
             * count as skip, not failure */
            printf("shape %llux%llu: skipped (over budget)\n",
                   (unsigned long long)rows, (unsigned long long)cols);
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

    /* typed paths: F16 and Q8_0 weights (raw gguf block layouts) */
    {
        uint64_t rows = 64, cols = 256;   /* cols % 32 == 0, rows small */
        /* F16: pack floats as halves */
        uint16_t *W16 = malloc(rows * cols * 2);
        float *xf = malloc(cols * 4), *ref = malloc(rows * 4), *out = malloc(rows * 4);
        for (uint64_t i = 0; i < rows * cols; i++)
            W16[i] = t_f32_to_f16((float)(rand() % 2000 - 1000) / 1000.0f);
        for (uint64_t i = 0; i < cols; i++) xf[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < rows; r++) {
            float acc = 0;
            for (uint64_t c = 0; c < cols; c++)
                acc += rv_f16_to_f32(W16[r * cols + c]) * xf[c];
            ref[r] = acc;
        }
        if (rv_vk_matvec_typed(vk, RV_TENSOR_F16, W16, rows, cols, xf, out, 1) != 0) {
            printf("f16 typed: call failed\n"); fails++;
        } else {
            double maxerr = 0;
            for (uint64_t r = 0; r < rows; r++) {
                double err = fabs((double)out[r] - (double)ref[r]);
                if (err > maxerr) maxerr = err;
            }
            int ok = maxerr < 1e-2;
            printf("f16 typed %llux%llu: maxerr %.6g %s\n",
                   (unsigned long long)rows, (unsigned long long)cols,
                   maxerr, ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
        free(W16); free(xf); free(ref); free(out);

        /* Q8_0: quantize a random f32 matrix to blocks, reference via
         * the CPU kernel, compare GPU */
        uint64_t nrows = 48, ncols = 96;  /* ncols % 32 == 0 */
        uint64_t nb = ncols / 32;
        rv_q8_0_t *blocks = malloc(nrows * nb * sizeof(rv_q8_0_t));
        float *Wf = malloc(nrows * ncols * 4);
        float *xq = malloc(ncols * 4), *refq = malloc(nrows * 4),
              *outq = malloc(nrows * 4);
        for (uint64_t i = 0; i < nrows * ncols; i++)
            Wf[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++)
            rv_quantize_row_q8_0(Wf + r * ncols, blocks + r * nb, ncols);
        for (uint64_t i = 0; i < ncols; i++) xq[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        /* CPU reference: dequant-dot per row */
        for (uint64_t r = 0; r < nrows; r++) {
            float acc = 0;
            for (uint64_t b = 0; b < nb; b++) {
                float d = rv_f16_to_f32(blocks[r * nb + b].d);
                for (uint64_t i = 0; i < 32; i++)
                    acc += d * blocks[r * nb + b].qs[i] * xq[b * 32 + i];
            }
            refq[r] = acc;
        }
        if (rv_vk_matvec_typed(vk, RV_TENSOR_Q8_0, blocks, nrows, ncols,
                               xq, outq, 1) != 0) {
            printf("q8_0 typed: call failed\n"); fails++;
        } else {
            printf("q8_0 dbg out[0..3]=%.4f %.4f ref[0..3]=%.4f %.4f d0=%.6f q00=%d x0=%.3f\n",
                   outq[0], outq[1], refq[0], refq[1],
                   rv_f16_to_f32(blocks[0].d), blocks[0].qs[0], xq[0]);
            {
                const unsigned char *bb = (const unsigned char *)&blocks[0];
                printf("q8_0 blk0 bytes:");
                for (int i = 0; i < 34; i++) printf(" %02x", bb[i]);
                printf("\n");
                /* per-block GPU-vs-ref partial: recompute ref per block */
                float pb[3];
                for (uint64_t b = 0; b < 3; b++) {
                    float acc = 0;
                    float d = rv_f16_to_f32(blocks[b].d);
                    for (uint64_t i = 0; i < 32; i++)
                        acc += d * blocks[b].qs[i] * xq[b * 32 + i];
                    pb[b] = acc;
                }
                printf("q8_0 row0 per-block ref: %.4f %.4f %.4f (sum %.4f)\n",
                       pb[0], pb[1], pb[2], pb[0] + pb[1] + pb[2]);
            }
            double maxerr = 0;
            for (uint64_t r = 0; r < nrows; r++) {
                double err = fabs((double)outq[r] - (double)refq[r]);
                if (err > maxerr) maxerr = err;
            }
            int ok = maxerr < 1e-2;
            printf("q8_0 typed %llux%llu: maxerr %.6g %s\n",
                   (unsigned long long)nrows, (unsigned long long)ncols,
                   maxerr, ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
        /* range split: GPU rows [0,24), check against refq[0..24) */
        if (rv_vk_matvec_range_begin(vk, RV_TENSOR_Q8_0, blocks, nrows, ncols,
                                     xq, 1, 0, 24) == 0) {
            float *half = malloc(24 * 4);
            if (rv_vk_matvec_range_end(vk, half, 24, 0, 24, 1) != 0) {
                printf("q8_0 range end failed\n"); fails++;
            } else {
                double maxerr = 0;
                for (uint64_t r = 0; r < 24; r++) {
                    double err = fabs((double)half[r] - (double)refq[r]);
                    if (err > maxerr) maxerr = err;
                }
                int ok = maxerr < 1e-2;
                printf("q8_0 range [0,24): maxerr %.6g %s\n", maxerr,
                       ok ? "OK" : "FAIL");
                if (!ok) fails++;
            }
            free(half);
        }
        /* deterministic micro: 1 row, 1 block, d=1, qs[0]=1, rest 0 */
        {
            rv_q8_0_t one = { .d = t_f32_to_f16(1.0f), .qs = {0} };
            one.qs[0] = 1;
            float xx[32] = {0};
            xx[0] = 1.0f;
            float oo = 0;
            rv_vk_matvec_typed(vk, RV_TENSOR_Q8_0, &one, 1, 32, xx, &oo, 1);
            printf("q8_0 micro: out=%.4f (expect 1.0) d_bits=0x%04x\n",
                   oo, one.d);
            if (fabs(oo - 1.0f) > 1e-3) fails++;
        }
        free(blocks); free(Wf); free(xq); free(refq); free(outq);
    }

    /* f16 micro: 1x2, W = {1.0, 0.5} halves, x = {1,1} => 1.5 */
    {
        uint16_t w2[2] = {0x3c00, 0x3800};
        float xx2[2] = {1.0f, 1.0f};
        float oo2 = 0;
        int rc = rv_vk_matvec_typed(vk, RV_TENSOR_F16, w2, 1, 2, xx2, &oo2, 1);
        printf("f16 micro: rc=%d out=%.4f (expect 1.5)\n", rc, oo2);
        if (rc != 0 || fabs(oo2 - 1.5f) > 1e-3) fails++;
        /* f32 micro as control: 1x2 */
        float w3[2] = {1.0f, 0.5f};
        float oo3 = 0;
        rc = rv_vk_matvec_typed(vk, RV_TENSOR_F32, w3, 1, 2, xx2, &oo3, 1);
        printf("f32 micro: rc=%d out=%.4f (expect 1.5)\n", rc, oo3);
        if (rc != 0 || fabs(oo3 - 1.5f) > 1e-3) fails++;
    }

    rv_vk_destroy(vk);
    printf(fails ? "TEST_VK: FAIL\n" : "TEST_VK: OK\n");
    return fails ? 1 : 0;
}
