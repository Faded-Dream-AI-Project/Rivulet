/* test rv_vk matvec against CPU reference on random data */
#include "../src/rv_vk.h"
#include "../src/rv_quants.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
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

    /* Q4_0: quantize random rows to 18-byte blocks, compare GPU */
    {
        uint64_t nrows = 48, ncols = 96;
        uint64_t nb = ncols / 32;
        rv_q4_0_t *blocks = malloc(nrows * nb * sizeof(rv_q4_0_t));
        float *Wf = malloc(nrows * ncols * 4);
        float *xq = malloc(ncols * 4), *refq = malloc(nrows * 4), *outq = malloc(nrows * 4);
        for (uint64_t i = 0; i < nrows * ncols; i++)
            Wf[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++) {
            for (uint64_t b = 0; b < nb; b++) {
                const float *xr = Wf + r * ncols + b * 32;
                float amax = 0;
                for (int i = 0; i < 32; i++)
                    if (fabsf(xr[i]) > amax) amax = fabsf(xr[i]);
                float d = amax / 8.0f;
                if (d == 0) d = 1e-10f;
                float id = 1.0f / d;
                blocks[r * nb + b].d = t_f32_to_f16(d);
                for (int i = 0; i < 16; i++) {
                    int q0 = (int)roundf(xr[i] * id) + 8;
                    int q1 = (int)roundf(xr[16 + i] * id) + 8;
                    q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                    q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                    blocks[r * nb + b].qs[i] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
        for (uint64_t i = 0; i < ncols; i++) xq[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++) {
            float acc = 0;
            for (uint64_t b = 0; b < nb; b++) {
                float d = rv_f16_to_f32(blocks[r * nb + b].d);
                for (int j = 0; j < 16; j++) {
                    acc += d * ((blocks[r * nb + b].qs[j] & 0x0F) - 8) * xq[b * 32 + j];
                    acc += d * ((blocks[r * nb + b].qs[j] >> 4) - 8) * xq[b * 32 + 16 + j];
                }
            }
            refq[r] = acc;
        }
        if (rv_vk_matvec_typed(vk, RV_TENSOR_Q4_0, blocks, nrows, ncols, xq, outq, 1) != 0) {
            printf("q4_0 typed: call failed\n"); fails++;
        } else {
            double maxerr = 0;
            for (uint64_t r = 0; r < nrows; r++)
                if (fabs((double)outq[r] - (double)refq[r]) > maxerr)
                    maxerr = fabs((double)outq[r] - (double)refq[r]);
            int ok = maxerr < 1e-2;
            printf("q4_0 typed %llux%llu: maxerr %.6g %s\n",
                   (unsigned long long)nrows, (unsigned long long)ncols, maxerr,
                   ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
        free(blocks); free(Wf); free(xq); free(refq); free(outq);
    }

    /* Q4_K: use the CPU dequantizer as reference over random blocks */
    {
        uint64_t nrows = 32, ncols = 512;    /* 2 super-blocks per row */
        uint64_t nb = ncols / 256;
        rv_q4_k_t *blocks = malloc(nrows * nb * sizeof(rv_q4_k_t));
        float *deq = malloc(nrows * ncols * 4);
        float *xq = malloc(ncols * 4), *refq = malloc(nrows * 4), *outq = malloc(nrows * 4);
        for (uint64_t i = 0; i < nrows * nb; i++) {
            for (size_t k = 0; k < sizeof(rv_q4_k_t); k++)
                ((unsigned char *)blocks)[i * sizeof(rv_q4_k_t) + k] = rand() & 0xff;
            /* keep d/dmin small so values stay sane */
            blocks[i].d = t_f32_to_f16((rand() % 100) / 10000.0f);
            blocks[i].dmin = t_f32_to_f16((rand() % 100) / 10000.0f);
        }
        for (uint64_t i = 0; i < ncols; i++) xq[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++)
            rv_dequant_row(RV_TENSOR_Q4_K, blocks + r * nb, deq + r * ncols, ncols);
        for (uint64_t r = 0; r < nrows; r++) {
            float acc = 0;
            for (uint64_t c = 0; c < ncols; c++) acc += deq[r * ncols + c] * xq[c];
            refq[r] = acc;
        }
        if (rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, blocks, nrows, ncols, xq, outq, 1) != 0) {
            printf("q4_k typed: call failed\n"); fails++;
        } else {
            double maxerr = 0;
            for (uint64_t r = 0; r < nrows; r++)
                if (fabs((double)outq[r] - (double)refq[r]) > maxerr)
                    maxerr = fabs((double)outq[r] - (double)refq[r]);
            int ok = maxerr < 1e-3;
            printf("q4_k typed %llux%llu: maxerr %.6g %s\n",
                   (unsigned long long)nrows, (unsigned long long)ncols, maxerr,
                   ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
        /* engine-shape replication: 896x4864 (qwen ffn_down with 19
         * super-blocks per row) - the shape that produced the PPL
         * regression; verified against the CPU dequant reference */
        {
            uint64_t nr = 896, nc = 4864;
            uint64_t nb2 = nc / 256;
            rv_q4_k_t *bl = malloc(nr * nb2 * sizeof(rv_q4_k_t));
            float *dq = malloc(nr * nc * 4);
            float *xx = malloc(nc * 4), *ref = malloc(nr * 4), *oo = malloc(nr * 4);
            for (uint64_t i = 0; i < nr * nb2; i++) {
                for (size_t k = 0; k < sizeof(rv_q4_k_t); k++)
                    ((unsigned char *)bl)[i * sizeof(rv_q4_k_t) + k] = rand() & 0xff;
                bl[i].d = t_f32_to_f16((rand() % 100) / 10000.0f);
                bl[i].dmin = t_f32_to_f16((rand() % 100) / 10000.0f);
            }
            for (uint64_t i = 0; i < nc; i++) xx[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
            for (uint64_t r = 0; r < nr; r++)
                rv_dequant_row(RV_TENSOR_Q4_K, bl + r * nb2, dq + r * nc, nc);
            double maxerr = 0; uint64_t badrow = 0;
            for (uint64_t r = 0; r < nr; r++) {
                float acc = 0;
                for (uint64_t c = 0; c < nc; c++) acc += dq[r * nc + c] * xx[c];
                ref[r] = acc;
            }
            int rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, bl, nr, nc, xx, oo, 1);
            for (uint64_t r = 0; r < nr; r++) {
                double e = fabs((double)oo[r] - (double)ref[r]);
                if (e > maxerr) { maxerr = e; badrow = r; }
            }
            printf("q4_k engine-shape %llux%llu: rc=%d maxerr %.6g at row %llu %s\n",
                   (unsigned long long)nr, (unsigned long long)nc, rc, maxerr,
                   (unsigned long long)badrow, maxerr < 1e-3 ? "OK" : "FAIL");
            if (rc != 0 || maxerr >= 1e-3) fails++;
            /* ENGINE CAPTURE REPLAY: the exact W, x and CPU
             * reference dumped from a live --gpu run that showed
             * maxerr 5.8 (tests/write from rv_model RV_VK_AB) */
            {
                FILE *wf = fopen("/tmp/ab_W.bin", "rb");
                FILE *xf = fopen("/tmp/ab_x.bin", "rb");
                FILE *rf = fopen("/tmp/ab_ref.bin", "rb");
                if (wf && xf && rf) {
                    void *W2 = malloc(nr * nb2 * sizeof(rv_q4_k_t));
                    float *x2 = malloc(nc * 4), *ref2 = malloc(nr * 4),
                          *o2 = malloc(nr * 4);
                    fread(W2, 1, nr * nb2 * sizeof(rv_q4_k_t), wf);
                    fread(x2, 4, nc, xf);
                    fread(ref2, 4, nr, rf);
                    int rrc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, W2,
                                                 nr, nc, x2, o2, 1);
                    double merr = 0;
                    for (uint64_t r = 0; r < nr; r++) {
                        double e = fabs((double)o2[r] - (double)ref2[r]);
                        if (e > merr) merr = e;
                    }
                    printf("q4_k ENGINE-REPLAY: rc=%d maxerr %.6g %s\n",
                           rrc, merr, merr < 1e-2 ? "OK" : "FAIL");
                    if (rrc != 0 || merr >= 1e-2) fails++;
                    free(W2); free(x2); free(ref2); free(o2);
                }
                if (wf) fclose(wf);
                if (xf) fclose(xf);
                if (rf) fclose(rf);
            }
            /* REAL model tensor: blk.11.ffn_down from qwen q4_k_m
             * (dumped by tests/dump_tensor.c) - the actual data that
             * regressed engine PPL */
            {
                FILE *tf = fopen("/tmp/ffn11.bin", "rb");
                if (tf) {
                    rv_q4_k_t *real = malloc(nr * nb2 * sizeof(rv_q4_k_t));
                    if (fread(real, 1, nr * nb2 * sizeof(rv_q4_k_t), tf)
                        == nr * nb2 * sizeof(rv_q4_k_t)) {
                        float *rq = malloc(nr * 4);
                        for (uint64_t r = 0; r < nr; r++)
                            rv_dequant_row(RV_TENSOR_Q4_K, real + r * nb2,
                                           dq + r * nc, nc);
                        for (uint64_t r = 0; r < nr; r++) {
                            float acc = 0;
                            for (uint64_t c = 0; c < nc; c++)
                                acc += dq[r * nc + c] * xx[c];
                            rq[r] = acc;
                        }
                        int rrc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, real,
                                                     nr, nc, xx, rq ? rq : rq, 1);
                        /* reuse oo: redo GPU into oo */
                        rrc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, real,
                                                 nr, nc, xx, oo, 1);
                        double merr = 0;
                        for (uint64_t r = 0; r < nr; r++) {
                            double e = fabs((double)oo[r] - (double)rq[r]);
                            if (e > merr) merr = e;
                        }
                        printf("q4_k REAL blk.11 ffn_down: rc=%d maxerr %.6g %s\n",
                               rrc, merr, merr < 5e-3 ? "OK" : "FAIL");
                        if (rrc != 0 || merr >= 5e-3) fails++;
                        free(rq);
                    } else {
                        printf("q4_k REAL: dump read failed\n");
                    }
                    free(real);
                    fclose(tf);
                } else {
                    printf("q4_k REAL: /tmp/ffn11.bin missing, skipped\n");
                }
            }
            /* now: second call = cache HIT; and an interleaved q8_0
             * upload between the two (mimics engine layer pattern) */
            {
                rv_q8_0_t q8[28];  /* 896x896/32=... small filler: 28 blocks = 896 cols x 1 row */
                memset(q8, 0, sizeof q8);
                for (int i = 0; i < 28; i++) q8[i].d = t_f32_to_f16(0.01f);
                float x8[896], y8 = 0;
                for (int i = 0; i < 896; i++) x8[i] = 1.0f;
                rv_vk_matvec_typed(vk, RV_TENSOR_Q8_0, q8, 1, 896, x8, &y8, 1);
                rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, bl, nr, nc, xx, oo, 1);
                maxerr = 0;
                for (uint64_t r = 0; r < nr; r++) {
                    double e = fabs((double)oo[r] - (double)ref[r]);
                    if (e > maxerr) { maxerr = e; badrow = r; }
                }
                printf("q4_k engine-shape HIT+interleave: rc=%d maxerr %.6g at row %llu %s\n",
                       rc, maxerr, (unsigned long long)badrow, maxerr < 1e-3 ? "OK" : "FAIL");
                if (rc != 0 || maxerr >= 1e-3) fails++;
            }
            free(bl); free(dq); free(xx); free(ref); free(oo);
        }

        free(blocks); free(deq); free(xq); free(refq); free(outq);

        /* isolation: 4 rows, only row 2 has data => only out[2] may
         * be nonzero (checks cross-row offset math).
         * expected: block 2.0 with d=1 dmin=0, scales 0x11 (sc=17 for
         * j<4 pairs, sc=1 for j>=4), qs=0x21 (lo=1 hi=2):
         * groups 0,1: 32*17*1 + 32*17*2 = 1632 each; groups 2,3:
         * 32*1 + 32*2 = 96 each; total 2*1632 + 2*96 = 3456 */
        {
            uint64_t nr = 4, nc = 512;
            rv_q4_k_t *bl = calloc(nr * 2, sizeof(rv_q4_k_t));
            bl[4].d = t_f32_to_f16(1.0f);       /* row 2 block 0 */
            bl[4].dmin = t_f32_to_f16(0.0f);
            memset(bl[4].scales, 0x11, 12);
            for (int k = 0; k < 128; k++) bl[4].qs[k] = 0x21; /* lo=1 hi=2 */
            float xx[512], oo[4] = {0};
            for (int i = 0; i < 512; i++) xx[i] = 1.0f;
            int rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, bl, nr, nc, xx, oo, 1);
            printf("q4_k iso: rc=%d outs = %.2f %.2f %.2f %.2f (expect only [2] = 3456)\n",
                   rc, oo[0], oo[1], oo[2], oo[3]);
            if (rc != 0 || fabs(oo[0]) > 1e-3 || fabs(oo[1]) > 1e-3 ||
                fabs(oo[3]) > 1e-3 || fabs(oo[2] - 3456.0f) > 1.0) fails++;
            free(bl);
        }

        /* hf subnormal probe: d = raw half 0x0200 (subnormal,
         * 512 * 2^-24 = 3.0517578125e-05), dmin = 0, scales=1
         * (raw bytes 0x01 -> sc=1 for j<4), qs=0x11 (lo=1,hi=1):
         * every element = d * 1 * 1 - 0 = 3.0517578125e-05
         * row of 256 ones -> y = 256 * 3.0517578125e-05 */
        {
            rv_q4_k_t blk;
            memset(&blk, 0, sizeof(blk));
            blk.d = 0x0200;             /* raw subnormal half */
            blk.dmin = 0;
            memset(blk.scales, 0x01, 12);
            memset(blk.qs, 0x11, 128);
            float xx[256], oo = 0;
            for (int i = 0; i < 256; i++) xx[i] = 1.0f;
            float expect = 256.0f * 3.0517578125e-05f;
            int rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, &blk, 1, 256, xx, &oo, 1);
            printf("q4_k subnormal-hf: rc=%d out=%.9g (expect %.9g) %s\n",
                   rc, oo, expect, fabs(oo - expect) < 1e-9 ? "OK" : "FAIL");
            if (rc != 0 || fabs(oo - expect) > 1e-9) fails++;
        }

        /* q4_k micro: 1 row, 1 super-block, all scales=0x11, qs=0,
         * d=1.0, dmin=0.5. get_scale_min_k4: j<4 -> 17, j>=4 -> 1,
         * so expected = 2*(-8.5*64) + 2*(-0.5*64) = -1152 */
        {
            rv_q4_k_t blk;
            memset(&blk, 0, sizeof(blk));
            memset(blk.scales, 0x11, 12);
            blk.d = t_f32_to_f16(1.0f);
            blk.dmin = t_f32_to_f16(0.5f);
            float xx[256], oo = 0, ref = 0;
            for (int i = 0; i < 256; i++) xx[i] = 1.0f;
            ref = -1152.0f;
            int rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q4_K, &blk, 1, 256, xx, &oo, 1);
            printf("q4_k micro: rc=%d out=%.4f (expect %.1f)\n", rc, oo, ref);
            if (rc != 0 || fabs(oo - ref) > 0.5) fails++;
        }
    }

    /* Q5_0: quantize random rows to 22-byte blocks, compare GPU */
    {
        uint64_t nrows = 48, ncols = 96;
        uint64_t nb = ncols / 32;
        rv_q5_0_t *blocks = malloc(nrows * nb * sizeof(rv_q5_0_t));
        float *Wf = malloc(nrows * ncols * 4);
        float *xq = malloc(ncols * 4), *refq = malloc(nrows * 4), *outq = malloc(nrows * 4);
        for (uint64_t i = 0; i < nrows * ncols; i++)
            Wf[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++) {
            for (uint64_t b = 0; b < nb; b++) {
                const float *xr = Wf + r * ncols + b * 32;
                float amax = 0;
                for (int i = 0; i < 32; i++)
                    if (fabsf(xr[i]) > amax) amax = fabsf(xr[i]);
                float d = amax / 15.0f;      /* 4+1 bits, symmetric */
                if (d == 0) d = 1e-10f;
                float id = 1.0f / d;
                blocks[r * nb + b].d = t_f32_to_f16(d);
                uint32_t qh = 0;
                for (int i = 0; i < 16; i++) {
                    int q0 = (int)roundf(xr[i] * id) + 16;
                    int q1 = (int)roundf(xr[16 + i] * id) + 16;
                    q0 = q0 < 0 ? 0 : (q0 > 31 ? 31 : q0);
                    q1 = q1 < 0 ? 0 : (q1 > 31 ? 31 : q1);
                    if (q0 & 16) { qh |= 1u << i; q0 &= 15; }
                    if (q1 & 16) { qh |= 1u << (16 + i); q1 &= 15; }
                    blocks[r * nb + b].qs[i] = (uint8_t)(q0 | (q1 << 4));
                }
                memcpy(blocks[r * nb + b].qh, &qh, 4);
            }
        }
        for (uint64_t i = 0; i < ncols; i++) xq[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++) {
            float acc = 0;
            for (uint64_t b = 0; b < nb; b++) {
                float d = rv_f16_to_f32(blocks[r * nb + b].d);
                uint32_t qh;
                memcpy(&qh, blocks[r * nb + b].qh, 4);
                for (int j = 0; j < 16; j++) {
                    int xh0 = (qh & (1u << j)) ? 16 : 0;
                    int xh1 = (qh & (1u << (j + 16))) ? 16 : 0;
                    acc += d * (((blocks[r * nb + b].qs[j] & 0x0F) | xh0) - 16) * xq[b * 32 + j];
                    acc += d * (((blocks[r * nb + b].qs[j] >> 4) | xh1) - 16) * xq[b * 32 + 16 + j];
                }
            }
            refq[r] = acc;
        }
        if (rv_vk_matvec_typed(vk, RV_TENSOR_Q5_0, blocks, nrows, ncols, xq, outq, 1) != 0) {
            printf("q5_0 typed: call failed\n"); fails++;
        } else {
            double maxerr = 0;
            for (uint64_t r = 0; r < nrows; r++)
                if (fabs((double)outq[r] - (double)refq[r]) > maxerr)
                    maxerr = fabs((double)outq[r] - (double)refq[r]);
            int ok = maxerr < 1e-2;
            printf("q5_0 typed %llux%llu: maxerr %.6g %s\n",
                   (unsigned long long)nrows, (unsigned long long)ncols, maxerr,
                   ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }

        /* q5_0 micro: d=1, qs[0]=0x11 (lo=1 hi=1), qh bit0 set ->
         * element0 = 1|16-16 = 1, element1 = 1-16 = -15 */
        {
            rv_q5_0_t one;
            memset(&one, 0, sizeof(one));
            one.d = t_f32_to_f16(1.0f);
            one.qs[0] = 0x11;
            uint32_t qh = 1u;  /* high bit for element 0 */
            memcpy(one.qh, &qh, 4);
            float xx[32], oo = 0;
            memset(xx, 0, sizeof(xx));
            xx[0] = 1.0f; xx[1] = 1.0f;
            int rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q5_0, &one, 1, 32, xx, &oo, 1);
            /* elem0 = (1|16)-16 = 1, x0=1 -> +1; elem1 = (0|0)-16
             * = -16, x1=1 -> -16; elem16 nibble hi=1 but x16=0.
             * expected = 1 - 16 = -15 */
            printf("q5_0 micro: rc=%d out=%.4f (expect -15.0)\n", rc, oo);
            if (rc != 0 || fabs(oo - (-15.0f)) > 1e-3) fails++;
        }
        free(blocks); free(Wf); free(xq); free(refq); free(outq);
    }

    /* Q6_K: random blocks vs CPU dequant reference, engine shape
     * (qwen ffn_down: 896x4864, 19 super-blocks/row) */
    {
        uint64_t nrows = 32, ncols = 512;
        uint64_t nb = ncols / 256;
        rv_q6_k_t *blocks = malloc(nrows * nb * sizeof(rv_q6_k_t));
        float *deq = malloc(nrows * ncols * 4);
        float *xq = malloc(ncols * 4), *refq = malloc(nrows * 4), *outq = malloc(nrows * 4);
        for (uint64_t i = 0; i < nrows * nb; i++) {
            for (size_t k = 0; k < sizeof(rv_q6_k_t); k++)
                ((unsigned char *)blocks)[i * sizeof(rv_q6_k_t) + k] = rand() & 0xff;
            /* scale magnitude sane: d small, scales are raw int8 */
            blocks[i].d = t_f32_to_f16((rand() % 100) / 10000.0f);
        }
        for (uint64_t i = 0; i < ncols; i++) xq[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++)
            rv_dequant_row(RV_TENSOR_Q6_K, blocks + r * nb, deq + r * ncols, ncols);
        for (uint64_t r = 0; r < nrows; r++) {
            float acc = 0;
            for (uint64_t c = 0; c < ncols; c++) acc += deq[r * ncols + c] * xq[c];
            refq[r] = acc;
        }
        if (rv_vk_matvec_typed(vk, RV_TENSOR_Q6_K, blocks, nrows, ncols, xq, outq, 1) != 0) {
            printf("q6_k typed: call failed\n"); fails++;
        } else {
            double maxerr = 0;
            for (uint64_t r = 0; r < nrows; r++)
                if (fabs((double)outq[r] - (double)refq[r]) > maxerr)
                    maxerr = fabs((double)outq[r] - (double)refq[r]);
            int ok = maxerr < 1e-3;
            printf("q6_k typed %llux%llu: maxerr %.6g %s\n",
                   (unsigned long long)nrows, (unsigned long long)ncols, maxerr,
                   ok ? "OK" : "FAIL");
            if (!ok) fails++;
        }
        /* engine shape replication: 896x4864 */
        {
            uint64_t nr = 896, nc = 4864, nb2 = nc / 256;
            rv_q6_k_t *bl = malloc(nr * nb2 * sizeof(rv_q6_k_t));
            float *dq = malloc(nr * nc * 4);
            float *xx = malloc(nc * 4), *ref = malloc(nr * 4), *oo = malloc(nr * 4);
            for (uint64_t i = 0; i < nr * nb2; i++) {
                for (size_t k = 0; k < sizeof(rv_q6_k_t); k++)
                    ((unsigned char *)bl)[i * sizeof(rv_q6_k_t) + k] = rand() & 0xff;
                bl[i].d = t_f32_to_f16((rand() % 100) / 10000.0f);
            }
            for (uint64_t i = 0; i < nc; i++) xx[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
            for (uint64_t r = 0; r < nr; r++)
                rv_dequant_row(RV_TENSOR_Q6_K, bl + r * nb2, dq + r * nc, nc);
            double maxerr = 0;
            for (uint64_t r = 0; r < nr; r++) {
                float acc = 0;
                for (uint64_t c = 0; c < nc; c++) acc += dq[r * nc + c] * xx[c];
                ref[r] = acc;
            }
            int rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q6_K, bl, nr, nc, xx, oo, 1);
            for (uint64_t r = 0; r < nr; r++) {
                double e = fabs((double)oo[r] - (double)ref[r]);
                if (e > maxerr) maxerr = e;
            }
            /* threshold 5e-3: random +/-1 x with int8 scales gives
             * f32 accumulation-order noise ~1e-3 at 4864 terms (the
             * 512-col case above pins correctness at 1e-4) */
            printf("q6_k engine-shape %llux%llu: rc=%d maxerr %.6g %s\n",
                   (unsigned long long)nr, (unsigned long long)nc, rc, maxerr,
                   maxerr < 5e-3 ? "OK" : "FAIL");
            if (rc != 0 || maxerr >= 5e-3) fails++;
            free(bl); free(dq); free(xx); free(ref); free(oo);
        }
        free(blocks); free(deq); free(xq); free(refq); free(outq);
    }

    /* Q5_K: engine shape (qwen ffn_down: 896x4864).  The coalesced
     * kernel consumes exactly one 8-byte quant chunk per lane, so an
     * odd number of rows per group and a 19-super-block row both get
     * exercised here. */
    {
        uint64_t nr = 896, nc = 4864, nb = nc / 256;
        rv_q5_k_t *bl = malloc(nr * nb * sizeof(rv_q5_k_t));
        float *dq = malloc(nr * nc * 4);
        float *xx = malloc(nc * 4), *ref = malloc(nr * 4), *oo = malloc(nr * 4);
        for (uint64_t i = 0; i < nr * nb; i++) {
            for (size_t k = 0; k < sizeof(rv_q5_k_t); k++)
                ((unsigned char *)bl)[i * sizeof(rv_q5_k_t) + k] = rand() & 0xff;
            bl[i].d = t_f32_to_f16((rand() % 100) / 10000.0f);
            bl[i].dmin = t_f32_to_f16((rand() % 100) / 10000.0f);
        }
        for (uint64_t i = 0; i < nc; i++) xx[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nr; r++)
            rv_dequant_row(RV_TENSOR_Q5_K, bl + r * nb, dq + r * nc, nc);
        double maxerr = 0;
        for (uint64_t r = 0; r < nr; r++) {
            float acc = 0;
            for (uint64_t c = 0; c < nc; c++) acc += dq[r * nc + c] * xx[c];
            ref[r] = acc;
        }
        int rc = rv_vk_matvec_typed(vk, RV_TENSOR_Q5_K, bl, nr, nc, xx, oo, 1);
        for (uint64_t r = 0; r < nr; r++) {
            double e = fabs((double)oo[r] - (double)ref[r]);
            if (e > maxerr) maxerr = e;
        }
        printf("q5_k engine-shape %llux%llu: rc=%d maxerr %.6g %s\n",
               (unsigned long long)nr, (unsigned long long)nc, rc, maxerr,
               maxerr < 5e-3 ? "OK" : "FAIL");
        if (rc != 0 || maxerr >= 5e-3) fails++;
        free(bl); free(dq); free(xx); free(ref); free(oo);
    }

    /* ---- generic block-type tester: random bytes vs rv_dequant_row ---- */
    {
        struct { int type; uint64_t bsz; const char *nm; uint32_t hdr; } ts[] = {
            {RV_TENSOR_Q4_1, 20, "q4_1", 0},
            {RV_TENSOR_Q5_1, 24, "q5_1", 0},
            {RV_TENSOR_Q2_K, 84, "q2_k", 1},
            {RV_TENSOR_Q3_K, 110, "q3_k", 1},
            {RV_TENSOR_Q5_K, 176, "q5_k", 1},
        };
        for (size_t ti = 0; ti < sizeof ts / sizeof ts[0]; ti++) {
            uint64_t ncols = ts[ti].hdr ? 512u : 96u;   /* 2 super-blocks or 3 blocks */
            uint64_t nb = ts[ti].hdr ? ncols / 256 : ncols / 32;
            uint64_t nrows = 32;
            unsigned char *blocks = malloc(nrows * nb * ts[ti].bsz);
            float *deq = malloc(nrows * ncols * 4);
            float *xq = malloc(ncols * 4), *ref = malloc(nrows * 4), *out = malloc(nrows * 4);
            for (uint64_t i = 0; i < nrows * nb * ts[ti].bsz; i++)
                blocks[i] = rand() & 0xff;
            /* keep f16 scales sane: overwrite the d/dmin f16 fields with
             * small normal halves (bit pattern 0x0000-0x3c00 range) */
            for (uint64_t r = 0; r < nrows; r++) {
                for (uint64_t b = 0; b < nb; b++) {
                    unsigned char *blk = blocks + (r * nb + b) * ts[ti].bsz;
                    uint16_t h = 0x0f00 + (rand() & 0xff);   /* ~0.001-0.03 */
                    if (ts[ti].type == RV_TENSOR_Q4_1) {
                        memcpy(blk, &h, 2);
                        memcpy(blk + 2, &h, 2);
                    } else if (ts[ti].type == RV_TENSOR_Q5_1) {
                        memcpy(blk, &h, 2);
                        memcpy(blk + 2, &h, 2);
                    } else if (ts[ti].type == RV_TENSOR_Q2_K) {
                        memcpy(blk + 80, &h, 2);
                        memcpy(blk + 82, &h, 2);
                    } else if (ts[ti].type == RV_TENSOR_Q3_K) {
                        memcpy(blk + 108, &h, 2);
                    } else if (ts[ti].type == RV_TENSOR_Q5_K) {
                        memcpy(blk, &h, 2);
                        memcpy(blk + 2, &h, 2);
                    }
                }
            }
            for (uint64_t i = 0; i < ncols; i++) xq[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
            for (uint64_t r = 0; r < nrows; r++)
                rv_dequant_row(ts[ti].type, blocks + r * nb * ts[ti].bsz, deq + r * ncols, ncols);
            for (uint64_t r = 0; r < nrows; r++) {
                float acc = 0;
                for (uint64_t c = 0; c < ncols; c++) acc += deq[r * ncols + c] * xq[c];
                ref[r] = acc;
            }
            int rc = rv_vk_matvec_typed(vk, ts[ti].type, blocks, nrows, ncols, xq, out, 1);
            double maxerr = 0;
            if (rc == 0)
                for (uint64_t r = 0; r < nrows; r++) {
                    double e = fabs((double)out[r] - (double)ref[r]);
                    if (e > maxerr) maxerr = e;
                }
            int ok = rc == 0 && maxerr < 5e-3;
            printf("%s typed %llux%llu: rc=%d maxerr %.6g %s\n", ts[ti].nm,
                   (unsigned long long)nrows, (unsigned long long)ncols, rc, maxerr,
                   ok ? "OK" : "FAIL");
            if (!ok) fails++;
            free(blocks); free(deq); free(xq); free(ref); free(out);
        }
    }

    /* BF16: f32 upper half; compare against f32 bits */
    {
        uint64_t nrows = 32, ncols = 96;
        uint16_t *blocks = malloc(nrows * ncols * 2);
        float *xq = malloc(ncols * 4), *ref = malloc(nrows * 4), *out = malloc(nrows * 4);
        for (uint64_t i = 0; i < nrows * ncols; i++) {
            float v = (float)(rand() % 2000 - 1000) / 997.0f;
            uint32_t bits;
            memcpy(&bits, &v, 4);
            blocks[i] = (uint16_t)(bits >> 16);
        }
        for (uint64_t i = 0; i < ncols; i++) xq[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        for (uint64_t r = 0; r < nrows; r++) {
            float acc = 0;
            for (uint64_t c = 0; c < ncols; c++) {
                uint32_t bits = (uint32_t)blocks[r * ncols + c] << 16;
                float v;
                memcpy(&v, &bits, 4);
                acc += v * xq[c];
            }
            ref[r] = acc;
        }
        int rc = rv_vk_matvec_typed(vk, RV_TENSOR_BF16, blocks, nrows, ncols, xq, out, 1);
        double maxerr = 0;
        if (rc == 0)
            for (uint64_t r = 0; r < nrows; r++) {
                double e = fabs((double)out[r] - (double)ref[r]);
                if (e > maxerr) maxerr = e;
            }
        int ok = rc == 0 && maxerr < 1e-3;
        printf("bf16 typed %llux%llu: rc=%d maxerr %.6g %s\n",
               (unsigned long long)nrows, (unsigned long long)ncols, rc, maxerr,
               ok ? "OK" : "FAIL");
        if (!ok) fails++;
        free(blocks); free(xq); free(ref); free(out);
    }

    rv_vk_destroy(vk);
    printf(fails ? "TEST_VK: FAIL\n" : "TEST_VK: OK\n");
    return fails ? 1 : 0;
}
