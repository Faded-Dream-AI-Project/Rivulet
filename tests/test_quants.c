/* quant kernel self-tests: dequant known patterns + matvec vs scalar */
#include "../src/rv_quants.h"
#include <stdio.h>
#include <math.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: " __VA_ARGS__); printf("\n"); failures++; } } while (0)

int main(void) {
    /* q4_0 dequant: d=1.0(fp16), nibbles 0..15 -> values -8..7 */
    rv_q4_0_t b4;
    b4.d = 0x3C00; /* fp16 1.0 */
    for (int i = 0; i < 16; i++) b4.qs[i] = (uint8_t)((i << 4) | (15 - i));
    float out[32];
    rv_dequant_row(RV_TENSOR_Q4_0, &b4, out, 32);
    /* qs[i] = (i<<4)|(15-i): lo nibble = 15-i, hi nibble = i */
    for (int i = 0; i < 16; i++) {
        CHECK(out[i] == (float)((15 - i) - 8), "q4_0 lo[%d] = %f", i, out[i]);
        CHECK(out[16 + i] == (float)(i - 8), "q4_0 hi[%d] = %f", i, out[16 + i]);
    }

    /* q8_0: d=0.5, qs=+/-values */
    rv_q8_0_t b8;
    b8.d = 0x3800; /* fp16 0.5 */
    for (int i = 0; i < 32; i++) b8.qs[i] = (int8_t)(i - 16);
    rv_dequant_row(RV_TENSOR_Q8_0, &b8, out, 32);
    for (int i = 0; i < 32; i++)
        CHECK(out[i] == 0.5f * (i - 16), "q8_0[%d] = %f", i, out[i]);

    /* q8_0 quantize->dequant roundtrip tolerance */
    float src[32];
    for (int i = 0; i < 32; i++) src[i] = sinf(i * 0.7f) * 3.0f;
    rv_q8_0_t q;
    rv_quantize_row_q8_0(src, &q, 32);
    float rt[32];
    rv_dequant_row(RV_TENSOR_Q8_0, &q, rt, 32);
    for (int i = 0; i < 32; i++)
        CHECK(fabsf(rt[i] - src[i]) < 0.05f, "roundtrip[%d] %f vs %f", i, rt[i], src[i]);

    /* matvec q8_0: expected computed from dequantized W and quantized x */
    enum { N = 4, M = 32 };
    rv_q8_0_t w[N];
    for (int r = 0; r < N; r++) {
        w[r].d = 0x3C00; /* 1.0 */
        for (int j = 0; j < 32; j++) w[r].qs[j] = (int8_t)(r == j / 8 ? 8 : 1);
    }
    float x[32], y[4];
    for (int j = 0; j < 32; j++) x[j] = 1.0f;
    rv_matvec_quant(RV_TENSOR_Q8_0, w, N, M, x, y, 1);
    /* self-consistent expectation: dequant W rows, quantize x, exact dot */
    rv_q8_0_t xq;
    rv_quantize_row_q8_0(x, &xq, 32);
    float dx = rv_f16_to_f32(xq.d);
    for (int r = 0; r < N; r++) {
        float expect = 0;
        for (int j = 0; j < 32; j++)
            expect += (float)w[r].qs[j] * (float)xq.qs[j];
        expect *= dx; /* w.d = 1.0 */
        CHECK(fabsf(y[r] - expect) < 0.01f, "matvec[%d] = %f want %f", r, y[r], expect);
    }

    /* matvec q4_0 vs manual scalar computation */
    rv_q4_0_t w4[2];
    w4[0].d = 0x3C00; w4[1].d = 0x4000; /* 1.0, 2.0 */
    for (int j = 0; j < 16; j++) { w4[0].qs[j] = 0x11; w4[1].qs[j] = 0x22; }
    float x2[32], y2[2];
    for (int j = 0; j < 32; j++) x2[j] = (float)(j + 1) / 32.0f;
    rv_matvec_quant(RV_TENSOR_Q4_0, w4, 2, 32, x2, y2, 1);
    /* manual: w4[0] all nibbles=1 -> value (1-8)=-7; y0 = -7*sum(x2)
     * w4[1] all nibbles=2 -> value (2-8)=-6 * d=2 -> -12; y1=-12*sum(x2) */
    float sum = 0;
    for (int j = 0; j < 32; j++) sum += x2[j];
    CHECK(fabsf(y2[0] - (-7.0f * sum)) / fabsf(sum * 7.0f) < 0.005f, "q4 matvec y0 %f want %f", y2[0], -7.0f * sum);
    CHECK(fabsf(y2[1] - (-12.0f * sum)) / fabsf(sum * 12.0f) < 0.005f, "q4 matvec y1 %f want %f", y2[1], -12.0f * sum);

    /* Q3_K known-answer test: the hmask bit walks once per j (two 16-value
     * groups share a bit) and continues into the second 128-value chunk.
     * Expected values were generated independently with the llama.cpp
     * dequantize_row_q3_K formula.  This catches the old double-shift bug
     * that made the second half of every super-block wrong. */
    {
        rv_q3_k_t b3;
        memset(&b3, 0, sizeof b3);
        b3.d = 0x3C00; /* fp16 1.0 */
        for (int i = 0; i < 32; i++)
            b3.hmask[i] = (uint8_t)((i * 13 + 7) & 0xff);
        for (int i = 0; i < 64; i++)
            b3.qs[i] = (uint8_t)((i * 37 + 11) & 0xff);
        const uint8_t sc[12] = {0x12,0x34,0x56,0x78,0x9a,0xbc,
                                0xde,0xf0,0x11,0x22,0x33,0x44};
        memcpy(b3.scales, sc, 12);
        float y3[256];
        rv_dequant_row(RV_TENSOR_Q3_K, &b3, y3, 256);
        CHECK(y3[0] == -42.0f, "q3_k y[0] = %f", y3[0]);
        CHECK(y3[127] == -32.0f, "q3_k y[127] = %f", y3[127]);
        CHECK(y3[128] == 15.0f, "q3_k y[128] = %f", y3[128]);
        CHECK(y3[144] == 9.0f, "q3_k y[144] = %f", y3[144]);
        CHECK(y3[255] == 0.0f, "q3_k y[255] = %f", y3[255]);
        float s3 = 0;
        for (int i = 0; i < 256; i++)
            s3 += y3[i];
        CHECK(fabsf(s3 - 1814.0f) < 1e-3f, "q3_k sum = %f want 1814", s3);
    }

    printf(failures ? "TEST_QUANTS: %d FAILURES\n" : "TEST_QUANTS: OK\n", failures);
    return failures ? 1 : 0;
}
