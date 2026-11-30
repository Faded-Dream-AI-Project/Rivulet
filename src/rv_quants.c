/* rivulet - quantized tensor kernels implementation
 *
 * Layouts and dequant math byte-compatible with llama.cpp (MIT):
 *   https://github.com/ggml-org/llama.cpp
 *
 * Hot path: rv_matvec_quant - W (quant, row-major) * x (f32).
 * Strategy: quantize x to q8_0 once (per token), then per-row int8 dot
 * with dequant-on-the-fly scale accumulation. AVX2 maddubs paths for
 * Q4_0/Q4_1/Q5_0/Q5_1/Q8_0; scalar fallback elsewhere.
 */
#include "rv_quants.h"
#include "rv_pool.h"

#include <math.h>

/* fp32 -> fp16 (round to nearest even). Used by q8_0 quantize. */
static inline uint16_t rv_f32_to_f16(float f) {
#if defined(__F16C__) && (defined(__x86_64__) || defined(_M_X64))
    return _cvtss_sh(f, 0);
#else
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) {
        /* inf/nan */
        return (uint16_t)(sign | 0x7c00 | (man ? 1 : 0));
    }
    if (exp >= 0x1f)
        return (uint16_t)(sign | 0x7c00); /* overflow -> inf */
    if (exp <= 0) {
        /* subnormal or zero */
        if (exp < -10)
            return (uint16_t)sign;
        man |= 0x800000;
        {
            uint32_t shift = (uint32_t)(14 - exp);
            uint32_t half = 0;
            /* round to nearest even */
            uint32_t mant = man >> shift;
            uint32_t rem = man & ((1u << shift) - 1);
            uint32_t mid = 1u << (shift - 1);
            if (rem > mid || (rem == mid && (mant & 1)))
                mant++;
            return (uint16_t)(sign | mant);
        }
    }
    /* normal: round mantissa 23->10 bits */
    {
        uint32_t mant = man >> 13;
        uint32_t rem = man & 0x1fff;
        if (rem > 0x1000 || (rem == 0x1000 && (mant & 1)))
            mant++;
        if (mant == 0x400) {
            mant = 0;
            exp++;
            if (exp >= 0x1f)
                return (uint16_t)(sign | 0x7c00);
        }
        return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
    }
#endif
}

/* ============ f32 / f16 / bf16 ====================================== */

float rv_vec_dot_f32(const float *a, const float *b, uint64_t n) {
#if defined(RV_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float sum = rv_hsum256(acc);
    for (; i < n; i++)
        sum += a[i] * b[i];
    return sum;
#else
    float sum = 0;
    for (uint64_t i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
#endif
}

void rv_matvec_f32(const float *w, uint64_t n, uint64_t m, const float *x, float *y, int nthreads) {
    (void)nthreads;
    for (uint64_t i = 0; i < n; i++)
        y[i] = rv_vec_dot_f32(w + i * m, x, m);
}

/* ============ scalar dequant ========================================= */

static void deq_f16(const void *blocks, float *dst, uint64_t n) {
    const uint16_t *h = blocks;
    for (uint64_t i = 0; i < n; i++)
        dst[i] = rv_f16_to_f32(h[i]);
}

static void deq_bf16(const void *blocks, float *dst, uint64_t n) {
    const uint16_t *h = blocks;
    for (uint64_t i = 0; i < n; i++)
        dst[i] = rv_bf16_to_f32(h[i]);
}

static void deq_q4_0(const void *blocks, float *dst, uint64_t n) {
    const rv_q4_0_t *b = blocks;
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++) {
        float d = rv_f16_to_f32(b[i].d);
        for (int j = 0; j < 16; j++) {
            dst[i * 32 + j]      = d * ((b[i].qs[j] & 0x0F) - 8);
            dst[i * 32 + j + 16] = d * ((b[i].qs[j] >> 4) - 8);
        }
    }
}

static void deq_q4_1(const void *blocks, float *dst, uint64_t n) {
    const rv_q4_1_t *b = blocks;
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++) {
        float d = rv_f16_to_f32(b[i].d);
        float m = rv_f16_to_f32(b[i].m);
        for (int j = 0; j < 16; j++) {
            dst[i * 32 + j]      = d * (b[i].qs[j] & 0x0F) + m;
            dst[i * 32 + j + 16] = d * (b[i].qs[j] >> 4) + m;
        }
    }
}

static void deq_q5_0(const void *blocks, float *dst, uint64_t n) {
    const rv_q5_0_t *b = blocks;
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++) {
        float d = rv_f16_to_f32(b[i].d);
        uint32_t qh;
        memcpy(&qh, b[i].qh, 4);
        for (int j = 0; j < 16; j++) {
            int xh0 = (qh & (1u << j)) ? 16 : 0;
            int xh1 = (qh & (1u << (j + 16))) ? 16 : 0;
            dst[i*32 + j]      = d * (((b[i].qs[j] & 0x0F) | xh0) - 16);
            dst[i*32 + j+16]   = d * (((b[i].qs[j] >> 4) | xh1) - 16);
        }
    }
}

static void deq_q5_1(const void *blocks, float *dst, uint64_t n) {
    const rv_q5_1_t *b = blocks;
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++) {
        float d = rv_f16_to_f32(b[i].d);
        float m = rv_f16_to_f32(b[i].m);
        uint32_t qh;
        memcpy(&qh, b[i].qh, 4);
        for (int j = 0; j < 16; j++) {
            int xh0 = ((qh >> j)      << 4) & 0x10;
            int xh1 = ((qh >> (j+12))      ) & 0x10;
            dst[i*32 + j]    = d * ((b[i].qs[j] & 0x0F) | xh0) + m;
            dst[i*32 + j+16] = d * ((b[i].qs[j] >> 4)   | xh1) + m;
        }
    }
}

static void deq_q8_0(const void *blocks, float *dst, uint64_t n) {
    const rv_q8_0_t *b = blocks;
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++) {
        float d = rv_f16_to_f32(b[i].d);
        for (int j = 0; j < 32; j++)
            dst[i * 32 + j] = d * b[i].qs[j];
    }
}

/* --- K-quant scale helper (llama.cpp semantics) ---------------------- */

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

static void deq_q2_k(const void *blocks, float *dst, uint64_t n) {
    const rv_q2_k_t *x = blocks;
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const float d = rv_f16_to_f32(x[i].d);
        const float min = rv_f16_to_f32(x[i].dmin);
        const uint8_t *q = x[i].qs;
        float *y = dst + i * QK_K;
        int is = 0;
        for (int nn = 0; nn < QK_K; nn += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = x[i].scales[is++];
                float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                for (int l = 0; l < 16; l++)
                    y[nn + j*32 + l] = dl * ((q[l] >> shift) & 3) - ml;
                sc = x[i].scales[is++];
                dl = d * (sc & 0xF); ml = min * (sc >> 4);
                for (int l = 0; l < 16; l++)
                    y[nn + j*32 + 16 + l] = dl * ((q[l+16] >> shift) & 3) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

static void deq_q3_k(const void *blocks, float *dst, uint64_t n) {
    const rv_q3_k_t *x = blocks;
    uint64_t nb = n / QK_K;
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    for (uint64_t i = 0; i < nb; i++) {
        const float d_all = rv_f16_to_f32(x[i].d);
        const uint8_t *q = x[i].qs;
        const uint8_t *hm = x[i].hmask;
        float *y = dst + i * QK_K;

        uint32_t aux[4];
        memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t *scales = (const int8_t *)aux;

        uint8_t m = 1;
        int is = 0;
        for (int nn = 0; nn < QK_K; nn += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; l++)
                    y[nn + j*32 + l] = dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; l++)
                    y[nn + j*32 + 16 + l] = dl * ((int8_t)((q[l+16] >> shift) & 3) - ((hm[l+16] & m) ? 0 : 4));
                shift += 2;
                m <<= 1;   /* one hmask bit per j; 8 bits over the 2 chunks */
            }
            q += 32;
        }
    }
}

static void deq_q4_k(const void *blocks, float *dst, uint64_t n) {
    const rv_q4_k_t *x = blocks;
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *q = x[i].qs;
        const float d = rv_f16_to_f32(x[i].d);
        const float min = rv_f16_to_f32(x[i].dmin);
        float *y = dst + i * QK_K;
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++) y[j + l]      = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

static void deq_q5_k(const void *blocks, float *dst, uint64_t n) {
    const rv_q5_k_t *x = blocks;
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const float d = rv_f16_to_f32(x[i].d);
        const float min = rv_f16_to_f32(x[i].dmin);
        float *y = dst + i * QK_K;
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++)
                y[j + l] = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++)
                y[j + 32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static void deq_q6_k(const void *blocks, float *dst, uint64_t n) {
    const rv_q6_k_t *x = blocks;
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++) {
        const float d = rv_f16_to_f32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t *sc = x[i].scales;
        float *y = dst + i * QK_K;
        for (int nn = 0; nn < QK_K; nn += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[nn + l]      = d * sc[is + 0] * q1;
                y[nn + 32 + l] = d * sc[is + 2] * q2;
                y[nn + 64 + l] = d * sc[is + 4] * q3;
                y[nn + 96 + l] = d * sc[is + 6] * q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void rv_dequant_row(uint32_t type, const void *blocks, float *dst, uint64_t n) {
    switch (type) {
    case RV_TENSOR_F32:  memcpy(dst, blocks, n * 4); break;
    case RV_TENSOR_F16:  deq_f16(blocks, dst, n); break;
    case RV_TENSOR_BF16: deq_bf16(blocks, dst, n); break;
    case RV_TENSOR_Q4_0: deq_q4_0(blocks, dst, n); break;
    case RV_TENSOR_Q4_1: deq_q4_1(blocks, dst, n); break;
    case RV_TENSOR_Q5_0: deq_q5_0(blocks, dst, n); break;
    case RV_TENSOR_Q5_1: deq_q5_1(blocks, dst, n); break;
    case RV_TENSOR_Q8_0: deq_q8_0(blocks, dst, n); break;
    case RV_TENSOR_Q2_K: deq_q2_k(blocks, dst, n); break;
    case RV_TENSOR_Q3_K: deq_q3_k(blocks, dst, n); break;
    case RV_TENSOR_Q4_K: deq_q4_k(blocks, dst, n); break;
    case RV_TENSOR_Q5_K: deq_q5_k(blocks, dst, n); break;
    case RV_TENSOR_Q6_K: deq_q6_k(blocks, dst, n); break;
    default: RV_ERROR("dequant: unsupported type %u", type); break;
    }
}

/* ============ q8_0 quantization of activations ======================== */

void rv_quantize_row_q8_0(const float *x, rv_q8_0_t *y, uint64_t n) {
    /* llama.cpp semantics (quantize_row_q8_0_ref): the inverse
     * scale comes from the F32 d BEFORE the f16 rounding; the f16
     * d is stored as-is. Matching this exactly keeps our int8 dot
     * path bit-compatible with the oracle (quantizing with the
     * f16-rounded d instead made every activation block differ
     * slightly from llama.cpp and inflated NLL vs the oracle). */
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) {
            float v = fabsf(x[i * 32 + j]);
            if (v > amax)
                amax = v;
        }
        float d = amax / 127.0f;
        float id = d ? 1.0f / d : 0.0f;
        y[i].d = rv_f32_to_f16(d);
        for (int j = 0; j < 32; j++) {
            float v = x[i * 32 + j] * id;
            int q = (int)lrintf(v);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            y[i].qs[j] = (int8_t)q;
        }
    }
}

/* ============ quant x q8_0 row dots =================================== */
/* Each returns dot(W_row, x_q8) for one row of W.
 * Layouts follow llama.cpp exactly: for 32-elem blocks the first 16
 * dequantized weights pair with y.qs[0..16), the second 16 with y.qs[16..32). */

#if defined(RV_HAVE_AVX2)
/* x, y: 32 x int8 lanes. returns pairwise int32 products summed as float.
 * sign trick handles signed x with unsigned maddubs. */
static inline __m256 rv_mul_sum_i8_pairs_float(__m256i x, __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);  /* |x| as unsigned */
    const __m256i sy = _mm256_sign_epi8(y, x);  /* y * sign(x)     */
    const __m256i dot16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i dot32 = _mm256_madd_epi16(dot16, _mm256_set1_epi16(1));
    return _mm256_cvtepi32_ps(dot32);
}

/* 16 bytes of 4-bit nibbles -> 32 bytes: low nibbles in low lane (w[0..16)),
 * high nibbles in high lane (w[16..32)). */
static inline __m256i rv_bytes_from_nibbles_32(const uint8_t *p) {
    const __m128i tmp = _mm_loadu_si128((const __m128i *)p);
    return _mm256_and_si256(_mm256_set1_epi8(0xF),
                            _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp));
}
#endif

static float dot_q4_0_q8_0(const void *vw, const rv_q8_0_t *y, uint64_t nb) {
    const rv_q4_0_t *x = vw;
#if defined(RV_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (uint64_t ib = 0; ib < nb; ib++) {
        const float d = rv_f16_to_f32(x[ib].d) * rv_f16_to_f32(y[ib].d);
        __m256i qx = rv_bytes_from_nibbles_32(x[ib].qs);
        qx = _mm256_sub_epi8(qx, _mm256_set1_epi8(8));
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d),
                              rv_mul_sum_i8_pairs_float(qx, qy), acc);
    }
    return rv_hsum256(acc);
#else
    float sumf = 0;
    for (uint64_t ib = 0; ib < nb; ib++) {
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            sumi += ((x[ib].qs[j] & 0x0F) - 8) * y[ib].qs[j];
            sumi += ((x[ib].qs[j] >> 4) - 8) * y[ib].qs[j + 16];
        }
        sumf += sumi * rv_f16_to_f32(x[ib].d) * rv_f16_to_f32(y[ib].d);
    }
    return sumf;
#endif
}

static float dot_q4_1_q8_0(const void *vw, const rv_q8_0_t *y, uint64_t nb) {
    const rv_q4_1_t *x = vw;
    float sumf = 0, summ = 0;
    for (uint64_t ib = 0; ib < nb; ib++) {
        int sumi = 0, sumy = 0;
        for (int j = 0; j < 16; j++) {
            sumi += (x[ib].qs[j] & 0x0F) * y[ib].qs[j];
            sumi += (x[ib].qs[j] >> 4) * y[ib].qs[j + 16];
            sumy += y[ib].qs[j] + y[ib].qs[j + 16];
        }
        sumf += sumi * rv_f16_to_f32(x[ib].d) * rv_f16_to_f32(y[ib].d);
        summ += sumy * rv_f16_to_f32(x[ib].m) * rv_f16_to_f32(y[ib].d);
    }
    return sumf + summ;
}

static float dot_q5_0_q8_0(const void *vw, const rv_q8_0_t *y, uint64_t nb) {
    const rv_q5_0_t *x = vw;
    float sumf = 0;
    for (uint64_t ib = 0; ib < nb; ib++) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, 4);
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            int xh0 = (qh & (1u << j)) ? 16 : 0;
            int xh1 = (qh & (1u << (j + 16))) ? 16 : 0;
            sumi += (((x[ib].qs[j] & 0x0F) | xh0) - 16) * y[ib].qs[j];
            sumi += (((x[ib].qs[j] >> 4) | xh1) - 16) * y[ib].qs[j + 16];
        }
        sumf += sumi * rv_f16_to_f32(x[ib].d) * rv_f16_to_f32(y[ib].d);
    }
    return sumf;
}

static float dot_q5_1_q8_0(const void *vw, const rv_q8_0_t *y, uint64_t nb) {
    const rv_q5_1_t *x = vw;
    float sumf = 0, summ = 0;
    for (uint64_t ib = 0; ib < nb; ib++) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, 4);
        int sumi = 0, sumy = 0;
        for (int j = 0; j < 16; j++) {
            int xh0 = ((qh >> j) << 4) & 0x10;
            int xh1 = ((qh >> (j + 12))) & 0x10;
            sumi += ((x[ib].qs[j] & 0x0F) | xh0) * y[ib].qs[j];
            sumi += ((x[ib].qs[j] >> 4) | xh1) * y[ib].qs[j + 16];
            sumy += y[ib].qs[j] + y[ib].qs[j + 16];
        }
        sumf += sumi * rv_f16_to_f32(x[ib].d) * rv_f16_to_f32(y[ib].d);
        summ += sumy * rv_f16_to_f32(x[ib].m) * rv_f16_to_f32(y[ib].d);
    }
    return sumf + summ;
}

static float dot_q8_0_q8_0(const void *vw, const rv_q8_0_t *y, uint64_t nb) {
    const rv_q8_0_t *x = vw;
#if defined(RV_HAVE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (uint64_t ib = 0; ib < nb; ib++) {
        const float d = rv_f16_to_f32(x[ib].d) * rv_f16_to_f32(y[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d),
                              rv_mul_sum_i8_pairs_float(qx, qy), acc);
    }
    return rv_hsum256(acc);
#else
    float sumf = 0;
    for (uint64_t ib = 0; ib < nb; ib++) {
        int sumi = 0;
        for (int j = 0; j < 32; j++)
            sumi += x[ib].qs[j] * y[ib].qs[j];
        sumf += sumi * rv_f16_to_f32(x[ib].d) * rv_f16_to_f32(y[ib].d);
    }
    return sumf;
#endif
}

/* K-quants phase 1: dequant W row block to scratch, f32 dot. */
static float dot_k_generic(uint32_t type, const void *vw, const float *xf, uint64_t row_elems) {
    float tmp[QK_K];
    float sum = 0;
    uint64_t bs, bb;
    rv_quant_shape(type, &bs, &bb);
    uint64_t nb = row_elems / bs;
    for (uint64_t ib = 0; ib < nb; ib++) {
        rv_dequant_row(type, (const char *)vw + ib * bb, tmp, bs);
        sum += rv_vec_dot_f32(tmp, xf + ib * bs, bs);
    }
    return sum;
}

/* ============ public matvec =========================================== */

typedef struct {
    uint32_t type;
    const void *w;
    const rv_q8_0_t *xq;    /* quantized activation */
    const float *xf;        /* f32 activation (k-quants / f32 / f16) */
    uint64_t n, m;
    float *y;
} matvec_job;

static void matvec_worker(void *vjob, int worker, int nworkers) {
    matvec_job *j = vjob;
    uint64_t bs, bb;
    rv_quant_shape(j->type, &bs, &bb);
    uint64_t blocks_per_row = j->m / bs;
    for (uint64_t i = worker; i < j->n; i += nworkers) {
        const char *row = (const char *)j->w + i * blocks_per_row * bb;
        switch (j->type) {
        case RV_TENSOR_Q4_0: j->y[i] = dot_q4_0_q8_0(row, j->xq, blocks_per_row); break;
        case RV_TENSOR_Q4_1: j->y[i] = dot_q4_1_q8_0(row, j->xq, blocks_per_row); break;
        case RV_TENSOR_Q5_0: j->y[i] = dot_q5_0_q8_0(row, j->xq, blocks_per_row); break;
        case RV_TENSOR_Q5_1: j->y[i] = dot_q5_1_q8_0(row, j->xq, blocks_per_row); break;
        case RV_TENSOR_Q8_0: j->y[i] = dot_q8_0_q8_0(row, j->xq, blocks_per_row); break;
        case RV_TENSOR_F32:
            j->y[i] = rv_vec_dot_f32((const float *)row, j->xf, j->m);
            break;
        case RV_TENSOR_F16: {
            float tmp[QK_K > 32 ? QK_K : 32];
            uint64_t nb = j->m / bs;
            float s = 0;
            for (uint64_t ib = 0; ib < nb; ib++) {
                deq_f16(row + ib * bb, tmp, bs);
                s += rv_vec_dot_f32(tmp, j->xf + ib * bs, bs);
            }
            j->y[i] = s;
            break;
        }
        case RV_TENSOR_BF16: {
            float tmp[QK_K > 32 ? QK_K : 32];
            uint64_t nb = j->m / bs;
            float s = 0;
            for (uint64_t ib = 0; ib < nb; ib++) {
                deq_bf16(row + ib * bb, tmp, bs);
                s += rv_vec_dot_f32(tmp, j->xf + ib * bs, bs);
            }
            j->y[i] = s;
            break;
        }
        default:
            j->y[i] = dot_k_generic(j->type, row, j->xf, j->m);
            break;
        }
    }
}

/* range variant: compute rows [row0,row1) only, into y+row0.
 * Used by the hybrid GPU+CPU path: the GPU computes [0,row0).
 * NOTE: single-threaded; the CPU half of hybrid intentionally runs on
 * ONE worker while the GPU stream is busy (rv_pool threads stay free
 * for the GPU driver's own software rasterization on llvmpipe). */
void rv_matvec_quant_range(uint32_t type,
                           const void *w_blocks, uint64_t n, uint64_t m,
                           const float *x, float *y,
                           uint64_t row0, uint64_t row1, int nthreads) {
    (void)nthreads;
    bool need_q8 = (type == RV_TENSOR_Q4_0 || type == RV_TENSOR_Q4_1 ||
                    type == RV_TENSOR_Q5_0 || type == RV_TENSOR_Q5_1 ||
                    type == RV_TENSOR_Q8_0);
    rv_q8_0_t *xq = NULL;
    if (need_q8) {
        xq = rv_aligned_alloc(32, m / 32 * sizeof(rv_q8_0_t));
        rv_quantize_row_q8_0(x, xq, m);
    }
    uint64_t bs, bb;
    rv_quant_shape(type, &bs, &bb);
    uint64_t blocks_per_row = m / bs;
    for (uint64_t i = row0; i < row1 && i < n; i++) {
        const char *row = (const char *)w_blocks + i * blocks_per_row * bb;
        float acc;
        switch (type) {
        case RV_TENSOR_Q8_0: acc = dot_q8_0_q8_0(row, xq, blocks_per_row); break;
        case RV_TENSOR_F16: {
            float tmp[QK_K > 32 ? QK_K : 32];
            uint64_t nb = m / bs;
            acc = 0;
            for (uint64_t ib = 0; ib < nb; ib++) {
                deq_f16(row + ib * bb, tmp, bs);
                acc += rv_vec_dot_f32(tmp, x + ib * bs, bs);
            }
            break;
        }
        case RV_TENSOR_F32:
            acc = rv_vec_dot_f32((const float *)row, x, m);
            break;
        default: {
            float tmp[QK_K];
            acc = 0;
            uint64_t nb = m / bs;
            for (uint64_t ib = 0; ib < nb; ib++) {
                rv_dequant_row(type, row + ib * bb, tmp, bs);
                acc += rv_vec_dot_f32(tmp, x + ib * bs, bs);
            }
            break;
        }
        }
        y[i] = acc;
    }
    if (xq)
        rv_aligned_free(xq);
}

void rv_matvec_quant(uint32_t type,
                     const void *w_blocks, uint64_t n, uint64_t m,
                     const float *x, float *y, int nthreads) {
    /* quantize x once (only for the maddubs-friendly types) */
    bool need_q8 = (type == RV_TENSOR_Q4_0 || type == RV_TENSOR_Q4_1 ||
                    type == RV_TENSOR_Q5_0 || type == RV_TENSOR_Q5_1 ||
                    type == RV_TENSOR_Q8_0);
    rv_q8_0_t *xq = NULL;
    if (need_q8) {
        xq = rv_aligned_alloc(32, m / 32 * sizeof(rv_q8_0_t));
        rv_quantize_row_q8_0(x, xq, m);
    }
    matvec_job j = {type, w_blocks, xq, x, n, m, y};

    if (nthreads <= 1) {
        matvec_worker(&j, 0, 1);
    } else {
        extern rv_pool *g_rv_pool; /* set by rv_model_load; may be NULL */
        if (g_rv_pool)
            rv_pool_run(g_rv_pool, matvec_worker, &j);
        else
            matvec_worker(&j, 0, 1);
    }
    if (xq)
        rv_aligned_free(xq);
}
