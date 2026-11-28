/* rivulet - quantized tensor kernels
 *
 * Supports: F32, F16, BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 (32-elem blocks),
 *           Q2_K..Q6_K (256-elem super-blocks, "K-quants").
 *
 * Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and F16/BF16 have AVX2 fast paths.
 * K-quants use reference-style scalar dequant in phase 1.
 *
 * K-quant block layouts and dequant math follow llama.cpp (MIT):
 *   https://github.com/ggml-org/llama.cpp  (ggml/src/ggml-common.h, ggml-quants.c)
 */
#ifndef RV_QUANTS_H
#define RV_QUANTS_H

#include "rv_common.h"
#include "rv_gguf.h"

/* ---- constants ------------------------------------------------------ */
#define QK_32  32
#define QK_K   256
#define K_SCALE_SIZE 12

#if defined(__x86_64__) || defined(_M_X64)
#define RV_HAVE_AVX2 1
#include <immintrin.h>
#endif

/* ---- block structs (packed, little endian) ---------------------------
 * Byte-exact with ggml-common.h so we can mmap gguf data directly.
 * -------------------------------------------------------------------- */
#pragma pack(push, 1)
typedef struct { uint16_t d; uint8_t qs[16]; }                    rv_q4_0_t;
typedef struct { uint16_t d, m; uint8_t qs[16]; }                 rv_q4_1_t;
typedef struct { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; }     rv_q5_0_t;
typedef struct { uint16_t d, m; uint8_t qh[4]; uint8_t qs[16]; }  rv_q5_1_t;
typedef struct { uint16_t d; int8_t  qs[32]; }                    rv_q8_0_t;

typedef struct {
    uint8_t  scales[QK_K / 16];   /* 16 x 4-bit scale/min packed nibbles */
    uint8_t  qs[QK_K / 4];        /* 64 bytes, 4-bit quants */
    uint16_t d, dmin;
} rv_q2_k_t;                      /* 84 bytes */

typedef struct {
    uint8_t  hmask[QK_K / 8];     /* 32 bytes high-bit mask */
    uint8_t  qs[QK_K / 4];        /* 64 bytes, 2-bit quants */
    uint8_t  scales[K_SCALE_SIZE];/* 12 bytes: 64 x 6-bit scales */
    uint16_t d;                   /* super-block scale */
} rv_q3_k_t;                      /* 110 bytes */

typedef struct {
    uint16_t d, dmin;
    uint8_t  scales[K_SCALE_SIZE];/* 8 x 6-bit scales in 12 bytes */
    uint8_t  qs[QK_K / 2];        /* 128 bytes, 4-bit pairs */
} rv_q4_k_t;                      /* 144 bytes */

typedef struct {
    uint16_t d, dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];        /* 32 bytes, high bits */
    uint8_t  qs[QK_K / 2];        /* 128 bytes */
} rv_q5_k_t;                      /* 176 bytes */

typedef struct {
    uint8_t  ql[QK_K / 2];        /* 128 bytes: quants low */
    uint8_t  qh[QK_K / 4];        /* 64 bytes: quants high (2 bits each) */
    int8_t   scales[QK_K / 16];   /* 16 scales */
    uint16_t d;
} rv_q6_k_t;                      /* 210 bytes */
#pragma pack(pop)

/* C17-compatible static assert */
#define RV_STATIC_ASSERT(cond, msg) \
    typedef char rv_sa_##msg[(cond) ? 1 : -1]

RV_STATIC_ASSERT(sizeof(rv_q4_0_t) == 18, q4_0_block_18);
RV_STATIC_ASSERT(sizeof(rv_q4_1_t) == 20, q4_1_block_20);
RV_STATIC_ASSERT(sizeof(rv_q5_0_t) == 22, q5_0_block_22);
RV_STATIC_ASSERT(sizeof(rv_q5_1_t) == 24, q5_1_block_24);
RV_STATIC_ASSERT(sizeof(rv_q8_0_t) == 34, q8_0_block_34);
RV_STATIC_ASSERT(sizeof(rv_q2_k_t) == 84,  q2_k_block_84);
RV_STATIC_ASSERT(sizeof(rv_q3_k_t) == 110, q3_k_block_110);
RV_STATIC_ASSERT(sizeof(rv_q4_k_t) == 144, q4_k_block_144);
RV_STATIC_ASSERT(sizeof(rv_q5_k_t) == 176, q5_k_block_176);
RV_STATIC_ASSERT(sizeof(rv_q6_k_t) == 210, q6_k_block_210);

/* ---- fp conversion --------------------------------------------------- */
static inline float rv_f16_to_f32(uint16_t h) {
#if defined(__F16C__) && (defined(__x86_64__) || defined(_M_X64))
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t man  = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            /* subnormal: normalize */
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; exp--; }
            man &= 0x3ff;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
#endif
}

static inline float rv_bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

/* ---- core kernels -----------------------------------------------------
 * Each quant type provides:
 *   dequant_row : expand blocks to f32
 *   vec_dot     : dot product (f32 lhs, quant rhs) for one row
 * -------------------------------------------------------------------- */

void rv_dequant_row(uint32_t type, const void *blocks, float *dst, uint64_t n);

/* y = W(n x m) * x(m), W row-major, quantized rows.
 * Used for attention projections and head. */
void rv_matvec_quant(uint32_t type,
                     const void *w_blocks, uint64_t n, uint64_t m,
                     const float *x, float *y, int nthreads);

/* rows [row0,row1) only, into y+row0 (hybrid CPU half) */
void rv_matvec_quant_range(uint32_t type,
                           const void *w_blocks, uint64_t n, uint64_t m,
                           const float *x, float *y,
                           uint64_t row0, uint64_t row1, int nthreads);

/* quantize a f32 row to q8_0 blocks (for f32 x quant dot products) */
void rv_quantize_row_q8_0(const float *x, rv_q8_0_t *y, uint64_t n);

/* f32 x f32 dot / matvec */
float rv_vec_dot_f32(const float *a, const float *b, uint64_t n);
void  rv_matvec_f32(const float *w, uint64_t n, uint64_t m, const float *x, float *y, int nthreads);

/* hsum helper for avx2 paths */
#if defined(RV_HAVE_AVX2)
static inline float rv_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
static inline int32_t rv_hsum256i(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    __m128i hi16 = _mm_unpackhi_epi64(lo, lo);
    lo = _mm_add_epi32(lo, hi16);
    __m128i hi32 = _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2));
    lo = _mm_add_epi32(lo, hi32);
    return _mm_cvtsi128_si32(lo);
}
#endif

#endif /* RV_QUANTS_H */
