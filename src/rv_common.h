/* rivulet - stream LLMs through tiny machines
 *
 * common platform + utility declarations
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef RV_COMMON_H
#define RV_COMMON_H

/* strict ISO C builds need explicit feature macros: clock_gettime
 * (199309L), madvise (_DEFAULT_SOURCE), strdup (200809L) */
#if !defined(_POSIX_C_SOURCE) && !defined(_DEFAULT_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1
#endif

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#define RV_VERSION "0.1.0"
#define RV_NAME    "rivulet"

/* --- attributes -------------------------------------------------- */
#if defined(__GNUC__) || defined(__clang__)
#define RV_ATTR_PRINTF(fmt, va) __attribute__((format(printf, fmt, va)))
#define RV_ATTR_UNUSED          __attribute__((unused))
#define RV_ATTR_MALLOC          __attribute__((malloc))
#define RV_LIKELY(x)            __builtin_expect(!!(x), 1)
#define RV_UNLIKELY(x)          __builtin_expect(!!(x), 0)
#else
#define RV_ATTR_PRINTF(fmt, va)
#define RV_ATTR_UNUSED
#define RV_ATTR_MALLOC
#define RV_LIKELY(x)   (x)
#define RV_UNLIKELY(x) (x)
#endif

/* --- alloc helpers ------------------------------------------------ */
static inline void *rv_malloc(size_t n) {
    void *p = malloc(n);
    if (!p && n) {
        fprintf(stderr, "rivulet: out of memory (%zu bytes)\n", n);
        abort();
    }
    return p;
}

static inline void *rv_calloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (!p && n && sz) {
        fprintf(stderr, "rivulet: out of memory (%zu x %zu)\n", n, sz);
        abort();
    }
    return p;
}

static inline void *rv_realloc(void *old, size_t n) {
    void *p = realloc(old, n);
    if (!p && n) {
        fprintf(stderr, "rivulet: out of memory (%zu bytes)\n", n);
        abort();
    }
    return p;
}

/* aligned allocation (for AVX friendly buffers) */
static inline void *rv_aligned_alloc(size_t align, size_t n) {
#if defined(_ISOC11_SOURCE) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__APPLE__))
    void *p = aligned_alloc(align, (n + align - 1) / align * align);
#elif defined(_POSIX_C_SOURCE) || defined(__unix__)
    void *p = NULL;
    if (posix_memalign(&p, align, n) != 0)
        p = NULL;
#else
    void *p = malloc(n); /* fallback, unaligned */
#endif
    if (!p && n) {
        fprintf(stderr, "rivulet: out of memory (%zu bytes, align %zu)\n", n, align);
        abort();
    }
    return p;
}

static inline void rv_aligned_free(void *p) { free(p); }

/* --- misc --------------------------------------------------------- */
static inline uint64_t rv_now_ms(void) {
    struct timespec ts;
#if defined(CLOCK_MONOTONIC)
    clock_gettime(CLOCK_MONOTONIC, &ts);
#else
    clock_gettime(CLOCK_REALTIME, &ts);
#endif
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static inline size_t rv_min_sz(size_t a, size_t b) { return a < b ? a : b; }
static inline size_t rv_max_sz(size_t a, size_t b) { return a > b ? a : b; }

/* peak RSS in bytes (linux: ru_maxrss is KiB) */
static inline uint64_t rv_peak_rss_bytes(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0)
        return 0;
    return (uint64_t)ru.ru_maxrss * 1024u;
}

/* current RSS in bytes by walking /proc/self/statm */
static inline uint64_t rv_current_rss_bytes(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f)
        return 0;
    unsigned long total = 0, resident = 0;
    if (fscanf(f, "%lu %lu", &total, &resident) != 2)
        resident = 0;
    fclose(f);
    return (uint64_t)resident * 4096u;
}

#endif /* RV_COMMON_H */
