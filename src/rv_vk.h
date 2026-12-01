/* rivulet - Vulkan compute backend (phase 2)
 *
 * Three execution modes:
 *   RV_VK_MODE_OFF    CPU only
 *   RV_VK_MODE_GPU    every supported matvec on the device
 *   RV_VK_MODE_HYBRID each matvec split by rows: GPU + CPU threads run
 *                     concurrently, each at full tilt
 *
 * Supported weight types on device: F32, F16, Q8_0 (in-shader dequant).
 * Weights are cached on the device (LRU, byte-budgeted) so steady-state
 * decode uploads nothing; x/y are per-call.
 */
#ifndef RV_VK_H
#define RV_VK_H

#include "rv_common.h"

typedef struct rv_vk rv_vk;

typedef enum {
    RV_VK_MODE_OFF = 0,
    RV_VK_MODE_GPU,
    RV_VK_MODE_HYBRID,
} rv_vk_mode;

/* create a context (device, queue, command pool, pipelines).
 * Returns NULL with a log line if no usable device. */
rv_vk *rv_vk_create(int verbose);

void rv_vk_destroy(rv_vk *vk);

/* mode + tuning */
void rv_vk_set_mode(rv_vk *vk, rv_vk_mode mode);
rv_vk_mode rv_vk_get_mode(const rv_vk *vk);
void rv_vk_set_weight_budget(rv_vk *vk, uint64_t bytes);

/* cache statistics (all optional) */
void rv_vk_stats(const rv_vk *vk, uint64_t *uploads, uint64_t *upload_bytes,
                 uint64_t *cached, uint64_t *hits, uint64_t *misses);

/* One weight tensor for grouped prefetching (e.g. a whole layer). */
typedef struct {
    const void *host;
    uint64_t bytes;
    int type;
} rv_vk_weight;

/* Upload a group of weights (one transformer layer) to the device with a
 * single transfer submission.  The cache still owns the bytes and may
 * evict older groups; this only batches the transfer and warms the cache
 * so the following matvecs hit.  Returns 0 if the group is resident, -1
 * if it does not fit (the caller falls back to per-matvec streaming). */
int rv_vk_prefetch(rv_vk *vk, const rv_vk_weight *weights, uint32_t n);

/* out[nvec*rows] = W(rows x cols) @ x (nvec vectors, F32 in/out).
 * type = RV_TENSOR_F32/F16/Q8_0 selects the dequant shader.
 * Blocking. Returns -1 if the type/mode is unsupported (caller falls
 * back to CPU). */
int rv_vk_matvec_typed(rv_vk *vk, int type, const void *W,
                       uint64_t rows, uint64_t cols,
                       const float *x, float *out, uint64_t nvec);

/* F32 convenience wrappers */
int rv_vk_matvec(rv_vk *vk, const float *W, uint64_t rows, uint64_t cols,
                 const float *x, float *out);
int rv_vk_matvec_many(rv_vk *vk, const float *W, uint64_t rows, uint64_t cols,
                      const float *xs, float *outs, uint64_t n);

/* hybrid pair: begin() submits rows [row0,row1) asynchronously and
 * returns immediately (caller computes the CPU half meanwhile); end()
 * waits and copies the GPU rows into out (per-vector stride out_off,
 * i.e. out[k*out_off + row0 .. row1)). */
int rv_vk_matvec_range_begin(rv_vk *vk, int type, const void *W,
                             uint64_t rows, uint64_t cols,
                             const float *x, uint64_t nvec,
                             uint64_t row0, uint64_t row1);
int rv_vk_matvec_range_end(rv_vk *vk, float *out, uint64_t out_off,
                           uint64_t row0, uint64_t row1, uint64_t nvec);

const char *rv_vk_device_name(const rv_vk *vk);

#endif
