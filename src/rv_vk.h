/* rivulet - Vulkan compute backend (phase 2)
 *
 * Design:
 *  - one physical device (any: dGPU/iGPU/CPU lavapipe); compute queue
 *  - weights kept in device-local-ish memory: per-matvec upload via a
 *    host-visible staging buffer + vkCmdCopyBuffer into device buffer
 *    (on pure-CPU drivers these collapse to the same memory and the
 *    copy is cheap)
 *  - single generic F32 matvec shader: out[r] = sum_c W[r,c]*x[c] for
 *    r in [row0, row1), one workgroup per row-block, 256 threads
 *  - the LLM layer streamer calls rv_vk_matvec when enabled; weights are
 *    re-uploaded whenever the owning layer re-pins (stream layer cache),
 *    so device memory tracks the resident ring
 *
 * No external dependencies: vulkan.h from the system loader package.
 */
#ifndef RV_VK_H
#define RV_VK_H

#include "rv_common.h"

typedef struct rv_vk rv_vk;

/* create a context (device, queue, command pool, shader module, pipeline).
 * Returns NULL with a log line if no usable device. */
rv_vk *rv_vk_create(int verbose);

void rv_vk_destroy(rv_vk *vk);

/* out[rows] = W(rows x cols, row-major F32) @ x[cols].
 * W and x are host pointers; the call uploads both, dispatches, syncs and
 * copies `rows` floats back to out (host). Blocking convenience path. */
int rv_vk_matvec(rv_vk *vk, const float *W, uint64_t rows, uint64_t cols,
                 const float *x, float *out);

/* async variant used by the batched prompt path: submit N matvecs over
 * the same W with different x rows, then wait once. */
int rv_vk_matvec_many(rv_vk *vk, const float *W, uint64_t rows, uint64_t cols,
                      const float *xs, float *outs, uint64_t n);

const char *rv_vk_device_name(const rv_vk *vk);

#endif
