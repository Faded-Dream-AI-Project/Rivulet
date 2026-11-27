/* rivulet - layer-by-layer weight streaming
 *
 * Core idea: model weights live in an mmap of the gguf file. Layers are
 * grouped into "tiles". A tile is "resident" when its pages are faulted in
 * and pinned with MADV_WILLNEED + touched; eviction uses MADV_DONTNEED so
 * the kernel drops the pages (RSS falls) while the page cache keeps them
 * warm for fast refault.
 *
 * Ring buffer of tiles: while tile k computes, tile k+1 prefetches (I/O and
 * compute overlap). The number of resident tiles bounds RSS.
 */
#ifndef RV_STREAM_H
#define RV_STREAM_H

#include "rv_common.h"
#include "rv_gguf.h"

typedef struct rv_stream rv_stream;

/* configuration */
typedef struct {
    uint64_t rss_budget_bytes;  /* 0 = unlimited */
    int nthreads;               /* prefetch threads, >= 1 */
} rv_stream_cfg;

int  rv_stream_open(rv_stream **out, const rv_gguf *gguf, const rv_stream_cfg *cfg);
void rv_stream_close(rv_stream *s);

/* raw pointer into the mapping for one tensor (valid while tile resident) */
const void *rv_stream_tensor_data(const rv_stream *s, const rv_tensor_info *t);

/* residency control for a byte range [off, off+len) */
void rv_stream_pin_range(rv_stream *s, uint64_t off, uint64_t len);
void rv_stream_unpin_range(rv_stream *s, uint64_t off, uint64_t len);

/* whole-tensor helpers */
void rv_stream_pin_tensor(rv_stream *s, const rv_tensor_info *t);
void rv_stream_unpin_tensor(rv_stream *s, const rv_tensor_info *t);

/* stats */
uint64_t rv_stream_fault_bytes(rv_stream *s);

#endif
