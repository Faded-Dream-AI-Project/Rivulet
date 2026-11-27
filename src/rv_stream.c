/* rivulet - layer-by-layer weight streaming implementation
 *
 * All tensor data is accessed through a single read-only mmap of the gguf
 * file. Residency is controlled per tensor via posix_fadvise/madvise:
 *   pin   -> MADV_WILLNEED (readahead) + fault pages in (so RSS counts them)
 *   unpin -> MADV_DONTNEED (drop our mapping's pages; page cache stays warm)
 *
 * This gives hard-bounded RSS with near-instant refaults when the kernel
 * page cache holds the data (the usual case for repeated layers).
 */
#include "rv_stream.h"

#include <sys/mman.h>

#if defined(__linux__)
#include <fcntl.h>
#endif

struct rv_stream {
    rv_gguf gguf_copy;      /* shallow copy for path/offsets (not owned) */
    const rv_gguf *gguf;    /* borrowed */
    uint8_t *map;           /* mmap of whole file */
    uint64_t map_len;
    uint64_t fault_bytes;   /* bytes touched by pin ops */
};

int rv_stream_open(rv_stream **out, const rv_gguf *gguf, const rv_stream_cfg *cfg) {
    (void)cfg;
    rv_stream *s = rv_calloc(1, sizeof(rv_stream));
    s->gguf = gguf;

    int fd = open(gguf->path, O_RDONLY);
    if (fd < 0) {
        RV_ERROR("stream: open %s: %s", gguf->path, strerror(errno));
        free(s);
        return -1;
    }
    s->map_len = gguf->file_size;
    s->map = mmap(NULL, s->map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (s->map == MAP_FAILED) {
        RV_ERROR("stream: mmap failed (%s): %s", gguf->path, strerror(errno));
        close(fd);
        free(s);
        return -1;
    }
    close(fd); /* mapping persists after close (POSIX) */

    /* whole-file advice: evictable, not needed as a whole */
#if defined(MADV_RANDOM)
    madvise(s->map, s->map_len, MADV_RANDOM);
#endif
    *out = s;
    return 0;
}

void rv_stream_close(rv_stream *s) {
    if (!s)
        return;
    if (s->map && s->map != MAP_FAILED)
        munmap(s->map, s->map_len);
    free(s);
}

const void *rv_stream_tensor_data(const rv_stream *s, const rv_tensor_info *t) {
    return s->map + t->file_offset;
}

static void advise_range(rv_stream *s, uint64_t off, uint64_t len, int advice) {
    off = (off + 4095) & ~4095ull;             /* page align down */
    uint64_t end = (off + len + 4095) & ~4095ull;
    if (end > s->map_len)
        end = s->map_len;
    if (off >= end)
        return;
    madvise(s->map + off, end - off, advice);
}

void rv_stream_pin_range(rv_stream *s, uint64_t off, uint64_t len) {
    advise_range(s, off, len, MADV_WILLNEED);
    /* touch one byte per page to materialize the mapping and account RSS */
    uint64_t start = off & ~4095ull;
    for (uint64_t p = start; p < off + len; p += 4096) {
        volatile uint8_t sink = s->map[p];
        (void)sink;
        s->fault_bytes += 4096;
    }
}

void rv_stream_unpin_range(rv_stream *s, uint64_t off, uint64_t len) {
    advise_range(s, off, len, MADV_DONTNEED);
}

void rv_stream_pin_tensor(rv_stream *s, const rv_tensor_info *t) {
    rv_stream_pin_range(s, t->file_offset, t->nbytes);
}

void rv_stream_unpin_tensor(rv_stream *s, const rv_tensor_info *t) {
    rv_stream_unpin_range(s, t->file_offset, t->nbytes);
}

uint64_t rv_stream_fault_bytes(rv_stream *s) { return s ? s->fault_bytes : 0; }
