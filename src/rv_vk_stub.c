/* rivulet - Vulkan stub (used when no Vulkan headers are available).
 *
 * The Makefile swaps this in for src/rv_vk.c on header-less systems.
 * Same interface, always-fail semantics: rv_vk_create logs once and
 * returns NULL, the engine falls back to the CPU path, and --gpu just
 * prints a notice. rv_vk.c is compiled out entirely, so no Vulkan
 * headers are ever required.
 */
#include "rv_vk.h"
#include "rv_log.h"

rv_vk *rv_vk_create(int verbose) {
    (void)verbose;
    RV_INFO("this build has no Vulkan backend (no headers at build time); using CPU");
    return NULL;
}

void rv_vk_destroy(rv_vk *vk) { (void)vk; }

void rv_vk_set_mode(rv_vk *vk, rv_vk_mode mode) { (void)vk; (void)mode; }
rv_vk_mode rv_vk_get_mode(const rv_vk *vk) { (void)vk; return RV_VK_MODE_OFF; }
void rv_vk_set_weight_budget(rv_vk *vk, uint64_t bytes) { (void)vk; (void)bytes; }

void rv_vk_stats(const rv_vk *vk, uint64_t *a, uint64_t *b, uint64_t *c,
                 uint64_t *d, uint64_t *e) {
    (void)vk; (void)a; (void)b; (void)c; (void)d; (void)e;
}

int rv_vk_prefetch(rv_vk *vk, const rv_vk_weight *weights, uint32_t n) {
    (void)vk; (void)weights; (void)n;
    return -1;
}

int rv_vk_matvec_typed(rv_vk *vk, int type, const void *W, uint64_t rows,
                       uint64_t cols, const float *x, float *out, uint64_t nvec) {
    (void)vk; (void)type; (void)W; (void)rows; (void)cols; (void)x; (void)out; (void)nvec;
    return -1;
}

int rv_vk_matvec(rv_vk *vk, const float *W, uint64_t rows, uint64_t cols,
                 const float *x, float *out) {
    (void)vk; (void)W; (void)rows; (void)cols; (void)x; (void)out;
    return -1;
}

int rv_vk_matvec_many(rv_vk *vk, const float *W, uint64_t rows, uint64_t cols,
                      const float *xs, float *outs, uint64_t n) {
    (void)vk; (void)W; (void)rows; (void)cols; (void)xs; (void)outs; (void)n;
    return -1;
}

int rv_vk_matvec_range_begin(rv_vk *vk, int type, const void *W, uint64_t rows,
                             uint64_t cols, const float *x, uint64_t nvec,
                             uint64_t row0, uint64_t row1) {
    (void)vk; (void)type; (void)W; (void)rows; (void)cols; (void)x; (void)nvec;
    (void)row0; (void)row1;
    return -1;
}

int rv_vk_matvec_range_end(rv_vk *vk, float *out, uint64_t out_off,
                           uint64_t row0, uint64_t row1, uint64_t nvec) {
    (void)vk; (void)out; (void)out_off; (void)row0; (void)row1; (void)nvec;
    return -1;
}

const char *rv_vk_device_name(const rv_vk *vk) { (void)vk; return "none"; }
