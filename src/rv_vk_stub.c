/* rivulet - Vulkan stub (used when no Vulkan headers are available).
 *
 * The Makefile swaps this in for src/rv_vk.c on header-less systems.
 * Same interface, always-fail semantics: rv_vk_create logs once and
 * returns NULL, the engine falls back to the CPU path, and --vk just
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

int rv_vk_matvec(rv_vk *vk, const float *w, uint64_t rows, uint64_t cols,
                 const float *x, float *y) {
    (void)vk; (void)w; (void)rows; (void)cols; (void)x; (void)y;
    return -1; /* not built */
}
