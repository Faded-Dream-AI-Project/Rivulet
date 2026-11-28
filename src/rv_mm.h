/* rivulet - multimodal interface */
#ifndef RV_MM_H
#define RV_MM_H

#include "rv_common.h"
#include "rv_gguf.h"

typedef struct rv_mm rv_mm;

/* load an mmproj file. Supports projector types: idefics3 (SmolVLM2),
 * mlp (moondream2 / llava-1.5). Others -> error at open. */
int  rv_mm_open(rv_mm **out, const char *path);
void rv_mm_close(rv_mm *m);

/* number of output tokens / embedding dim for one image */
uint32_t rv_mm_out_tokens(const rv_mm *m);
uint32_t rv_mm_out_dim(const rv_mm *m);

/* encode image file -> out_embd (rv_mm_out_tokens * rv_mm_out_dim f32) */
int rv_mm_encode(rv_mm *m, const char *image_path, float *out_embd);

#endif
