/* rivulet - multimodal (vision) support, phase 2
 *
 * Generic mmproj pipeline for the idefics3 projector family (SmolVLM2)
 * and the mlp family (moondream2 / llava-1.5), driven entirely by the
 * mmproj GGUF metadata: no model-specific constants in code.
 *
 * Pipeline (SigLIP-style tower):
 *   image -> resize to image_size -> /255 -> (x-mean)/std per channel
 *   -> conv2d patchify (k=patch_size, stride=patch) + bias
 *   -> + position_embd -> [pre_ln] -> N x (LN1 attn LN2 gelu FFN)
 *   -> post_ln
 *   -> projector:
 *        mlp:      drop CLS, mm.0 -> gelu -> mm.2
 *        idefics3: pixel-shuffle merge (scale_factor) -> mm.model.fc
 *   -> n_out embeddings of projection_dim, injected into the LLM token
 *      stream at the <image> marker position (llama_batch-style external
 *      embeddings).
 *
 * Attention: plain ViT full attention, no mask, scale 1/sqrt(d_head).
 */
#include "rv_mm.h"
#include "rv_log.h"
#include "rv_quants.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
/* we only decode jpg/png/bmp from files - compile out the rest of the
 * stb surface (hdr, gif, psd, pic, pnm, float, callbacks, threads) so
 * most unused functions never exist. The remainder (info/16-bit
 * variants) is third-party single-header surface we can't delete;
 * scope a diagnostics pragma to exactly this include instead of
 * suppressing warnings project-wide. */
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_NO_GIF
#define STBI_NO_PIC
#define STBI_NO_PNM
#define STBI_NO_PSD
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stb_image.h"
#pragma GCC diagnostic pop
#else
#include "stb_image.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int mm_dbg(void) { static int e = -1; if (e < 0) e = getenv("RV_MM_DEBUG") != NULL; return e; }
static void mm_dbg_sum(const char *tag, const float *v, uint64_t n) {
    if (!mm_dbg()) return;
    double s = 0;
    for (uint64_t i = 0; i < n; i++) s += v[i];
    fprintf(stderr, "[mmdbg] %-14s sum = %.6f\n", tag, s);
}

/* ------------------------------------------------------------------ */
/* small helpers */

static void lnorm(float *x, const float *w, const float *b, uint64_t n, float eps) {
    float mu = 0;
    for (uint64_t i = 0; i < n; i++) mu += x[i];
    mu /= (float)n;
    float var = 0;
    for (uint64_t i = 0; i < n; i++) var += (x[i] - mu) * (x[i] - mu);
    var /= (float)n;
    float isd = 1.0f / sqrtf(var + eps);
    for (uint64_t i = 0; i < n; i++)
        x[i] = (x[i] - mu) * isd * w[i] + b[i];
}

static void softmax_inplace(float *x, uint64_t n) {
    float mx = x[0];
    for (uint64_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float s = 0;
    for (uint64_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); s += x[i]; }
    for (uint64_t i = 0; i < n; i++) x[i] /= s;
}

static float gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

/* bilinear resize with Pillow-style antialias-free mapping
 * (align_corners=false, half-pixel centers). Good enough for 512x512
 * square sources; matches llama.cpp's non-torch bilinear closely. */
static void resize_bilinear(const unsigned char *src, int sw, int sh,
                            unsigned char *dst, int dw, int dh) {
    float sx = (float)sw / dw, sy = (float)sh / dh;
    for (int y = 0; y < dh; y++) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int y0 = (int)floorf(fy); if (y0 < 0) y0 = 0; if (y0 > sh - 2) y0 = sh - 2;
        float wy = fy - y0; if (wy < 0) wy = 0; if (wy > 1) wy = 1;
        for (int x = 0; x < dw; x++) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int x0 = (int)floorf(fx); if (x0 < 0) x0 = 0; if (x0 > sw - 2) x0 = sw - 2;
            float wx = fx - x0; if (wx < 0) wx = 0; if (wx > 1) wx = 1;
            for (int c = 0; c < 3; c++) {
                float a = src[(y0 * sw + x0) * 3 + c];
                float b = src[(y0 * sw + x0 + 1) * 3 + c];
                float d = src[((y0 + 1) * sw + x0) * 3 + c];
                float e = src[((y0 + 1) * sw + x0 + 1) * 3 + c];
                float top = a + (b - a) * wx;
                float bot = d + (e - d) * wx;
                dst[(y * dw + x) * 3 + c] = (unsigned char)(top + (bot - top) * wy + 0.5f);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* mmproj context */

struct rv_mm {
    rv_gguf gg;
    /* hparams */
    uint32_t image_size, patch_size, n_embd, n_ff, n_blk, n_head, proj_dim;
    uint32_t scale_factor;      /* idefics3 pixel shuffle */
    float mean[3], std[3];
    float ln_eps;
    int use_gelu;
    char projector_type[32];

    /* tensors we use (borrowed from gg) */
    const rv_tensor_info *patch_w, *patch_b, *pos, *pre_ln_w, *pre_ln_b;
    const rv_tensor_info *post_ln_w, *post_ln_b, *cls;
    const rv_tensor_info *fc_w, *mm0_w, *mm2_w;      /* idefics3 / mlp */
    const rv_tensor_info *mm0_b, *mm2_b;

    /* per-layer tensor pointers */
    struct {
        const rv_tensor_info *ln1_w, *ln1_b, *ln2_w, *ln2_b;
        const rv_tensor_info *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
        const rv_tensor_info *up_w, *up_b, *dn_w, *dn_b;
    } blk[64];

    /* loaded F32 weights for the whole projector+tower? No - stream from
     * mmap like the LLM. We read tensor data lazily through the gguf mmap
     * (mmproj files are small; simplest correct path is direct reads). */
    float *scratch;      /* dequant staging for one tensor at a time */
    uint64_t scratch_elems;
};

/* dequant a whole tensor to f32 by reading bytes from the gguf file */
static const float *tensor_f32(rv_mm *m, const rv_tensor_info *t) {
    uint64_t elems = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) elems *= t->dim[d];
    if (m->scratch_elems < elems) {
        free(m->scratch);
        m->scratch = malloc(elems * sizeof(float));
        m->scratch_elems = elems;
    }
    FILE *tf = fopen(m->gg.path, "rb");
    if (!tf) return NULL;
    if (t->type == RV_TENSOR_F32) {
        fseek(tf, (long)t->file_offset, SEEK_SET);
        size_t got = fread(m->scratch, 4, elems, tf);
        (void)got;
        fclose(tf);
        return m->scratch;
    }
    uint64_t bs, bb;
    rv_quant_shape(t->type, &bs, &bb);
    uint64_t nblk = (elems + bs - 1) / bs;
    unsigned char *raw = malloc(nblk * bb);
    fseek(tf, (long)t->file_offset, SEEK_SET);
    size_t got = fread(raw, 1, nblk * bb, tf);
    (void)got;
    fclose(tf);
    rv_dequant_row(t->type, raw, m->scratch, nblk * bs);
    free(raw);
    return m->scratch;
}

static uint64_t tensor_nbytes_f32(const rv_tensor_info *t) {
    uint64_t elems = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) elems *= t->dim[d];
    return elems * sizeof(float);
}

/* read + dequant a tensor into caller-provided f32 buffer */
static int read_tensor_f32(rv_mm *m, const rv_tensor_info *t, float *dst) {
    uint64_t elems = 1;
    for (uint32_t d = 0; d < t->n_dims; d++) elems *= t->dim[d];
    FILE *tf = fopen(m->gg.path, "rb");
    if (!tf) return -1;
    if (t->type == RV_TENSOR_F32) {
        fseek(tf, (long)t->file_offset, SEEK_SET);
        if (fread(dst, 4, elems, tf) != elems) { fclose(tf); return -1; }
        fclose(tf);
        return 0;
    }
    uint64_t bs, bb;
    rv_quant_shape(t->type, &bs, &bb);
    uint64_t nblk = (elems + bs - 1) / bs;
    unsigned char *raw = malloc(nblk * bb);
    fseek(tf, (long)t->file_offset, SEEK_SET);
    if (fread(raw, 1, nblk * bb, tf) != nblk * bb) { free(raw); fclose(tf); return -1; }
    fclose(tf);
    rv_dequant_row(t->type, raw, dst, nblk * bs);
    free(raw);
    return 0;
}

/* matmul y = W x + b ; W gguf dims (cols=ne0 inner, rows=ne1) f32 */
static void lin(const float *W, const float *b, const float *x, float *y,
                uint64_t rows, uint64_t cols) {
    for (uint64_t r = 0; r < rows; r++) {
        const float *wr = W + r * cols;
        float acc = 0;
        for (uint64_t c = 0; c < cols; c++)
            acc += wr[c] * x[c];
        y[r] = acc + (b ? b[r] : 0.0f);
    }
}

int rv_mm_open(rv_mm **out, const char *path) {
    rv_mm *m = calloc(1, sizeof(*m));
    if (rv_gguf_open(&m->gg, path) != 0) {
        RV_ERROR("mmproj: cannot open %s", path);
        free(m);
        return -1;
    }
    rv_gguf *g = &m->gg;
    m->image_size = rv_gguf_get_u32(g, "clip.vision.image_size", 0);
    m->patch_size = rv_gguf_get_u32(g, "clip.vision.patch_size", 0);
    m->n_embd = rv_gguf_get_u32(g, "clip.vision.embedding_length", 0);
    m->n_ff = rv_gguf_get_u32(g, "clip.vision.feed_forward_length", 0);
    m->n_blk = rv_gguf_get_u32(g, "clip.vision.block_count", 0);
    m->n_head = rv_gguf_get_u32(g, "clip.vision.attention.head_count", 0);
    m->proj_dim = rv_gguf_get_u32(g, "clip.vision.projection_dim", 0);
    m->scale_factor = rv_gguf_get_u32(g, "clip.vision.projector.scale_factor", 0);
    m->ln_eps = rv_gguf_get_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    m->use_gelu = rv_gguf_get_bool(g, "clip.use_gelu", false);
    const char *pt = rv_gguf_get_str(g, "clip.projector_type", "");
    snprintf(m->projector_type, sizeof m->projector_type, "%s", pt);

    /* mean/std arrays */
    {
        uint64_t nn;
        const float *arr = rv_gguf_get_f32_array(g, "clip.vision.image_mean", &nn);
        if (arr && nn >= 3) { m->mean[0]=arr[0]; m->mean[1]=arr[1]; m->mean[2]=arr[2]; }
        else { m->mean[0]=m->mean[1]=m->mean[2]=0.5f; }
        arr = rv_gguf_get_f32_array(g, "clip.vision.image_std", &nn);
        if (arr && nn >= 3) { m->std[0]=arr[0]; m->std[1]=arr[1]; m->std[2]=arr[2]; }
        else { m->std[0]=m->std[1]=m->std[2]=0.5f; }
    }

    /* resolve tensors */
    m->patch_w = rv_gguf_tensor(g, "v.patch_embd.weight");
    m->patch_b = rv_gguf_tensor(g, "v.patch_embd.bias");
    m->pos = rv_gguf_tensor(g, "v.position_embd.weight");
    m->pre_ln_w = rv_gguf_tensor(g, "v.pre_ln.weight");
    m->pre_ln_b = rv_gguf_tensor(g, "v.pre_ln.bias");
    m->post_ln_w = rv_gguf_tensor(g, "v.post_ln.weight");
    m->post_ln_b = rv_gguf_tensor(g, "v.post_ln.bias");
    m->cls = rv_gguf_tensor(g, "v.class_embd");
    m->fc_w = rv_gguf_tensor(g, "mm.model.fc.weight");     /* idefics3 */
    m->mm0_w = rv_gguf_tensor(g, "mm.0.weight");           /* mlp */
    m->mm0_b = rv_gguf_tensor(g, "mm.0.bias");
    m->mm2_w = rv_gguf_tensor(g, "mm.2.weight");
    m->mm2_b = rv_gguf_tensor(g, "mm.2.bias");

    for (uint32_t i = 0; i < m->n_blk && i < 64; i++) {
        char n[96];
#define T(dst, fmt) m->blk[i].dst = rv_gguf_tensor(g, (snprintf(n, sizeof n, fmt, i), n))
        T(ln1_w, "v.blk.%u.ln1.weight");   T(ln1_b, "v.blk.%u.ln1.bias");
        T(ln2_w, "v.blk.%u.ln2.weight");   T(ln2_b, "v.blk.%u.ln2.bias");
        T(q_w, "v.blk.%u.attn_q.weight");  T(q_b, "v.blk.%u.attn_q.bias");
        T(k_w, "v.blk.%u.attn_k.weight");  T(k_b, "v.blk.%u.attn_k.bias");
        T(v_w, "v.blk.%u.attn_v.weight");  T(v_b, "v.blk.%u.attn_v.bias");
        T(o_w, "v.blk.%u.attn_out.weight");T(o_b, "v.blk.%u.attn_out.bias");
        T(up_w, "v.blk.%u.ffn_up.weight"); T(up_b, "v.blk.%u.ffn_up.bias");
        T(dn_w, "v.blk.%u.ffn_down.weight");T(dn_b, "v.blk.%u.ffn_down.bias");
#undef T
    }

    if (!m->patch_w || !m->pos) {
        RV_ERROR("mmproj: missing patch/pos embeddings (unsupported projector?)");
        rv_mm_close(m);
        return -1;
    }
    if (strcmp(pt, "idefics3") != 0 && strcmp(pt, "mlp") != 0) {
        RV_ERROR("mmproj: projector '%s' not yet supported (have: idefics3, mlp)", pt);
        rv_mm_close(m);
        return -1;
    }
    *out = m;
    return 0;
}

void rv_mm_close(rv_mm *m) {
    if (!m) return;
    rv_gguf_close(&m->gg);
    free(m->scratch);
    free(m);
}

uint32_t rv_mm_out_tokens(const rv_mm *m) {
    uint32_t g = m->image_size / m->patch_size;
    if (strcmp(m->projector_type, "idefics3") == 0)
        return (g / m->scale_factor) * (g / m->scale_factor);
    return g * g; /* mlp: patches only (CLS dropped) */
}

uint32_t rv_mm_out_dim(const rv_mm *m) { return m->proj_dim; }

/* ------------------------------------------------------------------ */
/* encode */

int rv_mm_encode(rv_mm *m, const char *image_path, float *out_embd /* n_out*proj_dim */) {
    int w, h, ch;
    unsigned char *img = NULL;
    int synthetic_gray = strcmp(image_path, "gray") == 0;
    if (synthetic_gray) {
        w = h = (int)m->image_size;
        img = malloc((size_t)w * h * 3);
        memset(img, 128, (size_t)w * h * 3); /* ~0.5 */
    } else {
        img = stbi_load(image_path, &w, &h, &ch, 3);
    }
    if (!img) {
        RV_ERROR("mm: cannot load image %s", image_path);
        return -1;
    }
    const uint32_t S = m->image_size, P = m->patch_size;
    const uint32_t G = S / P;                 /* patches per side */
    const uint32_t E = m->n_embd;

    /* resize */
    unsigned char *res = img;
    if (!synthetic_gray && ((uint32_t)w != S || (uint32_t)h != S)) {
        res = malloc(S * S * 3);
        resize_bilinear(img, w, h, res, (int)S, (int)S);
        stbi_image_free(img);
    }

    /* normalize into channel-planar f32 */
    float *planar = malloc(S * S * 3 * sizeof(float));
    for (uint32_t y = 0; y < S; y++)
        for (uint32_t x = 0; x < S; x++)
            for (int c = 0; c < 3; c++) {
                if (synthetic_gray) {
                    /* llama-mtmd-debug synthetic inputs are already
                     * pre-normalized: feed the raw value through */
                    planar[((size_t)c * S + y) * S + x] = 0.5f;
                } else {
                    float v = res[((size_t)y * S + x) * 3 + c] / 255.0f;
                    planar[((size_t)c * S + y) * S + x] = (v - m->mean[c]) / m->std[c];
                }
            }
    if (res != img) free(res);
    if (getenv("RV_MM_DEBUG")) {
        double s = 0;
        for (uint32_t i = 0; i < S * S * 3; i++) s += planar[i];
        fprintf(stderr, "[mmdbg] planar sum = %.6f\n", s);
    }

    /* conv2d patchify: weight GGUF dims [kW,kH,Cin,Cout] (ne order) ->
     * element (cout,cin,ky,kx) at cout*(P*P*3) + cin*(P*P) + ky*P + kx.
     * NOTE: kw/kb must live in dedicated buffers - tensor_f32() returns
     * a shared scratch that would alias. */
    float *kw = malloc(tensor_nbytes_f32(m->patch_w));
    read_tensor_f32(m, m->patch_w, kw);
    float *kb = NULL;
    if (m->patch_b) {
        kb = malloc(tensor_nbytes_f32(m->patch_b));
        read_tensor_f32(m, m->patch_b, kb);
    }
    uint32_t n_tok = G * G;
    float *x = malloc((n_tok + 1) * E * sizeof(float)); /* +1 for CLS slot */
    for (uint32_t py = 0; py < G; py++)
        for (uint32_t px = 0; px < G; px++) {
            float *dst = x + ((size_t)py * G + px) * E;
            for (uint32_t e = 0; e < E; e++) {
                float acc = kb ? kb[e] : 0;
                const float *kbase = kw + ((size_t)e * P * P * 3);
                for (int c = 0; c < 3; c++)
                    for (uint32_t ky = 0; ky < P; ky++)
                        for (uint32_t kx = 0; kx < P; kx++)
                            acc += kbase[(size_t)c * P * P + ky * P + kx] *
                                   planar[(((size_t)c * S) + py * P + ky) * S + px * P + kx];
                dst[e] = acc;
            }
        }
    free(planar);
    mm_dbg_sum("patch_bias", x, (uint64_t)n_tok * E);

    free(kw); free(kb);

    /* position embedding: pos dims (E, n_pos) row-major: token i at i*E */
    {
        const float *pw = tensor_f32(m, m->pos);
        for (uint32_t i = 0; i < n_tok; i++)
            for (uint32_t e = 0; e < E; e++)
                x[i * E + e] += pw[i * E + e];
    }

    mm_dbg_sum("pos_embed", x, (uint64_t)n_tok * E);
    /* pre-LN if present (SigLIP usually none; llava CLIP has it) */
    if (m->pre_ln_w) {
        const float *w = tensor_f32(m, m->pre_ln_w);
        const float *b = m->pre_ln_b ? tensor_f32(m, m->pre_ln_b) : NULL;
        for (uint32_t i = 0; i < n_tok; i++)
            lnorm(x + i * E, w, b, E, m->ln_eps);
    }

    /* transformer blocks (two-pass per block: all QKV first, then
     * bidirectional attention - ViT is non-causal; plus per-block weight
     * caching so tensors are read from disk once per block, not per token) */
    const uint32_t hd = E / m->n_head;
    float *qall = malloc((size_t)n_tok * E * sizeof(float));
    float *kall = malloc((size_t)n_tok * E * sizeof(float));
    float *vall = malloc((size_t)n_tok * E * sizeof(float));
    float *att = malloc(n_tok * sizeof(float));
    float *ff = malloc(m->n_ff * sizeof(float));
    float *tmp = malloc(E * sizeof(float));
    float *oproj = malloc(E * sizeof(float));
    float *xn = malloc(E * sizeof(float));   /* ln output, residual stays in x */
    /* per-block weight cache */
    float *w_ln1=NULL,*w_ln2=NULL,*b_ln1=NULL,*b_ln2=NULL;
    float *w_q=NULL,*w_k=NULL,*w_v=NULL,*w_o=NULL;
    float *b_q=NULL,*b_k=NULL,*b_v=NULL,*b_o=NULL;
    float *w_up=NULL,*w_dn=NULL,*b_up=NULL,*b_dn=NULL;
    float *cw, *cb;
    for (uint32_t bl = 0; bl < m->n_blk; bl++) {
        /* load weights once (dedicated buffers, not the shared scratch) */
        #define LDW(dst, t) do { \
            free(dst); dst = NULL; \
            if ((t)) { \
                uint64_t nb_ = tensor_nbytes_f32(t); \
                dst = malloc(nb_ ? nb_ : 4); \
                if (read_tensor_f32(m, (t), dst) != 0) { free(dst); dst = NULL; } \
            } \
        } while (0)
        LDW(w_ln1, m->blk[bl].ln1_w); LDW(b_ln1, m->blk[bl].ln1_b);
        LDW(w_ln2, m->blk[bl].ln2_w); LDW(b_ln2, m->blk[bl].ln2_b);
        LDW(w_q, m->blk[bl].q_w); LDW(b_q, m->blk[bl].q_b);
        LDW(w_k, m->blk[bl].k_w); LDW(b_k, m->blk[bl].k_b);
        LDW(w_v, m->blk[bl].v_w); LDW(b_v, m->blk[bl].v_b);
        LDW(w_o, m->blk[bl].o_w); LDW(b_o, m->blk[bl].o_b);
        /* ffn up/down tensors are NAME-SWAPPED in this mmproj family
         * (llama.cpp: "ffn up/down are swapped"): up_w holds the DOWN
         * tensor (3072->768) and dn_w holds the UP tensor (768->3072).
         * Swap them at load so w_up is the real up projection. */
        LDW(w_up, m->blk[bl].dn_w); LDW(b_up, m->blk[bl].dn_b);
        LDW(w_dn, m->blk[bl].up_w); LDW(b_dn, m->blk[bl].up_b);
        /* pass 1: ln1 + q/k/v for every token. Normalize into xn -
         * the residual stream x must NOT be overwritten. */
        for (uint32_t i = 0; i < n_tok; i++) {
            memcpy(xn, x + i * E, E * sizeof(float));
            lnorm(xn, w_ln1, b_ln1, E, m->ln_eps);
            if (bl == 0 && i == 0) mm_dbg_sum("inp_normed", xn, E);
            lin(w_q, b_q, xn, qall + (size_t)i * E, E, E);
            lin(w_k, b_k, xn, kall + (size_t)i * E, E, E);
            lin(w_v, b_v, xn, vall + (size_t)i * E, E, E);
        }
        if (bl == 0) {
            mm_dbg_sum("Q", qall, (uint64_t)n_tok * E);
            mm_dbg_sum("K", kall, (uint64_t)n_tok * E);
            mm_dbg_sum("V", vall, (uint64_t)n_tok * E);
        }
        /* pass 2: bidirectional attention + out proj + residual */
        for (uint32_t i = 0; i < n_tok; i++) {
            for (uint32_t h = 0; h < m->n_head; h++) {
                const float *qh = qall + (size_t)i * E + h * hd;
                for (uint32_t j = 0; j < n_tok; j++) {
                    const float *kh = kall + (size_t)j * E + h * hd;
                    float s = 0;
                    for (uint32_t d = 0; d < hd; d++) s += qh[d] * kh[d];
                    att[j] = s / sqrtf((float)hd);
                }
                softmax_inplace(att, n_tok);
                float *oh = tmp + h * hd;
                for (uint32_t d = 0; d < hd; d++) oh[d] = 0;
                for (uint32_t j = 0; j < n_tok; j++) {
                    const float *vh = vall + (size_t)j * E + h * hd;
                    float wgt = att[j];
                    for (uint32_t d = 0; d < hd; d++) oh[d] += wgt * vh[d];
                }
            }
            if (bl == 0 && i == 0) mm_dbg_sum("kqv_tok0", tmp, E);
            lin(w_o, b_o, tmp, oproj, E, E);
            if (bl == 0 && i == 0) mm_dbg_sum("attnout_tok0", oproj, E);
            for (uint32_t e = 0; e < E; e++) x[i * E + e] += oproj[e];
        }
        if (bl == 0) mm_dbg_sum("ffn_inp", x, (uint64_t)n_tok * E);
        /* pass 3: ln2 + gelu FFN + residual. NOTE: llama.cpp swaps
         * ffn_up/ffn_down names for this arch (load warning "ffn up/down
         * are swapped"): the tensor NAMED ffn_down is actually the UP
         * projection (768->3072) and vice versa - see oracle trace:
         * ffn_up-0 = MUL_MAT(v.blk.0.ffn_down.weight{768,3072}, ...) */
        for (uint32_t i = 0; i < n_tok; i++) {
            memcpy(xn, x + i * E, E * sizeof(float));
            lnorm(xn, w_ln2, b_ln2, E, m->ln_eps);
            if (bl == 0 && i == 0) mm_dbg_sum("ffn_inp_norm", xn, E);
            /* w_up holds the ffn_down tensor (swapped): dims
             * (768, 3072) -> 3072 rows x 768 cols = up proj */
            lin(w_up, b_up, xn, ff, m->n_ff, E);
            if (bl == 0 && i == 0) mm_dbg_sum("ffn_up", ff, m->n_ff);
            for (uint32_t f = 0; f < m->n_ff; f++) ff[f] = gelu(ff[f]);
            lin(w_dn, b_dn, ff, tmp, E, m->n_ff);
            for (uint32_t e = 0; e < E; e++) x[i * E + e] += tmp[e];
        }
        if (bl == 0 || bl == 1) mm_dbg_sum("layer_out", x, (uint64_t)n_tok * E);
    }
    free(qall); free(kall); free(vall); free(att); free(ff); free(tmp); free(oproj); free(xn);
    free(w_ln1); free(w_ln2); free(b_ln1); free(b_ln2);
    free(w_q); free(w_k); free(w_v); free(w_o);
    free(b_q); free(b_k); free(b_v); free(b_o);
    free(w_up); free(w_dn); free(b_up); free(b_dn);
    (void)cw; (void)cb;

    /* post_ln (dedicated buffers - tensor_f32 aliases!) */
    if (m->post_ln_w) {
        float *w = malloc(tensor_nbytes_f32(m->post_ln_w));
        read_tensor_f32(m, m->post_ln_w, w);
        float *b = NULL;
        if (m->post_ln_b) {
            b = malloc(tensor_nbytes_f32(m->post_ln_b));
            read_tensor_f32(m, m->post_ln_b, b);
        }
        for (uint32_t i = 0; i < n_tok; i++)
            lnorm(x + i * E, w, b, E, m->ln_eps);
        mm_dbg_sum("post_ln", x, (uint64_t)n_tok * E);
        free(w); free(b);
    }

    /* projector */
    if (strcmp(m->projector_type, "idefics3") == 0) {
        /* pixel shuffle - simulate the exact ggml op chain from
         * llama.cpp build_patch_merge_permute (reshape is a no-op on
         * flat data; permute is an index remap; cont is a copy):
         *   cur  : (E, G, G)            [tokens: t = y*G + x]
         *   rs1  : (E*sf, G/sf, G)      view
         *   pm1  : (E*sf, G, G/sf)      permute(0,2,1)
         *   c1   : (E*sf*sf, G/sf, G/sf) cont_3d
         *   pm2  : (E*sf*sf, G/sf, G/sf) permute(0,2,1)
         *   out  : (E*sf*sf, (G/sf)^2)  cont_2d
         * We walk the OUTPUT and pull from the source via inverted
         * index arithmetic done step by step (no closed form - each
         * ggml op inverted separately, mirroring the numpy simulation
         * that was verified against the oracle trace). */
        const uint32_t sf = m->scale_factor;
        const uint32_t Gs = G / sf;
        const uint32_t Es = E * sf * sf;
        const uint32_t Eh = E * sf;
        /* output: out[(b*Gs + a)*Es + q] where pm2 dims are (q, a, b)
         * after permute(0,2,1) of c1 dims (q, b, a)...
         * Walk: out flat p -> pm2 coords -> c1 coords -> pm1 coords ->
         * rs1/cur coords -> source element. */
        float *sh = malloc((size_t)Gs * Gs * Es * sizeof(float));
        for (uint64_t p = 0; p < (uint64_t)Gs * Gs * Es; p++) {
            /* out cont_2d of pm2 (Es, Gs*Gs): pm2 flat p
             * pm2 dims (Es, Gs, Gs) row-major: p = q + a*Es + b*Es*Gs */
            uint32_t q = p % Es;
            uint32_t a = (p / Es) % Gs;
            uint32_t b = (p / Es) / Gs;
            /* pm2 = permute(0,2,1) of c1: pm2(q, a, b) = c1(q, b, a)
             * c1 flat = q + b*Es + a*Es*Gs (c1 dims (Es, Gs, Gs)) */
            uint64_t c1p = q + (uint64_t)b * Es + (uint64_t)a * Es * Gs;
            /* c1 = cont_3d(pm1, Es, Gs, Gs): c1 flat == pm1 flat
             * pm1 dims (Eh, G, Gs): flat = d + y*Eh + xi*Eh*G */
            uint32_t d = c1p % Eh;
            uint32_t y = (c1p / Eh) % G;
            uint32_t xi = (c1p / Eh) / G;
            /* pm1 = permute(0,2,1) of rs1: pm1(d, y, xi) = rs1(d, xi, y)
             * rs1 dims (Eh, Gs, G): flat = d + xi*Eh + y*Eh*Gs
             * rs1 is a reshape of cur (E, G, G): flat = e + x*E + y2*E*G
             * with d = s*E + e, xi = x/sf grouping:
             *   d + xi*Eh + y*Eh*Gs = (s*E+e) + (xi*sf)*E + y*G*E
             *   => x = xi*sf + s, token t = y*G + x, channel e */
            uint32_t s = d / E, e = d % E;
            uint32_t xg = xi * sf + s;
            uint32_t t = y * G + xg;
            sh[p] = x[(size_t)t * E + e];
        }
        /* fc: (proj_dim=576? no: fc dims (12288, 576): rows=12288? we
         * need y = W x with W (out=proj_dim? ) - gguf (ne0=576 inner,
         * ne1=12288 rows) BUT llama.cpp transposes fc before mul_mat;
         * effective: out[e] = sum_i W[i, e] * in[i], W layout (12288
         * rows of 576) meaning in=12288 -> out=576 via W^T */
        /* fc.weight GGUF ne=[12288,576]: ne0=12288 inner (K), ne1=576
         * rows (M). ggml mul_mat: out[m,t] = sum_k W[m*12288 + k]*x[k].
         * i.e. row m of 12288 - NOT 12288 rows of 576. */
        float *W = malloc(tensor_nbytes_f32(m->fc_w));
        read_tensor_f32(m, m->fc_w, W);
        for (uint32_t t = 0; t < Gs * Gs; t++) {
            const float *xt = sh + (size_t)t * Es;
            float *yt = out_embd + (size_t)t * m->proj_dim;
            for (uint32_t e = 0; e < m->proj_dim; e++) {
                const float *wrow = W + (size_t)e * Es;
                float acc = 0;
                for (uint32_t i = 0; i < Es; i++)
                    acc += wrow[i] * xt[i];
                yt[e] = acc;
            }
        }
        free(W);
        free(sh);
    } else {
        /* mlp: drop CLS (we never added it), mm.0 -> gelu -> mm.2 */
        const float *w0 = tensor_f32(m, m->mm0_w);
        const float *b0 = m->mm0_b ? tensor_f32(m, m->mm0_b) : NULL;
        const float *w2 = tensor_f32(m, m->mm2_w);
        const float *b2 = m->mm2_b ? tensor_f32(m, m->mm2_b) : NULL;
        uint64_t r0 = m->mm0_w->dim[1], c0 = m->mm0_w->dim[0];
        uint64_t r2 = m->mm2_w->dim[1], c2 = m->mm2_w->dim[0];
        float *mid = malloc(r0 * sizeof(float));
        for (uint32_t t = 0; t < n_tok; t++) {
            lin(w0, b0, x + (size_t)t * E, mid, r0, c0);
            for (uint64_t i = 0; i < r0; i++) mid[i] = gelu(mid[i]);
            lin(w2, b2, mid, out_embd + (size_t)t * m->proj_dim, r2, c2);
        }
        free(mid);
    }

    free(x);
    return 0;
}
