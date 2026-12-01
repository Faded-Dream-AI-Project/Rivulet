/* rivulet - model implementation */
#include "rv_model.h"
#include "rv_quants.h"
#include "rv_pool.h"
#include "rv_log.h"
#include "rv_vk.h"

#include <math.h>

rv_pool *g_rv_pool = NULL;

struct rv_model {
    rv_gguf gguf;
    rv_stream *stream;
    rv_tokenizer *tok;
    rv_pool *pool;
    rv_hparams hp;
    rv_arch arch;
    char arch_name[32];
    rv_layer_tensors *layers;
    const rv_tensor_info *tok_embd;
    const rv_tensor_info *out_norm;
    const rv_tensor_info *out_w;     /* may be NULL (tied embeddings) */

    /* optional custom RoPE frequency factors (rope_freqs.weight, f32,
     * head_dim/2 entries).  Llama 3.x GGUFs bake the llama3 scaling
     * ramp here; without it the model produces garbage at any position. */
    float   *rope_freqs;
    uint32_t n_rope_freqs;

    /* runtime state */
    float *x;            /* hidden state [hidden] */
    float *xb;           /* normed [hidden] */
    float *q, *k, *v;    /* projections */
    float *att;          /* attention scores [n_heads * ctx] */
    float *ffn_gate, *ffn_up, *ffn_down_out;
    float *logits;

    /* kv cache [kv_layers][max_ctx][n_kv_heads][head_dim].
     * Only layers that use full attention get a slot (qwen35 has hybrid
     * layers whose KV cache would otherwise waste gigabytes). */
    float *kv_k, *kv_v;
    int32_t *kv_layer_index;   /* layer -> kv slot, -1 if no cache */
    uint32_t kv_layers;
    uint64_t kv_layer_stride_k, kv_layer_stride_v;
    uint64_t kv_pos;        /* absolute position of the next write (info) */
    uint64_t kv_start;      /* absolute position stored in physical slot 0 */

    /* --- qwen35 hybrid linear-attention state ------------------------- */
    int32_t *lin_layer_index;  /* layer -> ssm slot, -1 if full attention */
    uint32_t n_linear;
    float *ssm_state;          /* [n_linear][nv][hv][hv] recurrence state */
    float *ssm_conv;           /* [n_linear][d_conv-1][conv_dim] history */
    uint64_t ssm_state_stride; /* floats per linear slot */
    uint64_t ssm_conv_stride;  /* floats per linear slot */

    /* qwen35 scratch */
    float *qgate;              /* full-attn q|gate projection (2*nq*hd) */
    float *attn_gate;          /* gate half (nq*hd) */
    float *lin_qkv;            /* linear q|k|v projection (conv_dim) */
    float *lin_z;              /* linear value gate (value_dim) */
    float *lin_alpha, *lin_beta; /* per value head */
    float *lin_conv;           /* conv+silu output (conv_dim) */
    float *lin_out;            /* delta-net output (value_dim) */
    float *lin_delta;          /* per-head row scratch (hv) */

    /* streaming ring */
    uint32_t resident_layers;   /* ring size */
    int32_t *ring;              /* layer ids currently pinned, LRU order */
    uint32_t ring_n;

    /* batch (prompt ingest) buffers */
    uint64_t bat_cap;
    float *bat_x, *bat_xb, *bat_q, *bat_k, *bat_v;
    uint64_t bat_ffn_cap;
    float *bat_g, *bat_u;

    /* scratch for matvec x quant */
    uint64_t scratch_elems;
    float *scratch;

    rv_vk *vk;              /* optional compute offload (NULL on CPU-only builds) */
    rv_vk_mode vk_mode;     /* OFF / GPU / HYBRID */
    float vk_split;         /* hybrid: fraction of rows on the GPU */

    uint64_t peak_rss;
    int verbose;
};

/* ------------------------------------------------------------------------ */
static int tget(rv_model *m, const char *name, const rv_tensor_info **out) {
    *out = rv_gguf_tensor(&m->gguf, name);
    return *out ? 0 : -1;
}

/* Map GGUF general.architecture strings onto a small set of layout
 * families.  qwen2/qwen3/llama/mistral/yi all use the same tensor naming
 * (blk.N.attn_... and blk.N.ffn_...) and the same SwiGLU/RMSNorm/GQA forward; they
 * differ only in RoPE pairing and (qwen3) per-head Q/K normalisation.
 * Unknown families are rejected loudly instead of silently producing
 * garbage from a different tensor layout. */
static int arch_from_name(const char *a, rv_arch *out) {
    if (strcmp(a, "qwen2") == 0)            *out = RV_ARCH_QWEN2;
    else if (strcmp(a, "qwen3") == 0)       *out = RV_ARCH_QWEN3;
    else if (strcmp(a, "llama") == 0)       *out = RV_ARCH_LLAMA;
    else if (strcmp(a, "mistral") == 0)     *out = RV_ARCH_MISTRAL;
    else if (strcmp(a, "yi") == 0)          *out = RV_ARCH_YI;
    else if (strcmp(a, "qwen35") == 0)      *out = RV_ARCH_QWEN35;
    else return -1;
    return 0;
}

static int load_hparams(rv_model *m) {
    const char *arch = rv_gguf_get_str(&m->gguf, "general.architecture", "");
    if (arch_from_name(arch, &m->arch) != 0) {
        RV_ERROR("unsupported architecture '%s' (supported: qwen2, qwen3, "
                 "llama, mistral, yi, qwen35)", arch);
        return -1;
    }
    snprintf(m->arch_name, sizeof m->arch_name, "%s", arch);
    const char *a = arch;
    char key[128];
    rv_hparams *hp = &m->hp;

#define GETU(kname, dst) \
    do { snprintf(key, sizeof key, "%s." kname, a); (dst) = rv_gguf_get_u32(&m->gguf, key, (dst)); } while (0)
#define GETF(kname, dst) \
    do { snprintf(key, sizeof key, "%s." kname, a); (dst) = rv_gguf_get_f32(&m->gguf, key, (dst)); } while (0)

    GETU("block_count", hp->n_layers);
    GETU("embedding_length", hp->hidden);
    GETU("feed_forward_length", hp->ffn);
    GETU("attention.head_count", hp->n_heads);
    GETU("attention.head_count_kv", hp->n_kv_heads);
    hp->head_dim = hp->head_dim ? hp->head_dim : hp->hidden / hp->n_heads;
    GETU("attention.key_length", hp->head_dim);
    hp->vocab = 0;
    GETU("vocab_size", hp->vocab);
    GETF("rope.freq_base", hp->rope_base);
    if (hp->rope_base == 0)
        hp->rope_base = 10000.0f;
    GETF("attention.layer_norm_rms_epsilon", hp->rms_eps);
    if (hp->rms_eps == 0)
        hp->rms_eps = 1e-5f;
    GETU("context_length", hp->ctx_train);

    const int is_qwen35 = (m->arch == RV_ARCH_QWEN35);
    if (is_qwen35) {
        GETU("ssm.conv_kernel", hp->ssm_d_conv);
        GETU("ssm.inner_size", hp->ssm_d_inner);
        GETU("ssm.state_size", hp->ssm_d_state);
        GETU("ssm.time_step_rank", hp->ssm_dt_rank);
        GETU("ssm.group_count", hp->ssm_n_group);
        GETU("full_attention_interval", hp->full_attn_interval);
        GETU("rope.dimension_count", hp->n_rot);
        if (hp->full_attn_interval == 0)
            hp->full_attn_interval = 4;
        if (hp->n_rot == 0)
            hp->n_rot = hp->head_dim;
        /* The MTP/NextN draft block is stored as one extra decoder layer
         * after the trunk.  We do not implement speculative decoding yet,
         * so drop it from the executed stack (block_count includes it). */
        uint32_t nextn = rv_gguf_get_u32(&m->gguf, "qwen35.nextn_predict_layers", 0);
        if (nextn < hp->n_layers)
            hp->n_layers -= nextn;
        if (hp->ssm_d_conv < 1 || hp->ssm_d_state == 0 ||
            hp->ssm_dt_rank == 0 || hp->ssm_n_group == 0 ||
            hp->ssm_d_inner == 0) {
            RV_ERROR("qwen35: incomplete SSM hyperparameters");
            return -1;
        }
        RV_INFO("qwen35 hybrid: %u trunk layers, %u full-attn every %u; "
                "ssm conv=%u inner=%u state=%u v_heads=%u k_heads=%u rope=%u",
                hp->n_layers, hp->n_layers, hp->full_attn_interval,
                hp->ssm_d_conv, hp->ssm_d_inner, hp->ssm_d_state,
                hp->ssm_dt_rank, hp->ssm_n_group, hp->n_rot);
    }

    /* Allocate the KV cache for the requested window, but never beyond
     * the model's training context (we have no rope-scaling override). */
    if (hp->max_ctx == 0)
        hp->max_ctx = hp->ctx_train ? hp->ctx_train : RV_DEFAULT_CTX;
    if (hp->ctx_train && hp->max_ctx > hp->ctx_train)
        hp->max_ctx = hp->ctx_train;
    if (hp->max_ctx == 0) {
        RV_ERROR("model reports no context length; pass -c");
        return -1;
    }
#undef GETU
#undef GETF

    /* vocab from token tensor if zero */
    const rv_tensor_info *ti = rv_gguf_tensor(&m->gguf, "token_embd.weight");
    if (!ti) {
        RV_ERROR("missing token_embd.weight");
        return -1;
    }
    m->tok_embd = ti;
    if (hp->vocab == 0)
        hp->vocab = (uint32_t)ti->dim[0]; /* (hidden, vocab) */
    if (ti->n_dims == 2 && ti->dim[1] > hp->vocab)
        hp->vocab = (uint32_t)ti->dim[1];

    m->out_norm = rv_gguf_tensor(&m->gguf, "output_norm.weight");
    m->out_w = rv_gguf_tensor(&m->gguf, "output.weight");
    if (!m->out_w)
        m->out_w = m->tok_embd; /* tied */

    m->layers = rv_calloc(hp->n_layers, sizeof(rv_layer_tensors));
    for (uint32_t l = 0; l < hp->n_layers; l++) {
        rv_layer_tensors *lt = &m->layers[l];
        lt->linear_slot = -1;
        char n[96];
        int rc = 0;
        rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_norm.weight", l), n), &lt->attn_norm);
        if (is_qwen35) {
            /* qwen35 has no pre-FFN norm: post_attention_norm plays that
             * role (applied after the attention residual). */
            rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.post_attention_norm.weight", l), n),
                       &lt->ffn_norm);
            lt->is_linear = ((l + 1) % hp->full_attn_interval) != 0;
            if (lt->is_linear) {
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_qkv.weight", l), n), &lt->attn_qkv);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_gate.weight", l), n), &lt->attn_gate);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ssm_conv1d.weight", l), n), &lt->ssm_conv1d);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ssm_dt.bias", l), n), &lt->ssm_dt);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ssm_alpha.weight", l), n), &lt->ssm_alpha);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ssm_beta.weight", l), n), &lt->ssm_beta);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ssm_a", l), n), &lt->ssm_a);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ssm_norm.weight", l), n), &lt->ssm_norm);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ssm_out.weight", l), n), &lt->ssm_out);
            } else {
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_q.weight", l), n), &lt->attn_q);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_k.weight", l), n), &lt->attn_k);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_v.weight", l), n), &lt->attn_v);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_output.weight", l), n), &lt->attn_o);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_q_norm.weight", l), n), &lt->attn_q_norm);
                rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_k_norm.weight", l), n), &lt->attn_k_norm);
            }
        } else {
            rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ffn_norm.weight", l), n), &lt->ffn_norm);
            rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_q.weight", l), n), &lt->attn_q);
            rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_k.weight", l), n), &lt->attn_k);
            rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_v.weight", l), n), &lt->attn_v);
            rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.attn_output.weight", l), n), &lt->attn_o);
            /* biases are optional (qwen2 has none; llama does) */
            tget(m, (snprintf(n, sizeof n, "blk.%u.attn_q.bias", l), n), &lt->attn_q_bias);
            tget(m, (snprintf(n, sizeof n, "blk.%u.attn_k.bias", l), n), &lt->attn_k_bias);
            tget(m, (snprintf(n, sizeof n, "blk.%u.attn_v.bias", l), n), &lt->attn_v_bias);
            /* qwen3 adds per-head RMSNorm on Q/K (optional for everyone else) */
            tget(m, (snprintf(n, sizeof n, "blk.%u.attn_q_norm.weight", l), n), &lt->attn_q_norm);
            tget(m, (snprintf(n, sizeof n, "blk.%u.attn_k_norm.weight", l), n), &lt->attn_k_norm);
        }
        rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ffn_gate.weight", l), n), &lt->ffn_gate);
        rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ffn_up.weight", l), n), &lt->ffn_up);
        rc |= tget(m, (snprintf(n, sizeof n, "blk.%u.ffn_down.weight", l), n), &lt->ffn_down);
        if (rc != 0) {
            RV_ERROR("layer %u missing required tensors (rc=%d)", l, rc);
            return -1;
        }
    }
    return 0;
}

/* --- streaming ring ------------------------------------------------------ */

static void ring_push(rv_model *m, uint32_t layer) {
    /* already resident? move to front */
    for (uint32_t i = 0; i < m->ring_n; i++) {
        if (m->ring[i] == (int32_t)layer) {
            for (uint32_t j = i; j > 0; j--)
                m->ring[j] = m->ring[j - 1];
            m->ring[0] = (int32_t)layer;
            return;
        }
    }
    /* evict oldest if full */
    if (m->ring_n >= m->resident_layers) {
        int32_t victim = m->ring[m->ring_n - 1];
        if (victim >= 0) {
            const rv_layer_tensors *lt = &m->layers[victim];
            const rv_tensor_info *ts[] = {
                lt->attn_norm, lt->ffn_norm, lt->attn_q, lt->attn_k, lt->attn_v,
                lt->attn_o, lt->attn_q_bias, lt->attn_k_bias, lt->attn_v_bias,
                lt->attn_q_norm, lt->attn_k_norm,
                lt->ffn_gate, lt->ffn_up, lt->ffn_down,
                lt->attn_qkv, lt->attn_gate, lt->ssm_conv1d, lt->ssm_dt,
                lt->ssm_alpha, lt->ssm_beta, lt->ssm_a, lt->ssm_norm, lt->ssm_out,
            };
            for (size_t i = 0; i < sizeof ts / sizeof ts[0]; i++)
                if (ts[i])
                    rv_stream_unpin_tensor(m->stream, ts[i]);
            m->ring_n--;
        }
    }
    /* pin new layer */
    const rv_layer_tensors *lt = &m->layers[layer];
    const rv_tensor_info *ts[] = {
        lt->attn_norm, lt->ffn_norm, lt->attn_q, lt->attn_k, lt->attn_v,
        lt->attn_o, lt->attn_q_bias, lt->attn_k_bias, lt->attn_v_bias,
        lt->attn_q_norm, lt->attn_k_norm,
        lt->ffn_gate, lt->ffn_up, lt->ffn_down,
        lt->attn_qkv, lt->attn_gate, lt->ssm_conv1d, lt->ssm_dt,
        lt->ssm_alpha, lt->ssm_beta, lt->ssm_a, lt->ssm_norm, lt->ssm_out,
    };
    for (size_t i = 0; i < sizeof ts / sizeof ts[0]; i++)
        if (ts[i])
            rv_stream_pin_tensor(m->stream, ts[i]);
    /* shift ring, insert front */
    for (uint32_t j = m->ring_n; j > 0; j--)
        m->ring[j] = m->ring[j - 1];
    m->ring[0] = (int32_t)layer;
    m->ring_n++;
}

static const rv_layer_tensors *layer_resident(rv_model *m, uint32_t l) {
    ring_push(m, l);
    return &m->layers[l];
}

/* Warm the device weight cache for a whole layer with one batched upload
 * so the following matvecs hit instead of streaming tensor-by-tensor.
 * Only projection weights go through the Vulkan matvec path; norms and
 * biases stay on the CPU. */
static void vk_prefetch_layer(rv_model *m, const rv_layer_tensors *lt) {
    if (!m->vk || m->vk_mode == RV_VK_MODE_OFF)
        return;
    const rv_tensor_info *ts[] = {
        lt->attn_q, lt->attn_k, lt->attn_v, lt->attn_o,
        lt->attn_qkv, lt->attn_gate, lt->ssm_out,
        lt->ffn_gate, lt->ffn_up, lt->ffn_down,
    };
    rv_vk_weight w[sizeof ts / sizeof ts[0]];
    uint32_t n = 0;
    for (size_t i = 0; i < sizeof ts / sizeof ts[0]; i++) {
        if (!ts[i])
            continue;
        w[n].host = rv_stream_tensor_data(m->stream, ts[i]);
        w[n].bytes = ts[i]->nbytes;
        w[n].type = (int)ts[i]->type;
        n++;
    }
    if (n)
        rv_vk_prefetch(m->vk, w, n);
}

/* --- kernels -------------------------------------------------------------- */

static void rms_norm(const float *x, const float *w, float *out, uint64_t n, float eps) {
    float ss = 0;
    for (uint64_t i = 0; i < n; i++)
        ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint64_t i = 0; i < n; i++)
        out[i] = x[i] * ss * w[i];
}

static void softmax(float *x, uint64_t n) {
    float mx = x[0];
    for (uint64_t i = 1; i < n; i++)
        if (x[i] > mx)
            mx = x[i];
    float sum = 0;
    for (uint64_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint64_t i = 0; i < n; i++)
        x[i] *= inv;
}

/* RoPE, NEOX style (ggml rotate_pairs with n_offset=dim/2): pairs are
 * (v[i], v[i+dim/2]); theta for pair i is pos * base^(-2i/dim) */
static void rope_neox(float *v, uint32_t dim, uint64_t pos, float base,
                      const float *ff) {
    const uint32_t half = dim / 2;
    for (uint32_t i = 0; i < half; i++) {
        float freq = powf(base, -2.0f * (float)i / (float)dim);
        if (ff)
            freq /= ff[i];
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

/* interleaved ("norm") rope: original-llama style, pairs (2i, 2i+1).
 * llama.cpp uses this for LLAMA_ARCH; qwen2 uses the neox split style. */
static void rope_norm(float *v, uint32_t dim, uint64_t pos, float base,
                      const float *ff) {
    for (uint32_t i = 0; i < dim / 2; i++) {
        float freq = powf(base, -2.0f * (float)i / (float)dim);
        if (ff)
            freq /= ff[i];
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = v[2 * i], x1 = v[2 * i + 1];
        v[2 * i]     = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

static void rope_apply(rv_model *m, float *v, uint32_t dim, uint64_t pos) {
    const float *ff = (m->n_rope_freqs >= dim / 2) ? m->rope_freqs : NULL;
    if (m->arch == RV_ARCH_LLAMA || m->arch == RV_ARCH_MISTRAL || m->arch == RV_ARCH_YI)
        rope_norm(v, dim, pos, m->hp.rope_base, ff);
    else
        rope_neox(v, dim, pos, m->hp.rope_base, ff);  /* qwen2 / qwen3 */
}

/* Qwen3 applies an RMSNorm to each Q/K head before RoPE.  The weight is
 * head_dim long and shared across heads.  In-place is safe: rms_norm
 * computes the sum first, then writes element by element. */
static void qk_norm_heads(rv_model *m, float *v, uint32_t n_heads,
                          const rv_tensor_info *w) {
    if (!w)
        return;
    const float *wn = rv_stream_tensor_data(m->stream, w);
    for (uint32_t h = 0; h < n_heads; h++)
        rms_norm(v + (uint64_t)h * m->hp.head_dim, wn,
                 v + (uint64_t)h * m->hp.head_dim, m->hp.head_dim, m->hp.rms_eps);
}

/* --- sliding KV window ----------------------------------------------------
 * The KV cache has max_ctx physical slots.  Absolute RoPE positions keep
 * increasing; kv_start records which absolute position lives in slot 0.
 * When the window fills we drop max_ctx/2 old positions (one memmove per
 * layer, once every max_ctx/2 tokens) instead of erroring at the limit. */

static void kv_shift(rv_model *m, uint64_t shift) {
    const rv_hparams *hp = &m->hp;
    uint64_t per_pos = (uint64_t)hp->n_kv_heads * hp->head_dim;
    uint64_t keep = hp->max_ctx - shift;
    for (uint32_t l = 0; l < m->kv_layers; l++) {
        float *k = m->kv_k + (uint64_t)l * m->kv_layer_stride_k;
        float *v = m->kv_v + (uint64_t)l * m->kv_layer_stride_v;
        memmove(k, k + shift * per_pos, keep * per_pos * sizeof(float));
        memmove(v, v + shift * per_pos, keep * per_pos * sizeof(float));
    }
    m->kv_start += shift;
}

static int kv_reserve(rv_model *m, uint64_t pos0, uint64_t pos1) {
    const rv_hparams *hp = &m->hp;
    if (pos0 < m->kv_start) {
        RV_ERROR("position %llu is older than the KV window (starts at %llu)",
                 (unsigned long long)pos0, (unsigned long long)m->kv_start);
        return -1;
    }
    if (pos1 < m->kv_start + hp->max_ctx)
        return 0;

    uint64_t min_start = pos1 + 1 - hp->max_ctx;
    uint64_t chunk = hp->max_ctx / 2;
    if (chunk == 0)
        chunk = 1;
    uint64_t new_start = min_start;
    if (new_start < m->kv_start + chunk)
        new_start = m->kv_start + chunk;      /* keep half the window warm */
    if (new_start > pos0)
        new_start = pos0;                     /* batch must still fit */
    uint64_t shift = new_start - m->kv_start;
    if (shift >= hp->max_ctx) {
        /* Jumped so far ahead that no cached position overlaps: reset. */
        uint64_t bytes = (uint64_t)m->kv_layers * m->kv_layer_stride_k * sizeof(float);
        memset(m->kv_k, 0, bytes);
        memset(m->kv_v, 0, bytes);
        m->kv_start = pos0;
        return 0;
    }
    kv_shift(m, shift);
    return 0;
}

/* --- forward --------------------------------------------------------------- */

static void proj_matvec(rv_model *m, const rv_tensor_info *w, const rv_tensor_info *bias,
                        const float *x, float *y) {
    /* w: (n, m) row-major, gguf dim[0]=m (inner), dim[1]=n */
    uint64_t rows = w->dim[1], cols = w->dim[0];
    if (w->n_dims > 2) {
        /* (n, m) with extra broadcast dims: flatten trailing */
        rows = 1;
        for (uint32_t d = 1; d < w->n_dims; d++)
            rows *= w->dim[d];
    }
    const void *data = rv_stream_tensor_data(m->stream, w);
    int nth = m->pool ? rv_pool_nthreads(m->pool) : 1;
    /* device-supported types: F32/F16/Q8_0 (in-shader dequant) */
    int vktype = (w->type == RV_TENSOR_F32 || w->type == RV_TENSOR_F16 ||
                  w->type == RV_TENSOR_Q8_0 || w->type == RV_TENSOR_Q4_0 ||
                  w->type == RV_TENSOR_Q4_K || w->type == RV_TENSOR_Q5_0 ||
                  w->type == RV_TENSOR_Q6_K || w->type == RV_TENSOR_Q4_1 ||
                  w->type == RV_TENSOR_Q5_1 || w->type == RV_TENSOR_BF16 ||
                  w->type == RV_TENSOR_Q2_K || w->type == RV_TENSOR_Q3_K ||
                  w->type == RV_TENSOR_Q5_K);
    if (m->vk && m->vk_mode == RV_VK_MODE_GPU && vktype) {
        if (rv_vk_matvec_typed(m->vk, w->type, data, rows, cols, x, y, 1) == 0)
            goto bias;
        /* fall through to CPU on device hiccup */
    } else if (m->vk && m->vk_mode == RV_VK_MODE_HYBRID && vktype && rows >= 64) {
        uint64_t gsplit = (uint64_t)(m->vk_split * (float)rows);
        if (gsplit >= 32 && rows - gsplit >= 32) {
            /* GPU rows [0,gsplit) async; CPU rows [gsplit,rows) now */
            if (rv_vk_matvec_range_begin(m->vk, w->type, data, rows, cols,
                                         x, 1, 0, gsplit) == 0) {
                rv_matvec_quant_range(w->type, data, rows, cols, x, y,
                                      gsplit, rows, 1);
                if (rv_vk_matvec_range_end(m->vk, y, rows, 0, gsplit, 1) != 0)
                    rv_matvec_quant_range(w->type, data, rows, cols, x, y,
                                          0, gsplit, 1);
                goto bias;
            }
        }
    }
    rv_matvec_quant(w->type, data, rows, cols, x, y, nth);
bias:;
    if (bias) {
        const float *b = rv_stream_tensor_data(m->stream, bias);
        /* bias tensors are f32 in qwen2 gguf */
        for (uint64_t i = 0; i < rows; i++)
            y[i] += b[i];
    }
}

static const float *rv_model_forward_rest(rv_model *m, uint64_t pos);
static const float *qwen35_forward_rest(rv_model *m, uint64_t pos, int emit_logits);

static void dbg_stats(const char *tag, const float *v, uint64_t n) {
    static int enabled = -1;
    if (enabled < 0)
        enabled = getenv("RV_DEBUG") != NULL;
    if (!enabled)
        return;
    float mx = -1e30f, mn = 1e30f;
    int nan = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (isnan(v[i])) { nan++; continue; }
        if (v[i] > mx) mx = v[i];
        if (v[i] < mn) mn = v[i];
    }
    fprintf(stderr, "    %-18s n=%-5llu min=%9.4f max=%9.4f nan=%d\n", tag,
            (unsigned long long)n, mn == 1e30f ? 0.f : mn, mx == -1e30f ? 0.f : mx, nan);
    /* optional dump: RV_DUMP=L0ATT writes layer-0 post-attn to file */
    static int dump_checked = 0;
    static const char *dump_tag = NULL;
    if (!dump_checked) {
        dump_checked = 1;
        dump_tag = getenv("RV_DUMP");
    }
    if (dump_tag && strcmp(dump_tag, tag) == 0) {
        FILE *df = fopen("/tmp/rv_dump.bin", "ab");
        if (df) {
            fwrite(v, sizeof(float), n, df);
            fclose(df);
        }
    }
}

/* Load one token's embedding into m->x. */
static void embed_token(rv_model *m, int32_t token) {
    /* embedding: token_embd is (hidden, vocab) row-major -> token t's
     * embedding is the contiguous slice [t*hidden, t*hidden+hidden) */
    const rv_tensor_info *te = m->tok_embd;
    const void *base = rv_stream_tensor_data(m->stream, te);
    const uint64_t n = m->hp.hidden;
    if (te->type == RV_TENSOR_F32) {
        const float *src = (const float *)base + (uint64_t)token * n;
        memcpy(m->x, src, n * sizeof(float));
    } else if (te->type == RV_TENSOR_F16 || te->type == RV_TENSOR_BF16) {
        const uint16_t *src = (const uint16_t *)base + (uint64_t)token * n;
        for (uint64_t i = 0; i < n; i++)
            m->x[i] = (te->type == RV_TENSOR_BF16) ? rv_bf16_to_f32(src[i])
                                                   : rv_f16_to_f32(src[i]);
    } else {
        /* Quantized embeddings: walk block-by-block straight into x.
         * The row can be much larger than one block, so never dequant
         * more than a single block into scratch. */
        uint64_t bs, bb;
        rv_quant_shape(te->type, &bs, &bb);
        const uint64_t start = (uint64_t)token * n;
        const char *p = (const char *)base + (start / bs) * bb;
        uint64_t done = 0, off = start % bs;
        float tmp[256];   /* largest supported block is 256 elements */
        while (done < n) {
            uint64_t take = bs - off;
            if (take > n - done)
                take = n - done;
            rv_dequant_row(te->type, p, tmp, bs);
            memcpy(m->x + done, tmp + off, take * sizeof(float));
            done += take;
            off = 0;
            p += bb;
        }
    }
    dbg_stats("embd", m->x, m->hp.hidden);
}

const float *rv_model_forward(rv_model *m, int32_t token, uint64_t pos) {
    embed_token(m, token);
    return rv_model_forward_rest(m, pos);
}

/* run the layer stack + logits on an externally provided hidden vector
 * (used for multimodal embedding injection) */
const float *rv_model_forward_embd(rv_model *m, const float *embd, uint64_t pos) {
    memcpy(m->x, embd, m->hp.hidden * sizeof(float));
    return rv_model_forward_rest(m, pos);
}

static const float *rv_model_forward_rest(rv_model *m, uint64_t pos) {
    if (m->arch == RV_ARCH_QWEN35)
        return qwen35_forward_rest(m, pos, 1);
    const rv_hparams *hp = &m->hp;
    const uint32_t hd = hp->head_dim;
    const uint32_t nq = hp->n_heads, nkv = hp->n_kv_heads;
    if (kv_reserve(m, pos, pos) != 0)
        return NULL;
    const uint64_t pslot = pos - m->kv_start;
    const uint64_t n_att = pslot + 1;

    for (uint32_t l = 0; l < hp->n_layers; l++) {
        const rv_layer_tensors *lt = layer_resident(m, l);
        vk_prefetch_layer(m, lt);

        /* attention norm */
        rms_norm(m->x, rv_stream_tensor_data(m->stream, lt->attn_norm), m->xb, hp->hidden, hp->rms_eps);
        dbg_stats("attn_norm", m->xb, hp->hidden);

        /* qkv */
        proj_matvec(m, lt->attn_q, lt->attn_q_bias, m->xb, m->q);
        proj_matvec(m, lt->attn_k, lt->attn_k_bias, m->xb, m->k);
        proj_matvec(m, lt->attn_v, lt->attn_v_bias, m->xb, m->v);
        qk_norm_heads(m, m->q, nq, lt->attn_q_norm);
        qk_norm_heads(m, m->k, nkv, lt->attn_k_norm);
        dbg_stats("q", m->q, nq * hd);
        dbg_stats("k", m->k, nkv * hd);

        /* rope on q and k (pairing depends on architecture) */
        for (uint32_t h = 0; h < nq; h++)
            rope_apply(m, m->q + h * hd, hd, pos);
        for (uint32_t h = 0; h < nkv; h++)
            rope_apply(m, m->k + h * hd, hd, pos);

        /* store kv at the physical slot for this absolute position */
        float *kb = m->kv_k + l * m->kv_layer_stride_k + pslot * nkv * hd;
        float *vb = m->kv_v + l * m->kv_layer_stride_v + pslot * nkv * hd;
        memcpy(kb, m->k, nkv * hd * sizeof(float));
        memcpy(vb, m->v, nkv * hd * sizeof(float));

        /* attention per query head over [kv_start, pos] */
        for (uint32_t h = 0; h < nq; h++) {
            uint32_t kvh = h / (nq / nkv);
            const float *q = m->q + h * hd;
            float *att = m->att + (uint64_t)h * hp->max_ctx;
            for (uint64_t t = 0; t < n_att; t++) {
                const float *k = m->kv_k + l * m->kv_layer_stride_k +
                                 t * nkv * hd + (uint64_t)kvh * hd;
                float s = 0;
                for (uint32_t d = 0; d < hd; d++)
                    s += q[d] * k[d];
                att[t] = s / sqrtf((float)hd);
            }
            softmax(att, n_att);
            /* weighted sum of v */
            float *o = m->q + h * hd; /* reuse q buffer for output */
            for (uint32_t d = 0; d < hd; d++)
                o[d] = 0;
            for (uint64_t t = 0; t < n_att; t++) {
                const float *v = m->kv_v + l * m->kv_layer_stride_v +
                                 t * nkv * hd + (uint64_t)kvh * hd;
                float w = att[t];
                for (uint32_t d = 0; d < hd; d++)
                    o[d] += w * v[d];
            }
        }
        /* o proj: input is m->q (heads concatenated) */
        proj_matvec(m, lt->attn_o, NULL, m->q, m->xb);
        for (uint64_t i = 0; i < hp->hidden; i++)
            m->x[i] += m->xb[i];
        dbg_stats("post_attn", m->x, hp->hidden);

        /* ffn norm */
        rms_norm(m->x, rv_stream_tensor_data(m->stream, lt->ffn_norm), m->xb, hp->hidden, hp->rms_eps);

        /* swiglu */
        proj_matvec(m, lt->ffn_gate, NULL, m->xb, m->ffn_gate);
        proj_matvec(m, lt->ffn_up, NULL, m->xb, m->ffn_up);
        for (uint64_t i = 0; i < hp->ffn; i++) {
            float g = m->ffn_gate[i];
            g = g * (1.0f / (1.0f + expf(-g)));  /* silu */
            m->ffn_up[i] = g * m->ffn_up[i];
        }
        proj_matvec(m, lt->ffn_down, NULL, m->ffn_up, m->xb);
        for (uint64_t i = 0; i < hp->hidden; i++)
            m->x[i] += m->xb[i];
        dbg_stats("post_ffn", m->x, hp->hidden);
    }

    /* final norm + logits */
    rms_norm(m->x, rv_stream_tensor_data(m->stream, m->out_norm), m->xb, hp->hidden, hp->rms_eps);

    const rv_tensor_info *ow = m->out_w;
    /* out_w: (vocab, hidden) row-major -> matvec rows=vocab, cols=hidden.
     * Tied case: out_w == tok_embd, whose GGUF layout is ne=(hidden, vocab)
     * = rows of `hidden` elements per vocab entry - the SAME linear layout
     * as an untied output head, so the identical matvec path applies.
     * Route it through proj_matvec so the device can take the (large) head
     * too; on a 4B model the CPU head alone costs most of a token. */
    proj_matvec(m, ow, NULL, m->xb, m->logits);
    return m->logits;
}


/* --- qwen35 hybrid forward --------------------------------------------- *
 *
 * Qwen3.5 alternates two block types:
 *   full attention: qwen3-style GQA with per-head Q/K RMSNorm, a sigmoid
 *     output gate, and IMROPE (text reduces to NeoX over the first
 *     `n_rot` channels of each head);
 *   linear attention: gated delta net (GatedDeltaNet).  q|k|v are fused
 *     into one projection, passed through a causal depthwise conv+SiLU,
 *     L2-normalised per key head, and fed to a per-value-head 128x128
 *     recurrent state with a softplus/log-sigmoid decay gate.  The output
 *     is RMS-gated by a separate z projection before ssm_out.
 *
 * There is no separate pre-FFN norm: post_attention_norm is applied to the
 * residual after attention and feeds the FFN. */

static void silu_inplace(float *v, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        float x = v[i];
        v[i] = x * (1.0f / (1.0f + expf(-x)));
    }
}

/* L2-normalise every head of a [n_heads][dim] vector: x/sqrt(sum x^2+eps). */
static void l2_norm_heads(float *v, uint32_t n_heads, uint32_t dim, float eps) {
    for (uint32_t h = 0; h < n_heads; h++) {
        float *x = v + (uint64_t)h * dim;
        float ss = 0;
        for (uint32_t i = 0; i < dim; i++)
            ss += x[i] * x[i];
        float inv = 1.0f / sqrtf(ss + eps);
        for (uint32_t i = 0; i < dim; i++)
            x[i] *= inv;
    }
}

static const float *qwen35_forward_rest(rv_model *m, uint64_t pos, int emit_logits) {
    const rv_hparams *hp = &m->hp;
    const uint32_t H = hp->hidden;
    const uint32_t hd = hp->head_dim;
    const uint32_t nq = hp->n_heads, nkv = hp->n_kv_heads;
    const uint32_t hk = hp->ssm_d_state;
    const uint32_t nk = hp->ssm_n_group;
    const uint32_t nv = hp->ssm_dt_rank;
    const uint32_t key_dim = hk * nk;
    const uint32_t val_dim = hp->ssm_d_inner;
    const uint32_t conv_dim = key_dim * 2 + val_dim;
    const uint32_t K = hp->ssm_d_conv;
    if (kv_reserve(m, pos, pos) != 0)
        return NULL;
    const uint64_t pslot = pos - m->kv_start;

    for (uint32_t l = 0; l < hp->n_layers; l++) {
        const rv_layer_tensors *lt = layer_resident(m, l);
        vk_prefetch_layer(m, lt);
        rms_norm(m->x, rv_stream_tensor_data(m->stream, lt->attn_norm),
                 m->xb, H, hp->rms_eps);

        if (lt->is_linear) {
            const int32_t slot = lt->linear_slot;
            proj_matvec(m, lt->attn_qkv, NULL, m->xb, m->lin_qkv);
            proj_matvec(m, lt->attn_gate, NULL, m->xb, m->lin_z);
            proj_matvec(m, lt->ssm_alpha, NULL, m->xb, m->lin_alpha);
            proj_matvec(m, lt->ssm_beta, NULL, m->xb, m->lin_beta);

            /* causal depthwise conv over [q|k|v] + SiLU */
            const float *cw = rv_stream_tensor_data(m->stream, lt->ssm_conv1d);
            float *hist = m->ssm_conv + (uint64_t)slot * m->ssm_conv_stride;
            for (uint32_t c = 0; c < conv_dim; c++) {
                float s = m->lin_qkv[c] * cw[(uint64_t)c * K + (K - 1)];
                for (uint32_t i = 0; i + 1 < K; i++)
                    s += hist[(uint64_t)i * conv_dim + c] * cw[(uint64_t)c * K + i];
                m->lin_conv[c] = s;
            }
            silu_inplace(m->lin_conv, conv_dim);
            /* shift history left, append the current pre-conv vector */
            for (uint32_t i = 0; i + 2 < K; i++)
                memcpy(hist + (uint64_t)i * conv_dim,
                       hist + (uint64_t)(i + 1) * conv_dim,
                       conv_dim * sizeof(float));
            memcpy(hist + (uint64_t)(K - 2) * conv_dim, m->lin_qkv,
                   conv_dim * sizeof(float));

            float *q = m->lin_conv;
            float *k = m->lin_conv + key_dim;
            float *v = m->lin_conv + 2 * key_dim;
            l2_norm_heads(q, nk, hk, hp->rms_eps);
            l2_norm_heads(k, nk, hk, hp->rms_eps);

            const float *dt = rv_stream_tensor_data(m->stream, lt->ssm_dt);
            const float *am = rv_stream_tensor_data(m->stream, lt->ssm_a);
            const float *sn = rv_stream_tensor_data(m->stream, lt->ssm_norm);
            float *state = m->ssm_state + (uint64_t)slot * m->ssm_state_stride;
            const float scale = 1.0f / sqrtf((float)hk);

            for (uint32_t h = 0; h < nv; h++) {
                const uint32_t kh = h % nk;
                const float *qh = q + (uint64_t)kh * hk;
                const float *khv = k + (uint64_t)kh * hk;
                const float *vh = v + (uint64_t)h * hk;
                float *S = state + (uint64_t)h * hk * hk;
                float a = m->lin_alpha[h] + dt[h];
                a = a > 20.0f ? a : log1pf(expf(a));      /* softplus */
                const float decay = expf(a * am[h]);
                const float beta = 1.0f / (1.0f + expf(-m->lin_beta[h]));
                for (uint64_t j = 0; j < (uint64_t)hk * hk; j++)
                    S[j] *= decay;
                for (uint32_t j = 0; j < hk; j++) {
                    float *Sj = S + (uint64_t)j * hk;
                    float kv = 0;
                    for (uint32_t i = 0; i < hk; i++)
                        kv += Sj[i] * khv[i];
                    m->lin_delta[j] = (vh[j] - kv) * beta;
                }
                for (uint32_t j = 0; j < hk; j++) {
                    float *Sj = S + (uint64_t)j * hk;
                    const float d = m->lin_delta[j];
                    for (uint32_t i = 0; i < hk; i++)
                        Sj[i] += khv[i] * d;
                }
                float *oh = m->lin_out + (uint64_t)h * hk;
                for (uint32_t j = 0; j < hk; j++) {
                    const float *Sj = S + (uint64_t)j * hk;
                    float o = 0;
                    for (uint32_t i = 0; i < hk; i++)
                        o += Sj[i] * qh[i];
                    oh[j] = o * scale;
                }
                rms_norm(oh, sn, oh, hk, hp->rms_eps);
                const float *zh = m->lin_z + (uint64_t)h * hk;
                for (uint32_t d = 0; d < hk; d++) {
                    float zz = zh[d];
                    oh[d] *= zz * (1.0f / (1.0f + expf(-zz)));
                }
            }
            proj_matvec(m, lt->ssm_out, NULL, m->lin_out, m->xb);
            for (uint32_t i = 0; i < H; i++)
                m->x[i] += m->xb[i];
        } else {
            const int32_t slot = m->kv_layer_index[l];
            /* q projection is interleaved [q_head | gate_head] per head */
            proj_matvec(m, lt->attn_q, NULL, m->xb, m->qgate);
            proj_matvec(m, lt->attn_k, NULL, m->xb, m->k);
            proj_matvec(m, lt->attn_v, NULL, m->xb, m->v);
            for (uint32_t h = 0; h < nq; h++) {
                memcpy(m->q + (uint64_t)h * hd,
                       m->qgate + (uint64_t)h * 2 * hd, hd * sizeof(float));
                memcpy(m->attn_gate + (uint64_t)h * hd,
                       m->qgate + (uint64_t)h * 2 * hd + hd, hd * sizeof(float));
            }
            qk_norm_heads(m, m->q, nq, lt->attn_q_norm);
            qk_norm_heads(m, m->k, nkv, lt->attn_k_norm);
            for (uint32_t h = 0; h < nq; h++)
                rope_neox(m->q + (uint64_t)h * hd, hp->n_rot, pos,
                          hp->rope_base, NULL);
            for (uint32_t h = 0; h < nkv; h++)
                rope_neox(m->k + (uint64_t)h * hd, hp->n_rot, pos,
                          hp->rope_base, NULL);
            float *kb = m->kv_k + (uint64_t)slot * m->kv_layer_stride_k +
                        pslot * nkv * hd;
            float *vb = m->kv_v + (uint64_t)slot * m->kv_layer_stride_v +
                        pslot * nkv * hd;
            memcpy(kb, m->k, nkv * hd * sizeof(float));
            memcpy(vb, m->v, nkv * hd * sizeof(float));

            const uint64_t n_att = pslot + 1;
            for (uint32_t h = 0; h < nq; h++) {
                const uint32_t kvh = h / (nq / nkv);
                const float *qh = m->q + (uint64_t)h * hd;
                float *att = m->att + (uint64_t)h * hp->max_ctx;
                for (uint64_t t = 0; t < n_att; t++) {
                    const float *kk = m->kv_k +
                        (uint64_t)slot * m->kv_layer_stride_k +
                        t * nkv * hd + (uint64_t)kvh * hd;
                    float s = 0;
                    for (uint32_t d = 0; d < hd; d++)
                        s += qh[d] * kk[d];
                    att[t] = s / sqrtf((float)hd);
                }
                softmax(att, n_att);
                float *o = m->q + (uint64_t)h * hd;
                for (uint32_t d = 0; d < hd; d++)
                    o[d] = 0;
                for (uint64_t t = 0; t < n_att; t++) {
                    const float *vv = m->kv_v +
                        (uint64_t)slot * m->kv_layer_stride_v +
                        t * nkv * hd + (uint64_t)kvh * hd;
                    const float w = att[t];
                    for (uint32_t d = 0; d < hd; d++)
                        o[d] += w * vv[d];
                }
            }
            for (uint32_t i = 0; i < nq * hd; i++) {
                const float g = m->attn_gate[i];
                m->q[i] *= 1.0f / (1.0f + expf(-g));
            }
            proj_matvec(m, lt->attn_o, NULL, m->q, m->xb);
            for (uint32_t i = 0; i < H; i++)
                m->x[i] += m->xb[i];
        }

        /* post-attention norm is the FFN input norm (no separate ffn_norm) */
        rms_norm(m->x, rv_stream_tensor_data(m->stream, lt->ffn_norm),
                 m->xb, H, hp->rms_eps);
        proj_matvec(m, lt->ffn_gate, NULL, m->xb, m->ffn_gate);
        proj_matvec(m, lt->ffn_up, NULL, m->xb, m->ffn_up);
        for (uint32_t i = 0; i < hp->ffn; i++) {
            float g = m->ffn_gate[i];
            g = g * (1.0f / (1.0f + expf(-g)));
            m->ffn_up[i] = g * m->ffn_up[i];
        }
        proj_matvec(m, lt->ffn_down, NULL, m->ffn_up, m->xb);
        for (uint32_t i = 0; i < H; i++)
            m->x[i] += m->xb[i];
    }

    if (!emit_logits)
        return m->x;
    rms_norm(m->x, rv_stream_tensor_data(m->stream, m->out_norm),
             m->xb, H, hp->rms_eps);
    proj_matvec(m, m->out_w, NULL, m->xb, m->logits);
    return m->logits;
}

/* --- batched forward (prompt ingest) ----------------------------------- */

/* matvec for one weight against T inputs: out[t] = W @ x_t.
 * The weight stays hot in cache across the T matvecs. */
static void proj_matvec_T(rv_model *m, const rv_tensor_info *w, const rv_tensor_info *bias,
                          const float *xT, float *yT, uint64_t T) {
    uint64_t rows = w->dim[1], cols = w->dim[0];
    if (w->n_dims > 2) {
        rows = 1;
        for (uint32_t d = 1; d < w->n_dims; d++)
            rows *= w->dim[d];
    }
    const void *data = rv_stream_tensor_data(m->stream, w);
    int nth = m->pool ? rv_pool_nthreads(m->pool) : 1;
    int vktype = (w->type == RV_TENSOR_F32 || w->type == RV_TENSOR_F16 ||
                  w->type == RV_TENSOR_Q8_0 || w->type == RV_TENSOR_Q4_0 ||
                  w->type == RV_TENSOR_Q4_K || w->type == RV_TENSOR_Q5_0 ||
                  w->type == RV_TENSOR_Q6_K || w->type == RV_TENSOR_Q4_1 ||
                  w->type == RV_TENSOR_Q5_1 || w->type == RV_TENSOR_BF16 ||
                  w->type == RV_TENSOR_Q2_K || w->type == RV_TENSOR_Q3_K ||
                  w->type == RV_TENSOR_Q5_K);
    if (m->vk && m->vk_mode != RV_VK_MODE_OFF && vktype &&
        rv_vk_matvec_typed(m->vk, w->type, data, rows, cols,
                           xT, yT, T) == 0)
        goto biasT;
    for (uint64_t t = 0; t < T; t++)
        rv_matvec_quant(w->type, data, rows, cols, xT + t * cols, yT + t * rows, nth);
biasT:;
    if (bias) {
        const float *b = rv_stream_tensor_data(m->stream, bias);
        for (uint64_t t = 0; t < T; t++)
            for (uint64_t i = 0; i < rows; i++)
                yT[t * rows + i] += b[i];
    }
}

const float *rv_model_forward_batch(rv_model *m, const int32_t *tokens,
                                    uint64_t T, uint64_t pos0) {
    const rv_hparams *hp = &m->hp;
    const uint32_t hd = hp->head_dim;
    const uint32_t nq = hp->n_heads, nkv = hp->n_kv_heads;
    const uint64_t H = hp->hidden;
    if (T == 0)
        return NULL;
    if (T > hp->max_ctx) {
        RV_ERROR("batch of %llu tokens exceeds context window %u",
                 (unsigned long long)T, hp->max_ctx);
        return NULL;
    }
    /* qwen35's recurrent linear-attention layers are inherently sequential
     * over tokens, so ingest one token at a time (only the last token pays
     * for the LM head). */
    if (m->arch == RV_ARCH_QWEN35) {
        for (uint64_t t = 0; t < T; t++) {
            embed_token(m, tokens[t]);
            if (!qwen35_forward_rest(m, pos0 + t, t + 1 == T))
                return NULL;
        }
        return m->logits;
    }
    if (kv_reserve(m, pos0, pos0 + T - 1) != 0)
        return NULL;

    /* batch buffers */
    if (m->bat_cap < T) {
        rv_aligned_free(m->bat_x);
        rv_aligned_free(m->bat_xb);
        rv_aligned_free(m->bat_q);
        rv_aligned_free(m->bat_k);
        rv_aligned_free(m->bat_v);
        m->bat_cap = T * 2;
        m->bat_x  = rv_aligned_alloc(64, m->bat_cap * H * sizeof(float));
        m->bat_xb = rv_aligned_alloc(64, m->bat_cap * H * sizeof(float));
        m->bat_q  = rv_aligned_alloc(64, m->bat_cap * nq * hd * sizeof(float));
        m->bat_k  = rv_aligned_alloc(64, m->bat_cap * nkv * hd * sizeof(float));
        m->bat_v  = rv_aligned_alloc(64, m->bat_cap * nkv * hd * sizeof(float));
    }

    /* embeddings for all T tokens */
    {
        const rv_tensor_info *te = m->tok_embd;
        const void *base = rv_stream_tensor_data(m->stream, te);
        for (uint64_t t = 0; t < T; t++) {
            float *dst = m->bat_x + t * H;
            if (te->type == RV_TENSOR_F32) {
                memcpy(dst, (const float *)base + (uint64_t)tokens[t] * H, H * sizeof(float));
            } else if (te->type == RV_TENSOR_F16 || te->type == RV_TENSOR_BF16) {
                const uint16_t *src = (const uint16_t *)base + (uint64_t)tokens[t] * H;
                for (uint64_t i = 0; i < H; i++)
                    dst[i] = (te->type == RV_TENSOR_BF16) ? rv_bf16_to_f32(src[i])
                                                          : rv_f16_to_f32(src[i]);
            } else {
                /* See rv_model_forward: dequant one block at a time. */
                uint64_t bs, bb;
                rv_quant_shape(te->type, &bs, &bb);
                const uint64_t start = (uint64_t)tokens[t] * H;
                const char *p = (const char *)base + (start / bs) * bb;
                uint64_t done = 0, off = start % bs;
                float tmp[256];
                while (done < H) {
                    uint64_t take = bs - off;
                    if (take > H - done)
                        take = H - done;
                    rv_dequant_row(te->type, p, tmp, bs);
                    memcpy(dst + done, tmp + off, take * sizeof(float));
                    done += take;
                    off = 0;
                    p += bb;
                }
            }
        }
    }

    for (uint32_t l = 0; l < hp->n_layers; l++) {
        const rv_layer_tensors *lt = layer_resident(m, l);
        vk_prefetch_layer(m, lt);

        /* attention norm (per token) */
        for (uint64_t t = 0; t < T; t++)
            rms_norm(m->bat_x + t * H, rv_stream_tensor_data(m->stream, lt->attn_norm),
                     m->bat_xb + t * H, H, hp->rms_eps);

        /* qkv for all tokens */
        proj_matvec_T(m, lt->attn_q, lt->attn_q_bias, m->bat_xb, m->bat_q, T);
        proj_matvec_T(m, lt->attn_k, lt->attn_k_bias, m->bat_xb, m->bat_k, T);
        proj_matvec_T(m, lt->attn_v, lt->attn_v_bias, m->bat_xb, m->bat_v, T);

        /* qwen3 per-head Q/K norm (per token) */
        for (uint64_t t = 0; t < T; t++) {
            qk_norm_heads(m, m->bat_q + t * nq * hd, nq, lt->attn_q_norm);
            qk_norm_heads(m, m->bat_k + t * nkv * hd, nkv, lt->attn_k_norm);
        }

        /* rope + kv store */
        for (uint64_t t = 0; t < T; t++) {
            uint64_t pos = pos0 + t;
            for (uint32_t h = 0; h < nq; h++)
                rope_apply(m, m->bat_q + t * nq * hd + h * hd, hd, pos);
            for (uint32_t h = 0; h < nkv; h++)
                rope_apply(m, m->bat_k + t * nkv * hd + h * hd, hd, pos);
            uint64_t slot = pos - m->kv_start;
            float *kb = m->kv_k + l * m->kv_layer_stride_k + slot * nkv * hd;
            float *vb = m->kv_v + l * m->kv_layer_stride_v + slot * nkv * hd;
            memcpy(kb, m->bat_k + t * nkv * hd, nkv * hd * sizeof(float));
            memcpy(vb, m->bat_v + t * nkv * hd, nkv * hd * sizeof(float));
        }

        /* causal attention: query at pos0+t attends [kv_start, pos0+t] */
        for (uint64_t t = 0; t < T; t++) {
            uint64_t pos = pos0 + t;
            uint64_t n_att = pos - m->kv_start + 1;
            float *q_t = m->bat_q + t * nq * hd; /* outputs reuse q buffer */
            for (uint32_t h = 0; h < nq; h++) {
                uint32_t kvh = h / (nq / nkv);
                const float *qh = m->bat_q + t * nq * hd + h * hd;
                float *att = m->att + (uint64_t)h * hp->max_ctx;
                for (uint64_t tt = 0; tt < n_att; tt++) {
                    const float *k = m->kv_k + l * m->kv_layer_stride_k +
                                     tt * nkv * hd + (uint64_t)kvh * hd;
                    float s = 0;
                    for (uint32_t d = 0; d < hd; d++)
                        s += qh[d] * k[d];
                    att[tt] = s / sqrtf((float)hd);
                }
                softmax(att, n_att);
                float *o = q_t + h * hd;
                for (uint32_t d = 0; d < hd; d++)
                    o[d] = 0;
                for (uint64_t tt = 0; tt < n_att; tt++) {
                    const float *v = m->kv_v + l * m->kv_layer_stride_v +
                                     tt * nkv * hd + (uint64_t)kvh * hd;
                    float w = att[tt];
                    for (uint32_t d = 0; d < hd; d++)
                        o[d] += w * v[d];
                }
            }
        }

        /* o proj + residual */
        proj_matvec_T(m, lt->attn_o, NULL, m->bat_q, m->bat_xb, T);
        for (uint64_t t = 0; t < T; t++)
            for (uint64_t i = 0; i < H; i++)
                m->bat_x[t * H + i] += m->bat_xb[t * H + i];

        /* ffn */
        if (m->bat_ffn_cap < T) {
            rv_aligned_free(m->bat_g);
            rv_aligned_free(m->bat_u);
            m->bat_ffn_cap = T * 2;
            m->bat_g = rv_aligned_alloc(64, m->bat_ffn_cap * hp->ffn * sizeof(float));
            m->bat_u = rv_aligned_alloc(64, m->bat_ffn_cap * hp->ffn * sizeof(float));
        }
        for (uint64_t t = 0; t < T; t++)
            rms_norm(m->bat_x + t * H, rv_stream_tensor_data(m->stream, lt->ffn_norm),
                     m->bat_xb + t * H, H, hp->rms_eps);
        proj_matvec_T(m, lt->ffn_gate, NULL, m->bat_xb, m->bat_g, T);
        proj_matvec_T(m, lt->ffn_up, NULL, m->bat_xb, m->bat_u, T);
        for (uint64_t t = 0; t < T; t++) {
            float *g = m->bat_g + t * hp->ffn;
            float *u = m->bat_u + t * hp->ffn;
            for (uint64_t i = 0; i < hp->ffn; i++) {
                float gg = g[i];
                gg = gg * (1.0f / (1.0f + expf(-gg)));
                u[i] = gg * u[i];
            }
        }
        proj_matvec_T(m, lt->ffn_down, NULL, m->bat_u, m->bat_xb, T);
        for (uint64_t t = 0; t < T; t++)
            for (uint64_t i = 0; i < H; i++)
                m->bat_x[t * H + i] += m->bat_xb[t * H + i];
    }

    /* final norm for last token + logits */
    rms_norm(m->bat_x + (T - 1) * H, rv_stream_tensor_data(m->stream, m->out_norm),
             m->xb, H, hp->rms_eps);
    /* tied case (out_w == tok_embd): same linear layout as an untied head */
    proj_matvec(m, m->out_w, NULL, m->xb, m->logits);
    return m->logits;
}

/* --- sampling --------------------------------------------------------------- */

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

/* comparator for top-p: descending by probability */
typedef struct {
    float p;
    uint32_t i;
} rv_pidx;

static int cmp_pidx_desc(const void *a, const void *b) {
    float pa = ((const rv_pidx *)a)->p;
    float pb = ((const rv_pidx *)b)->p;
    if (pa > pb)
        return -1;
    if (pa < pb)
        return 1;
    return 0;
}

static void apply_top_p(float *probs, uint32_t n, float top_p) {
    rv_pidx *arr = rv_malloc(n * sizeof(rv_pidx));
    for (uint32_t i = 0; i < n; i++) {
        arr[i].p = probs[i];
        arr[i].i = i;
    }
    qsort(arr, n, sizeof(rv_pidx), cmp_pidx_desc);
    float cum = 0;
    uint32_t cutoff = n;
    for (uint32_t i = 0; i < n; i++) {
        cum += arr[i].p;
        if (cum >= top_p) {
            cutoff = i + 1;
            break;
        }
    }
    float sum = 0;
    for (uint32_t i = 0; i < cutoff; i++)
        sum += arr[i].p;
    if (sum <= 0)
        sum = 1;
    memset(probs, 0, n * sizeof(float));
    for (uint32_t i = 0; i < cutoff; i++)
        probs[arr[i].i] = arr[i].p / sum;
    free(arr);
}

/* keep only the k most probable tokens, renormalized */
static void apply_top_k(float *probs, uint32_t n, uint32_t k) {
    if (k == 0 || k >= n)
        return;
    rv_pidx *arr = rv_malloc(n * sizeof(rv_pidx));
    for (uint32_t i = 0; i < n; i++) {
        arr[i].p = probs[i];
        arr[i].i = i;
    }
    qsort(arr, n, sizeof(rv_pidx), cmp_pidx_desc);
    float sum = 0;
    for (uint32_t i = 0; i < k; i++)
        sum += arr[i].p;
    if (sum <= 0)
        sum = 1;
    memset(probs, 0, n * sizeof(float));
    for (uint32_t i = 0; i < k; i++)
        probs[arr[i].i] = arr[i].p / sum;
    free(arr);
}

int32_t rv_model_sample(rv_model *m, float temp, int top_k, float top_p, uint64_t rng) {
    const uint32_t n = m->hp.vocab;
    const float *logits = m->logits;
    if (temp <= 0.01f) {
        int32_t best = 0;
        for (uint32_t i = 1; i < n; i++)
            if (logits[i] > logits[best])
                best = (int32_t)i;
        return best;
    }
    float *probs = rv_malloc(n * sizeof(float));
    float mx = logits[0];
    for (uint32_t i = 1; i < n; i++)
        if (logits[i] > mx)
            mx = logits[i];
    float sum = 0;
    for (uint32_t i = 0; i < n; i++) {
        probs[i] = expf((logits[i] - mx) / temp);
        sum += probs[i];
    }
    for (uint32_t i = 0; i < n; i++)
        probs[i] /= sum;

    if (top_k > 0 && (uint32_t)top_k < n)
        apply_top_k(probs, n, (uint32_t)top_k);
    if (top_p < 1.0f)
        apply_top_p(probs, n, top_p);

    /* sample */
    xorshift64(&rng);
    float target = (float)(rng % 1000000000u) / 1000000000.0f;
    float acc = 0;
    int32_t pick = (int32_t)(n - 1);
    for (uint32_t i = 0; i < n; i++) {
        acc += probs[i];
        if (acc >= target) {
            pick = (int32_t)i;
            break;
        }
    }
    free(probs);
    return pick;
}

/* --- load/free ---------------------------------------------------------------- */

int rv_model_load(rv_model **out, const rv_model_cfg *cfg) {
    rv_model *m = rv_calloc(1, sizeof(rv_model));
    m->verbose = cfg->verbose;

    if (rv_gguf_open(&m->gguf, cfg->path) != 0) {
        free(m);
        return -1;
    }
    m->hp.max_ctx = cfg->max_ctx;
    if (load_hparams(m) != 0) {
        rv_model_free(m);
        return -1;
    }

    rv_stream_cfg scfg = {.rss_budget_bytes = cfg->rss_budget_bytes, .nthreads = cfg->nthreads};
    if (rv_stream_open(&m->stream, &m->gguf, &scfg) != 0) {
        rv_model_free(m);
        return -1;
    }

    /* Llama 3.x stores its llama3 rope ramp as a plain tensor rather than
     * as scaling metadata.  Pull it out once; it is tiny and used on every
     * head of every token. */
    {
        const rv_tensor_info *rf = getenv("RV_NO_ROPE_FREQS")
                                       ? NULL
                                       : rv_gguf_tensor(&m->gguf, "rope_freqs.weight");
        if (rf) {
            uint64_t n = rf->nelements;
            if (rf->type != RV_TENSOR_F32 && rf->type != RV_TENSOR_F16 &&
                rf->type != RV_TENSOR_BF16) {
                RV_ERROR("rope_freqs.weight has unsupported type %u", rf->type);
                rv_model_free(m);
                return -1;
            }
            m->rope_freqs = rv_aligned_alloc(64, n * sizeof(float));
            if (!m->rope_freqs) {
                rv_model_free(m);
                return -1;
            }
            m->n_rope_freqs = (uint32_t)n;
            const void *src = rv_stream_tensor_data(m->stream, rf);
            if (rf->type == RV_TENSOR_F32) {
                memcpy(m->rope_freqs, src, n * sizeof(float));
            } else {
                const uint16_t *h = src;
                for (uint64_t i = 0; i < n; i++)
                    m->rope_freqs[i] = (rf->type == RV_TENSOR_BF16)
                                           ? rv_bf16_to_f32(h[i])
                                           : rv_f16_to_f32(h[i]);
            }
        }
    }

    if (rv_tokenizer_init(&m->tok, &m->gguf) != 0) {
        rv_model_free(m);
        return -1;
    }

    if (cfg->nthreads > 0) {
        m->pool = rv_pool_create(cfg->nthreads - 1); /* -1: main thread joins */
        g_rv_pool = m->pool;
    }

    /* runtime buffers */
    const rv_hparams *hp = &m->hp;
    m->x = rv_aligned_alloc(64, hp->hidden * sizeof(float));
    m->xb = rv_aligned_alloc(64, hp->hidden * sizeof(float));
    m->q = rv_aligned_alloc(64, hp->n_heads * hp->head_dim * sizeof(float));
    m->k = rv_aligned_alloc(64, hp->n_kv_heads * hp->head_dim * sizeof(float));
    m->v = rv_aligned_alloc(64, hp->n_kv_heads * hp->head_dim * sizeof(float));
    m->att = rv_aligned_alloc(64, (uint64_t)hp->n_heads * hp->max_ctx * sizeof(float));
    m->ffn_gate = rv_aligned_alloc(64, hp->ffn * sizeof(float));
    m->ffn_up = rv_aligned_alloc(64, hp->ffn * sizeof(float));
    m->logits = rv_aligned_alloc(64, (uint64_t)hp->vocab * sizeof(float));

    /* Map layers onto KV-cache slots and (for qwen35) SSM state slots.
     * The hybrid model has full attention only every Nth layer, so giving
     * every layer a KV cache would waste gigabytes of RAM. */
    m->kv_layer_index = rv_malloc(hp->n_layers * sizeof(int32_t));
    m->lin_layer_index = rv_malloc(hp->n_layers * sizeof(int32_t));
    m->kv_layers = 0;
    m->n_linear = 0;
    for (uint32_t l = 0; l < hp->n_layers; l++) {
        if (m->arch == RV_ARCH_QWEN35 && m->layers[l].is_linear) {
            m->kv_layer_index[l] = -1;
            m->lin_layer_index[l] = (int32_t)m->n_linear;
            m->layers[l].linear_slot = (int32_t)m->n_linear;
            m->n_linear++;
        } else {
            m->kv_layer_index[l] = (int32_t)m->kv_layers;
            m->lin_layer_index[l] = -1;
            m->kv_layers++;
        }
    }

    m->kv_layer_stride_k = (uint64_t)hp->n_kv_heads * hp->head_dim * hp->max_ctx;
    m->kv_layer_stride_v = m->kv_layer_stride_k;
    m->kv_k = rv_aligned_alloc(64, (uint64_t)m->kv_layers * m->kv_layer_stride_k * sizeof(float));
    m->kv_v = rv_aligned_alloc(64, (uint64_t)m->kv_layers * m->kv_layer_stride_v * sizeof(float));
    m->kv_pos = 0;
    m->kv_start = 0;

    /* qwen35 per-layer recurrent state + scratch */
    m->ssm_state = m->ssm_conv = NULL;
    m->qgate = m->attn_gate = NULL;
    m->lin_qkv = m->lin_z = m->lin_conv = m->lin_out = NULL;
    m->lin_alpha = m->lin_beta = m->lin_delta = NULL;
    if (m->arch == RV_ARCH_QWEN35) {
        const uint32_t hk = hp->ssm_d_state;
        const uint32_t nv = hp->ssm_dt_rank;
        const uint32_t key_dim = hk * hp->ssm_n_group;
        const uint32_t conv_dim = key_dim * 2 + hp->ssm_d_inner;
        m->ssm_state_stride = (uint64_t)nv * hk * hk;
        m->ssm_conv_stride = (uint64_t)(hp->ssm_d_conv - 1) * conv_dim;
        m->ssm_state = rv_calloc(m->n_linear ? m->n_linear : 1,
                                 m->ssm_state_stride * sizeof(float));
        m->ssm_conv = rv_calloc(m->n_linear ? m->n_linear : 1,
                                m->ssm_conv_stride * sizeof(float));
        m->qgate = rv_aligned_alloc(64, (uint64_t)2 * hp->n_heads * hp->head_dim * sizeof(float));
        m->attn_gate = rv_aligned_alloc(64, (uint64_t)hp->n_heads * hp->head_dim * sizeof(float));
        m->lin_qkv = rv_aligned_alloc(64, (uint64_t)conv_dim * sizeof(float));
        m->lin_z = rv_aligned_alloc(64, (uint64_t)hp->ssm_d_inner * sizeof(float));
        m->lin_alpha = rv_aligned_alloc(64, (uint64_t)nv * sizeof(float));
        m->lin_beta = rv_aligned_alloc(64, (uint64_t)nv * sizeof(float));
        m->lin_conv = rv_aligned_alloc(64, (uint64_t)conv_dim * sizeof(float));
        m->lin_out = rv_aligned_alloc(64, (uint64_t)hp->ssm_d_inner * sizeof(float));
        m->lin_delta = rv_aligned_alloc(64, (uint64_t)hk * sizeof(float));
        RV_INFO("qwen35 state: %u linear layers, %.1f MiB recurrence, "
                "%.1f MiB conv history, %u KV layers",
                m->n_linear,
                (double)m->n_linear * (double)m->ssm_state_stride * sizeof(float) / (1 << 20),
                (double)m->n_linear * (double)m->ssm_conv_stride * sizeof(float) / (1 << 20),
                m->kv_layers);
    }

    m->resident_layers = cfg->resident_layers ? cfg->resident_layers : 1;
    if (m->resident_layers > hp->n_layers)
        m->resident_layers = hp->n_layers;
    m->ring = rv_calloc(hp->n_layers, sizeof(int32_t));
    m->ring_n = 0;
    m->bat_cap = 0;
    m->bat_ffn_cap = 0;
    m->bat_x = m->bat_xb = m->bat_q = m->bat_k = m->bat_v = NULL;
    m->bat_g = m->bat_u = NULL;

    m->vk = NULL;
    m->vk_mode = RV_VK_MODE_OFF;
    m->vk_split = 0.0f;
    if (cfg->use_vk) {
        m->vk = rv_vk_create(cfg->verbose);
        if (m->vk) {
            m->vk_mode = cfg->vk_mode;
            rv_vk_set_mode(m->vk, m->vk_mode);
            if (m->vk_mode == RV_VK_MODE_HYBRID) {
                m->vk_split = cfg->vk_split > 0.0f ? cfg->vk_split : 0.5f;
                /* quick calibration: time GPU vs CPU on an ffn-shaped
                 * matvec and tilt the split accordingly */
                uint64_t rows = hp->ffn, cols = hp->hidden;
                float *cw = malloc(rows * cols * 4);
                float *cx = malloc(cols * 4);
                float *cy = malloc(rows * 4);
                for (uint64_t i = 0; i < rows * cols; i++)
                    cw[i] = (float)((i * 2654435761u) % 2000 - 1000) / 1000.0f;
                for (uint64_t i = 0; i < cols; i++)
                    cx[i] = (float)(i % 17) * 0.01f;
                uint64_t t0 = rv_now_ms();
                if (rv_vk_matvec_typed(m->vk, RV_TENSOR_F32, cw, rows, cols,
                                       cx, cy, 1) == 0) {
                    uint64_t t_gpu = rv_now_ms() - t0 + 1;
                    t0 = rv_now_ms();
                    rv_matvec_quant(RV_TENSOR_F32, cw, rows, cols, cx, cy,
                                    cfg->nthreads);
                    uint64_t t_cpu = rv_now_ms() - t0 + 1;
                    m->vk_split = (float)t_cpu / (float)(t_cpu + t_gpu);
                    if (m->vk_split < 0.05f) m->vk_split = 0.05f;
                    if (m->vk_split > 0.95f) m->vk_split = 0.95f;
                    RV_INFO("vulkan hybrid split calibrated: gpu %.0f%% "
                            "(gpu %ums vs cpu %ums on %ux%u)",
                            m->vk_split * 100.0f, (unsigned)t_gpu,
                            (unsigned)t_cpu, hp->ffn, hp->hidden);
                }
                free(cw); free(cx); free(cy);
            }
        } else {
            RV_ERROR("vulkan requested but unavailable; continuing on CPU");
        }
    }

    /* pin persistent tensors: embeddings + norms + output */
    rv_stream_pin_tensor(m->stream, m->tok_embd);
    rv_stream_pin_tensor(m->stream, m->out_norm);
    if (m->out_w && m->out_w != m->tok_embd)
        rv_stream_pin_tensor(m->stream, m->out_w);
    for (uint32_t l = 0; l < hp->n_layers; l++) {
        rv_stream_pin_tensor(m->stream, m->layers[l].attn_norm);
        rv_stream_pin_tensor(m->stream, m->layers[l].ffn_norm);
    }

    *out = m;
    return 0;
}

void rv_model_free(rv_model *m) {
    if (!m)
        return;
    if (m->vk)
        rv_vk_destroy(m->vk);
    if (m->pool) {
        rv_pool_destroy(m->pool);
        g_rv_pool = NULL;
    }
    rv_tokenizer_free(m->tok);
    rv_stream_close(m->stream);
    rv_gguf_close(&m->gguf);
    rv_aligned_free(m->x);
    rv_aligned_free(m->xb);
    rv_aligned_free(m->q);
    rv_aligned_free(m->k);
    rv_aligned_free(m->v);
    rv_aligned_free(m->att);
    rv_aligned_free(m->ffn_gate);
    rv_aligned_free(m->ffn_up);
    rv_aligned_free(m->logits);
    rv_aligned_free(m->rope_freqs);
    rv_aligned_free(m->kv_k);
    rv_aligned_free(m->kv_v);
    free(m->kv_layer_index);
    free(m->lin_layer_index);
    free(m->ssm_state);
    free(m->ssm_conv);
    rv_aligned_free(m->qgate);
    rv_aligned_free(m->attn_gate);
    rv_aligned_free(m->lin_qkv);
    rv_aligned_free(m->lin_z);
    rv_aligned_free(m->lin_alpha);
    rv_aligned_free(m->lin_beta);
    rv_aligned_free(m->lin_conv);
    rv_aligned_free(m->lin_out);
    rv_aligned_free(m->lin_delta);
    rv_aligned_free(m->bat_x);
    rv_aligned_free(m->bat_xb);
    rv_aligned_free(m->bat_q);
    rv_aligned_free(m->bat_k);
    rv_aligned_free(m->bat_v);
    rv_aligned_free(m->bat_g);
    rv_aligned_free(m->bat_u);
    free(m->ring);
    free(m->layers);
    free(m);
}

const rv_tokenizer *rv_model_tokenizer(const rv_model *m) { return m->tok; }
const rv_hparams *rv_model_hparams(const rv_model *m) { return &m->hp; }
const char *rv_model_arch_name(const rv_model *m) { return m->arch_name; }
rv_chat_template rv_model_chat_template(const rv_model *m) {
    return rv_chat_detect(&m->gguf, m->tok, m->arch_name);
}
uint64_t rv_model_peak_rss(const rv_model *m) { return rv_peak_rss_bytes(); }
