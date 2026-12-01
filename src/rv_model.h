/* rivulet - model: qwen2/llama-class dense transformer forward pass
 *
 * Weights are never fully resident: the model walks layers in order,
 * pinning each layer's tensors (madvise WILLNEED + touch) before compute
 * and unpinning (DONTNEED) after, optionally keeping N layers in a ring
 * for faster short-context inference. KV cache lives in plain RAM.
 */
#ifndef RV_MODEL_H
#define RV_MODEL_H

#include "rv_common.h"
#include "rv_vk.h"
#include "rv_gguf.h"
#include "rv_stream.h"
#include "rv_tokenizer.h"
#include "rv_chat.h"

/* Default context cap when the CLI does not pass -c.  The KV cache is
 * allocated eagerly for the whole window, so using a 128k training
 * context by default would reserve tens of GB on a 3B model.  8k keeps
 * the "large context in RAM" promise without exploding on small boxes. */
#define RV_DEFAULT_CTX 8192u

typedef enum {
    RV_ARCH_UNKNOWN = 0,
    RV_ARCH_QWEN2,     /* Qwen2 / Qwen2.5: NEOX rope */
    RV_ARCH_QWEN3,     /* Qwen3: NEOX rope + per-head Q/K RMSNorm */
    RV_ARCH_LLAMA,     /* Llama 2/3.x: interleaved rope */
    RV_ARCH_MISTRAL,   /* Mistral/Mixtral dense blocks: llama layout */
    RV_ARCH_YI,        /* Yi: llama layout */
    RV_ARCH_QWEN35,    /* Qwen3.5: hybrid gated-delta-net + full attention */
} rv_arch;

typedef struct {
    uint32_t n_layers;
    uint32_t hidden;
    uint32_t ffn;             /* intermediate (gate/up) size */
    uint32_t n_heads;         /* query heads */
    uint32_t n_kv_heads;      /* key/value heads (GQA) */
    uint32_t head_dim;
    uint32_t vocab;
    float    rope_base;
    float    rms_eps;
    uint32_t ctx_train;       /* training context */
    uint32_t max_ctx;         /* runtime cap */

    /* --- qwen35 hybrid (gated delta net) --------------------------------- */
    uint32_t ssm_d_conv;      /* causal conv kernel size (e.g. 4) */
    uint32_t ssm_d_inner;     /* value width of the linear-attention block */
    uint32_t ssm_d_state;     /* per-head key/value dim (state matrix is square) */
    uint32_t ssm_dt_rank;     /* number of value heads (state matrices per layer) */
    uint32_t ssm_n_group;     /* number of key/query heads */
    uint32_t full_attn_interval; /* every Nth layer is full attention */
    uint32_t n_rot;           /* rope.dimension_count (rotated dims per head) */
} rv_hparams;

/* per-layer tensor table (offsets into stream) */
typedef struct {
    const rv_tensor_info *attn_norm, *ffn_norm;
    const rv_tensor_info *attn_q, *attn_k, *attn_v, *attn_o;
    const rv_tensor_info *attn_q_bias, *attn_k_bias, *attn_v_bias;
    const rv_tensor_info *attn_q_norm, *attn_k_norm;  /* qwen3 per-head norm */
    const rv_tensor_info *ffn_gate, *ffn_up, *ffn_down;

    /* qwen35 linear-attention (gated delta net) tensors */
    int is_linear;                       /* 1: delta-net layer, 0: full attention */
    const rv_tensor_info *attn_qkv;      /* fused q|k|v projection */
    const rv_tensor_info *attn_gate;     /* z gate for the value path */
    const rv_tensor_info *ssm_conv1d;
    const rv_tensor_info *ssm_dt;
    const rv_tensor_info *ssm_alpha;
    const rv_tensor_info *ssm_beta;
    const rv_tensor_info *ssm_a;
    const rv_tensor_info *ssm_norm;
    const rv_tensor_info *ssm_out;
    int32_t linear_slot;                 /* index into the SSM state arrays */
} rv_layer_tensors;

typedef struct rv_model rv_model;

typedef struct {
    const char *path;
    int nthreads;
    uint64_t rss_budget_bytes;    /* 0: keep all pinned layers in a small ring */
    uint32_t resident_layers;     /* how many layers to keep resident (>=1) */
    uint32_t max_ctx;             /* 0: model ctx_train */
    int use_vk;                   /* 0: CPU only */
    rv_vk_mode vk_mode;           /* GPU or HYBRID when use_vk */
    float vk_split;               /* hybrid row split (0 = auto-calibrate) */
    int verbose;
} rv_model_cfg;

int  rv_model_load(rv_model **out, const rv_model_cfg *cfg);
void rv_model_free(rv_model *m);

/* forward one token; returns logits pointer (vocab floats, valid until next call) */
const float *rv_model_forward(rv_model *m, int32_t token, uint64_t pos);

/* forward a batch of T tokens (prompt ingest). Runs the layer loop once
 * per layer over all T tokens (matvec rows shared across the batch), so
 * the streaming ring pins each layer once instead of once per token.
 * Writes logits for the LAST token only into the model's logits buffer
 * (returned); returns NULL on error. Positions are pos0..pos0+T-1,
 * attention causal within the batch + over cached positions < pos0. */
const float *rv_model_forward_batch(rv_model *m, const int32_t *tokens,
                                    uint64_t T, uint64_t pos0);

/* forward with an explicit embedding vector (multimodal injection) */
const float *rv_model_forward_embd(rv_model *m, const float *embd, uint64_t pos);

/* convenience: greedy + temperature/top-k/top-p sampling */
int32_t rv_model_sample(rv_model *m, float temp, int top_k, float top_p, uint64_t rng);

const rv_tokenizer *rv_model_tokenizer(const rv_model *m);
const rv_hparams   *rv_model_hparams(const rv_model *m);
const char         *rv_model_arch_name(const rv_model *m);
rv_chat_template    rv_model_chat_template(const rv_model *m);

/* stats */
uint64_t rv_model_peak_rss(const rv_model *m);

#endif
