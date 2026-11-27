/* rivulet CLI - run a gguf model with layer streaming
 *
 * usage: rivulet [options] --model file.gguf --prompt "text"
 *   -m, --model PATH         gguf model (qwen2/llama arch, phase 1)
 *   -p, --prompt TEXT        prompt (default: interactive)
 *   -n, --n-predict N        max tokens to generate (default 128)
 *   -t, --threads N          cpu threads (default: all)
 *   -c, --ctx N              context size cap (default: model's)
 *   -r, --resident N         resident layers ring size (default 1)
 *   --temp F                 temperature (default 0 = greedy)
 *   --top-p F                top-p (default 0.95, used when temp > 0)
 *   --perplexity FILE        compute mean nll over a text file instead of generating
 *   --info                   print model info and exit
 */
#include "rv_model.h"
#include "rv_pool.h"
#include "rv_log.h"

#include <getopt.h>
#include <math.h>

static void usage(void) {
    fputs(
        "rivulet " RV_VERSION " - stream LLMs through tiny machines\n"
        "\n"
        "options:\n"
        "  -m, --model PATH       gguf model file (required)\n"
        "  -p, --prompt TEXT      prompt text (default: interactive)\n"
        "  -n, --n-predict N      tokens to generate (default 128)\n"
        "  -t, --threads N        cpu threads (default: all)\n"
        "  -c, --ctx N            context cap (default: model training ctx)\n"
        "  -r, --resident N       resident layer ring (default 1, model layers = fully resident)\n"
        "  --temp F               sampling temperature (default 0 = greedy)\n"
        "  --top-k N              top-k sampling (default 0 = off)\n"
        "  --top-p F              nucleus sampling cutoff (default 0.95)\n"
        "  --chat                 apply ChatML template (qwen instruct models)\n"
        "  --perplexity FILE      compute perplexity of a text file and exit\n"
        "  --info                 print model info and exit\n"
        "  -h, --help             this help\n",
        stderr);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = NULL;
    const char *ppl_file = NULL;
    int n_predict = 128;
    int nthreads = 0;
    uint32_t ctx = 0;
    uint32_t resident = 1;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 0;
    bool chat_mode = false;
    bool use_vk = false;
    bool info_only = false;

    static const struct option longopts[] = {
        {"model", required_argument, NULL, 'm'},
        {"prompt", required_argument, NULL, 'p'},
        {"n-predict", required_argument, NULL, 'n'},
        {"threads", required_argument, NULL, 't'},
        {"ctx", required_argument, NULL, 'c'},
        {"resident", required_argument, NULL, 'r'},
        {"temp", required_argument, NULL, 1000},
        {"top-k", required_argument, NULL, 1004},
        {"top-p", required_argument, NULL, 1001},
        {"chat", no_argument, NULL, 1005},
        {"vk", no_argument, NULL, 1006},
        {"perplexity", required_argument, NULL, 1002},
        {"info", no_argument, NULL, 1003},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0},
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "m:p:n:t:c:r:h", longopts, NULL)) != -1) {
        switch (opt) {
        case 'm': model_path = optarg; break;
        case 'p': prompt = optarg; break;
        case 'n': n_predict = atoi(optarg); break;
        case 't': nthreads = atoi(optarg); break;
        case 'c': ctx = (uint32_t)strtoul(optarg, NULL, 10); break;
        case 'r': resident = (uint32_t)strtoul(optarg, NULL, 10); break;
        case 1000: temp = strtof(optarg, NULL); break;
        case 1004: top_k = atoi(optarg); break;
        case 1001: top_p = strtof(optarg, NULL); break;
        case 1005: chat_mode = true; break;
        case 1006: use_vk = true; break;
        case 1002: ppl_file = optarg; break;
        case 1003: info_only = true; break;
        case 'h':
        default:
            usage();
            return 1;
        }
    }
    if (!model_path) {
        usage();
        return 1;
    }

    uint64_t t0 = rv_now_ms();
    rv_model_cfg cfg = {
        .path = model_path,
        .nthreads = nthreads > 0 ? nthreads : rv_pool_hw_threads(),
        .rss_budget_bytes = 0,
        .resident_layers = resident,
        .max_ctx = ctx,
#ifdef RV_HAVE_VK
        .use_vk = use_vk,
#endif
        .verbose = 1,
    };
    rv_model *m = NULL;
    if (rv_model_load(&m, &cfg) != 0) {
        RV_ERROR("failed to load model");
        return 1;
    }
    const rv_hparams *hp = rv_model_hparams(m);
    uint64_t t1 = rv_now_ms();

    fprintf(stderr, "rivulet " RV_VERSION ": %s\n", model_path);
    fprintf(stderr, "  arch=qwen2-class layers=%u hidden=%u ffn=%u heads=%u kvh=%u hd=%u\n",
            hp->n_layers, hp->hidden, hp->ffn, hp->n_heads, hp->n_kv_heads, hp->head_dim);
    fprintf(stderr, "  vocab=%u ctx_train=%u ctx_run=%u rope=%.1f\n",
            hp->vocab, hp->ctx_train, hp->max_ctx, hp->rope_base);
    fprintf(stderr, "  threads=%d resident_layers=%u  load=%ums  rss=%llu MiB\n",
            cfg.nthreads, resident, (unsigned)(t1 - t0),
            (unsigned long long)(rv_current_rss_bytes() >> 20));

    if (info_only) {
        rv_model_free(m);
        return 0;
    }

    if (ppl_file) {
        /* perplexity mode */
        FILE *f = fopen(ppl_file, "r");
        if (!f) {
            RV_ERROR("cannot open %s", ppl_file);
            return 1;
        }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *text = rv_malloc((size_t)sz + 1);
        size_t rd = fread(text, 1, (size_t)sz, f);
        text[rd] = 0;
        fclose(f);

        const rv_tokenizer *tok = rv_model_tokenizer(m);
        int32_t *ids;
        uint64_t n_ids;
        rv_tokenizer_encode(tok, text, &ids, &n_ids);
        fprintf(stderr, "tokenized %llu bytes -> %llu tokens\n",
                (unsigned long long)rd, (unsigned long long)n_ids);

        double nll = 0;
        uint64_t counted = 0;
        uint64_t n_eval = n_ids > 512 ? 512 : n_ids;
        for (uint64_t i = 0; i < n_eval; i++) {
            const float *logits = rv_model_forward(m, ids[i], i);
            if (!logits) {
                RV_ERROR("forward failed");
                return 1;
            }
            if (i + 1 < n_eval) {
                /* predict ids[i+1] */
                int32_t next = ids[i + 1];
                float mx = logits[0];
                for (uint32_t j = 1; j < hp->vocab; j++)
                    if (logits[j] > mx)
                        mx = logits[j];
                double sum = 0;
                for (uint32_t j = 0; j < hp->vocab; j++)
                    sum += exp((double)logits[j] - mx);
                nll += -(log(exp((double)logits[next] - mx) / sum));
                counted++;
            }
        }
        fprintf(stderr, "mean NLL over %llu tokens: %.4f  (ppl %.4f)\n",
                (unsigned long long)counted, nll / (double)(counted ? counted : 1),
                exp(nll / (double)(counted ? counted : 1)));
        free(ids);
        free(text);
        rv_model_free(m);
        return 0;
    }

    /* generation mode */
    const rv_tokenizer *tok = rv_model_tokenizer(m);
    int32_t eos = rv_tokenizer_eos(tok);

    int32_t *ids = NULL;
    uint64_t n_ids = 0;
    if (chat_mode) {
        /* ChatML (qwen2/qwen2.5 instruct):
         * <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n */
        if (!prompt) {
            RV_ERROR("--chat requires -p");
            return 1;
        }
        char buf[65536];
        int w = snprintf(buf, sizeof buf,
                         "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                         prompt);
        if (w < 0 || (size_t)w >= sizeof buf) {
            RV_ERROR("prompt too long for chat template");
            return 1;
        }
        rv_tokenizer_encode_ex(tok, buf, true, &ids, &n_ids);
    } else if (prompt) {
        rv_tokenizer_encode(tok, prompt, &ids, &n_ids);
    } else {
        const char *def = "Hello";
        rv_tokenizer_encode(tok, def, &ids, &n_ids);
    }

    uint64_t pos = 0;
    {
        /* batched prompt ingest: pins each layer once per chunk instead of
         * once per token; chunks of 64 bound batch memory */
        const uint64_t CHUNK = 64;
        uint64_t i = 0;
        while (i < n_ids) {
            uint64_t t = n_ids - i < CHUNK ? n_ids - i : CHUNK;
            if (!rv_model_forward_batch(m, ids + i, t, pos)) {
                RV_ERROR("batch forward failed");
                return 1;
            }
            pos += t;
            i += t;
        }
        if (n_ids == 0)
            pos = 0;
    }

    /* generate */
    uint64_t gen_t0 = rv_now_ms();
    uint64_t generated = 0;
    int32_t cur = n_ids ? ids[n_ids - 1] : eos;
    for (int n = 0; n < n_predict; n++) {
        const float *logits = rv_model_forward(m, cur, pos++);
        if (!logits)
            break;
        int32_t next;
        if (temp > 0.01f)
            next = rv_model_sample(m, temp, top_k, top_p, 0x9E3779B97F4A7C15ull ^ pos);
        else
            next = rv_model_sample(m, 0, 0, 1.0f, 0);
        if (next == eos || (chat_mode && strcmp(rv_tokenizer_token_text(tok, next), "<|im_end|>") == 0))
            break;
        char *piece = rv_tokenizer_decode(tok, &next, 1);
        fputs(piece, stdout);
        if (getenv("RV_TRACE"))
            fprintf(stderr, "[%d]", next);
        fflush(stdout);
        free(piece);
        cur = next;
        generated++;
    }
    uint64_t gen_t1 = rv_now_ms();
    fputc('\n', stdout);
    double dt = (double)(gen_t1 - gen_t0) / 1000.0;
    fprintf(stderr, "\n%llu tokens in %.2fs -> %.2f tok/s | peak rss %llu MiB\n",
            (unsigned long long)generated, dt, generated ? generated / dt : 0.0,
            (unsigned long long)(rv_peak_rss_bytes() >> 20));

    free(ids);
    rv_model_free(m);
    return 0;
}
