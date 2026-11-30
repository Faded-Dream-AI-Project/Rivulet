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
#include "rv_mm.h"
#include "rv_pool.h"
#include "rv_chat.h"
#include "rv_log.h"

#include <getopt.h>
#include <math.h>

static bool is_stop_token(const rv_tokenizer *tok, rv_chat_template tmpl,
                          int32_t eos, int32_t id) {
    if (id == eos)
        return true;
    const char *text = rv_tokenizer_token_text(tok, id);
    const char *const *stops = rv_chat_stop_texts(tmpl);
    for (; stops && *stops; stops++)
        if (strcmp(text, *stops) == 0)
            return true;
    return false;
}

static void usage(void) {
    fputs(
        "rivulet " RV_VERSION " - stream LLMs through tiny machines\n"
        "\n"
        "options:\n"
        "  -m, --model PATH       gguf model file (required)\n"
        "  -p, --prompt TEXT      prompt text (default: interactive)\n"
        "  -n, --n-predict N      tokens to generate (default 128)\n"
        "  -t, --threads N        cpu threads (default: all)\n"
        "  -c, --ctx N            context cap (default: 8192, clamped to training ctx)\n"
        "  -r, --resident N       resident layer ring (default 1; pass layer count for all)\n"
        "  --temp F               sampling temperature (default 0 = greedy)\n"
        "  --top-k N              top-k sampling (default 0 = off)\n"
        "  --top-p F              nucleus sampling cutoff (default 0.95)\n"
        "  --chat                 apply the auto-detected chat template\n"
        "  --template NAME        chat template: raw chatml llama3 mistral\n"
        "                         gemma phi3 zephyr alpaca (default: auto)\n"
        "  --system TEXT          system prompt (chat templates that support it)\n"
        "  --list-templates       print available chat templates and exit\n"
        "  --cpu                  CPU only (default)\n"
        "  --gpu                  run all supported matvecs on the Vulkan device\n"
        "  --hybrid               split each matvec between GPU and CPU threads\n"
        "  --vk                   alias for --gpu\n"
        "  --image FILE           image for a multimodal model (needs --mmproj)\n"
        "  --mmproj FILE          multimodal projector GGUF\n"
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
    bool template_explicit = false;
    rv_chat_template chat_template = RV_CHAT_RAW;
    const char *system_prompt = NULL;
    bool list_templates = false;
    bool use_vk = false;
    rv_vk_mode vk_mode = RV_VK_MODE_GPU;
    const char *image_path = NULL;
    const char *mmproj_path = NULL;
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
        {"template", required_argument, NULL, 1012},
        {"system", required_argument, NULL, 1013},
        {"list-templates", no_argument, NULL, 1014},
        {"vk", no_argument, NULL, 1006},
        {"gpu", no_argument, NULL, 1009},
        {"cpu", no_argument, NULL, 1010},
        {"hybrid", no_argument, NULL, 1011},
        {"image", required_argument, NULL, 1007},
        {"mmproj", required_argument, NULL, 1008},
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
        case 1012:
            if (rv_chat_parse(optarg, &chat_template) != 0) {
                RV_ERROR("unknown chat template '%s' (try --list-templates)", optarg);
                return 1;
            }
            chat_mode = true;
            template_explicit = true;
            break;
        case 1013: system_prompt = optarg; chat_mode = true; break;
        case 1014: list_templates = true; break;
        case 1006: use_vk = true; vk_mode = RV_VK_MODE_GPU; break;
        case 1009: use_vk = true; vk_mode = RV_VK_MODE_GPU; break;
        case 1010: use_vk = false; break;
        case 1011: use_vk = true; vk_mode = RV_VK_MODE_HYBRID; break;
        case 1007: image_path = optarg; break;
        case 1008: mmproj_path = optarg; break;
        case 1002: ppl_file = optarg; break;
        case 1003: info_only = true; break;
        case 'h':
        default:
            usage();
            return 1;
        }
    }
    if (list_templates) {
        printf("%s\n", rv_chat_template_list());
        return 0;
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
        /* eager KV allocation: cap the default so a 128k training
         * context does not reserve tens of GB; -c overrides. */
        .max_ctx = ctx ? ctx : RV_DEFAULT_CTX,
        .use_vk = use_vk,
        .vk_mode = vk_mode,
        .vk_split = 0.0f,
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
    fprintf(stderr, "  arch=%s layers=%u hidden=%u ffn=%u heads=%u kvh=%u hd=%u\n",
            rv_model_arch_name(m), hp->n_layers, hp->hidden, hp->ffn,
            hp->n_heads, hp->n_kv_heads, hp->head_dim);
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
        int64_t off0 = 0;
        if (getenv("RV_ADD_BOS") && n_ids) {
            /* shift the eval window right by one: position 0 becomes
             * BOS, predictions target ids[0..n_eval-2]... simpler:
             * prepend BOS to ids and keep predicting pairs. */
            int64_t bos = atoi(getenv("RV_BOS_ID") ? getenv("RV_BOS_ID") : "1");
            int32_t *nid = malloc((n_ids + 1) * sizeof(int32_t));
            nid[0] = (int32_t)bos;
            memcpy(nid + 1, ids, n_ids * sizeof(int32_t));
            free(ids);
            ids = nid;
            n_ids += 1;
            off0 = 1; /* logits[i] at position i predict ids[i+1] */
        }
        (void)off0;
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
                double nlli = -(log(exp((double)logits[next] - mx) / sum));
                nll += nlli;
                if (getenv("RV_PPL_DEBUG") && counted < 600)
                    fprintf(stderr, "[ppl] i=%llu tok=%d nll=%.4f\n",
                            (unsigned long long)counted, next, nlli);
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
        if (!prompt) {
            RV_ERROR("--chat requires -p");
            return 1;
        }
        if (!template_explicit)
            chat_template = rv_model_chat_template(m);
        fprintf(stderr, "  chat template: %s%s\n", rv_chat_name(chat_template),
                template_explicit ? " (explicit)" : " (auto)");
        if (image_path) {
            /* SmolVLM2 vision template: the <image> marker is replaced by
             * the projector embeddings later in this function. */
            char buf[65536];
            int w = snprintf(buf, sizeof buf,
                             "<|im_start|>User:%s<image><end_of_utterance>\nAssistant:",
                             prompt);
            if (w < 0 || (size_t)w >= sizeof buf) {
                RV_ERROR("prompt too long for chat template");
                return 1;
            }
            rv_tokenizer_encode_ex(tok, buf, true, &ids, &n_ids);
        } else {
            char *buf = NULL;
            if (rv_chat_build(chat_template, system_prompt, prompt, &buf) != 0) {
                RV_ERROR("chat template build failed");
                return 1;
            }
            rv_tokenizer_encode_ex(tok, buf, true, &ids, &n_ids);
            free(buf);
        }
    } else if (prompt) {
        rv_tokenizer_encode(tok, prompt, &ids, &n_ids);
    } else {
        const char *def = "Hello";
        rv_tokenizer_encode(tok, def, &ids, &n_ids);
    }

    /* Plain (non-chat) prompts: honour tokenizer.ggml.add_bos_token.
     * Chat templates already contain their own BOS marker (llama3
     * <|begin_of_text|>, mistral <s>, gemma <bos>). */
    if (!chat_mode && rv_tokenizer_add_bos(tok) && n_ids) {
        int32_t bos = rv_tokenizer_bos(tok);
        if (bos >= 0 && ids[0] != bos) {
            int32_t *nid = rv_malloc((n_ids + 1) * sizeof(int32_t));
            nid[0] = bos;
            memcpy(nid + 1, ids, n_ids * sizeof(int32_t));
            free(ids);
            ids = nid;
            n_ids += 1;
        }
    }
    if (getenv("RV_ADD_BOS") && n_ids) {
        /* prepend BOS token (llama-cli parity test) */
        int64_t bos = atoi(getenv("RV_BOS_ID") ? getenv("RV_BOS_ID") : "1");
        int32_t *nid = malloc((n_ids + 1) * sizeof(int32_t));
        nid[0] = (int32_t)bos;
        memcpy(nid + 1, ids, n_ids * sizeof(int32_t));
        free(ids);
        ids = nid;
        n_ids += 1;
    }
    if (getenv("RV_MM_DEBUG") && n_ids) {
        fprintf(stderr, "[mmdbg] prompt_ids:");
        for (uint64_t k = 0; k < n_ids; k++)
            fprintf(stderr, " %d", ids[k]);
        fprintf(stderr, "\n");
    }
    uint64_t pos = 0;
    if (image_path) {
        /* multimodal: encode image, splice embeddings at <image> marker */
        if (!mmproj_path) { RV_ERROR("--image requires --mmproj"); return 1; }
        rv_mm *mm = NULL;
        if (rv_mm_open(&mm, mmproj_path) != 0) return 1;
        if (rv_mm_out_dim(mm) != rv_model_hparams(m)->hidden) {
            RV_ERROR("mmproj proj_dim %u != model hidden %u",
                     rv_mm_out_dim(mm), rv_model_hparams(m)->hidden);
            return 1;
        }
        uint32_t n_out = rv_mm_out_tokens(mm);
        float *embd = malloc((size_t)n_out * rv_mm_out_dim(mm) * sizeof(float));
        uint64_t t0e = rv_now_ms();
        if (rv_mm_encode(mm, image_path, embd) != 0) return 1;
        if (getenv("RV_MM_DEBUG")) {
            /* print in the same condensed form as llama-mtmd-debug */
            double s = 0;
            for (uint32_t i = 0; i < n_out * rv_mm_out_dim(mm); i++) s += embd[i];
            fprintf(stderr, "[mmdbg] final embd sum = %.6f (n=%u x %u)\n",
                    s, n_out, rv_mm_out_dim(mm));
        }
        fprintf(stderr, "  image: %s -> %u x %u embeddings in %llu ms\n",
                image_path, n_out, rv_mm_out_dim(mm),
                (unsigned long long)(rv_now_ms() - t0e));
        /* find the <image> marker token id */
        int32_t img_id = -1;
        for (uint32_t i = 0; i < rv_tokenizer_vocab_size(tok); i++)
            if (strcmp(rv_tokenizer_token_text(tok, (int32_t)i), "<image>") == 0) {
                img_id = (int32_t)i;
                break;
            }
        if (img_id < 0) { RV_ERROR("no <image> token in vocab"); return 1; }
        if (getenv("RV_MM_DEBUG")) {
            uint64_t hits = 0;
            for (uint64_t i = 0; i < n_ids; i++) if (ids[i] == img_id) hits++;
            fprintf(stderr, "[mmdbg] n_ids=%llu marker_hits=%llu first_ids:", (unsigned long long)n_ids, (unsigned long long)hits);
            for (int k = 0; k < 12 && (uint64_t)k < n_ids; k++)
                fprintf(stderr, " %d", ids[k]);
            fprintf(stderr, "\n");
        }
        /* feed: marker position gets the n_out embeddings (single-token
         * forward; n is small) */
        for (uint64_t i = 0; i < n_ids; i++) {
            if (ids[i] == img_id) {
                for (uint32_t k = 0; k < n_out; k++)
                    if (!rv_model_forward_embd(m, embd + (size_t)k * rv_mm_out_dim(mm), pos++)) {
                        RV_ERROR("embd forward failed");
                        return 1;
                    }
            } else {
                if (!rv_model_forward(m, ids[i], pos++)) {
                    RV_ERROR("forward failed");
                    return 1;
                }
            }
        }
        rv_mm_close(mm);
        free(embd);
    } else {
        /* ingest all but the LAST token: the generate loop below
         * forwards the final token itself (its logits feed the first
         * sample). Ingesting it here too would double-process it and
         * skew the KV cache ("... last last" instead of "... last"). */
        if (getenv("RV_MM_DEBUG")) {
            /* single-token ingest path (bisect vs batch) */
            for (uint64_t i = 0; i + 1 < n_ids; i++)
                if (!rv_model_forward(m, ids[i], pos++)) {
                    RV_ERROR("forward failed");
                    return 1;
                }
        } else {
        const uint64_t CHUNK = 64;
        uint64_t i = 0;
        while (n_ids > 1 && i + 1 < n_ids) {
            uint64_t t = n_ids - 1 - i < CHUNK ? n_ids - 1 - i : CHUNK;
            if (!rv_model_forward_batch(m, ids + i, t, pos)) {
                RV_ERROR("batch forward failed");
                return 1;
            }
            pos += t;
            i += t;
        }
        }
        if (n_ids == 0)
            pos = 0;
    }

    /* generate */
    rv_chat_template stop_tmpl = chat_mode ? chat_template : rv_model_chat_template(m);
    uint64_t gen_t0 = rv_now_ms();
    uint64_t generated = 0;
    int32_t cur = n_ids ? ids[n_ids - 1] : eos;
    for (int n = 0; n < n_predict; n++) {
        const float *logits = rv_model_forward(m, cur, pos++);
        if (n == 0 && getenv("RV_DUMP_LOGITS")) {
            /* top-5 for comparison with numpy reference */
            uint32_t V = rv_model_hparams(m)->vocab;
            typedef struct { float v; uint32_t i; } P;
            P top[6]; int nt = 0;
            for (uint32_t i = 0; i < V; i++) {
                float lv = logits[i];
                int k = nt < 6 ? nt++ : (lv > top[5].v ? 5 : -1);
                if (k < 0) continue;
                for (; k > 0 && top[k-1].v < lv; k--) top[k] = top[k-1];
                top[k].v = lv; top[k].i = i;
            }
            fprintf(stderr, "[logits] top5:");
            for (int k = 0; k < 5 && k < nt; k++)
                fprintf(stderr, " %u:%.4f", top[k].i, top[k].v);
            fprintf(stderr, "\n");
        }
        if (!logits)
            break;
        int32_t next;
        if (temp > 0.01f)
            next = rv_model_sample(m, temp, top_k, top_p, 0x9E3779B97F4A7C15ull ^ pos);
        else
            next = rv_model_sample(m, 0, 0, 1.0f, 0);
        if (is_stop_token(tok, stop_tmpl, eos, next))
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
