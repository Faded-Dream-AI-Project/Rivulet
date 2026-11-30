/* rivulet - chat template implementation */
#include "rv_chat.h"
#include <stdarg.h>

static const char *const g_names[RV_CHAT__COUNT] = {
    "raw", "chatml", "llama3", "mistral", "gemma", "phi3", "zephyr", "alpaca",
};

const char *rv_chat_name(rv_chat_template t) {
    return (t >= 0 && t < RV_CHAT__COUNT) ? g_names[t] : "raw";
}

int rv_chat_parse(const char *name, rv_chat_template *out) {
    if (!name)
        return -1;
    for (int i = 0; i < RV_CHAT__COUNT; i++) {
        if (strcmp(name, g_names[i]) == 0) {
            *out = (rv_chat_template)i;
            return 0;
        }
    }
    /* friendly aliases */
    if (strcmp(name, "qwen") == 0 || strcmp(name, "qwen2") == 0 ||
        strcmp(name, "qwen3") == 0 || strcmp(name, "hermes") == 0) {
        *out = RV_CHAT_CHATML;
        return 0;
    }
    if (strcmp(name, "llama") == 0 || strcmp(name, "llama-3") == 0 ||
        strcmp(name, "llama3.1") == 0 || strcmp(name, "llama3.2") == 0) {
        *out = RV_CHAT_LLAMA3;
        return 0;
    }
    if (strcmp(name, "none") == 0 || strcmp(name, "plain") == 0) {
        *out = RV_CHAT_RAW;
        return 0;
    }
    return -1;
}

const char *rv_chat_template_list(void) {
    return "raw chatml llama3 mistral gemma phi3 zephyr alpaca";
}

/* Prefer the actual GGUF chat_template string when it is present: it is
 * authoritative even when the architecture name is generic ("llama"). */
static rv_chat_template detect_from_template_string(const rv_gguf *g) {
    const char *ct = rv_gguf_get_str(g, "tokenizer.chat_template", "");
    if (!ct || !*ct)
        return RV_CHAT_RAW;
    if (strstr(ct, "<|start_header_id|>"))
        return RV_CHAT_LLAMA3;
    if (strstr(ct, "<|im_start|>"))
        return RV_CHAT_CHATML;
    if (strstr(ct, "<start_of_turn>"))
        return RV_CHAT_GEMMA;
    if (strstr(ct, "<|user|>"))
        return RV_CHAT_PHI3;
    if (strstr(ct, "[INST]"))
        return RV_CHAT_MISTRAL;
    if (strstr(ct, "<|system|>"))
        return RV_CHAT_ZEPHYR;
    if (strstr(ct, "### Instruction"))
        return RV_CHAT_ALPACA;
    return RV_CHAT_RAW;
}

rv_chat_template rv_chat_detect(const rv_gguf *g, const rv_tokenizer *tok,
                                const char *arch) {
    rv_chat_template t = detect_from_template_string(g);
    if (t != RV_CHAT_RAW)
        return t;

    /* fall back to the special tokens actually present in the vocab */
    if (rv_tokenizer_find_token(tok, "<|start_header_id|>") >= 0)
        return RV_CHAT_LLAMA3;
    if (rv_tokenizer_find_token(tok, "<|im_start|>") >= 0)
        return RV_CHAT_CHATML;
    if (rv_tokenizer_find_token(tok, "<start_of_turn>") >= 0)
        return RV_CHAT_GEMMA;
    if (rv_tokenizer_find_token(tok, "<|user|>") >= 0)
        return RV_CHAT_PHI3;
    if (rv_tokenizer_find_token(tok, "[INST]") >= 0)
        return RV_CHAT_MISTRAL;
    if (rv_tokenizer_find_token(tok, "<|system|>") >= 0)
        return RV_CHAT_ZEPHYR;

    if (arch && (strcmp(arch, "qwen2") == 0 || strcmp(arch, "qwen3") == 0))
        return RV_CHAT_CHATML;
    if (arch && strcmp(arch, "mistral") == 0)
        return RV_CHAT_MISTRAL;
    if (arch && (strcmp(arch, "llama") == 0 || strcmp(arch, "yi") == 0))
        return RV_CHAT_LLAMA3;
    return RV_CHAT_RAW;
}

static int appendf(char **buf, size_t *cap, size_t *len, const char *fmt, ...) {
    va_list ap;
    for (;;) {
        va_start(ap, fmt);
        int n = vsnprintf(*buf + *len, *cap - *len, fmt, ap);
        va_end(ap);
        if (n < 0)
            return -1;
        if (*len + (size_t)n < *cap) {
            *len += (size_t)n;
            return 0;
        }
        size_t need = *len + (size_t)n + 1;
        *cap = need * 2;
        *buf = rv_realloc(*buf, *cap);
    }
}

int rv_chat_build(rv_chat_template t, const char *system, const char *user,
                  char **out) {
    if (!user)
        user = "";
    size_t cap = strlen(user) + (system ? strlen(system) : 0) + 512;
    size_t len = 0;
    char *buf = rv_malloc(cap);
    buf[0] = 0;

    switch (t) {
    case RV_CHAT_CHATML:
        if (system && *system)
            appendf(&buf, &cap, &len, "<|im_start|>system\n%s<|im_end|>\n", system);
        appendf(&buf, &cap, &len,
                "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", user);
        break;
    case RV_CHAT_LLAMA3:
        appendf(&buf, &cap, &len, "<|begin_of_text|>");
        if (system && *system)
            appendf(&buf, &cap, &len,
                    "<|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|>", system);
        appendf(&buf, &cap, &len,
                "<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>", user);
        appendf(&buf, &cap, &len,
                "<|start_header_id|>assistant<|end_header_id|>\n\n");
        break;
    case RV_CHAT_MISTRAL:
        if (system && *system)
            appendf(&buf, &cap, &len, "<s>[INST] %s\n\n%s [/INST]", system, user);
        else
            appendf(&buf, &cap, &len, "<s>[INST] %s [/INST]", user);
        break;
    case RV_CHAT_GEMMA:
        appendf(&buf, &cap, &len, "<bos>");
        if (system && *system)
            appendf(&buf, &cap, &len,
                    "<start_of_turn>user\n%s\n\n%s<end_of_turn>\n<start_of_turn>model\n",
                    system, user);
        else
            appendf(&buf, &cap, &len,
                    "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", user);
        break;
    case RV_CHAT_PHI3:
        if (system && *system)
            appendf(&buf, &cap, &len, "<|system|>\n%s<|end|>\n", system);
        appendf(&buf, &cap, &len, "<|user|>\n%s<|end|>\n<|assistant|>\n", user);
        break;
    case RV_CHAT_ZEPHYR:
        if (system && *system)
            appendf(&buf, &cap, &len, "<|system|>\n%s</s>\n", system);
        appendf(&buf, &cap, &len, "<|user|>\n%s</s>\n<|assistant|>\n", user);
        break;
    case RV_CHAT_ALPACA:
        if (system && *system)
            appendf(&buf, &cap, &len, "%s\n\n", system);
        appendf(&buf, &cap, &len,
                "### Instruction:\n%s\n\n### Response:\n", user);
        break;
    case RV_CHAT_RAW:
    default:
        if (system && *system)
            appendf(&buf, &cap, &len, "%s\n\n", system);
        appendf(&buf, &cap, &len, "%s", user);
        break;
    }
    *out = buf;
    return 0;
}

static const char *const g_stop_chatml[] = { "<|im_end|>", "<|endoftext|>", NULL };
static const char *const g_stop_llama3[] = { "<|eot_id|>", "<|end_of_text|>", NULL };
static const char *const g_stop_mistral[] = { "</s>", NULL };
static const char *const g_stop_gemma[] = { "<end_of_turn>", "<eos>", NULL };
static const char *const g_stop_phi3[] = { "<|end|>", "<|endoftext|>", NULL };
static const char *const g_stop_zephyr[] = { "</s>", NULL };
static const char *const g_stop_none[] = { NULL };

const char *const *rv_chat_stop_texts(rv_chat_template t) {
    switch (t) {
    case RV_CHAT_CHATML:  return g_stop_chatml;
    case RV_CHAT_LLAMA3:  return g_stop_llama3;
    case RV_CHAT_MISTRAL: return g_stop_mistral;
    case RV_CHAT_GEMMA:   return g_stop_gemma;
    case RV_CHAT_PHI3:    return g_stop_phi3;
    case RV_CHAT_ZEPHYR:  return g_stop_zephyr;
    default:              return g_stop_none;
    }
}
