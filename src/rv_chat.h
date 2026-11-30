/* rivulet - built-in chat prompt templates
 *
 * Rivulet does not embed a jinja interpreter.  Instead it recognises the
 * common instruction formats by their special-token vocabulary (and the
 * GGUF tokenizer.chat_template string) and builds the prompt in C.
 * `--template NAME` overrides auto-detection; `--system` adds a system
 * turn where the format supports one.
 */
#ifndef RV_CHAT_H
#define RV_CHAT_H

#include "rv_common.h"
#include "rv_gguf.h"
#include "rv_tokenizer.h"

typedef enum {
    RV_CHAT_RAW = 0,
    RV_CHAT_CHATML,     /* Qwen2/2.5/3, Yi, many Hermes-style models */
    RV_CHAT_LLAMA3,     /* Llama 3.x <|start_header_id|> format */
    RV_CHAT_MISTRAL,    /* Mistral/Mixtral [INST] format */
    RV_CHAT_GEMMA,      /* Gemma/Gemma2 <start_of_turn> format */
    RV_CHAT_PHI3,       /* Phi-3/Phi-4 <|user|> format */
    RV_CHAT_ZEPHYR,     /* Zephyr <|system|>/<|user|> format */
    RV_CHAT_ALPACA,     /* plain instruction/response format */
    RV_CHAT__COUNT
} rv_chat_template;

const char *rv_chat_name(rv_chat_template t);

/* parse a --template argument. returns 0 on success, -1 if unknown. */
int rv_chat_parse(const char *name, rv_chat_template *out);

/* newline-separated list for --list-templates */
const char *rv_chat_template_list(void);

/* auto-detect from GGUF metadata + tokenizer vocab + architecture. */
rv_chat_template rv_chat_detect(const rv_gguf *g, const rv_tokenizer *tok,
                                const char *arch);

/* build a prompt. caller frees *out. system may be NULL. */
int rv_chat_build(rv_chat_template t, const char *system, const char *user,
                  char **out);

/* NULL-terminated stop-token texts for this template (may be empty). */
const char *const *rv_chat_stop_texts(rv_chat_template t);

#endif
