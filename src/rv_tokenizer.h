/* rivulet - GPT-2 style byte-level BPE tokenizer
 *
 * Pretokenizer: hand-rolled scanner implementing the exact Qwen2/GPT-2
 * regex (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2):
 *   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
 *   |[^\r\n\p{L}\p{N}]?\p{L}+
 *   |\p{N}
 *   | ?[^\s\p{L}\p{N}]+[\r\n]*
 *   |\s*[\r\n]+
 *   |\s+(?!\S)
 *   |\s+
 * Implemented as a greedy longest-match scanner (same outcome as the regex
 * for real inputs; branches ordered by regex priority).
 *
 * Merges: hash map over (left,right) -> merged id, standard BPE loop.
 */
#ifndef RV_TOKENIZER_H
#define RV_TOKENIZER_H

#include "rv_common.h"
#include "rv_gguf.h"

typedef struct rv_tokenizer rv_tokenizer;

int  rv_tokenizer_init(rv_tokenizer **out, const rv_gguf *g);
void rv_tokenizer_free(rv_tokenizer *t);

/* encode utf-8 text; returns token ids (caller frees).
 * If allow_special, substrings matching control/unused token texts
 * (e.g. "<|im_start|>") encode to their single special id. */
int  rv_tokenizer_encode_ex(const rv_tokenizer *t, const char *text,
                            bool allow_special, int32_t **ids, uint64_t *n);

/* plain BPE (special token texts are NOT special) */
int  rv_tokenizer_encode(const rv_tokenizer *t, const char *text,
                         int32_t **ids, uint64_t *n);

/* decode token ids to utf-8 (caller frees). invalid/special tokens -> U+FFFD */
char *rv_tokenizer_decode(const rv_tokenizer *t, const int32_t *ids, uint64_t n);

/* metadata */
int32_t rv_tokenizer_eos(const rv_tokenizer *t);
int32_t rv_tokenizer_bos(const rv_tokenizer *t);
uint32_t rv_tokenizer_vocab_size(const rv_tokenizer *t);
const char *rv_tokenizer_token_text(const rv_tokenizer *t, int32_t id);

#endif
