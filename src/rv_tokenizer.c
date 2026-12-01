/* rivulet - GPT-2 style byte-level BPE tokenizer implementation
 *
 * Pretokenizer: hand-rolled scanner implementing the Qwen2/GPT-2 regex
 * (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2), matched branch-by-branch:
 *   1. (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
 *   2. [^\r\n\p{L}\p{N}]?\p{L}+
 *   3. \p{N}
 *   4. ?[^\s\p{L}\p{N}]+[\r\n]*
 *   5. \s*[\r\n]+
 *   6. \s+(?!\S)
 *   7. \s+
 *
 * Byte-level encoding uses the GPT-2 visible-byte map (space -> 'Ġ' etc).
 */
#include "rv_tokenizer.h"
#include "rv_log.h"

#include "rv_unicode_data.h"

/* --- utf8 helpers ------------------------------------------------------ */

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static uint32_t utf8_decode(const char **pp) {
    const uint8_t *s = (const uint8_t *)*pp;
    uint8_t c = *s;
    if (c < 0x80) {
        *pp += 1;
        return c;
    }
    if ((c & 0xE0) == 0xC0 && (s[1] & 0xC0) == 0x80) {
        *pp += 2;
        return ((c & 0x1F) << 6) | (s[1] & 0x3F);
    }
    if ((c & 0xF0) == 0xE0 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        *pp += 3;
        return ((c & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F);
    }
    if ((c & 0xF8) == 0xF0 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 &&
        (s[3] & 0xC0) == 0x80) {
        *pp += 4;
        return ((c & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);
    }
    *pp += 1;
    return 0xFFFD;
}

static int utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* --- unicode class tables (generated) ---------------------------------- */

/* rv_cprange is defined in rv_unicode_data.h (generated) */

static bool cp_in_table(uint32_t cp, const struct rv_cprange *tbl, int n) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < tbl[mid].first)
            hi = mid - 1;
        else if (cp > tbl[mid].last)
            lo = mid + 1;
        else
            return true;
    }
    return false;
}

static bool cp_is_letter(uint32_t cp) { return cp_in_table(cp, rv_cp_letter, RV_N_CP_LETTER); }
static bool cp_is_number(uint32_t cp) { return cp_in_table(cp, rv_cp_number, RV_N_CP_NUMBER); }
static bool cp_is_space(uint32_t cp)  { return cp_in_table(cp, rv_cp_whitespace, RV_N_CP_WHITESPACE); }

/* regex \s = [\t\n\x0b\x0c\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]
 * our White_Space table covers exactly this set. */

/* --- GPT-2 byte <-> visible codepoint maps ----------------------------- */
/* bytes 33..126, 161..172, 174..255 map to themselves;
 * the other 68 bytes map to 256..323 in order. */

static uint32_t g_byte_to_cp[256];
static bool g_maps_init = false;

static void init_byte_maps(void) {
    if (g_maps_init)
        return;
    int n = 256;
    for (int i = 0; i < 256; i++) {
        if ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255))
            g_byte_to_cp[i] = (uint32_t)i;
        else
            g_byte_to_cp[i] = (uint32_t)(n++);
    }
    g_maps_init = true;
}

/* reverse: codepoint -> byte (identity for the self-mapped range) */
static int g_cp_to_byte[324];
static bool g_rev_init = false;

static void init_rev_map(void) {
    if (g_rev_init)
        return;
    for (int i = 0; i < 324; i++)
        g_cp_to_byte[i] = -1;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = g_byte_to_cp[b];
        if (cp < 324)
            g_cp_to_byte[cp] = b;
    }
    g_rev_init = true;
}

/* --- hash maps ---------------------------------------------------------- */

static uint64_t hash_str(const char *s, uint64_t len) {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ull;
    }
    return h;
}

#define TXT_BUCKETS (1 << 17)

typedef struct txt_entry {
    uint64_t h;
    uint64_t len;
    const char *s;
    int32_t id;
    struct txt_entry *next;
} txt_entry;

typedef enum {
    RV_PRE_QWEN2 = 0,      /* \p{N}: one digit per piece */
    RV_PRE_LLAMA3,         /* \p{N}{1,3}: up to three digits per piece */
    RV_PRE_GPT2,           /* ?\p{N}+: optional space + all digits */
} rv_pre_type;

struct rv_tokenizer {
    char **tokens;
    uint8_t *token_type;   /* ggml token types: 1 normal, 2 control, 3 bytes, 4 unused */
    uint32_t n_vocab;
    int32_t eos_id, bos_id;
    bool add_bos;
    bool is_spm;           /* tokenizer.ggml.model == "llama"/"spm" */
    float *scores;         /* SPM token scores (NULL for GPT-2 BPE) */
    int32_t byte_id[256];  /* "<0xXX>" byte-fallback token id, -1 if absent */
    char pre[32];
    rv_pre_type pre_type;
    txt_entry **txt_tbl;   /* token text -> id */
    /* merges: pair (id_a, id_b) -> merged id, with rank */
    struct merge_ent {
        int32_t a, b, out;
        int32_t rank;
        struct merge_ent *next;
    } **merge_tbl;
#define MERGE_BUCKETS (1 << 16)
};

static void txt_insert(txt_entry **tbl, const char *s, uint64_t len, int32_t id) {
    uint64_t h = hash_str(s, len);
    txt_entry *e = rv_malloc(sizeof(*e));
    e->h = h;
    e->len = len;
    e->s = s;
    e->id = id;
    e->next = tbl[h & (TXT_BUCKETS - 1)];
    tbl[h & (TXT_BUCKETS - 1)] = e;
}

static int32_t txt_lookup(const rv_tokenizer *t, const char *s, uint64_t len) {
    uint64_t h = hash_str(s, len);
    for (txt_entry *e = t->txt_tbl[h & (TXT_BUCKETS - 1)]; e; e = e->next)
        if (e->h == h && e->len == len && memcmp(e->s, s, len) == 0)
            return e->id;
    return -1;
}

static uint64_t hash_pair(int32_t a, int32_t b) {
    return ((uint64_t)(uint32_t)a << 32) ^ (uint64_t)(uint32_t)b * 1099511628211ull;
}

static void merge_insert(rv_tokenizer *t, int32_t a, int32_t b, int32_t out, int32_t rank) {
    uint64_t h = hash_pair(a, b);
    struct merge_ent *e = rv_malloc(sizeof(*e));
    e->a = a; e->b = b; e->out = out; e->rank = rank;
    e->next = t->merge_tbl[h & (MERGE_BUCKETS - 1)];
    t->merge_tbl[h & (MERGE_BUCKETS - 1)] = e;
}

static const struct merge_ent *merge_lookup(const rv_tokenizer *t, int32_t a, int32_t b) {
    uint64_t h = hash_pair(a, b);
    for (const struct merge_ent *e = t->merge_tbl[h & (MERGE_BUCKETS - 1)]; e; e = e->next)
        if (e->a == a && e->b == b)
            return e;
    return NULL;
}

/* --- pretokenizer -------------------------------------------------------- */
/* Produces byte ranges of the input. Output: array of (offset, len). */

typedef struct {
    uint64_t off, len;
} piece_t;


/* append piece helpers with dynamic array */
typedef struct {
    piece_t *v;
    uint64_t n, cap;
} pieces_t;

static void push_piece(pieces_t *ps, uint64_t off, uint64_t len) {
    if (ps->n == ps->cap) {
        ps->cap = ps->cap ? ps->cap * 2 : 64;
        ps->v = rv_realloc(ps->v, ps->cap * sizeof(piece_t));
    }
    ps->v[ps->n].off = off;
    ps->v[ps->n].len = len;
    ps->n++;
}

/* decode codepoint at p; advance; returns cp and length via out */
static uint32_t cp_at(const char *p, const char *end, int *len) {
    if (p >= end) {
        *len = 0;
        return 0xFFFFFFFF;
    }
    const char *q = p;
    uint32_t cp = utf8_decode(&q);
    *len = (int)(q - p);
    return cp;
}

static void pretokenize(const char *s, uint64_t n, rv_pre_type pre, pieces_t *out) {
    uint64_t i = 0;
    while (i < n) {
        /* try contraction branch: '(s|t|re|ve|m|ll|d) case-insensitive pairs */
        if (s[i] == '\'' && i + 2 < n + 0) {
            char a = s[i + 1];
            if (a && i + 2 < n) {
                char b = s[i + 2];
                bool two = (a == 's' || a == 'S' || a == 't' || a == 'T' || a == 'm' ||
                            a == 'M' || a == 'v' || a == 'V');
                bool ll = (a == 'l' || a == 'L') && (b == 'l' || b == 'L');
                bool re_ = (a == 'r' || a == 'R') && (b == 'e' || b == 'E');
                bool ve = (a == 'v' || a == 'V') && (b == 'e' || b == 'E');
                if (i + 2 < n && (ll || re_ || ve)) {
                    push_piece(out, i, 3);
                    i += 3;
                    continue;
                }
                if (i + 1 < n && two) {
                    push_piece(out, i, 2);
                    i += 2;
                    continue;
                }
            }
        }

        int l1;
        uint32_t c1 = cp_at(s + i, s + n, &l1);
        if (l1 == 0)
            break;

        /* branch 2: [^\r\n\p{L}\p{N}]?\p{L}+  (optional single prefix char
         * that is not \r, \n, letter or number - CAN be a space or tab -
         * followed by 1+ letters) */
        {
            bool matched = false;
            if (cp_is_letter(c1)) {
                uint64_t j = i + (uint64_t)l1;
                for (;;) {
                    int lj;
                    uint32_t cj = cp_at(s + j, s + n, &lj);
                    if (lj == 0 || !cp_is_letter(cj))
                        break;
                    j += (uint64_t)lj;
                }
                push_piece(out, i, j - i);
                i = j;
                matched = true;
            } else if (c1 != '\r' && c1 != '\n') {
                /* prefix can be any char except \r\n/L/N (incl. space) */
                uint64_t j = i + (uint64_t)l1;
                int lj;
                uint32_t cj = cp_at(s + j, s + n, &lj);
                if (lj > 0 && cp_is_letter(cj)) {
                    j += (uint64_t)lj;
                    for (;;) {
                        cj = cp_at(s + j, s + n, &lj);
                        if (lj == 0 || !cp_is_letter(cj))
                            break;
                        j += (uint64_t)lj;
                    }
                    push_piece(out, i, j - i);
                    i = j;
                    matched = true;
                }
            }
            if (matched)
                continue;
        }

        /* GPT-2 keeps a single leading space attached to a digit run
         * (" ?\p{N}+").  Do that before the generic whitespace branch. */
        if (pre == RV_PRE_GPT2 && c1 == ' ') {
            int lnext;
            uint32_t cnext = cp_at(s + i + 1, s + n, &lnext);
            if (lnext > 0 && cp_is_number(cnext)) {
                uint64_t j = i + 1;
                for (;;) {
                    int lj;
                    uint32_t cj = cp_at(s + j, s + n, &lj);
                    if (lj == 0 || !cp_is_number(cj))
                        break;
                    j += (uint64_t)lj;
                }
                push_piece(out, i, j - i);
                i = j;
                continue;
            }
        }

        /* branch 3: numbers.  qwen2 uses \p{N} (one digit), llama3
         * uses \p{N}{1,3}, GPT-2 uses ?\p{N}+ (whole run, optional
         * leading space).  This is the main pretokenizer difference
         * between the Qwen and Llama 3 tokenizer families. */
        if (cp_is_number(c1)) {
            uint64_t j = i + (uint64_t)l1;
            uint64_t max_digits = (pre == RV_PRE_QWEN2) ? 1 : (pre == RV_PRE_LLAMA3 ? 3 : UINT64_MAX);
            uint64_t ndig = 1;
            while (ndig < max_digits) {
                int lj;
                uint32_t cj = cp_at(s + j, s + n, &lj);
                if (lj == 0 || !cp_is_number(cj))
                    break;
                j += (uint64_t)lj;
                ndig++;
            }
            push_piece(out, i, j - i);
            i = j;
            continue;
        }

        /* branch 4: ?[^\s\p{L}\p{N}]+[\r\n]*  ('?' = literal space 0x20) */
        {
            uint64_t j = i;
            if (c1 == ' ') {
                j += 1;
            }
            int lj;
            uint32_t cj = cp_at(s + j, s + n, &lj);
            if (lj > 0 && !cp_is_space(cj) && !cp_is_letter(cj) && !cp_is_number(cj)) {
                while (lj > 0 && !cp_is_space(cj) && !cp_is_letter(cj) && !cp_is_number(cj)) {
                    j += (uint64_t)lj;
                    cj = cp_at(s + j, s + n, &lj);
                }
                while (lj > 0 && (cj == '\r' || cj == '\n')) {
                    j += (uint64_t)lj;
                    cj = cp_at(s + j, s + n, &lj);
                }
                push_piece(out, i, j - i);
                i = j;
                continue;
            }
        }

        /* branch 5: \s*[\r\n]+ */
        {
            uint64_t j = i;
            int lj;
            /* consume \s* */
            for (;;) {
                uint32_t cj = cp_at(s + j, s + n, &lj);
                if (lj == 0 || !cp_is_space(cj))
                    break;
                j += (uint64_t)lj;
            }
            /* need at least one \r or \n AFTER the \s* (regex backtracks:
             * \s* is greedy but overall match needs [\r\n]+; the first \r\n
             * may be inside the \s* run) */
            uint64_t k = j;
            uint32_t ck;
            int lk;
            for (;;) {
                ck = cp_at(s + k, s + n, &lk);
                if (lk == 0 || (ck != '\r' && ck != '\n'))
                    break;
                k += (uint64_t)lk;
            }
            if (k > j || (j > i && k == j)) {
                /* matched some \r\n; also include leading \s* before them.
                 * we must recompute: \s* then [\r\n]+ - our loop above may
                 * have eaten \r\n into \s*. Redo properly: */
                /* find the longest \s* prefix such that at least one \r\n follows */
                uint64_t best_end = 0;
                uint64_t p = i;
                for (;;) {
                    /* try: \s* = [i, p), then [\r\n]+ from p */
                    uint64_t q = p;
                    int lq;
                    for (;;) {
                        uint32_t cq = cp_at(s + q, s + n, &lq);
                        if (lq == 0 || (cq != '\r' && cq != '\n'))
                            break;
                        q += (uint64_t)lq;
                    }
                    if (q > p)
                        best_end = q; /* valid: at least one \r\n after prefix */
                    /* extend prefix by one more \s char */
                    int lp;
                    uint32_t cpp_ = cp_at(s + p, s + n, &lp);
                    if (lp == 0 || !cp_is_space(cpp_))
                        break;
                    p += (uint64_t)lp;
                }
                if (best_end > i) {
                    push_piece(out, i, best_end - i);
                    i = best_end;
                    continue;
                }
            }
        }

        /* branch 6: \s+(?!\S) - whitespace run not followed by non-space
         * branch 7: \s+ */
        if (cp_is_space(c1)) {
            uint64_t j = i + (uint64_t)l1;
            int lj;
            for (;;) {
                uint32_t cj = cp_at(s + j, s + n, &lj);
                if (lj == 0 || !cp_is_space(cj))
                    break;
                j += (uint64_t)lj;
            }
            /* (?!\S): if next char exists and is non-space, regex backtracks
             * one whitespace char (GPT-2: leaves last space to next token) */
            uint32_t cnext;
            int lnext;
            cnext = cp_at(s + j, s + n, &lnext);
            if (lnext > 0 && !cp_is_space(cnext)) {
                /* back off exactly one whitespace char (codepoint) */
                uint64_t back = j;
                /* find start of last codepoint in [i, j) */
                uint64_t q = j - 1;
                while (q > i && ((uint8_t)s[q] & 0xC0) == 0x80)
                    q--;
                back = q;
                if (back > i)
                    j = back;
                else
                    j = i + (uint64_t)l1; /* single space before non-space: branch 7 fails too;
                                             it stays for next token */
            }
            push_piece(out, i, j - i);
            i = j;
            continue;
        }

        /* fallback: single char (shouldn't happen) */
        push_piece(out, i, (uint64_t)l1);
        i += (uint64_t)l1;
    }
}

/* --- BPE merge ----------------------------------------------------------- */

/* word: sequence of token ids (each initially a 1-byte token or unknown) */
static void bpe_apply(const rv_tokenizer *t, int32_t *word, uint64_t *n_word) {
    while (*n_word >= 2) {
        /* find lowest-rank adjacent pair */
        int32_t best_rank = INT32_MAX;
        uint64_t best_i = 0;
        for (uint64_t k = 0; k + 1 < *n_word; k++) {
            const struct merge_ent *e = merge_lookup(t, word[k], word[k + 1]);
            if (e && e->rank < best_rank) {
                best_rank = e->rank;
                best_i = k;
            }
        }
        if (best_rank == INT32_MAX)
            break;
        /* merge all adjacent occurrences of this exact pair, left to right */
        int32_t a = word[best_i], b = word[best_i + 1];
        const struct merge_ent *e = merge_lookup(t, a, b);
        uint64_t w = 0;
        for (uint64_t r = 0; r < *n_word; ) {
            if (r + 1 < *n_word && word[r] == a && word[r + 1] == b) {
                word[w++] = e->out;
                r += 2;
            } else {
                word[w++] = word[r++];
            }
        }
        *n_word = w;
    }
}

/* --- SentencePiece (SPM) BPE --------------------------------------------- *
 * SPM GGUFs (tokenizer.ggml.model = "llama") carry per-token *scores*, not
 * merge ranks.  Encoding is the classic SentencePiece BPE: normalise spaces
 * to U+2581 and add a dummy prefix, start from one symbol per UTF-8
 * codepoint, then repeatedly merge the adjacent pair whose merged token has
 * the highest score.  The old code fed these models through the GPT-2 byte
 * map with an empty merge table, so prompts became one token per character
 * and decode printed raw U+2581 ("▁") instead of spaces. */

typedef struct {
    float score;
    int32_t l, r;
    uint32_t lv, rv;
} spm_cand;

typedef struct {
    char *s;
    uint64_t len;
    uint32_t ver;
} spm_sym;

static void spm_heap_push(spm_cand *h, uint32_t *n, spm_cand c) {
    uint32_t i = (*n)++;
    h[i] = c;
    while (i) {
        uint32_t p = (i - 1) / 2;
        if (!(h[i].score > h[p].score))
            break;
        spm_cand tmp = h[i]; h[i] = h[p]; h[p] = tmp;
        i = p;
    }
}

static spm_cand spm_heap_pop(spm_cand *h, uint32_t *n) {
    spm_cand top = h[0];
    h[0] = h[--(*n)];
    uint32_t i = 0;
    for (;;) {
        uint32_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < *n && h[l].score > h[m].score) m = l;
        if (r < *n && h[r].score > h[m].score) m = r;
        if (m == i)
            break;
        spm_cand tmp = h[i]; h[i] = h[m]; h[m] = tmp;
        i = m;
    }
    return top;
}

#define SPM_SPACE "\xE2\x96\x81"   /* U+2581 LOWER ONE EIGHTH BLOCK */

static int encode_spm(const rv_tokenizer *t, const char *text, uint64_t n,
                      int32_t **ids_out, uint64_t *n_out) {
    if (n > (UINT64_MAX - 8) / 3)
        return -1;
    uint64_t ncap = n * 3 + 8;
    char *norm = rv_malloc(ncap);
    uint64_t nn = 0;
    memcpy(norm + nn, SPM_SPACE, 3);      /* dummy prefix */
    nn += 3;
    for (uint64_t i = 0; i < n; i++) {
        if (text[i] == ' ') {
            memcpy(norm + nn, SPM_SPACE, 3);
            nn += 3;
        } else {
            norm[nn++] = text[i];
        }
    }
    norm[nn] = 0;

    /* one symbol per UTF-8 codepoint */
    uint32_t nsym = 0, symcap = 64;
    spm_sym *sym = rv_malloc(symcap * sizeof(*sym));
    for (uint64_t i = 0; i < nn; ) {
        const char *q = norm + i, *qp = q;
        (void)utf8_decode(&qp);
        uint64_t cl = (uint64_t)(qp - q);
        if (cl == 0)
            cl = 1;
        if (nsym == symcap) {
            symcap *= 2;
            sym = rv_realloc(sym, symcap * sizeof(*sym));
        }
        sym[nsym].s = rv_malloc(cl + 1);
        memcpy(sym[nsym].s, norm + i, cl);
        sym[nsym].s[cl] = 0;
        sym[nsym].len = cl;
        sym[nsym].ver = 0;
        nsym++;
        i += cl;
    }

    int32_t *prv = rv_malloc((nsym + 1) * sizeof(int32_t));
    int32_t *nxt = rv_malloc((nsym + 1) * sizeof(int32_t));
    uint8_t *alive = rv_malloc(nsym + 1);
    for (uint32_t i = 0; i < nsym; i++) {
        prv[i] = i ? (int32_t)i - 1 : -1;
        nxt[i] = (i + 1 < nsym) ? (int32_t)i + 1 : -1;
        alive[i] = 1;
    }

    uint32_t hcap = 4 * nsym + 16, hn = 0;
    spm_cand *heap = rv_malloc(hcap * sizeof(*heap));
    char *cat = rv_malloc(nn + 1);

#define SPM_PUSH_CAND(L, R)                                                   \
    do {                                                                      \
        int32_t l_ = (L), r_ = (R);                                           \
        if (l_ >= 0 && r_ >= 0 && alive[l_] && alive[r_] &&                   \
            nxt[l_] == r_ && hn < hcap) {                                     \
            uint64_t ncat_ = sym[l_].len + sym[r_].len;                       \
            memcpy(cat, sym[l_].s, sym[l_].len);                              \
            memcpy(cat + sym[l_].len, sym[r_].s, sym[r_].len);                \
            int32_t id_ = txt_lookup(t, cat, ncat_);                          \
            if (id_ >= 0) {                                                   \
                spm_cand c_;                                                  \
                c_.score = t->scores ? t->scores[id_] : (float)ncat_;         \
                c_.l = l_; c_.r = r_;                                         \
                c_.lv = sym[l_].ver; c_.rv = sym[r_].ver;                     \
                spm_heap_push(heap, &hn, c_);                                 \
            }                                                                 \
        }                                                                     \
    } while (0)

    for (uint32_t i = 0; i + 1 < nsym; i++)
        SPM_PUSH_CAND((int32_t)i, (int32_t)i + 1);

    while (hn) {
        spm_cand c = spm_heap_pop(heap, &hn);
        if (c.l < 0 || c.r < 0 || !alive[c.l] || !alive[c.r])
            continue;
        if (nxt[c.l] != c.r)
            continue;
        if (sym[c.l].ver != c.lv || sym[c.r].ver != c.rv)
            continue;
        /* merge right into left */
        uint64_t nl = sym[c.l].len + sym[c.r].len;
        char *buf = rv_malloc(nl + 1);
        memcpy(buf, sym[c.l].s, sym[c.l].len);
        memcpy(buf + sym[c.l].len, sym[c.r].s, sym[c.r].len);
        buf[nl] = 0;
        free(sym[c.l].s);
        sym[c.l].s = buf;
        sym[c.l].len = nl;
        sym[c.l].ver++;
        free(sym[c.r].s);
        sym[c.r].s = NULL;
        alive[c.r] = 0;
        int32_t nx = nxt[c.r];
        nxt[c.l] = nx;
        if (nx >= 0)
            prv[nx] = c.l;
        if (prv[c.l] >= 0)
            SPM_PUSH_CAND(prv[c.l], c.l);
        if (nx >= 0)
            SPM_PUSH_CAND(c.l, nx);
    }
#undef SPM_PUSH_CAND

    uint64_t ocap = nsym * 4 + 16, on = 0;
    int32_t *out = rv_malloc(ocap * sizeof(int32_t));
#define SPM_EMIT(ID)                                                          \
    do {                                                                      \
        if (on == ocap) {                                                     \
            ocap *= 2;                                                        \
            out = rv_realloc(out, ocap * sizeof(int32_t));                    \
        }                                                                     \
        out[on++] = (ID);                                                     \
    } while (0)
    for (int32_t i = nsym ? 0 : -1; i >= 0; i = nxt[i]) {
        if (!alive[i])
            continue;
        int32_t id = txt_lookup(t, sym[i].s, sym[i].len);
        if (id >= 0) {
            SPM_EMIT(id);
        } else {
            /* byte fallback: one <0xXX> token per raw byte */
            for (uint64_t b = 0; b < sym[i].len; b++) {
                int32_t bid = t->byte_id[(uint8_t)sym[i].s[b]];
                if (bid >= 0)
                    SPM_EMIT(bid);
            }
        }
    }
#undef SPM_EMIT

    for (uint32_t i = 0; i < nsym; i++)
        free(sym[i].s);
    free(sym);
    free(prv);
    free(nxt);
    free(alive);
    free(heap);
    free(cat);
    free(norm);

    *ids_out = out;
    *n_out = on;
    return 0;
}

/* --- public API ------------------------------------------------------------ */

int rv_tokenizer_init(rv_tokenizer **out, const rv_gguf *g) {
    const char **tok_strs = NULL;
    const uint32_t *types = NULL;
    uint64_t n_tokens = 0, n_types = 0;
    if (!rv_gguf_get_str_array(g, "tokenizer.ggml.tokens", &tok_strs, &n_tokens)) {
        RV_ERROR("tokenizer: no tokenizer.ggml.tokens");
        return -1;
    }
    rv_gguf_get_u32_array(g, "tokenizer.ggml.token_type", &types, &n_types);

    init_byte_maps();
    init_rev_map();

    rv_tokenizer *t = rv_calloc(1, sizeof(rv_tokenizer));
    t->n_vocab = (uint32_t)n_tokens;
    t->tokens = rv_calloc(n_tokens, sizeof(char *));
    t->token_type = rv_calloc(n_tokens, 1);
    t->txt_tbl = rv_calloc(TXT_BUCKETS, sizeof(txt_entry *));
    t->merge_tbl = rv_calloc(MERGE_BUCKETS, sizeof(struct merge_ent *));

    for (uint64_t i = 0; i < n_tokens; i++) {
        t->tokens[i] = strdup(tok_strs[i]);
        t->token_type[i] = (i < n_types) ? (uint8_t)types[i] : 1;
        txt_insert(t->txt_tbl, t->tokens[i], strlen(t->tokens[i]), (int32_t)i);
    }
    t->eos_id = (int32_t)rv_gguf_get_i32(g, "tokenizer.ggml.eos_token_id", -1);
    t->bos_id = (int32_t)rv_gguf_get_i32(g, "tokenizer.ggml.bos_token_id", -1);
    t->add_bos = rv_gguf_get_bool(g, "tokenizer.ggml.add_bos_token", false);
    snprintf(t->pre, sizeof t->pre, "%s",
             rv_gguf_get_str(g, "tokenizer.ggml.pre", ""));
    /* Pretokenizer families.  The default is qwen2 (phase-1 behaviour);
     * llama-bpe differs only in number grouping, GPT-2/SmolLM keep a
     * leading space on digit runs. */
    if (strcmp(t->pre, "llama-bpe") == 0)
        t->pre_type = RV_PRE_LLAMA3;
    else if (strcmp(t->pre, "gpt-2") == 0 || strcmp(t->pre, "smollm") == 0 ||
             strcmp(t->pre, "olmo") == 0 || strcmp(t->pre, "stablelm2") == 0)
        t->pre_type = RV_PRE_GPT2;
    else
        t->pre_type = RV_PRE_QWEN2;

    /* tokenizer.ggml.model: "gpt2" is byte-level BPE (merges), while
     * "llama"/"spm" is SentencePiece (scores, U+2581 space marker). */
    const char *tok_model = rv_gguf_get_str(g, "tokenizer.ggml.model", "");
    t->is_spm = (strcmp(tok_model, "llama") == 0 ||
                 strcmp(tok_model, "spm") == 0);
    for (int i = 0; i < 256; i++)
        t->byte_id[i] = -1;
    if (t->is_spm) {
        uint64_t n_scores = 0;
        const float *scores = rv_gguf_get_f32_array(g, "tokenizer.ggml.scores",
                                                    &n_scores);
        if (scores && n_scores) {
            t->scores = rv_calloc(t->n_vocab, sizeof(float));
            for (uint32_t i = 0; i < t->n_vocab; i++)
                t->scores[i] = (i < n_scores) ? scores[i] : -1e30f;
        }
        /* byte-fallback tokens: "<0xXX>" (exactly six chars) */
        for (uint32_t i = 0; i < t->n_vocab; i++) {
            const char *s = t->tokens[i];
            if (s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>' &&
                s[6] == 0) {
                int hi = hexval(s[3]), lo = hexval(s[4]);
                if (hi >= 0 && lo >= 0)
                    t->byte_id[hi * 16 + lo] = (int32_t)i;
            }
        }
    }

    /* merges: "A B" -> id of concat(A,B), rank = list index */
    const char **merges = NULL;
    uint64_t n_merges = 0;
    if (rv_gguf_get_str_array(g, "tokenizer.ggml.merges", &merges, &n_merges)) {
        for (uint64_t mi = 0; mi < n_merges; mi++) {
            const char *m = merges[mi];
            const char *sp = strchr(m, ' ');
            if (!sp)
                continue;
            uint64_t la = (uint64_t)(sp - m);
            const char *b = sp + 1;
            uint64_t lb = strlen(b);
            int32_t ida = txt_lookup(t, m, la);
            int32_t idb = txt_lookup(t, b, lb);
            if (ida < 0 || idb < 0)
                continue; /* merge refers to non-vocab pair (happens) */
            /* merged text = a ++ b */
            char *cat = rv_malloc(la + lb + 1);
            memcpy(cat, m, la);
            memcpy(cat + la, b, lb);
            cat[la + lb] = 0;
            int32_t out_id = txt_lookup(t, cat, la + lb);
            free(cat);
            if (out_id < 0)
                continue;
            merge_insert(t, ida, idb, out_id, (int32_t)mi);
        }
    }

    *out = t;
    return 0;
}

void rv_tokenizer_free(rv_tokenizer *t) {
    if (!t)
        return;
    for (uint32_t i = 0; i < t->n_vocab; i++)
        free(t->tokens[i]);
    free(t->tokens);
    free(t->token_type);
    free(t->scores);
    for (int i = 0; i < TXT_BUCKETS; i++) {
        txt_entry *e = t->txt_tbl[i];
        while (e) {
            txt_entry *nx = e->next;
            free(e);
            e = nx;
        }
    }
    free(t->txt_tbl);
    for (int i = 0; i < MERGE_BUCKETS; i++) {
        struct merge_ent *e = t->merge_tbl[i];
        while (e) {
            struct merge_ent *nx = e->next;
            free(e);
            e = nx;
        }
    }
    free(t->merge_tbl);
    free(t);
}

/* plain BPE encode (special token texts are not special) */
int rv_tokenizer_encode(const rv_tokenizer *t, const char *text,
                        int32_t **ids_out, uint64_t *n_out) {
    return rv_tokenizer_encode_ex(t, text, false, ids_out, n_out);
}

/* encode with optional special-token pre-scan: control/unused token texts
 * are matched greedily left-to-right and emit their single id. */
int rv_tokenizer_encode_ex(const rv_tokenizer *t, const char *text,
                           bool allow_special, int32_t **ids_out, uint64_t *n_out) {
    uint64_t n = strlen(text);

    if (allow_special) {
        /* collect special token texts (types 2 control, 3 user-defined,
         * 4 unused), longest first; scan input left to right; on match
         * emit id directly */
        typedef struct { const char *s; uint64_t len; int32_t id; } spec_t;
        spec_t specs[512];
        uint32_t n_spec = 0;
        for (uint32_t i = 0; i < t->n_vocab && n_spec < 512; i++) {
            if (t->token_type[i] == 2 || t->token_type[i] == 3 || t->token_type[i] == 4) {
                uint64_t l = strlen(t->tokens[i]);
                if (l >= 2) { /* ignore 0/1-char specials */
                    specs[n_spec].s = t->tokens[i];
                    specs[n_spec].len = l;
                    specs[n_spec].id = (int32_t)i;
                    n_spec++;
                }
            }
        }
        /* sort by length desc (greedy longest match) */
        for (uint32_t a = 0; a + 1 < n_spec; a++)
            for (uint32_t b = 0; b + 1 < n_spec - a; b++)
                if (specs[b].len < specs[b + 1].len) {
                    spec_t tmp = specs[b];
                    specs[b] = specs[b + 1];
                    specs[b + 1] = tmp;
                }

        int32_t *out = rv_malloc(n + 16 > 16 ? (n / 2 + 16) * sizeof(int32_t) : 16 * sizeof(int32_t));
        uint64_t out_n = 0, out_cap = n / 2 + 16;
        uint64_t i = 0;
        while (i < n) {
            /* try specials at this offset */
            uint32_t hit = UINT32_MAX;
            for (uint32_t s = 0; s < n_spec; s++) {
                if (specs[s].len <= n - i &&
                    memcmp(text + i, specs[s].s, specs[s].len) == 0) {
                    hit = s;
                    break;
                }
            }
            if (hit != UINT32_MAX) {
                if (out_n == out_cap) {
                    out_cap *= 2;
                    out = rv_realloc(out, out_cap * sizeof(int32_t));
                }
                out[out_n++] = specs[hit].id;
                i += specs[hit].len;
                continue;
            }
            /* ordinary text until next special start: find the earliest
             * position where any special begins; cheaper approach - scan
             * forward one byte at a time checking '<' as a heuristic start,
             * but be safe: just check every byte */
            uint64_t j = i + 1;
            while (j < n) {
                bool any = false;
                for (uint32_t s = 0; s < n_spec; s++) {
                    if (specs[s].len <= n - j &&
                        memcmp(text + j, specs[s].s, specs[s].len) == 0) {
                        any = true;
                        break;
                    }
                }
                if (any)
                    break;
                j++;
            }
            /* encode [i, j) as plain BPE and append */
            char *seg = rv_malloc(j - i + 1);
            memcpy(seg, text + i, j - i);
            seg[j - i] = 0;
            int32_t *sub;
            uint64_t n_sub;
            rv_tokenizer_encode_ex(t, seg, false, &sub, &n_sub);
            while (out_n + n_sub > out_cap) {
                out_cap *= 2;
                out = rv_realloc(out, out_cap * sizeof(int32_t));
            }
            memcpy(out + out_n, sub, n_sub * sizeof(int32_t));
            out_n += n_sub;
            free(sub);
            free(seg);
            i = j;
        }
        *ids_out = out;
        *n_out = out_n;
        return 0;
    }

    uint64_t unused = n;
    (void)unused;
    if (t->is_spm)
        return encode_spm(t, text, n, ids_out, n_out);

    pieces_t ps = {0};
    pretokenize(text, n, t->pre_type, &ps);

    uint64_t n_out_local = 0;
    /* upper bound: each piece can explode to many tokens in theory; we grow */
    uint64_t out_cap = ps.n * 2 + 16;
    int32_t *out = rv_malloc(out_cap * sizeof(int32_t));

    char mapbuf[8]; /* utf8 of mapped codepoint, up to 2 bytes needed (cp<=323 -> <=2 bytes) */
    for (uint64_t pi = 0; pi < ps.n; pi++) {
        const char *p = text + ps.v[pi].off;
        uint64_t plen = ps.v[pi].len;
        /* build word as ids: first try whole-piece lookup (fast path), else
         * per-byte tokens + BPE */
        int32_t whole = txt_lookup(t, p, plen);
        if (whole >= 0) {
            if (n_out_local == out_cap) {
                out_cap *= 2;
                out = rv_realloc(out, out_cap * sizeof(int32_t));
            }
            out[n_out_local++] = whole;
            continue;
        }
        /* map bytes -> visible string */
        char vis[512];
        uint64_t vl = 0;
        if (plen > sizeof(vis) / 2) {
            /* long piece: heap */
            char *hv = rv_malloc(plen * 2 + 1);
            for (uint64_t bi = 0; bi < plen; bi++)
                hv[vl++] = (char)g_byte_to_cp[(uint8_t)p[bi]]; /* cp<=255 -> 1 byte utf8 (identity range) or <=323 -> 2 bytes */
            /* NOTE: cp 256..323 encode as 2 utf8 bytes! handled below */
            vl = 0;
            for (uint64_t bi = 0; bi < plen; bi++) {
                uint32_t cp = g_byte_to_cp[(uint8_t)p[bi]];
                vl += (uint64_t)utf8_encode(cp, hv + vl);
            }
            hv[vl] = 0;
            /* word ids */
            int32_t *word = rv_malloc((vl + 1) * sizeof(int32_t));
            uint64_t nw = 0;
            /* split vis into existing longest tokens greedily as initial state:
             * BPE needs initial symbols = the pre-merge tokens. GPT-2 starts
             * from single characters. We start from single utf8 codepoints'
             * token ids (bytes). */
            for (uint64_t bi = 0; bi < vl;) {
                const char *q = hv + bi;
                const char *qp = q;
                uint32_t cp = utf8_decode(&qp);
                int cpl = (int)(qp - q);
                char buf[8];
                int bl = utf8_encode(cp, buf);
                int32_t id = txt_lookup(t, buf, (uint64_t)bl);
                if (id < 0) {
                    /* unknown single char: skip (shouldn't happen) */
                    bi += (uint64_t)cpl;
                    continue;
                }
                word[nw++] = id;
                bi += (uint64_t)cpl;
            }
            bpe_apply(t, word, &nw);
            for (uint64_t k = 0; k < nw; k++) {
                if (n_out_local == out_cap) {
                    out_cap *= 2;
                    out = rv_realloc(out, out_cap * sizeof(int32_t));
                }
                out[n_out_local++] = word[k];
            }
            free(word);
            free(hv);
            continue;
        }
        for (uint64_t bi = 0; bi < plen; bi++) {
            uint32_t cp = g_byte_to_cp[(uint8_t)p[bi]];
            vl += (uint64_t)utf8_encode(cp, vis + vl);
        }
        /* initial word: single codepoint tokens */
        int32_t word[256];
        uint64_t nw = 0;
        for (uint64_t bi = 0; bi < vl;) {
            const char *q = vis + bi;
            const char *qp = q;
            uint32_t cp = utf8_decode(&qp);
            int cpl = (int)(qp - q);
            char buf[8];
            int bl = utf8_encode(cp, buf);
            int32_t id = txt_lookup(t, buf, (uint64_t)bl);
            if (id < 0) {
                bi += (uint64_t)cpl;
                continue;
            }
            if (nw < 256)
                word[nw++] = id;
            bi += (uint64_t)cpl;
        }
        bpe_apply(t, word, &nw);
        for (uint64_t k = 0; k < nw; k++) {
            if (n_out_local == out_cap) {
                out_cap *= 2;
                out = rv_realloc(out, out_cap * sizeof(int32_t));
            }
            out[n_out_local++] = word[k];
        }
    }
    free(ps.v);
    (void)mapbuf;
    *ids_out = out;
    *n_out = n_out_local;
    return 0;
}

char *rv_tokenizer_decode(const rv_tokenizer *t, const int32_t *ids, uint64_t n) {
    /* upper bound: each token -> at most 4x its text len in bytes after decode */
    uint64_t cap = 16;
    for (uint64_t i = 0; i < n; i++) {
        int32_t id = ids[i];
        if (id >= 0 && (uint32_t)id < t->n_vocab)
            cap += strlen(t->tokens[id]) * 4 + 4;
    }
    char *out = rv_malloc(cap);
    uint64_t olen = 0;
    for (uint64_t i = 0; i < n; i++) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= t->n_vocab) {
            olen += (uint64_t)utf8_encode(0xFFFD, out + olen);
            continue;
        }
        const char *s = t->tokens[id];
        if (t->is_spm) {
            /* byte-fallback token "<0xXX>" -> raw byte */
            if (s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>' &&
                s[6] == 0) {
                int hi = hexval(s[3]), lo = hexval(s[4]);
                if (hi >= 0 && lo >= 0) {
                    out[olen++] = (char)(hi * 16 + lo);
                    continue;
                }
            }
            /* control/unused/user-defined tokens: emit raw text */
            if (t->token_type[id] == 2 || t->token_type[id] == 4) {
                uint64_t l = strlen(s);
                memcpy(out + olen, s, l);
                olen += l;
                continue;
            }
            /* SentencePiece: U+2581 is the space marker */
            const char *p = s;
            while (*p) {
                const char *q = p;
                uint32_t cp = utf8_decode(&q);
                if (cp == 0x2581)
                    out[olen++] = ' ';
                else
                    olen += (uint64_t)utf8_encode(cp, out + olen);
                p = q;
            }
            continue;
        }
        /* control/unused tokens: emit raw text */
        if (t->token_type[id] == 2 || t->token_type[id] == 4) {
            uint64_t l = strlen(s);
            memcpy(out + olen, s, l);
            olen += l;
            continue;
        }
        /* normal/bytes: decode visible -> bytes */
        const char *p = s;
        while (*p) {
            const char *q = p;
            uint32_t cp = utf8_decode(&q);
            if (cp <= 323 && g_cp_to_byte[cp] >= 0) {
                out[olen++] = (char)g_cp_to_byte[cp];
            } else {
                olen += (uint64_t)utf8_encode(cp, out + olen);
            }
            p = q;
        }
    }
    out[olen] = 0;
    return out;
}

int32_t rv_tokenizer_eos(const rv_tokenizer *t) { return t->eos_id; }
int32_t rv_tokenizer_bos(const rv_tokenizer *t) { return t->bos_id; }
uint32_t rv_tokenizer_vocab_size(const rv_tokenizer *t) { return t->n_vocab; }
const char *rv_tokenizer_token_text(const rv_tokenizer *t, int32_t id) {
    return (id >= 0 && (uint32_t)id < t->n_vocab) ? t->tokens[id] : "";
}
int32_t rv_tokenizer_find_token(const rv_tokenizer *t, const char *text) {
    return txt_lookup(t, text, strlen(text));
}
const char *rv_tokenizer_pre(const rv_tokenizer *t) { return t->pre; }
bool rv_tokenizer_is_spm(const rv_tokenizer *t) { return t->is_spm; }
bool rv_tokenizer_add_bos(const rv_tokenizer *t) { return t->add_bos; }
