/* rivulet - GGUF container reader implementation */
#include "rv_gguf.h"

#include <fcntl.h>
#include <unistd.h>

/* --- internal KV node -------------------------------------------------
 * We store values in "materialized" form: scalar or a typed array.
 * Strings inside arrays are materialized as char* copies.
 * -------------------------------------------------------------------- */
struct rv_gguf_kv {
    char *key;
    uint32_t type;        /* rv_gguf_type */
    /* scalar storage */
    union {
        uint8_t  u8;
        int8_t   i8;
        uint16_t u16;
        int16_t  i16;
        uint32_t u32;
        int32_t  i32;
        uint64_t u64;
        int64_t  i64;
        float    f32;
        double   f64;
        bool     b;
        char    *str;      /* RV_GGUF_TYPE_STRING */
    } v;
    /* array storage (RV_GGUF_TYPE_ARRAY) */
    uint32_t arr_type;    /* element rv_gguf_type */
    uint64_t arr_n;
    union {
        uint32_t *u32s;
        int32_t  *i32s;
        uint64_t *u64s;
        float    *f32s;
        double   *f64s;
        char    **strs;   /* arr_type == STRING */
        uint8_t  *u8s;
        bool     *bs;
    } arr;
};

/* --- low level file reader ------------------------------------------- */
typedef struct {
    int fd;
    uint8_t *buf;
    size_t buf_cap, buf_len, buf_pos;
    uint64_t file_off;   /* logical offset of buf[0] */
    bool eof;
} rv_reader;

static int rd_init(rv_reader *r, const char *path) {
    r->fd = open(path, O_RDONLY);
    if (r->fd < 0)
        return -1;
    r->buf_cap = 1u << 20;
    r->buf = rv_malloc(r->buf_cap);
    r->buf_len = r->buf_pos = 0;
    r->file_off = 0;
    r->eof = false;
    return 0;
}

static void rd_free(rv_reader *r) {
    if (r->buf)
        free(r->buf);
    if (r->fd >= 0)
        close(r->fd);
    r->buf = NULL;
    r->fd = -1;
}

static int rd_fill(rv_reader *r) {
    if (r->buf_pos < r->buf_len)
        return 0;
    ssize_t n = read(r->fd, r->buf, r->buf_cap);
    if (n < 0) {
        if (errno == EINTR)
            return rd_fill(r);
        return -1;
    }
    r->buf_pos = 0;
    r->buf_len = (size_t)n;
    r->file_off += (uint64_t)n;
    if (n == 0)
        r->eof = true;
    return 0;
}

/* read exactly n bytes; returns 0 ok, -1 fail */
static int rd_read(rv_reader *r, void *dst, size_t n) {
    uint8_t *d = dst;
    while (n > 0) {
        if (r->buf_pos == r->buf_len) {
            if (rd_fill(r) != 0)
                return -1;
            if (r->buf_len == 0) {
                RV_ERROR("unexpected EOF");
                return -1;
            }
        }
        size_t take = rv_min_sz(n, r->buf_len - r->buf_pos);
        memcpy(d, r->buf + r->buf_pos, take);
        r->buf_pos += take;
        d += take;
        n -= take;
    }
    return 0;
}

/* current absolute file offset */
static uint64_t rd_tell(const rv_reader *r) {
    return r->file_off - (r->buf_len - r->buf_pos);
}

static int rd_u8(rv_reader *r, uint8_t *v)  { return rd_read(r, v, 1); }
static int rd_u32(rv_reader *r, uint32_t *v) { return rd_read(r, v, 4); }
static int rd_i32(rv_reader *r, int32_t *v)  { return rd_read(r, v, 4); }
static int rd_u64(rv_reader *r, uint64_t *v) { return rd_read(r, v, 8); }
static int rd_f32(rv_reader *r, float *v)    { return rd_read(r, v, 4); }
static int rd_f64(rv_reader *r, double *v)   { return rd_read(r, v, 8); }

static char *rd_str(rv_reader *r) {
    uint64_t n;
    if (rd_u64(r, &n) != 0)
        return NULL;
    if (n > (1u << 20)) {
        RV_ERROR("string too long: %" PRIu64, n);
        return NULL;
    }
    char *s = rv_malloc(n + 1);
    if (n && rd_read(r, s, n) != 0) {
        free(s);
        return NULL;
    }
    s[n] = 0;
    return s;
}

static void kv_free(rv_gguf_kv *kv) {
    free(kv->key);
    if (kv->type == RV_GGUF_TYPE_STRING)
        free(kv->v.str);
    if (kv->type == RV_GGUF_TYPE_ARRAY) {
        if (kv->arr_type == RV_GGUF_TYPE_STRING && kv->arr.strs) {
            for (uint64_t i = 0; i < kv->arr_n; i++)
                free(kv->arr.strs[i]);
        }
        free(kv->arr.u8s); /* all arrays share the pointer */
        kv->arr.u8s = NULL;
    }
}

/* --- value reading ---------------------------------------------------- */
static int read_scalar(rv_reader *r, uint32_t type, rv_gguf_kv *kv) {
    switch (type) {
    case RV_GGUF_TYPE_UINT8:   return rd_u8(r, &kv->v.u8);
    case RV_GGUF_TYPE_INT8:    return rd_u8(r, (uint8_t *)&kv->v.i8);
    case RV_GGUF_TYPE_UINT16: { uint16_t x; if (rd_read(r, &x, 2)) return -1; kv->v.u16 = x; return 0; }
    case RV_GGUF_TYPE_INT16:   { int16_t x;  if (rd_read(r, &x, 2)) return -1; kv->v.i16 = x; return 0; }
    case RV_GGUF_TYPE_UINT32:  return rd_u32(r, &kv->v.u32);
    case RV_GGUF_TYPE_INT32:   return rd_i32(r, &kv->v.i32);
    case RV_GGUF_TYPE_UINT64:  return rd_u64(r, &kv->v.u64);
    case RV_GGUF_TYPE_INT64:   { int64_t x; if (rd_read(r, &x, 8)) return -1; kv->v.i64 = x; return 0; }
    case RV_GGUF_TYPE_FLOAT32: return rd_f32(r, &kv->v.f32);
    case RV_GGUF_TYPE_FLOAT64: return rd_f64(r, &kv->v.f64);
    case RV_GGUF_TYPE_BOOL:    { uint8_t x; if (rd_u8(r, &x)) return -1; kv->v.b = x != 0; return 0; }
    case RV_GGUF_TYPE_STRING:  kv->v.str = rd_str(r); return kv->v.str ? 0 : -1;
    default: RV_ERROR("bad scalar type %u", type); return -1;
    }
}

static int read_value(rv_reader *r, uint32_t type, rv_gguf_kv *kv) {
    if (type != RV_GGUF_TYPE_ARRAY)
        return read_scalar(r, type, kv);
    /* array */
    uint32_t et;
    uint64_t n;
    if (rd_u32(r, &et) != 0 || rd_u64(r, &n) != 0)
        return -1;
    if (et > RV_GGUF_TYPE_FLOAT64 || et == RV_GGUF_TYPE_ARRAY) {
        RV_ERROR("bad array element type %u", et);
        return -1;
    }
    if (n > (1ull << 32)) {
        RV_ERROR("array too big");
        return -1;
    }
    kv->arr_type = et;
    kv->arr_n = n;
    kv->arr.u8s = NULL;
    if (et == RV_GGUF_TYPE_STRING) {
        char **arr = rv_calloc(n ? n : 1, sizeof(char *));
        for (uint64_t i = 0; i < n; i++) {
            arr[i] = rd_str(r);
            if (!arr[i]) {
                for (uint64_t j = 0; j < i; j++) free(arr[j]);
                free(arr);
                return -1;
            }
        }
        kv->arr.strs = arr;
    } else {
        size_t esz =
            (et == RV_GGUF_TYPE_UINT8 || et == RV_GGUF_TYPE_INT8 || et == RV_GGUF_TYPE_BOOL) ? 1 :
            (et == RV_GGUF_TYPE_UINT16 || et == RV_GGUF_TYPE_INT16) ? 2 :
            (et == RV_GGUF_TYPE_FLOAT32 || et == RV_GGUF_TYPE_INT32 || et == RV_GGUF_TYPE_UINT32) ? 4 : 8;
        uint8_t *arr = rv_malloc(n * esz + 1);
        if (rd_read(r, arr, n * esz) != 0) {
            free(arr);
            return -1;
        }
        kv->arr.u8s = arr;
    }
    return 0;
}

/* --- quant shape table ------------------------------------------------ */
void rv_quant_shape(uint32_t type, uint64_t *block_size, uint64_t *block_nbytes) {
    switch (type) {
    case RV_TENSOR_F32:   *block_size = 1;  *block_nbytes = 4;  break;
    case RV_TENSOR_F16:
    case RV_TENSOR_BF16:  *block_size = 1;  *block_nbytes = 2;  break;
    case RV_TENSOR_Q4_0:  *block_size = 32; *block_nbytes = 18; break;
    case RV_TENSOR_Q4_1:  *block_size = 32; *block_nbytes = 20; break;
    case RV_TENSOR_Q5_0:  *block_size = 32; *block_nbytes = 22; break;
    case RV_TENSOR_Q5_1:  *block_size = 32; *block_nbytes = 24; break;
    case RV_TENSOR_Q8_0:  *block_size = 32; *block_nbytes = 34; break;
    case RV_TENSOR_Q2_K:  *block_size = 256; *block_nbytes = 84; break;
    case RV_TENSOR_Q3_K:  *block_size = 256; *block_nbytes = 110; break;
    case RV_TENSOR_Q4_K:  *block_size = 256; *block_nbytes = 144; break;
    case RV_TENSOR_Q5_K:  *block_size = 256; *block_nbytes = 176; break;
    case RV_TENSOR_Q6_K:  *block_size = 256; *block_nbytes = 210; break;
    default: *block_size = 0; *block_nbytes = 0; break;
    }
}

uint64_t rv_tensor_nbytes(uint32_t type, uint64_t nelements) {
    uint64_t bs, bb;
    rv_quant_shape(type, &bs, &bb);
    if (bs == 0)
        return 0;
    uint64_t nblocks = (nelements + bs - 1) / bs;
    return nblocks * bb;
}

/* --- header parse ------------------------------------------------------ */
static int fstat_compat(rv_gguf *g, rv_reader *r) {
    (void)g;
    /* portable-ish: lseek to end */
    off_t end = lseek(r->fd, 0, SEEK_END);
    if (end < 0)
        return -1;
    g->file_size = (uint64_t)end;
    return 0;
}

int rv_gguf_open(rv_gguf *g, const char *path) {
    memset(g, 0, sizeof(*g));
    if (strlen(path) >= sizeof(g->path)) {
        RV_ERROR("path too long");
        return -1;
    }
    strcpy(g->path, path);

    rv_reader r;
    if (rd_init(&r, path) != 0) {
        RV_ERROR("cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    int rc = -1;

    char magic[4];
    if (rd_read(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        RV_ERROR("bad magic (not a GGUF file?)");
        goto out;
    }
    uint32_t ver;
    if (rd_u32(&r, &ver) != 0)
        goto out;
    if (ver < 1 || ver > 3) {
        RV_ERROR("unsupported gguf version %u", ver);
        goto out;
    }
    g->version = ver;
    bool v1 = (ver == 1);

    if (rd_u64(&r, &g->n_tensors) != 0 || rd_u64(&r, &g->n_kv) != 0)
        goto out;
    if (g->n_tensors > 100000 || g->n_kv > 100000) {
        RV_ERROR("implausible counts (t=%" PRIu64 " kv=%" PRIu64 ")", g->n_tensors, g->n_kv);
        goto out;
    }

    g->kvs = rv_calloc(g->n_kv ? g->n_kv : 1, sizeof(rv_gguf_kv));
    g->n_kvs_alloc = 0;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        rv_gguf_kv kv;
        memset(&kv, 0, sizeof(kv));
        kv.key = rd_str(&r);
        uint32_t t;
        if (!kv.key || rd_u32(&r, &t) != 0)
            goto out;
        kv.type = t;
        /* v1 uses 32-bit array lengths and 32-bit offsets handled below */
        if (read_value(&r, t, &kv) != 0) {
            free(kv.key);
            goto out;
        }
        g->kvs[g->n_kvs_alloc++] = kv;
    }

    g->tensors = rv_calloc(g->n_tensors ? g->n_tensors : 1, sizeof(rv_tensor_info));
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        rv_tensor_info *ti = &g->tensors[i];
        char *name = rd_str(&r);
        if (!name)
            goto out;
        if (strlen(name) >= RV_TENSOR_NAME_MAX) {
            RV_ERROR("tensor name too long: %s", name);
            free(name);
            goto out;
        }
        strcpy(ti->name, name);
        free(name);

        uint32_t nd;
        if (rd_u32(&r, &nd) != 0 || nd < 1 || nd > 4)
            goto out;
        ti->n_dims = nd;
        for (uint32_t d = 0; d < nd; d++) {
            if (v1) {
                uint32_t x;
                if (rd_u32(&r, &x) != 0)
                    goto out;
                ti->dim[d] = x;
            } else {
                if (rd_u64(&r, &ti->dim[d]) != 0)
                    goto out;
            }
        }
        uint32_t tt;
        uint64_t off;
        if (rd_u32(&r, &tt) != 0)
            goto out;
        if (v1) {
            uint32_t o;
            if (rd_u32(&r, &o) != 0)
                goto out;
            off = o;
        } else {
            if (rd_u64(&r, &off) != 0)
                goto out;
        }
        ti->type = tt;
        ti->file_offset = off; /* relative to data section */

        ti->nelements = 1;
        for (uint32_t d = 0; d < nd; d++)
            ti->nelements *= ti->dim[d];
        rv_quant_shape(ti->type, &ti->block_size, &ti->block_nbytes);
        if (ti->block_size == 0) {
            RV_ERROR("tensor %s: unsupported type %u", ti->name, ti->type);
            goto out;
        }
        uint64_t nblocks = (ti->nelements + ti->block_size - 1) / ti->block_size;
        if (ti->nelements % ti->block_size != 0) {
            RV_ERROR("tensor %s: %" PRIu64 " elements not divisible by block %u",
                     ti->name, ti->nelements, ti->type);
            goto out;
        }
        ti->nbytes = nblocks * ti->block_nbytes;
        ti->nbytes_padded = (ti->nbytes + 31) / 32 * 32;
    }

    /* data section starts after tensor infos, aligned up to alignment */
    g->data_start = rd_tell(&r);
    /* default alignment 32; honor gguf.alignment if present */
    g->alignment = 32;
    for (uint64_t i = 0; i < g->n_kvs_alloc; i++) {
        if (strcmp(g->kvs[i].key, "general.alignment") == 0 &&
            g->kvs[i].type == RV_GGUF_TYPE_UINT32) {
            g->alignment = g->kvs[i].v.u32;
            break;
        }
    }
    g->data_start = (g->data_start + g->alignment - 1) / g->alignment * g->alignment;
    /* stored offsets are relative to the aligned data start (padding included) */
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        g->tensors[i].file_offset += g->data_start;
    }

    /* file size for sanity */
    if (fstat_compat(g, &r) != 0)
        goto out;

    rc = 0;
out:
    rd_free(&r);
    if (rc != 0) {
        rv_gguf_close(g);
    }
    return rc;
}

void rv_gguf_close(rv_gguf *g) {
    if (g->kvs) {
        for (uint64_t i = 0; i < g->n_kvs_alloc; i++)
            kv_free(&g->kvs[i]);
        free(g->kvs);
    }
    free(g->tensors);
    memset(g, 0, sizeof(*g));
}

/* --- lookups ----------------------------------------------------------- */
const rv_gguf_kv *rv_gguf_find(const rv_gguf *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kvs_alloc; i++)
        if (strcmp(g->kvs[i].key, key) == 0)
            return &g->kvs[i];
    return NULL;
}

const char *rv_gguf_get_str(const rv_gguf *g, const char *key, const char *def) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    return (kv && kv->type == RV_GGUF_TYPE_STRING) ? kv->v.str : def;
}

uint32_t rv_gguf_get_u32(const rv_gguf *g, const char *key, uint32_t def) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    if (!kv)
        return def;
    switch (kv->type) {
    case RV_GGUF_TYPE_UINT32: return kv->v.u32;
    case RV_GGUF_TYPE_INT32:  return (kv->v.i32 < 0) ? def : (uint32_t)kv->v.i32;
    case RV_GGUF_TYPE_UINT64: return (kv->v.u64 > UINT32_MAX) ? def : (uint32_t)kv->v.u64;
    default: return def;
    }
}

int32_t rv_gguf_get_i32(const rv_gguf *g, const char *key, int32_t def) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    if (!kv)
        return def;
    switch (kv->type) {
    case RV_GGUF_TYPE_INT32:  return kv->v.i32;
    case RV_GGUF_TYPE_UINT32: return (kv->v.u32 > INT32_MAX) ? def : (int32_t)kv->v.u32;
    default: return def;
    }
}

float rv_gguf_get_f32(const rv_gguf *g, const char *key, float def) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    if (!kv)
        return def;
    switch (kv->type) {
    case RV_GGUF_TYPE_FLOAT32: return kv->v.f32;
    case RV_GGUF_TYPE_FLOAT64: return (float)kv->v.f64;
    default: return def;
    }
}

bool rv_gguf_get_bool(const rv_gguf *g, const char *key, bool def) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    return (kv && kv->type == RV_GGUF_TYPE_BOOL) ? kv->v.b : def;
}

bool rv_gguf_get_str_array(const rv_gguf *g, const char *key,
                           const char ***out, uint64_t *n) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    if (!kv || kv->type != RV_GGUF_TYPE_ARRAY || kv->arr_type != RV_GGUF_TYPE_STRING)
        return false;
    *out = (const char **)kv->arr.strs;
    *n = kv->arr_n;
    return true;
}

bool rv_gguf_get_u32_array(const rv_gguf *g, const char *key,
                           const uint32_t **out, uint64_t *n) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    if (!kv || kv->type != RV_GGUF_TYPE_ARRAY)
        return false;
    if (kv->arr_type == RV_GGUF_TYPE_UINT32) {
        *out = kv->arr.u32s;
        *n = kv->arr_n;
        return true;
    }
    if (kv->arr_type == RV_GGUF_TYPE_INT32) {
        *out = (const uint32_t *)kv->arr.i32s;
        *n = kv->arr_n;
        return true;
    }
    return false;
}

const rv_tensor_info *rv_gguf_tensor(const rv_gguf *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0)
            return &g->tensors[i];
    return NULL;
}

const float *rv_gguf_get_f32_array(const rv_gguf *g, const char *key, uint64_t *n) {
    const rv_gguf_kv *kv = rv_gguf_find(g, key);
    if (!kv || kv->type != 9 || kv->arr_type != RV_GGUF_TYPE_FLOAT32 || kv->arr_n == 0) {
        if (n) *n = 0;
        return NULL;
    }
    if (n) *n = kv->arr_n;
    return kv->arr.f32s;
}
