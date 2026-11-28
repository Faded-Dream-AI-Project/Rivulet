/* rivulet - GGUF container reader
 *
 * Streams tensor metadata up front; tensor *data* is never read eagerly -
 * the streamer (rv_stream) owns the mapping and pulls bytes on demand.
 */
#ifndef RV_GGUF_H
#define RV_GGUF_H

#include "rv_common.h"

typedef enum {
    RV_GGUF_V1 = 1,
    RV_GGUF_V2 = 2,
    RV_GGUF_V3 = 3,
} rv_gguf_version;

/* value types (gguf spec) */
typedef enum {
    RV_GGUF_TYPE_UINT8 = 0,
    RV_GGUF_TYPE_INT8  = 1,
    RV_GGUF_TYPE_UINT16 = 2,
    RV_GGUF_TYPE_INT16  = 3,
    RV_GGUF_TYPE_UINT32 = 4,
    RV_GGUF_TYPE_INT32  = 5,
    RV_GGUF_TYPE_FLOAT32 = 6,
    RV_GGUF_TYPE_BOOL   = 7,
    RV_GGUF_TYPE_STRING = 8,
    RV_GGUF_TYPE_ARRAY  = 9,
    RV_GGUF_TYPE_UINT64 = 10,
    RV_GGUF_TYPE_INT64  = 11,
    RV_GGUF_TYPE_FLOAT64 = 12,
} rv_gguf_type;

/* tensor element types we support */
typedef enum {
    RV_TENSOR_F32 = 0,
    RV_TENSOR_F16 = 1,
    RV_TENSOR_Q4_0 = 2,
    RV_TENSOR_Q4_1 = 3,
    RV_TENSOR_Q5_0 = 6,
    RV_TENSOR_Q5_1 = 7,
    RV_TENSOR_Q8_0 = 8,
    RV_TENSOR_Q2_K = 10,
    RV_TENSOR_Q3_K = 11,
    RV_TENSOR_Q4_K = 12,
    RV_TENSOR_Q5_K = 13,
    RV_TENSOR_Q6_K = 14,
    RV_TENSOR_BF16 = 30,
} rv_tensor_type;

#define RV_TENSOR_NAME_MAX 64

typedef struct {
    char     name[RV_TENSOR_NAME_MAX];
    uint32_t n_dims;
    uint64_t dim[4];       /* GGUF is row-major: dim[0]=ne0 (innermost) */
    uint32_t type;         /* rv_tensor_type */
    uint64_t file_offset;  /* absolute byte offset of tensor data in file */
    uint64_t nbytes;       /* bytes of tensor data in file (unpadded) */
    uint64_t nbytes_padded;
    /* filled by quants module: */
    uint64_t nelements;
    uint64_t block_size;    /* elements per block */
    uint64_t block_nbytes;  /* bytes per block on disk */
} rv_tensor_info;

typedef struct rv_gguf_kv rv_gguf_kv;

typedef struct {
    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
    /* flattened KV list; arrays keep their raw form */
    rv_gguf_kv *kvs;
    uint64_t   n_kvs_alloc;
    rv_tensor_info *tensors;
    /* file bookkeeping (owned by gguf ctx, used by streamer) */
    uint64_t data_start;   /* absolute offset where tensor data begins */
    uint32_t alignment;    /* tensor alignment in file (32 default) */
    uint64_t file_size;
    char path[1024];
} rv_gguf;

/* parse header of file at path. returns 0 on success. */
int rv_gguf_open(rv_gguf *g, const char *path);
void rv_gguf_close(rv_gguf *g);

/* KV lookup. returns NULL if missing. */
const rv_gguf_kv *rv_gguf_find(const rv_gguf *g, const char *key);

/* typed getters with defaults */
const char *rv_gguf_get_str(const rv_gguf *g, const char *key, const char *def);
uint32_t    rv_gguf_get_u32(const rv_gguf *g, const char *key, uint32_t def);
int32_t     rv_gguf_get_i32(const rv_gguf *g, const char *key, int32_t def);
float       rv_gguf_get_f32(const rv_gguf *g, const char *key, float def);
bool        rv_gguf_get_bool(const rv_gguf *g, const char *key, bool def);

/* array access (points into gguf-owned memory) */
const float *rv_gguf_get_f32_array(const rv_gguf *g, const char *key, uint64_t *n);
bool rv_gguf_get_str_array(const rv_gguf *g, const char *key,
                           const char ***out, uint64_t *n);
bool rv_gguf_get_u32_array(const rv_gguf *g, const char *key,
                           const uint32_t **out, uint64_t *n);

/* tensor lookup by name; NULL if not found */
const rv_tensor_info *rv_gguf_tensor(const rv_gguf *g, const char *name);

/* byte size helpers for a tensor type: elems per block, bytes per block */
void rv_quant_shape(uint32_t type, uint64_t *block_size, uint64_t *block_nbytes);
uint64_t rv_tensor_nbytes(uint32_t type, uint64_t nelements);

#include "rv_log.h"

#endif
