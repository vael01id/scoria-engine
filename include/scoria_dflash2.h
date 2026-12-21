#ifndef SCORIA_DFLASH2_H
#define SCORIA_DFLASH2_H

#include "scoria_types.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Scoria DFlash2 packed checkpoint format (.scdf2, v1)
 *
 * Binary layout (all sections 64-byte aligned, little-endian):
 *   [0, 256)                             sc_df2_header_t (256 B)
 *   [dir_offset, +n_tensors * 128)       sc_df2_tensor_desc_t[n_tensors]
 *   [gpu_data_offset, +gpu_data_bytes)   Contiguous DEVICE_LOCAL (heap[0]) slab
 *   [host_data_offset, +host_data_bytes) Contiguous Host RAM slab (selector A/B)
 *
 * payload_fnv64 covers [gpu_data_offset, total_file_bytes) via FNV-1a 64-bit.
 * Loaded strictly via Win32 CreateFileA + ReadFile (zero mmap).
 */

#define SC_DF2_MAGIC            0x32464453U /* "SDF2" LE */
#define SC_DF2_VERSION          1U
#define SC_DF2_ALIGN            64ULL
#define SC_DF2_MAX_TAPS         16U
#define SC_DF2_MAX_TENSORS      128U
#define SC_DF2_NAME_MAX         64U
#define SC_DF2_DEFAULT_MASK_ID  248077U
#define SC_DF2_FNV64_INIT       14695981039346656037ULL
#define SC_DF2_FNV64_PRIME      1099511628211ULL

typedef enum {
    SC_DF2_PLACE_GPU  = 0, /* DEVICE_LOCAL heap[0] */
    SC_DF2_PLACE_HOST = 1  /* Host RAM (VirtualAlloc), never heap[0] */
} sc_df2_placement_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;

    uint32_t n_tensors;
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;

    uint32_t n_heads_q;
    uint32_t n_heads_kv;
    uint32_t head_dim;
    uint32_t vocab_size;

    uint32_t sliding_window;
    uint32_t block_size;
    uint32_t n_taps;
    uint32_t mask_token_id;

    uint32_t conv_kernel_size;
    uint32_t conv_group_size;
    uint32_t selector_rank;
    uint32_t selector_top_k;

    uint32_t main_gemm_type; /* SC_TYPE_Q4_K or SC_TYPE_Q8_0 */
    uint32_t selector_type;  /* SC_TYPE_Q8_0 or SC_TYPE_F16  */
    float    rms_eps;
    float    rope_theta;

    float    output_multiplier;
    float    logit_softcap;  /* 0.0f = disabled */
    int32_t  target_layer_ids[SC_DF2_MAX_TAPS];

    uint64_t dir_offset;
    uint64_t gpu_data_offset;
    uint64_t gpu_data_bytes;
    uint64_t host_data_offset;
    uint64_t host_data_bytes;
    uint64_t total_file_bytes;
    uint64_t payload_fnv64;
    uint64_t reserved[4];
} sc_df2_header_t;

_Static_assert(sizeof(sc_df2_header_t) == 256, "sc_df2_header_t must be 256 bytes");

typedef struct {
    char     name[SC_DF2_NAME_MAX];
    uint32_t ggml_type;       /* sc_ggml_type_t */
    uint32_t placement;       /* sc_df2_placement_t */
    uint32_t n_dims;          /* 1..4 */
    uint32_t reserved0;
    uint32_t dims[4];         /* dims[0] = innermost/row_elems, dims[1] = n_rows, ... */
    uint64_t file_offset;     /* absolute offset inside .scdf2, 64B aligned */
    uint64_t slab_offset;     /* offset inside GPU or Host slab, 64B aligned */
    uint64_t nbytes;          /* exact logical tensor payload size */
    uint64_t aligned_nbytes;  /* nbytes rounded up to 64B */
} sc_df2_tensor_desc_t;

_Static_assert(sizeof(sc_df2_tensor_desc_t) == 128, "sc_df2_tensor_desc_t must be 128 bytes");

typedef struct {
    sc_df2_header_t       hdr;
    sc_df2_tensor_desc_t *tensors;
    uint8_t              *gpu_buf;  /* populated iff load_gpu_data=true */
    uint8_t              *host_buf; /* populated iff load_host_data=true */
    char                  path[512];
} sc_df2_pack_t;

/* Streaming FNV-1a 64-bit hash update */
uint64_t sc_df2_fnv64_update(uint64_t h, const void *data, size_t n);

/* Exact tensor byte size (supports SC_TYPE_F16 in addition to sc_ggml_type_traits) */
uint64_t sc_df2_tensor_expected_bytes(uint32_t ggml_type, const uint32_t dims[4], uint32_t n_dims);

/*
 * Open, validate header + directory + bounds + non-overlap + FNV-64 checksum
 * of a .scdf2 pack using zero-mmap chunked file I/O.
 *
 * When load_gpu_data is false, gpu_buf stays NULL (DF-2 can stream directly into
 * Vulkan staging chunks via sc_df2_read_region). Same for load_host_data.
 * Returns 0 on success, negative on error (err_buf populated if non-NULL).
 */
int sc_df2_open(
    const char    *path,
    bool           load_gpu_data,
    bool           load_host_data,
    sc_df2_pack_t *out,
    char          *err_buf,
    size_t         err_cap
);

/* Release all allocated buffers (safe to call on zero-initialized struct). */
void sc_df2_close(sc_df2_pack_t *pack);

/* Linear lookup by exact tensor name (n_tensors <= 128; returns NULL if absent). */
const sc_df2_tensor_desc_t *sc_df2_find_tensor(const sc_df2_pack_t *pack, const char *name);

/* Pointer to tensor data inside gpu_buf or host_buf (NULL if that slab wasn't loaded). */
const void *sc_df2_tensor_ptr(const sc_df2_pack_t *pack, const sc_df2_tensor_desc_t *t);

/* Zero-mmap chunked read of [file_offset, file_offset + nbytes) into dst. */
int sc_df2_read_region(
    const char *path,
    uint64_t    file_offset,
    uint64_t    nbytes,
    void       *dst,
    char       *err_buf,
    size_t      err_cap
);

/* Zero-mmap read of a single tensor payload into dst (dst_cap >= t->nbytes). */
int sc_df2_read_tensor(
    const char                 *path,
    const sc_df2_tensor_desc_t *t,
    void                       *dst,
    size_t                      dst_cap,
    char                       *err_buf,
    size_t                      err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_DFLASH2_H */
