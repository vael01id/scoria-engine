#ifndef SCORIA_DSPINE2_H
#define SCORIA_DSPINE2_H

#include "scoria_types.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Scoria DSpine2-b8 packed checkpoint format (.scds2, v1)
 *
 * Source checkpoint : tencent/Qwen4-35B-A3B-DSpine2-b8
 *   HF SHA          : e7ec19cd8be5e94168ba24c5403c9edcafe2aff4
 * Reference code    : Tencent/DSpine
 *   Git SHA         : 63d70e56a381c0e11c648a1a57746f9bbdb273a7
 *
 * Binary layout (all sections 64-byte aligned, little-endian):
 *   [0, 256)                             sc_ds2_header_t (256 B)
 *   [dir_offset, +n_tensors * 128)       sc_ds2_tensor_desc_t[n_tensors]
 *   [gpu_data_offset, +gpu_data_bytes)   Contiguous DEVICE_LOCAL slab
 *
 * payload_fnv64 covers [gpu_data_offset, total_file_bytes) via FNV-1a 64-bit.
 * Loaded strictly via Win32 CreateFileA + ReadFile (zero mmap).
 */

#define SC_DS2_MAGIC            0x32534453U /* "SDS2" LE */
#define SC_DS2_VERSION          1U
#define SC_DS2_ALIGN            64ULL
#define SC_DS2_MAX_TENSORS      320U
#define SC_DS2_NAME_MAX         64U
#define SC_DS2_N_LAYERS         5U
#define SC_DS2_DEFAULT_MASK_ID  248077U
#define SC_DS2_FNV64_INIT       14695981039346656037ULL
#define SC_DS2_FNV64_PRIME      1099511628211ULL

/* Non-GGML integer/mask dtypes used by QSP cluster tables */
#define SC_DS2_TYPE_I32         100U
#define SC_DS2_TYPE_U8          101U

/* gdn_modes[] encoding */
#define SC_DS2_GDN_NONE         0
#define SC_DS2_GDN_READONLY     1
#define SC_DS2_GDN_INBLOCK_WY   2

typedef enum {
    SC_DS2_PLACE_GPU  = 0,
    SC_DS2_PLACE_HOST = 1
} sc_ds2_placement_t;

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
    uint32_t rotary_dim;

    uint32_t vocab_size;
    uint32_t block_size;
    uint32_t num_proposals;
    uint32_t n_taps;

    uint32_t mask_token_id;
    uint32_t aux_fusion_rank;
    uint32_t ctx_slot_rank;
    uint32_t conv_kernel_size;

    uint32_t conv_group_size;
    uint32_t qsp_core_k;
    uint32_t qsp_num_clusters;
    uint32_t qsp_cluster_cap;

    uint32_t qsp_top_clusters;
    uint32_t qsp_translator_rank;
    uint32_t qsp_spine_dim;
    uint32_t qsp_num_heads;

    uint32_t tail_inter_size;
    uint32_t tail_num_heads;
    uint32_t main_gemm_type;
    uint32_t k_sel;

    float    rms_eps;
    float    rope_theta;

    int32_t  target_layer_ids[SC_DS2_N_LAYERS];
    int32_t  qsa_target_layers[SC_DS2_N_LAYERS];
    int32_t  gdn_layer_map[SC_DS2_N_LAYERS]; /* -1 when unused */
    int32_t  gdn_modes[SC_DS2_N_LAYERS];     /* SC_DS2_GDN_* */

    uint64_t dir_offset;
    uint64_t gpu_data_offset;
    uint64_t gpu_data_bytes;
    uint64_t total_file_bytes;
    uint64_t payload_fnv64;
} sc_ds2_header_t;

_Static_assert(sizeof(sc_ds2_header_t) == 256, "sc_ds2_header_t must be 256 bytes");

typedef struct {
    char     name[SC_DS2_NAME_MAX];
    uint32_t ggml_type;
    uint32_t placement;
    uint32_t n_dims;
    uint32_t reserved0;
    uint32_t dims[4];        /* innermost-first: dims[0] = row_elems, dims[1] = n_rows */
    uint64_t file_offset;    /* absolute file offset, 64B aligned */
    uint64_t slab_offset;    /* offset inside GPU slab, 64B aligned */
    uint64_t nbytes;         /* exact logical payload size */
    uint64_t aligned_nbytes; /* nbytes rounded up to 64B */
} sc_ds2_tensor_desc_t;

_Static_assert(sizeof(sc_ds2_tensor_desc_t) == 128, "sc_ds2_tensor_desc_t must be 128 bytes");

typedef struct {
    sc_ds2_header_t       hdr;
    sc_ds2_tensor_desc_t *tensors;
    uint8_t              *gpu_buf; /* populated iff load_gpu_data=true */
    char                  path[512];
} sc_ds2_pack_t;

uint64_t sc_ds2_fnv64_update(uint64_t h, const void *data, size_t n);
uint64_t sc_ds2_tensor_expected_bytes(uint32_t ggml_type, const uint32_t dims[4], uint32_t n_dims);

int sc_ds2_open(
    const char    *path,
    bool           load_gpu_data,
    sc_ds2_pack_t *out,
    char          *err_buf,
    size_t         err_cap
);

void sc_ds2_close(sc_ds2_pack_t *pack);

const sc_ds2_tensor_desc_t *sc_ds2_find_tensor(const sc_ds2_pack_t *pack, const char *name);
const void *sc_ds2_tensor_ptr(const sc_ds2_pack_t *pack, const sc_ds2_tensor_desc_t *t);

int sc_ds2_read_region(
    const char *path,
    uint64_t    file_offset,
    uint64_t    nbytes,
    void       *dst,
    char       *err_buf,
    size_t      err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_DSPINE2_H */
