#ifndef SCORIA_GGUF_H
#define SCORIA_GGUF_H

#include "scoria_types.h"

#define SC_MAX_TENSORS      1024U
#define SC_TENSOR_HT_CAP    2048U /* power of 2, > 2x SC_MAX_TENSORS */
#define SC_TENSOR_NAME_MAX  64U
#define SC_MAX_SHARDS       6U

typedef struct {
    char     arch[32];
    uint64_t alignment;

    uint32_t n_layers;
    uint32_t context_length;
    uint32_t hidden_size;
    uint32_t n_heads_q;
    uint32_t n_heads_kv;
    uint32_t key_length;
    uint32_t value_length;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t moe_ff_dim;
    uint32_t shared_ff_dim;
    uint32_t nextn_predict_layers;
    uint32_t full_attn_interval;

    uint32_t hc_count;
    uint32_t hc_low_rank;

    uint32_t rope_dim;
    int32_t  rope_sections[4];
    float    rope_freq_base;
    float    rms_eps;

    uint32_t idx_head_count;
    uint32_t idx_key_length;
    uint32_t idx_top_k;

    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_time_step_rank;
    uint32_t ssm_inner_size;

    uint8_t  recurrent_layers[SC_N_LAYERS];
    int32_t  compress_ratios[SC_N_LAYERS];

    uint32_t n_ple_layers;
    int32_t  ple_layers[4];
    uint32_t ple_ngram_size;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_conv_kernel;
    uint32_t ple_dim;
    uint32_t ple_eos_token_id;
    uint32_t ple_image_token_id;
    uint64_t ple_layer_multipliers[SC_PLE_NGRAM_SIZE];
    uint64_t ple_head_offsets[SC_PLE_N_HEADS];
    uint64_t ple_head_vocab_sizes[SC_PLE_N_HEADS];

    uint32_t vocab_size;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t pad_token_id;
    bool     is_exl3;
} sc_hparams_t;

typedef struct {
    char     name[SC_TENSOR_NAME_MAX];
    uint64_t dims[4];
    uint32_t n_dims;
    uint32_t ggml_type;
    uint64_t rel_off;   /* relative to shard data_offset */
    uint64_t file_off;  /* shard data_offset + rel_off */
    uint64_t nbytes;    /* exact tensor payload size in bytes */
    uint8_t  shard_id;  /* 0 = Shard 1, 1 = Shard 2 */
} sc_tensor_info_t;

typedef struct {
    uint64_t file_off;
    uint64_t total_bytes;
    uint64_t n_rows;
    uint32_t row_dim;
    uint32_t row_bytes;
    uint8_t  shard_id;
    uint8_t  ggml_type;
    bool     present;
} sc_ple_table_t;

typedef struct {
    uint64_t data_offset;
    uint64_t file_size;
    uint64_t tensor_data_end; /* max(file_off + nbytes) across shard tensors */
    uint32_t n_tensors;
    uint32_t split_no;
    uint32_t split_count;
    uint32_t split_tensors_count;
} sc_shard_meta_t;

typedef struct {
    sc_hparams_t     hp;
    sc_shard_meta_t  shards[SC_MAX_SHARDS];
    uint32_t         n_tensors;
    sc_tensor_info_t tensors[SC_MAX_TENSORS];
    int16_t          ht[SC_TENSOR_HT_CAP]; /* open-addressed name -> tensor index, -1 empty */
    sc_slice_loc_t   expert_loc[SC_N_LAYERS][SC_N_EXPERTS][SC_EXP_N_PROJS];
    uint32_t         layer_n_experts[SC_N_LAYERS]; /* per-layer expert count (== hp.n_experts, or unpruned MTP) */
    uint32_t         expert_tensors_found; /* expected: 41 * 3 = 123 */
    sc_ple_table_t   ple_table;
} sc_gguf_index_t;

/*
 * Parse Shard 1 & Shard 2 GGUF v3 headers using buffered C file I/O (zero mmap).
 * When header_only is true, skips verifying tensor_data_end <= file_size
 * (for testing 12 MiB / 4 KiB header snapshots).
 * Returns 0 on success, negative on error (with optional err_buf populated).
 */
int sc_gguf_load(
    sc_gguf_index_t **out_idx,
    const char       *shard1_path,
    const char       *shard2_path,
    bool              header_only,
    char             *err_buf,
    size_t            err_cap
);

void sc_gguf_free(sc_gguf_index_t *idx);

/* O(1) tensor lookup by exact GGUF name (returns NULL if not found). */
const sc_tensor_info_t *sc_gguf_find_tensor(const sc_gguf_index_t *idx, const char *name);

/* Exact 4KB-aligned direct I/O location for any 80-byte Q4_1 PLE row in Shard 2. */
sc_slice_loc_t sc_gguf_ple_row_loc(const sc_gguf_index_t *idx, uint32_t row_id);

#endif /* SCORIA_GGUF_H */
