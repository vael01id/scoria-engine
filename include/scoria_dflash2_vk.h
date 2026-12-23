#ifndef SCORIA_DFLASH2_VK_H
#define SCORIA_DFLASH2_VK_H

#include "scoria_dflash2.h"
#include "scoria_vk.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Scoria DFlash2 Vulkan Forward Engine & Host CandidateSelector (DF-2)
 *
 * Placement invariants:
 *   - 79 GPU tensors (Q4_K / Q8_0 GEMMs, F16 conv/selector proj, F32 norms/base_kernel)
 *     live in a single DEVICE_LOCAL (heap[0]) slab (~159 MiB Q4_K / ~282 MiB Q8_0).
 *   - 5-layer sliding-window F16 KV cache (2048 tok, 5,120 B/tok) lives in DEVICE_LOCAL (~10 MiB).
 *   - 2 CandidateSelector vocab codebooks (A, B: [248320, 256]) live strictly in Host RAM
 *     (VirtualAlloc, NEVER heap[0] T1A).
 *   - Loaded zero-mmap via sc_df2_open() + CreateFileA/ReadFile staging upload.
 */

#define SC_DF2_MAX_LAYERS 8U

typedef struct {
    VkDeviceAddress bda;
    uint32_t        ggml_type;
    uint32_t        N;
    uint32_t        K;
} sc_df2_mat_t;

typedef struct {
    VkDeviceAddress input_ln;
    VkDeviceAddress post_attn_ln;
    VkDeviceAddress q_norm;
    VkDeviceAddress k_norm;
    VkDeviceAddress attn_conv_base;
    VkDeviceAddress mlp_conv_base;
    sc_df2_mat_t    attn_conv_proj;
    sc_df2_mat_t    mlp_conv_proj;
    sc_df2_mat_t    q_proj;
    sc_df2_mat_t    k_proj;
    sc_df2_mat_t    v_proj;
    sc_df2_mat_t    o_proj;
    sc_df2_mat_t    gate_proj;
    sc_df2_mat_t    up_proj;
    sc_df2_mat_t    down_proj;
} sc_df2_vk_layer_t;

typedef struct {
    sc_vk_ctx_t      *vk;       /* borrowed Vulkan context (must outlive sc_df2_vk_t) */
    sc_df2_header_t   hdr;

    /* DEVICE_LOCAL slabs */
    sc_vk_slab_t      weight_slab;
    sc_vk_slab_t      kv_slab;
    sc_vk_slab_t      scratch_slab;

    /* HOST_CACHED upload/readback slab */
    sc_vk_slab_t      io_slab;

    /* Host-RAM CandidateSelector vocab tables (VirtualAlloc, NEVER heap[0]) */
    uint8_t          *host_sel_buf;
    const uint8_t    *sel_pred_table; /* [vocab, rank] Q8_0 or F16 */
    const uint8_t    *sel_succ_table; /* [vocab, rank] Q8_0 or F16 */
    uint64_t          sel_row_bytes;

    /* Resolved GPU weight addresses */
    sc_df2_mat_t      fc;
    VkDeviceAddress   hidden_norm;
    VkDeviceAddress   final_norm;
    sc_df2_mat_t      sel_h_proj;
    sc_df2_vk_layer_t layers[SC_DF2_MAX_LAYERS];

    /* Per-layer F16 KV ring cache BDAs ([window, n_kv, head_dim]) */
    VkDeviceAddress   k_cache_bda[SC_DF2_MAX_LAYERS];
    VkDeviceAddress   v_cache_bda[SC_DF2_MAX_LAYERS];

    /* DF-4 Mod #1: pre-staged F32 context K/V for L36-39 pipeline overlap ([prep_max_m, n_kv, head_dim]) */
    VkDeviceAddress   bda_prep_k[SC_DF2_MAX_LAYERS];
    VkDeviceAddress   bda_prep_v[SC_DF2_MAX_LAYERS];
    uint32_t          prep_max_m;

    /* Scratch BDAs inside scratch_slab */
    VkDeviceAddress   bda_inv_freq;    /* F32 [head_dim / 2] */
    VkDeviceAddress   bda_ctx_taps;    /* F32 [B_max, n_taps * H] */
    VkDeviceAddress   bda_ctx_q8;      /* Q8_1 [B_max, n_taps * H / 32] */
    VkDeviceAddress   bda_ctx_h;       /* F32 [B_max, H] */
    VkDeviceAddress   bda_x;           /* F32 [B_max, H] */
    VkDeviceAddress   bda_res;         /* F32 [B_max, H] */
    VkDeviceAddress   bda_h;           /* F32 [B_max, H] */
    VkDeviceAddress   bda_h_conv;      /* F32 [B_max, H] */
    VkDeviceAddress   bda_h_q8;        /* Q8_1 [B_max, H / 32] */
    VkDeviceAddress   bda_conv_delta;  /* F32 [B_max, 2 * taps * num_groups] */
    VkDeviceAddress   bda_q;           /* F32 [B_max, n_q * head_dim] */
    VkDeviceAddress   bda_k;           /* F32 [B_max, n_kv * head_dim] */
    VkDeviceAddress   bda_v;           /* F32 [B_max, n_kv * head_dim] */
    VkDeviceAddress   bda_attn_out;    /* F32 [B_max, H] */
    VkDeviceAddress   bda_attn_q8;     /* Q8_1 [B_max, H / 32] */
    VkDeviceAddress   bda_gate;        /* F32 [B_max, inter] */
    VkDeviceAddress   bda_up;          /* F32 [B_max, inter] */
    VkDeviceAddress   bda_swiglu;      /* F32 [B_max, inter] */
    VkDeviceAddress   bda_swiglu_q8;   /* Q8_1 [B_max, inter / 32] */
    VkDeviceAddress   bda_sub_out;     /* F32 [B_max, H] */
    VkDeviceAddress   bda_sel_h;       /* F32 [B_max, selector_rank] */

    /* Pipelines (reuses Scoria's gemm_q4_k / gemm_q8_0 / quantize_q8_1 / matvec_f16) */
    sc_vk_pipeline_t  p_quant_q8_1;
    sc_vk_pipeline_t  p_gemm_q4_k;
    sc_vk_pipeline_t  p_gemm_q4_k_lds;
    sc_vk_pipeline_t  p_gemm_q8_0;
    sc_vk_pipeline_t  p_mv_f16;
    sc_vk_pipeline_t  p_df2_conv;
    sc_vk_pipeline_t  p_df2_attn;

    uint32_t          kv_pos;          /* committed context token count */
    uint32_t          max_batch;       /* max tokens per ingest/block call (>= block_size) */
} sc_df2_vk_t;

/* Initialize DFlash2 Vulkan engine from a packed .scdf2 file (zero mmap). */
int sc_df2_vk_init(
    sc_vk_ctx_t *vk,
    const char  *scdf2_path,
    const char  *spv_dir,
    sc_df2_vk_t *out,
    char        *err_buf,
    size_t       err_cap
);

void sc_df2_vk_destroy(sc_df2_vk_t *df2);

/* Reset committed sliding-window KV position to 0. */
void sc_df2_vk_reset_kv(sc_df2_vk_t *df2);

/* Roll back committed KV cursor (never grows past current kv_pos). */
void sc_df2_vk_set_kv_pos(sc_df2_vk_t *df2, uint32_t new_pos);

/*
 * DF-4 Mod #1: Record GPU-direct context feature fusion (fc + hidden_norm) and
 * 5-layer K_ctx/V_ctx projection (with k_norm + NeoX RoPE) from planar trunk taps
 * [n_taps, stride_toks, H] into internal staged buffers (bda_prep_k/v) WITHOUT
 * mutating the sliding-window KV ring cache. Safe to overlap with trunk L36..39 I/O.
 */
int sc_df2_vk_cmd_prepare_context_planar(
    sc_df2_vk_t    *df2,
    VkCommandBuffer cmd,
    VkDeviceAddress planar_taps_bda,
    uint32_t        stride_toks,
    uint32_t        n_ctx,
    uint32_t        pos0
);

/*
 * DF-4 Mod #1: Commit the first n_verified rows from bda_prep_k/v into the F16
 * sliding-window KV ring cache starting at pos0 (exact IEEE-754 RTE F16 store).
 */
int sc_df2_vk_cmd_commit_prepared_kv(
    sc_df2_vk_t    *df2,
    VkCommandBuffer cmd,
    uint32_t        n_verified,
    uint32_t        pos0
);

/*
 * Materialize n_ctx tokens of concatenated trunk hidden-state taps
 * [n_ctx, n_taps * H] F32 into the 5-layer sliding-window F16 KV cache
 * starting at position pos0.
 * If out_ctx_hidden is non-NULL, copies post-hidden_norm [n_ctx, H] F32 back.
 */
int sc_df2_vk_ingest_context(
    sc_df2_vk_t *df2,
    const float *taps_host,
    uint32_t     n_ctx,
    uint32_t     pos0,
    float       *out_ctx_hidden,
    char        *err_buf,
    size_t       err_cap
);

/*
 * Run 1 parallel block-diffusion forward pass over block_len (<= max_batch)
 * input embeddings [block_len, H] F32 attending to committed KV [0..pos0-1]
 * plus causal intra-block K/V [pos0..pos0+block_len-1].
 * Draft block K/V are NOT written into the committed KV cache.
 */
int sc_df2_vk_forward_block(
    sc_df2_vk_t *df2,
    const float *block_embeds_host,
    uint32_t     block_len,
    uint32_t     pos0,
    float       *out_draft_hidden,
    char        *err_buf,
    size_t       err_cap
);

/*
 * Project pred_hidden [n_pred, H] through candidate_selector.hidden_projection
 * on GPU, then evaluate the exact CandidateSelector transition lattice and
 * greedy path walk on CPU over the host-resident A/B codebooks.
 *
 * out_lattice (optional): [n_pred, top_k, top_k] F32
 * out_sel_h   (optional): [n_pred, rank] F32
 */
typedef struct {
    float           temperature;
    int32_t         top_k;
    float           top_p;
    float           repeat_penalty;
    float           presence_penalty;
    const uint32_t *pen_bits;
    uint32_t        pen_vocab;
    uint64_t       *rng_state;
} sc_df2_sample_opts_t;

int sc_df2_vk_selector_walk_ex(
    sc_df2_vk_t                *df2,
    const float                *pred_hidden,
    uint32_t                    n_pred,
    int32_t                     anchor_token_id,
    const int32_t              *cand_ids,      /* [n_pred, top_k] */
    const float                *unary_logits,  /* [n_pred, top_k] */
    float                      *out_sel_h,
    float                      *out_lattice,
    const sc_df2_sample_opts_t *sample_opts,   /* NULL or temp<=0 = greedy */
    int32_t                    *out_draft_ids, /* [n_pred] */
    float                      *out_p_sel,     /* [n_pred] Q(sampled/best) */
    int32_t                    *out_q_ids,     /* optional [n_pred, 32] */
    float                      *out_q_probs,   /* optional [n_pred, 32] */
    uint32_t                   *out_q_n,       /* optional [n_pred] */
    char                       *err_buf,
    size_t                      err_cap
);

int sc_df2_vk_selector_walk(
    sc_df2_vk_t   *df2,
    const float   *pred_hidden,
    uint32_t       n_pred,
    int32_t        anchor_token_id,
    const int32_t *cand_ids,      /* [n_pred, top_k] */
    const float   *unary_logits,  /* [n_pred, top_k] */
    float         *out_sel_h,
    float         *out_lattice,
    int32_t       *out_draft_ids, /* [n_pred] */
    float         *out_p_sel,     /* [n_pred] softmax_top16(S_e[prev, best]) */
    char          *err_buf,
    size_t         err_cap
);

/* DDTree best-first branching tree builder over DFlash2 selector lattice (n_nodes <= 8). */
int sc_df2_build_ddtree(
    int32_t        anchor_token_id,
    uint32_t       n_pred,
    uint32_t       top_k,
    const int32_t *cand_ids,
    const float   *lattice,
    uint32_t       max_nodes,
    int32_t       *out_tokens,
    int32_t       *out_parents,
    uint32_t      *out_depths,
    uint8_t       *out_anc_mask,
    float         *out_node_prob,
    uint32_t      *out_n_nodes
);

/* Total bytes allocated inside DEVICE_LOCAL (heap[0]) + Host RAM selector tables. */
uint64_t sc_df2_vk_device_bytes(const sc_df2_vk_t *df2);
uint64_t sc_df2_vk_host_bytes(const sc_df2_vk_t *df2);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_DFLASH2_VK_H */
