#ifndef SCORIA_CPU_REF_H
#define SCORIA_CPU_REF_H

#include "scoria_gguf.h"
#include "scoria_quant.h"
#include "scoria_types.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const void *data; /* Resident pointer (NULL if streamed via sc_slice_loc_t) */
    uint32_t    type; /* sc_ggml_type_t */
    uint32_t    ne0;  /* Input dimension (row length) */
    uint32_t    ne1;  /* Output dimension (number of rows) */
} sc_mat_t;

typedef struct {
    /* Hyper-Connections */
    const float *hc_attn_norm;      /* [hc * n_embd] F32 */
    sc_mat_t     hc_attn_down_inj;  /* [hc * n_embd, hc_lr + hc] */
    sc_mat_t     hc_attn_up;        /* [hc_lr, hc * n_embd] */
    const float *hc_ffn_norm;       /* [hc * n_embd] F32 */
    sc_mat_t     hc_ffn_down_inj;   /* [hc * n_embd, hc_lr + hc] */
    sc_mat_t     hc_ffn_up;         /* [hc_lr, hc * n_embd] */

    /* Recurrent Gated DeltaNet (when hp.recurrent_layers[il] != 0) */
    sc_mat_t     attn_qkv_gate;     /* [n_embd, conv_dim + value_dim] */
    sc_mat_t     ssm_beta_alpha;    /* [n_embd, 2 * n_v_heads] */
    const float *ssm_conv1d;        /* [conv_dim * conv_k] F32 */
    const float *ssm_dt;            /* [n_v_heads] F32 */
    const float *ssm_a;             /* [n_v_heads] F32 */
    const float *ssm_norm;          /* [head_v_dim] F32 */
    sc_mat_t     ssm_out;           /* [value_dim, n_embd] */

    /* QSA Full/Sparse Attention (when hp.recurrent_layers[il] == 0) */
    sc_mat_t     attn_q;            /* [n_embd, n_heads_q * head_dim * 2] */
    sc_mat_t     attn_k;            /* [n_embd, n_heads_kv * head_dim] */
    sc_mat_t     attn_v;            /* [n_embd, n_heads_kv * head_dim] */
    sc_mat_t     attn_output;       /* [n_heads_q * head_dim, n_embd] */
    const float *attn_q_norm;       /* [head_dim] F32 */
    const float *attn_k_norm;       /* [head_dim] F32 */
    sc_mat_t     idx_q_proj;        /* [n_embd, idx_heads * idx_dim] */
    sc_mat_t     idx_k_proj;        /* [n_embd, idx_dim] */
    const float *idx_q_norm;        /* [idx_dim] F32 */
    const float *idx_k_norm;        /* [idx_dim] F32 */

    /* PLE / Engram (blk.1 only) */
    bool         has_ple;
    sc_mat_t     ple_key;           /* [ple_heads * ple_dim, hc * n_embd] */
    sc_mat_t     ple_value;         /* [ple_heads * ple_dim, n_embd] */
    const float *ple_norm_key;      /* [hc * n_embd] F32 */
    const float *ple_norm_query;    /* [hc * n_embd] F32 */
    const float *ple_norm_conv;     /* [hc * n_embd] F32 */
    const float *ple_conv1d;        /* [hc * n_embd * ple_conv_k] F32 (dequantized from BF16) */

    /* MoE Router + Shared Expert (routed experts streamed on demand or in-memory for tests) */
    sc_mat_t     ffn_gate_inp;      /* [n_embd, n_experts] F32 */
    const float *ffn_gate_inp_shexp;/* [n_embd] F32 */
    sc_mat_t     ffn_gate_shexp;    /* [n_embd, shared_ff_dim] */
    sc_mat_t     ffn_up_shexp;      /* [n_embd, shared_ff_dim] */
    sc_mat_t     ffn_down_shexp;    /* [shared_ff_dim, n_embd] */

    /* In-memory routed expert overrides for synthetic self-tests (NULL in GGUF disk mode) */
    sc_mat_t    *mem_exp_gate;      /* [n_experts] */
    sc_mat_t    *mem_exp_up;        /* [n_experts] */
    sc_mat_t    *mem_exp_down;      /* [n_experts] */
} sc_cpu_layer_t;

typedef struct {
    sc_mat_t     eh_proj;           /* [2 * n_embd, n_embd] */
    const float *enorm;             /* [n_embd] F32 */
    const float *hnorm;             /* [hc * n_embd] F32 */
    const float *hc_head_norm;      /* [hc * n_embd] F32 */
    sc_mat_t     hc_head_down;      /* [hc * n_embd, hc_lr] */
    sc_mat_t     hc_head_up;        /* [hc_lr, hc * n_embd] */
} sc_cpu_mtp_t;

typedef void (*sc_cpu_dump_cb_t)(
    const char  *name,
    int          layer,
    const float *data,
    size_t       n_elems,
    void        *user
);

typedef struct sc_cpu_ctx sc_cpu_ctx_t;

/* ---- Core math primitives (exposed for unit verification & self-tests) ---- */

void sc_rms_norm_f32(float *dst, const float *x, const float *w, uint32_t n, float eps);
void sc_l2_norm_f32(float *dst, const float *x, uint32_t n, float eps);
void sc_imrope_f32(
    float         *vec,
    uint32_t       head_dim,
    uint32_t       rope_dim,
    const int32_t  sections[4],
    float          freq_base,
    int32_t        pos_t,
    int32_t        pos_h,
    int32_t        pos_w,
    int32_t        pos_e
);

/* Exact PLE int64 XOR bigram+trigram hash with EOS window reset */
void sc_ple_compute_rows(
    const sc_hparams_t *hp,
    int32_t             tok_cur,
    int32_t             tok_prev1,
    int32_t             tok_prev2,
    uint32_t           *out_rows /* [ple_n_heads] */
);

/* Single-token DeltaNet step on state [n_v_heads][head_dim][head_dim] */
void sc_deltanet_step_f32(
    float       *state,       /* [n_v_heads * head_dim * head_dim] transposed M[j][i] = S[i][j] */
    const float *q,           /* [n_k_heads * head_dim] (already L2-normed) */
    const float *k,           /* [n_k_heads * head_dim] (already L2-normed) */
    const float *v,           /* [n_v_heads * head_dim] */
    const float *gate,        /* [n_v_heads] (softplus(alpha+dt)*ssm_a) */
    const float *beta,        /* [n_v_heads] (sigmoid(beta)) */
    float       *out,         /* [n_v_heads * head_dim] */
    uint32_t     n_k_heads,
    uint32_t     n_v_heads,
    uint32_t     head_dim
);

/* Direct 4KB-aligned NO_BUFFERING slice read (handles partial EOF sectors safely) */
const void *sc_cpu_pread_slice_nb(
    void          *file_handle,
    sc_slice_loc_t loc,
    void          *aligned_buf,
    size_t         buf_cap
);

/* ---- Context lifecycle & execution ---- */

/*
 * Load qwen4exp from Shard 1 & Shard 2 GGUFs with ZERO mmap.
 * Resident non-expert weights loaded via buffered fopen/fread;
 * token_embd, PLE rows, and routed experts streamed on demand via Win32 ReadFile.
 */
int sc_cpu_load_gguf(
    sc_cpu_ctx_t **out_ctx,
    const char    *shard1_path,
    const char    *shard2_path,
    uint32_t       max_ctx,
    bool           kv_f16,
    uint32_t       n_threads,
    char          *err_buf,
    size_t         err_cap
);

/*
 * Create a CPU reference context from in-memory synthetic weights (used by --self-test).
 * Caller owns the weight memory pointed to by `layers`, `mtp`, `tok_embd`, `output`, `ple_table`.
 */
int sc_cpu_create_synthetic(
    sc_cpu_ctx_t        **out_ctx,
    const sc_hparams_t   *hp,
    uint32_t              max_ctx,
    bool                  kv_f16,
    uint32_t              n_threads,
    const sc_mat_t       *tok_embd,
    const sc_mat_t       *ple_table,
    const float          *output_hc_norm,
    const sc_mat_t       *output_hc_down,
    const sc_mat_t       *output_hc_up,
    const sc_mat_t       *output_weight,
    const sc_cpu_layer_t *layers,       /* [hp->n_layers] */
    const sc_cpu_mtp_t   *mtp           /* optional if nextn_predict_layers > 0 */
);

void sc_cpu_free(sc_cpu_ctx_t *ctx);
void sc_cpu_reset_state(sc_cpu_ctx_t *ctx);
void sc_cpu_set_dump_cb(sc_cpu_ctx_t *ctx, sc_cpu_dump_cb_t cb, void *user);

const sc_hparams_t *sc_cpu_hparams(const sc_cpu_ctx_t *ctx);

/*
 * Forward one token through the full 40-layer trunk + output head.
 * If compute_logits is true, populates out_logits[vocab_size].
 * If out_h_nextn is non-NULL, copies the pre-head 4-stream residual [hc * n_embd].
 */
int sc_cpu_forward_token(
    sc_cpu_ctx_t *ctx,
    int32_t       tok_id,
    uint32_t      pos,
    bool          compute_logits,
    float        *out_logits,
    float        *out_h_nextn
);

/*
 * Forward one token through the 1-layer MTP block (blk.40) + shared output head.
 * Reads `h_nextn_in` [hc * n_embd] and `tok_next`, updates MTP QSA KV cache at `pos`.
 */
int sc_cpu_forward_mtp(
    sc_cpu_ctx_t *ctx,
    int32_t       tok_next,
    const float  *h_nextn_in,
    uint32_t      pos,
    bool          compute_logits,
    float        *out_logits,
    float        *out_h_nextn
);

#endif /* SCORIA_CPU_REF_H */
