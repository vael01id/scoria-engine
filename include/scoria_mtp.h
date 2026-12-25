#ifndef SCORIA_MTP_H
#define SCORIA_MTP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SC_MTP_MAX_K            5U
#define SC_SPEC_MAX_K           16U /* max draft depth (M = 1 + 16 = 17 verify via prefill path) */
#define SC_SPEC_NEED_REPLAY     1   /* state_truncate return: restore snap + replay accepted tokens */

typedef enum {
    SC_DRAFT_NONE       = 0,
    SC_DRAFT_MTP        = 1,
    SC_DRAFT_PLD        = 2,
    SC_DRAFT_TR         = 3,
    SC_DRAFT_SELF_CACHE = 4,
    SC_DRAFT_DFLASH2    = 5,
    SC_DRAFT_BURST      = 6
} sc_draft_source_t;

#define SC_GPU_TOPK_MAX         32U

typedef struct {
    int32_t  ids[SC_GPU_TOPK_MAX];
    float    vals[SC_GPU_TOPK_MAX]; /* post-penalty raw logits, sorted desc */
    uint32_t k;
    float    max_z;                 /* max(v_pen / T) across full vocab */
    float    sum_exp;               /* sum exp(v_pen / T - max_z) across full vocab */
    float    draft_val;             /* post-penalty logit of draft token (-FLT_MAX if none) */
} sc_gpu_topk_row_t;                /* 272 B */

typedef struct {
    float   temperature;      /* <= 0.0f: exact greedy argmax; > 0.0f: stochastic rejection sampling */
    int32_t top_k;            /* <= 0: disabled */
    float   top_p;            /* <= 0.0f or >= 1.0f: disabled */
    float   repeat_penalty;   /* <= 1.0f: disabled; > 1.0f scales logits of last 128 tokens */
    float   presence_penalty; /* <= 0.0f: disabled; > 0.0f subtracts flat bias from last 128 tokens */
} sc_spec_sample_params_t;

/* Backend-agnostic vtable implemented by cpu_ref or vk_engine. */
typedef struct sc_spec_backend {
    void    *ctx;
    uint32_t vocab_size;
    uint32_t h_dim;      /* pre-head hidden dim (e.g. SC_HC_WIDTH = 8192; 0 if MTP unused) */
    void    *snap;       /* opaque snapshot handle passed to state_capture / state_restore */

    /*
     * Forward `n` tokens (1 <= n <= 1 + SC_SPEC_MAX_K) sequentially from current pos.
     * Writes logits for token i into out_logits_all + i * vocab_size (if out_logits_all != NULL).
     * Writes pre-head h_nextn for token i into out_h_all + i * h_dim (if out_h_all != NULL && h_dim > 0).
     * Returns 0 on success, negative on error.
     */
    int (*forward_batch)(
        void          *ctx,
        const int32_t *tokens,
        uint32_t       n,
        float         *out_logits_all,
        float         *out_h_all
    );

    /*
     * Iterative 1-layer MTP draft step (blk.40 + shared output head). Optional (NULL disables MTP).
     * Returns 0 on success, negative on error.
     */
    int (*mtp_step)(
        void        *ctx,
        int32_t      token,
        const float *h_in,
        float       *out_logits,
        float       *out_h_out
    );

    /*
     * State rollback hooks (KV cache, QSA indexer, DeltaNet, Conv1D, PLE, MTP KV).
     * state_truncate(ctx, new_pos):
     *   0                   : backend rolled back ALL state cleanly to new_pos.
     *   SC_SPEC_NEED_REPLAY : mtp_spec calls state_restore(ctx, snap) then replays
     *                         the (1 + accepted) verified tokens via forward_batch(..., NULL, NULL).
     *   < 0                 : fatal error.
     */
    int (*state_capture)(void *ctx, void *snap);
    int (*state_restore)(void *ctx, void *snap);
    int (*state_truncate)(void *ctx, uint32_t new_pos);

    /* Optional zero-copy GPU greedy callbacks (NULL = fallback to CPU logits/argmax) */
    int (*forward_batch_greedy)(void *ctx, const int32_t *tokens, uint32_t n, int32_t *out_argmax_ids);
    int (*mtp_step_greedy)(void *ctx, int32_t token, uint32_t step_idx, uint32_t h_select_idx, int32_t *out_argmax_id);
    int (*forward_batch_greedy_regret)(void *ctx, const int32_t *tokens, uint32_t n, int32_t *out_argmax_ids, float *out_regrets);
    int (*forward_batch_greedy_top3)(void *ctx, const int32_t *tokens, uint32_t n, int32_t *out_top3_ids, float *out_regrets);
    int (*mtp_step_greedy_top3)(void *ctx, int32_t token, uint32_t step_idx, uint32_t h_select_idx, int32_t out_top3_ids[3]);
    int (*mtp_step_greedy_top3_margin)(void *ctx, int32_t token, uint32_t step_idx, uint32_t h_select_idx, int32_t out_top3_ids[3], float *out_margin);
    int (*self_draft_cache_only)(void *ctx, int32_t seed_tok, uint32_t k_steps, float evict_penalty, int32_t *out_ids, float *out_confs);
    /* P8-1 optional fused GPU top-K (K <= 32) + online softmax + penalty bitset callbacks */
    int (*forward_batch_topk)(
        void                          *ctx,
        const int32_t                 *tokens,
        uint32_t                       n,
        const sc_spec_sample_params_t *sp,
        const uint32_t                *pen_bits,
        const int32_t                 *pen_extra,
        sc_gpu_topk_row_t             *out_rows
    );
    int (*mtp_step_topk)(
        void                          *ctx,
        int32_t                        token,
        uint32_t                       step_idx,
        uint32_t                       h_select_idx,
        const sc_spec_sample_params_t *sp,
        const uint32_t                *pen_bits,
        const int32_t                 *pen_extra,
        uint32_t                       n_extra,
        sc_gpu_topk_row_t             *out_row
    );
    /* P8-3B stochastic cache-only self-draft callback (returns sampled draft Q via pick_fn) */
    int (*self_draft_cache_only_topk)(
        void                          *ctx,
        int32_t                        seed_tok,
        uint32_t                       k_steps,
        float                          evict_penalty,
        const sc_spec_sample_params_t *sp,
        const uint32_t                *pen_bits,
        const int32_t                 *pen_extra,
        uint32_t                       n_extra,
        int32_t                      (*pick_fn)(void *pick_ctx, uint32_t step_j, const sc_gpu_topk_row_t *row, float *out_conf),
        void                          *pick_ctx,
        int32_t                       *out_ids,
        float                         *out_confs
    );
    /* P8-3D tier-aware NVMe miss risk in [0.0, 1.0] for additional draft depth */
    float (*draft_miss_risk)(void *ctx, int32_t token, uint32_t step_idx);
    /* DFlash2 DF-3 block-diffusion drafter & post-verify KV commit hooks */
    int (*dflash2_draft_block)(
        void     *ctx,
        int32_t   anchor_tok,
        uint32_t  max_draft_k,
        uint32_t  h_select_idx,
        int32_t  *out_draft_ids,
        float    *out_draft_confs,
        uint32_t *out_k_drafted
    );
    /* DF-5A stochastic DFlash2 draft emitting exact sparse Q (stride 32 per slot). */
    int (*dflash2_draft_block_sp)(
        void                          *ctx,
        int32_t                        anchor_tok,
        uint32_t                       max_draft_k,
        uint32_t                       h_select_idx,
        const sc_spec_sample_params_t *sp,
        const uint32_t                *pen_bits,
        uint64_t                      *rng_state,
        int32_t                       *out_draft_ids,
        float                         *out_draft_confs,
        int32_t                       *out_q_ids,
        float                         *out_q_probs,
        uint32_t                      *out_q_n,
        uint32_t                      *out_k_drafted
    );
    int (*dflash2_commit)(void *ctx, uint32_t pre_pos, uint32_t n_verified);
    /* DFlash2 DF-4 closed-loop miss-risk governor (returns 0; sets *out_fallback=1 for blk.40) */
    int (*dflash2_govern)(void *ctx, uint32_t req_k, uint32_t *out_k_cap, bool *out_fallback);
    void (*dflash2_outcome)(void *ctx, uint32_t k_drafted, uint32_t accepted);
    uint32_t (*dflash2_select_k)(void *ctx, const float *p_sel, uint32_t k_drafted, float conf_thresh);
    /* DDTree branching draft/verify/commit hooks (n_nodes <= 8, 100% lossless) */
    int (*dflash2_draft_tree)(void *ctx, int32_t anchor_tok, uint32_t max_nodes,
                              int32_t *out_tokens, int32_t *out_parents, uint32_t *out_depths,
                              uint8_t *out_anc_mask, float *out_node_prob, uint32_t *out_n_nodes);
    int (*dflash2_draft_tree_sp)(void *ctx, int32_t anchor_tok, uint32_t max_nodes,
                                 const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
                                 int32_t *out_tokens, int32_t *out_parents, uint32_t *out_depths,
                                 uint8_t *out_anc_mask, float *out_node_prob, uint32_t *out_n_nodes);
    int (*forward_tree_greedy_top3)(void *ctx, const int32_t *tokens, const int32_t *parents,
                                    const uint32_t *depths, const uint8_t *anc_mask,
                                    uint32_t n_nodes, int32_t *out_top3_ids);
    int (*forward_tree_topk)(void *ctx, const int32_t *tokens, const int32_t *parents,
                             const uint32_t *depths, const uint8_t *anc_mask, uint32_t n_nodes,
                             const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
                             sc_gpu_topk_row_t *out_rows);
    int (*commit_tree_path)(void *ctx, const int32_t *tokens, const int32_t *parents,
                            const uint32_t *depths, uint32_t n_nodes, uint32_t pre_pos,
                            const uint32_t *path_nodes, uint32_t n_path);
    /* Track 6 lossless Burst Speculative Editing prefill verifier (17..129 tokens) */
    int (*burst_verify)(void *ctx, const int32_t *tokens, uint32_t n_tokens,
                        const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
                        int (*pick_fn)(void *pick_ctx, uint32_t idx, const sc_gpu_topk_row_t *row, int32_t draft_tok, int32_t *out_tok),
                        void *pick_ctx, float *out_last_h, uint32_t *out_accepted, int32_t *out_next_tok);
} sc_spec_backend_t;

typedef struct {
    uint32_t max_draft_k;          /* MTP draft depth: 0 = no MTP draft, 1..SC_MTP_MAX_K */
    uint32_t pld_max_k;            /* PLD draft depth: 0 = inherit max_draft_k (or 3 when PLD enabled) */
    bool     adaptive_k;           /* dynamically adjust K in [1..max_draft_k] via EMA accept rate */
    bool     enable_prompt_lookup; /* Phase 6: 0-cost O(1) N-gram context draft before MTP */
    bool     enable_suffix_tree;   /* P4-4: SuffixDecoding multi-branch CPU suffix tree for PLD */
    uint32_t pld_window;           /* recent history window for PLD (0 -> default 4096) */
    float    ema_alpha;            /* EMA smoothing factor for adaptive_k (0 -> default 0.2f) */
    float    asd_regret_thresh;    /* P4-4 opt-in ASD regret gate (<= 0.0f: 100% lossless default) */
    uint32_t n_asd_protected;      /* count of protected stop/EOS tokens in asd_protected (0..2) */
    int32_t  asd_protected[2];     /* tokens that ASD must never relax (e.g. EOS, <|im_end|>) */
    uint64_t rng_seed;             /* deterministic PRNG seed for stochastic sampling (0 -> default) */
    float    evict_miss_penalty;   /* P7-1 EVICT cost-aware draft truncation penalty (<=0 = OFF) */
    uint32_t self_draft_k;         /* P7-2 SpecMoE cache-only greedy self-draft depth (0 = OFF) */
    uint32_t dflash2_max_k;        /* DF-3 DFlash2 block draft depth 0=OFF, 1..7 */
    float    dflash2_conf_thresh;  /* DF-3/4 cumulative CandidateSelector confidence cutoff (<=0 = OFF) */
    bool     dflash2_tree;         /* DDTree branching draft verify (default OFF) */
    uint32_t dflash2_fb_max_k;     /* DF-4 adaptive blk.40 fallback max depth (0 -> 1, 1..SC_MTP_MAX_K) */
    bool     hybrid_drafter;       /* Track B2: regime-aware DF2 <-> EXL3 blk.40 MTP1 dual-drafter (lossless) */
    uint32_t df2_mtp_handoff_ctx;  /* Track B2: switch DF2 -> MTP1 at pos >= handoff_ctx (0 -> 8192) */
    bool     burst_edit;           /* Track 6 opt-in lossless SamLookup burst editing (default OFF) */
    uint32_t burst_max_k;          /* Track 6 max burst draft tokens 32..128 (default 64 when enabled) */
} sc_spec_config_t;

typedef struct {
    sc_draft_source_t draft_source;
    uint32_t          k_drafted;
    uint32_t          k_accepted;
    uint32_t          n_emitted;     /* k_accepted + 1 */
    uint32_t          new_pos;       /* exact backend position after step + rollback */
} sc_spec_step_info_t;

typedef struct {
    uint64_t total_steps;
    uint64_t total_emitted;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t mtp_drafted;
    uint64_t mtp_accepted;
    uint64_t pld_drafted;
    uint64_t pld_accepted;
    uint64_t tr_drafted;
    uint64_t tr_accepted;
    uint64_t asd_accepted;
    uint64_t evict_truncated;
    uint64_t self_drafted;
    uint64_t self_accepted;
    uint64_t df2_drafted;
    uint64_t df2_accepted;
    uint64_t df2_gov_trunc;
    uint64_t df2_fallback_steps;
    uint64_t burst_steps;
    uint64_t burst_drafted;
    uint64_t burst_accepted;
    uint64_t replay_count;
    uint32_t current_k;
    float    ema_accept_rate;
    double   mtp_accept_rate;
    double   pld_accept_rate;
    double   tr_accept_rate;
    double   self_accept_rate;
    double   df2_accept_rate;
    double   overall_accept_rate;
    double   avg_tokens_per_step;
} sc_spec_stats_t;

typedef struct sc_spec_ctx sc_spec_ctx_t;

sc_spec_config_t sc_spec_default_config(void);

int  sc_spec_create(
    sc_spec_ctx_t           **out_ctx,
    const sc_spec_backend_t  *backend,
    const sc_spec_config_t   *cfg
);
void sc_spec_free(sc_spec_ctx_t *ctx);

/*
 * Reset sequence state after prompt prefill.
 * prompt_tokens[0..n_prompt-1] seeds the Prompt-Lookup N-gram history;
 * start_pos is the backend's current KV/recurrent position (normally n_prompt);
 * last_h_nextn [backend->h_dim] is the trunk hidden state from the last prompt token (optional).
 */
int sc_spec_reset(
    sc_spec_ctx_t *ctx,
    const int32_t *prompt_tokens,
    size_t         n_prompt,
    uint32_t       start_pos,
    const float   *last_h_nextn
);

/* Track 6: attempt SamLookup burst speculative editing step.
 * Returns 0 if burst did not trigger (caller falls back to sc_spec_step),
 *         n_emitted (1..out_cap) on success, or < 0 on error.
 */
int sc_spec_burst_step(
    sc_spec_ctx_t                 *ctx,
    int32_t                        cur_tok,
    const sc_spec_sample_params_t *sp,
    int32_t                       *out_tokens,
    uint32_t                       out_cap,
    sc_spec_step_info_t           *out_info
);

void sc_spec_reset_stats(sc_spec_ctx_t *ctx);
void sc_spec_get_stats(const sc_spec_ctx_t *ctx, sc_spec_stats_t *out_stats);
uint32_t sc_spec_pos(const sc_spec_ctx_t *ctx);

/* Sample a single token from logits using the context's RNG and (temperature, top_k, top_p). */
int32_t sc_spec_sample_logits(
    sc_spec_ctx_t                 *ctx,
    const float                   *logits,
    const sc_spec_sample_params_t *sp
);

/*
 * Phase 6 standalone Prompt-Lookup N-gram matcher (n = 4, 3, 2 longest recent suffix match).
 * Returns number of continuation tokens written into out_draft [0 .. max_k].
 */
uint32_t sc_spec_prompt_lookup(
    const int32_t *history,
    size_t         hist_len,
    uint32_t       window,
    uint32_t       max_k,
    int32_t       *out_draft
);

/*
 * Execute one speculative decode step for `cur_tok` (verified token not yet fed to trunk).
 * Writes `n_emitted = k_accepted + 1` verified continuation tokens into out_tokens
 * (caller buffer must hold at least SC_SPEC_MAX_K + 1 int32s); out_tokens[n_emitted - 1]
 * becomes the next step's `cur_tok`.
 * Returns n_emitted (1 .. SC_SPEC_MAX_K + 1) on success, negative on error.
 */
int sc_spec_step(
    sc_spec_ctx_t                 *ctx,
    int32_t                        cur_tok,
    const sc_spec_sample_params_t *sp,
    int32_t                       *out_tokens,
    sc_spec_step_info_t           *out_info
);

/*
 * Persistent cross-session 3/4-gram suffix cache for Prompt-Lookup Decoding (LL8).
 * load() allocates the bounded 65,536-entry (~2 MiB) corpus table and populates it
 * if `path` exists (missing file is non-fatal and starts an empty recording table).
 * save() writes the corpus table to `path` on clean exit.
 * Returns >= 0 (number of loaded/saved valid entries) on success, < 0 on error.
 */
int sc_spec_pld_cache_load(sc_spec_ctx_t *ctx, const char *path);
int sc_spec_pld_cache_save(const sc_spec_ctx_t *ctx, const char *path);

#endif /* SCORIA_MTP_H */
