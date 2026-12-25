#ifndef SCORIA_ENGINE_H
#define SCORIA_ENGINE_H

#include "scoria_cache.h"
#include "scoria_gguf.h"
#include "scoria_mtp.h"
#include "scoria_reap.h"
#include "scoria_types.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SC_PREFILL_MAX_P 1024U

typedef struct {
    const char *shard1_path;
    const char *shard2_path;
    const char *spv_dir;            /* optional; NULL -> auto-locate spv/ next to exe or build/spv */
    uint32_t    max_ctx;            /* 0 -> 16384 (Q8_0) or 8192 (F16) */
    bool        kv_f16;             /* false = Q8_0 KV (default), true = F16 KV */
    bool        backbone_hybrid_q4; /* false = exact Q8_0, true = hybrid Q4_K/Q5_K on-the-fly */
    bool        ssm_q5k_fallback;   /* true = keep attn_qkv_gate/ssm_out in Q5_K under hybrid-q4 */
    bool        lm_q4k;             /* P5-3 opt-in: requant output.weight to Q4_K SOA (-18.2% LM) */
    bool        hc_q4k;             /* Opt-in: requant hc_*_up.weight to Q4_K SOA (-80 MiB backbone/tok) */
    bool        enable_validation;  /* VK_LAYER_KHRONOS_validation */
    bool        enable_profile;     /* VK_QUERY_TYPE_TIMESTAMP per-phase GPU profiler */
    bool        force_io_fallback;  /* force OVERLAPPED+IOCP fallback instead of Win11 IoRing */
    float       prune_miss_thresh;  /* Phase 6 opt-in: 0.0 = lossless; >0 skips NVMe-miss rank 7-8 < thresh */
    bool        prefetch_markov;    /* Phase 6 opt-in: online Markov top-2 cross-layer prefetch (lossless) */
    bool        lookahead_router;   /* P7-4 opt-in: async L+1 Residual-Lookahead GPU router (default OFF) */
    double      max_cache_mib;      /* 0.0 = full auto <=10.0 GB budget; >0 = cap for tests */
    uint32_t    n_threads;          /* 0 -> auto CPU threads for startup requant */
    const char *warm_cache_path;         /* optional ~42 KB hot-expert frequency file to pre-warm at startup */
    int32_t     max_ckpt_slots;          /* <0 -> SC_MTP_MAX_CKPTS (8), 0 -> disabled, 1..8 -> exact cap */
    bool        slim_ckpt;               /* INF-2: 1 full state_slab slot + dn_replay(ssm+conv) + ple_extra */
    const char *expert_stripe_even_path; /* LL9 optional: even-eid contiguous .scpack (C:) */
    const char *expert_stripe_odd_path;  /* LL9 optional: odd-eid contiguous .scpack (D:) */
    const char *hobbit_even_path;        /* P4-5b opt-in: even-eid Q2_K shadow .scpack (C:) */
    const char *hobbit_odd_path;         /* P4-5b opt-in: odd-eid Q2_K shadow .scpack (D:) */
    float       hobbit_full_thresh;      /* P4-5b optional: >0 keeps misses w/ max(rw)>=thresh full-prec */
    const char *reap_calib_path;         /* P4-6a opt-in: REAP streaming calibration output (.reap) */
    float       ace_thresh;              /* P5-2 opt-in: 0.0 = lossless; >0 skips tail experts < thresh*w0*p0 */
    uint32_t    ace_min_k;               /* P5-2 opt-in: minimum kept experts per token (default 5U) */
    const char *ace_proxy_path;          /* P5-2 optional: .reap file for per-expert L2 proxies (NULL -> 1.0f) */
    float       mtp_ace_thresh;          /* P6-4 opt-in lossless draft-only ACE inside MTP blk.40 (0.0 = OFF) */
    uint32_t    mtp_min_k;               /* P6-4 minimum kept experts per MTP draft token (default 5U) */
    sc_cache_policy_t cache_policy;      /* P7-3 opt-in eviction policy (0 = S3-FIFO, 1 = Least-Stale) */
    uint32_t    prefill_shadow_max_cnt;  /* P7-6 opt-in P>16 selective prefill shadow max tok count (0 = OFF) */
    float       prefill_shadow_thresh;   /* P7-6 opt-in P>16 max router weight allowed for shadow (def 0.12) */
    bool        pool_b_q3s;              /* P7-5b opt-in compressed Pool B cache slots via Q3_S (needs --q3s) */
    bool        session_affinity;        /* P7-9 opt-in session-aware fast-decay domain affinity EWMA */
    const char *dflash2_path;            /* DF-3 optional .scdf2 block-diffusion drafter (NULL = OFF) */
    const char *dspine2_path;            /* Track 4 optional .scds2 DSpine2-b8 drafter (mutually exclusive w/ dflash2) */
    uint32_t    dflash2_max_k;           /* DF-3 hard cap on drafted tokens per block (0 -> 7) */
    float       dflash2_conf_thresh;     /* DF-3/4 cumulative confidence cutoff (default 0.75; 0=OFF) */
    bool        dflash2_governor;        /* DF-4 roofline miss-risk governor & blk.40 cold fallback */
    bool        dflash2_turbo;           /* DF-4 opt-in tail-slot Q3_S shadow read (default OFF) */
    bool        dflash2_tree;            /* DDTree branching verify (default OFF) */
    uint32_t    moe_spec_budget;         /* MoE-Spec opt-in unique expert cap for M=2..17 verify (0=OFF) */
    uint32_t    cache_ceil_mb;           /* Optional global RAM ceiling override in MB (0=auto by RAM) */
    bool        no_mtp_load;             /* Skip loading blk.40 MTP layer & Pool C (~528 MiB -> trunk cache) */
    float       toll_margin;             /* TollRoute opt-in: miss->resident logit margin (0.0 = OFF/lossless) */
    uint32_t    toll_max_subs;           /* TollRoute max replaced ranks per token (default 2) */
    uint32_t    toll_min_rank;           /* TollRoute protected top ranks (default 3) */
    bool        split_proj_io;           /* Split-projection async NVMe IO (gate+up -> Stage 0, down -> Stage 1) */
    const char *dflash2_vtrim_path;      /* DF-3/4 draft-only VocabTrim table (.bin; "0"=OFF, NULL=auto) */
    bool        dflash2_adapt_k;         /* DF-4 adaptive k_max=4 when al_ema<2.2 (single-pass LM + shorter block) */
    const char *lm_lora_path;            /* Track 1 opt-in target lm_head LoRA (.sclm, NULL = OFF/lossless) */
    const char *attn_lora_path;          /* Track 2 opt-in attention q/k/v/o LoRA (.sclora, NULL = OFF/lossless) */
    float       attn_lora_scale;         /* Optional multiplier when attn_lora_scale_set is true */
    bool        attn_lora_scale_set;
    const char *q4la_path;               /* Track 3b opt-in Qwen4-Lookahead 4-stream HC router (.scq4la, NULL = OFF) */
    float       q4la_tau;                /* Track 3b Platt margin threshold (<= 0 -> default 0.70) */
    const char *writer_overlay_path;     /* CE-8 opt-in rank-1 writer projection overlay (.scovl or LoRA .gguf) */
    float       writer_overlay_scale;    /* CE-8 scale multiplier (<= 0 -> use header default, e.g. 1.8) */
} sc_engine_config_t;

typedef struct {
    double   prefill_tok_s;
    double   decode_tok_s;
    uint64_t prefill_tokens;
    uint64_t decode_tokens;           /* real emitted tokens (excludes rejected/rolled-back drafts) */
    uint64_t decode_forwarded_tokens; /* total tokens forwarded through trunk (verify + decode) */
    double   prefill_ms;
    double   decode_ms;

    double   tier1a_hit_pct;
    double   tier1b_hit_pct;
    double   tier2_hit_pct;
    double   nvme_miss_pct;
    double   nvme_mb_per_tok;
    uint64_t total_expert_lookups;
    uint64_t experts_pruned;
    double   ace_avg_k;
    uint64_t markov_prefetch_submitted;
    uint64_t markov_prefetch_hits;
    uint64_t lookahead_prefetch_submitted;
    uint64_t lookahead_prefetch_hits;
    uint64_t hobbit_q2k_loads;
    double   hobbit_saved_mb;

    double   peak_vk_mb;
    double   peak_host_mb;
    double   total_mem_gb;
    double   backbone_mib;
    double   requant_ms;

    uint32_t vk_validation_errors;
    uint32_t vk_validation_warnings;

    /* Per-phase GPU/IO profile breakdown (ms, populated when enable_profile=true) */
    double   prof_ple_ms;
    double   prof_hc_ms;
    double   prof_deltanet_ms;
    double   prof_qsa_ms;
    double   prof_router_ms;
    double   prof_moe_gpu_ms;
    double   prof_moe_io_ms;
    double   prof_lm_head_ms;
    double   prof_mtp_ms;
    double   prof_embd_ms;
    double   prof_wave_b_gpu_ms;
    double   prof_pf_reduce_ms;
    double   prof_pf_sync_ms;
    double   prof_df2_ms;
} sc_engine_telemetry_t;

typedef struct sc_engine            sc_engine_t;
typedef struct sc_engine_state_snap sc_engine_state_snap_t;

sc_engine_config_t sc_engine_default_config(void);

int  sc_engine_create(
    sc_engine_t              **out_eng,
    const sc_engine_config_t  *cfg,
    char                      *err_buf,
    size_t                     err_cap
);
void sc_engine_destroy(sc_engine_t *eng);
void sc_engine_reset_state(sc_engine_t *eng);

/* DFlash2 DF-2/DF-3: Trunk hidden-state taps + integrated block-diffusion drafter. */
int      sc_engine_df2_enable_taps(sc_engine_t *eng, const int32_t *target_layer_ids, uint32_t n_taps);
uint64_t sc_engine_df2_tap_bda(const sc_engine_t *eng);
uint32_t sc_engine_df2_tap_stride_toks(const sc_engine_t *eng);
bool     sc_engine_has_dflash2(const sc_engine_t *eng);
int      sc_engine_df2_draft_block(
    sc_engine_t *eng,
    int32_t      anchor_tok,
    uint32_t     max_draft_k,
    uint32_t     h_select_idx,
    int32_t     *out_draft_ids,
    float       *out_draft_confs,
    uint32_t    *out_k_drafted
);
int      sc_engine_df2_draft_block_sp(
    sc_engine_t                   *eng,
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
typedef struct {
    int32_t  tokens[8];
    int32_t  parents[8];
    uint32_t depths[8];
    uint8_t  anc_mask[8];
    float    node_prob[8];
    uint32_t n_nodes;
} sc_df2_tree_t;

int      sc_engine_df2_draft_tree(
    sc_engine_t   *eng,
    int32_t        anchor_tok,
    uint32_t       max_nodes,
    sc_df2_tree_t *out_tree
);
int      sc_engine_df2_draft_tree_sp(
    sc_engine_t                   *eng,
    int32_t                        anchor_tok,
    uint32_t                       max_nodes,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    sc_df2_tree_t                 *out_tree
);
int      sc_engine_forward_tree_greedy_top3(
    sc_engine_t         *eng,
    const sc_df2_tree_t *tree,
    int32_t             *out_top3_ids
);
int      sc_engine_forward_tree_topk(
    sc_engine_t                   *eng,
    const sc_df2_tree_t           *tree,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    sc_gpu_topk_row_t             *out_rows
);
int      sc_engine_commit_tree_path(
    sc_engine_t         *eng,
    const sc_df2_tree_t *tree,
    uint32_t             pre_pos,
    const uint32_t      *path_nodes,
    uint32_t             n_path
);

int      sc_engine_df2_commit(sc_engine_t *eng, uint32_t pre_pos, uint32_t n_verified);
int      sc_engine_df2_govern(
    sc_engine_t *eng,
    uint32_t     req_k,
    uint32_t    *out_k_cap,
    bool        *out_use_fallback
);
void     sc_engine_df2_record_outcome(sc_engine_t *eng, uint32_t k_drafted, uint32_t accepted);
uint32_t sc_engine_df2_select_k(
    sc_engine_t *eng,
    const float *p_sel,
    uint32_t     k_drafted,
    float        conf_thresh
);

const sc_hparams_t *sc_engine_hparams(const sc_engine_t *eng);
uint32_t            sc_engine_pos(const sc_engine_t *eng);
uint32_t            sc_engine_mtp_pos(const sc_engine_t *eng);
bool                sc_engine_has_mtp(const sc_engine_t *eng);

/*
 * Forward n_tokens (supports 1..12+ for decode, prefill chunks, and M=5..12 spec verification).
 *   out_logits:  optional F32 [n_tokens, vocab_size] (pass NULL to skip LM head)
 *   out_h_nextn: optional F32 [n_tokens, hc_count * hidden_size]
 */
int sc_engine_forward(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    float         *out_logits,
    float         *out_h_nextn
);

/*
 * Fast batched prefill (chunks into M=4, computes LM head only on the last token).
 *   out_last_logits:  optional F32 [vocab_size]
 *   out_last_h_nextn: optional F32 [hc_count * hidden_size]
 */
int sc_engine_prefill(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    float         *out_last_logits,
    float         *out_last_h_nextn
);

/* Dump DFlash2 hidden-state taps [n_tok, n_taps, hidden] F16 to fp (.scdt chunks). */
int sc_engine_prefill_dump_taps(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    uint32_t       doc_id,
    FILE          *fp,
    uint64_t      *io_tokens_written
);

/* Teacher-forced chunked logits stream (0 extra host RAM) for PPL & exact KL-divergence eval. */
typedef void (*sc_logits_cb_t)(uint32_t pos0, uint32_t count, const float *logits, void *user);
int sc_engine_eval_logits(
    sc_engine_t    *eng,
    const int32_t  *tokens,
    uint32_t        n_tokens,
    sc_logits_cb_t  cb,
    void           *user
);

/*
 * 1-layer MTP step (blk.40 / last layer):
 *   token:            next candidate token ID
 *   h_nextn:          F32 [hc_count * hidden_size] from trunk or previous MTP step
 *   out_logits:       optional F32 [vocab_size]
 *   out_h_nextn_next: optional F32 [hc_count * hidden_size]
 */
int sc_engine_mtp_step(
    sc_engine_t *eng,
    int32_t      token,
    const float *h_nextn,
    float       *out_logits,
    float       *out_h_nextn_next
);

/* Zero-copy GPU greedy forward + GPU-resident h_nextn MTP draft (G6) */
int sc_engine_forward_greedy(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_argmax_ids
);

int sc_engine_forward_greedy_top3(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_top3_ids /* [n_tokens * 3] */
);

/* Zero-copy GPU greedy forward + per-draft logit regret (z_top1 - z_draft) for P4-4 ASD */
int sc_engine_forward_greedy_regret(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_argmax_ids,
    float         *out_regrets /* [n_tokens - 1]: max(0, logit_top1 - logit_draft) */
);

int sc_engine_forward_greedy_top3_regret(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_top3_ids, /* [n_tokens * 3] */
    float         *out_regrets   /* optional [n_tokens - 1] */
);

int sc_engine_mtp_step_greedy(
    sc_engine_t *eng,
    int32_t      token,
    uint32_t     step_idx,
    uint32_t     h_select_idx,
    int32_t     *out_argmax_id
);

int sc_engine_mtp_step_greedy_top3(
    sc_engine_t *eng,
    int32_t      token,
    uint32_t     step_idx,
    uint32_t     h_select_idx,
    int32_t      out_top3_ids[3]
);

int sc_engine_mtp_step_greedy_top3_margin(
    sc_engine_t *eng,
    int32_t      token,
    uint32_t     step_idx,
    uint32_t     h_select_idx,
    int32_t      out_top3_ids[3],
    float       *out_margin
);

/* P7-2 SpecMoE: cache-only (0 NVMe I/O) greedy self-assisted draft rollout with O(1) rollback. */
int sc_engine_self_draft_cache_only(
    sc_engine_t *eng,
    int32_t      seed_tok,
    uint32_t     k_steps,
    float        evict_penalty,
    int32_t     *out_draft_ids,
    float       *out_draft_confs
);

/* P8-3B stochastic cache-only self-draft with GPU top-K proposal Q via pick_fn */
int sc_engine_self_draft_cache_only_topk(
    sc_engine_t                   *eng,
    int32_t                        seed_tok,
    uint32_t                       k_steps,
    float                          evict_penalty,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    uint32_t                       n_extra,
    int32_t                      (*pick_fn)(void *pick_ctx, uint32_t step_j, const sc_gpu_topk_row_t *row, float *out_conf),
    void                          *pick_ctx,
    int32_t                       *out_draft_ids,
    float                         *out_draft_confs
);

/* P8-3D tier-aware NVMe miss risk estimate in [0.0, 1.0] for additional draft depth */
float sc_engine_draft_miss_risk(const sc_engine_t *eng, int32_t token, uint32_t step_idx);

/* P8-1 fused GPU Top-K (K <= 32) + online softmax + penalty bitset (zero rb_logits bounce) */
int sc_engine_forward_topk(
    sc_engine_t                   *eng,
    const int32_t                 *tokens,
    uint32_t                       n_tokens,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    sc_gpu_topk_row_t             *out_rows
);

int sc_engine_mtp_step_topk(
    sc_engine_t                   *eng,
    int32_t                        token,
    uint32_t                       step_idx,
    uint32_t                       h_select_idx,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    uint32_t                       n_extra,
    sc_gpu_topk_row_t             *out_row
);

/* Track 6 lossless Burst Speculative Editing prefill verifier (17..129 tokens).
 * When pick_fn == NULL: exact greedy (no penalty).
 * When pick_fn != NULL: invokes pick_fn per row (returns 1=accept draft, 0=reject with *out_tok).
 * Handles exact DeltaNet conv+SSM & PLE replay, KV truncate, and DF2/DS2/MTP sync internally.
 */
int sc_engine_burst_verify(
    sc_engine_t                   *eng,
    const int32_t                 *tokens,
    uint32_t                       n_tokens,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    int (*pick_fn)(void *pick_ctx, uint32_t idx, const sc_gpu_topk_row_t *row, int32_t draft_tok, int32_t *out_tok),
    void                          *pick_ctx,
    float                         *out_last_h,
    uint32_t                      *out_accepted,
    int32_t                       *out_next_tok
);

/* State snapshot & rollback (DeltaNet 60 MiB + Conv1D 3.2 MiB + PLE hist + KV/indexer pos) */
sc_engine_state_snap_t *sc_engine_state_snap_create(const sc_engine_t *eng);
int                     sc_engine_state_snap_capture(sc_engine_t *eng, sc_engine_state_snap_t *snap);
int                     sc_engine_state_snap_restore(sc_engine_t *eng, const sc_engine_state_snap_t *snap);
int                     sc_engine_state_truncate(sc_engine_t *eng, uint32_t new_pos);
bool                    sc_engine_has_checkpoint(const sc_engine_t *eng, uint32_t pos);
uint32_t                sc_engine_ckpt_pre_pos(const sc_engine_t *eng);
void                    sc_engine_state_snap_free(sc_engine_state_snap_t *snap);

/* Persistent full-state prefix cache (state_slab + QSA KV chunks + idx_raw/pool + token IDs) */
int sc_engine_prefix_save_file(sc_engine_t *eng, const char *path);
int sc_engine_prefix_load_file(sc_engine_t *eng, const char *path,
                               const int32_t *prompt_tokens, uint32_t n_prompt,
                               uint32_t *out_restored_pos);
int sc_engine_prefix_load_best(sc_engine_t *eng, const char *base_path,
                               const int32_t *prompt_tokens, uint32_t n_prompt,
                               uint32_t min_pos, uint32_t *out_restored_pos);

/* Telemetry & profiler */
void sc_engine_get_telemetry(const sc_engine_t *eng, sc_engine_telemetry_t *out);
void sc_engine_reset_telemetry(sc_engine_t *eng);
void sc_engine_print_telemetry(const sc_engine_t *eng, FILE *fp);

/* Persist (merge) observed expert routing frequencies (~42 KB) for sequential startup pre-warm */
int  sc_engine_save_hot_cache(const sc_engine_t *eng, const char *path);

/* Persist (merge) or read REAP calibration statistics (P4-6a) */
int  sc_engine_save_reap_calib(const sc_engine_t *eng, const char *path);
int  sc_engine_get_reap_calib(const sc_engine_t *eng, sc_reap_calib_file_t *out);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_ENGINE_H */
