#ifndef SCORIA_DSPINE2_VK_H
#define SCORIA_DSPINE2_VK_H

#include "scoria_dspine2.h"
#include "scoria_vk.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Scoria DSpine2-b8 Vulkan Forward Engine (zero draft KV, zero mmap)
 *
 * Reads target QSA KV pools (L23,27,31,35,39), target DeltaNet recurrent states
 * (L34,38, K_LAST=true), and target output.weight strictly read-only.
 * Only emb_core (8192 rows of target token_embd) is cached locally in Q8_0 (~17 MiB)
 * or populated via host callback for rare dynamic/tail token IDs.
 */

typedef struct {
    VkDeviceAddress bda;
    uint32_t        ggml_type;
    uint32_t        N;
    uint32_t        K;
} sc_ds2_mat_t;

typedef struct {
    VkDeviceAddress ctx_inject_proj; /* mat info in ctx_inject */
    sc_ds2_mat_t    ctx_inject;
    VkDeviceAddress in_norm;
    VkDeviceAddress post_norm;
    VkDeviceAddress attn_conv_base;
    VkDeviceAddress mlp_conv_base;
    sc_ds2_mat_t    attn_conv_proj;
    sc_ds2_mat_t    mlp_conv_proj;

    sc_ds2_mat_t    qsa_q, qsa_k, qsa_v, qsa_o;
    VkDeviceAddress qsa_q_norm, qsa_k_norm, qsa_q_scale, qsa_sink;
    sc_ds2_mat_t    qsa_oadapt_down, qsa_oadapt_up;

    int32_t         gdn_mode;       /* SC_DS2_GDN_* */
    int32_t         gdn_target_lid; /* 34, 38, or -1 */
    sc_ds2_mat_t    gdn_q, gdn_z, gdn_out, gdn_kv;
    VkDeviceAddress gdn_conv_q, gdn_conv_kv, gdn_norm;
    sc_ds2_mat_t    gdn_a, gdn_b;
    VkDeviceAddress gdn_a_log, gdn_dt_bias;
    VkDeviceAddress clsm_base_scale;
    sc_ds2_mat_t    clsm_h_down, clsm_gate_up;
    VkDeviceAddress clsm_s_down_w, clsm_s_down_b;

    sc_ds2_mat_t    mlp_gate, mlp_up, mlp_down;
} sc_ds2_vk_layer_t;

typedef struct {
    VkDeviceAddress read_norm;
    sc_ds2_mat_t    read_gate, read_down, read_up;
    sc_ds2_mat_t    router;
    float           beta;
    VkDeviceAddress emb_norm, state_norm;
    sc_ds2_mat_t    ctx_mod, steer_e, write_proj, steer_out;
} sc_ds2_vk_hop_t;

/* Callback to fetch arbitrary target token_embd rows as F32 [count, hidden_size] */
typedef bool (*sc_ds2_emb_fetch_fn)(void *user, const int32_t *ids, uint32_t count, float *out_f32);

/* Read-only view of target state passed into each draft block */
typedef struct {
    VkDeviceAddress qsa_k_tbl_bda[SC_DS2_N_LAYERS]; /* L23,27,31,35,39 */
    VkDeviceAddress qsa_v_tbl_bda[SC_DS2_N_LAYERS];
    uint32_t        qsa_n_heads_kv;
    uint32_t        qsa_kv_mode; /* 0 = F16, 1 = SoA Q8_0 */
    VkDeviceAddress qsa_sel_cells_bda[SC_DS2_N_LAYERS]; /* optional (0 = dense) */
    VkDeviceAddress qsa_sel_cnts_bda[SC_DS2_N_LAYERS];

    VkDeviceAddress gdn_ssm_bda[2]; /* [0]=L34, [1]=L38 ([32, 128, 128] F32 K_LAST) */
    uint32_t        anc_pos;        /* committed seq_len `a` */
    uint32_t        valid_prev;     /* 1 if h_prev/aux_prev valid */
    const float    *h_prev;         /* [2048] F32 */
    const float    *aux_prev;       /* [5, 2048] F32 */
    const float    *gdn_bnd34;      /* [3, 2048] F32 (oldest..newest) */
    const float    *gdn_bnd38;      /* [3, 2048] F32 */
    const uint32_t *gdn_bnd_valid;  /* [3] 0/1 */

    /* Borrowed target output.weight (lm_head) on GPU */
    VkDeviceAddress lm_w_bda;
    uint32_t        lm_w_type; /* SC_TYPE_Q4_K, SC_TYPE_Q5_K, or SC_TYPE_Q8_0 */
    uint32_t        lm_w_flags; /* bit0 = Q4_K_SOA, bit1 = Q8_0_SOA */
    uint32_t        lm_vocab;

    /* Optional VocabTrim table for Pass-1 shortlist (NULL = full 248320 lm_w) */
    VkDeviceAddress vtrim_w_bda;
    uint32_t        vtrim_w_type;
    uint32_t        vtrim_w_flags;
    uint32_t        vtrim_n;
    const uint32_t *vtrim_ids; /* [vtrim_n] original vocab IDs */

    /* Embedding row fetcher (optional if emb_core already uploaded) */
    sc_ds2_emb_fetch_fn fetch_emb;
    void               *fetch_user;
} sc_ds2_target_view_t;

typedef struct {
    sc_vk_ctx_t      *vk;
    sc_ds2_header_t   hdr;

    sc_vk_slab_t      weight_slab;
    sc_vk_slab_t      emb_core_slab; /* [8192, 2048] Q8_0 (~17 MiB) */
    sc_vk_slab_t      scratch_slab;
    sc_vk_slab_t      io_slab;

    /* Core IDs cached on host for emb_core population & zero-IO embedding cache */
    int32_t          *core_ids_host;
    int32_t          *cluster_ids_host;
    uint8_t          *cluster_novel_host;
    uint8_t          *emb_core_q8_host;  /* [8192, H/32*34] Q8_0 host mirror (~17.8 MiB) */
    int32_t          *emb_core_ht_id;    /* [16384] open-addressed hash keys (-1 = empty) */
    uint16_t         *emb_core_ht_row;   /* [16384] row index into emb_core_q8_host */
    int32_t          *emb_lru_id;        /* [1024] direct-mapped Q8_0 LRU keys (-1 = empty) */
    uint8_t          *emb_lru_q8;        /* [1024, H/32*34] (~2.1 MiB) */
    uint16_t          emb_lru_dirty[64]; /* dirty slot indices queued for GPU upload */
    uint32_t          emb_lru_n_dirty;
    bool              emb_gpu_inited;
    const uint32_t   *vtrim_ids_uploaded;
    uint32_t          vtrim_n_uploaded;
    bool              emb_core_ready;

    /* Weight handles */
    VkDeviceAddress   aux_norms[SC_DS2_N_LAYERS];
    sc_ds2_mat_t      aux_down, aux_up;
    VkDeviceAddress   mtp_enorm, mtp_hnorm;
    sc_ds2_mat_t      mtp_eh;
    VkDeviceAddress   si_enorm, si_hnorm, si_slot_embed;
    sc_ds2_mat_t      si_down, si_up;
    sc_ds2_mat_t      ctx_proj;
    VkDeviceAddress   ctx_norm, layer_fusion_probs, final_norm;

    sc_ds2_vk_layer_t layers[SC_DS2_N_LAYERS];

    VkDeviceAddress   core_ids_bda, cluster_ids_bda, cluster_novel_bda;
    sc_ds2_mat_t      pfx_q, pfx_k, pfx_v, adj_v, gate_q, gate_e;
    VkDeviceAddress   gate_biases, rec_gate_biases, write_scales, beta;
    float             write_scales_host[SC_DS2_N_LAYERS - 1];
    sc_ds2_vk_hop_t   hops[SC_DS2_N_LAYERS - 1];
    VkDeviceAddress   innov_norm, spine_norm;
    sc_ds2_mat_t      innov_down, innov_up;

    VkDeviceAddress   tail_hn, tail_en, tail_ln, tail_pfx_norm;
    sc_ds2_mat_t      tail_gate, tail_up, tail_down, tail_q, tail_k, tail_v, tail_o;

    /* Scratch BDAs */
    VkDeviceAddress   bda_rope_inv;    /* F32 [32] */
    VkDeviceAddress   bda_qsp_alibi;   /* F32 [8, 7, 7] */
    VkDeviceAddress   bda_tail_alibi;  /* F32 [16, 7, 7] */
    VkDeviceAddress   bda_aux_in;      /* F32 [5, H] */
    VkDeviceAddress   bda_h_prev;      /* F32 [H] */
    VkDeviceAddress   bda_ea;          /* F32 [H] */
    VkDeviceAddress   bda_taps6;       /* F32 [6, H] */
    VkDeviceAddress   bda_aux_cat;     /* F32 [10240] */
    VkDeviceAddress   bda_aux_lat;     /* F32 [512] */
    VkDeviceAddress   bda_h_fused;     /* F32 [H] */
    VkDeviceAddress   bda_mtp_cat;     /* F32 [4096] */
    VkDeviceAddress   bda_si_cat;      /* F32 [4096] */
    VkDeviceAddress   bda_mtp_delta;   /* F32 [H] */
    VkDeviceAddress   bda_si_lat;      /* F32 [3072] */
    VkDeviceAddress   bda_tail_delta;  /* F32 [6, H] */
    VkDeviceAddress   bda_base_ctx;    /* F32 [H] */
    VkDeviceAddress   bda_ctx5_n;      /* F32 [5, H] */
    VkDeviceAddress   bda_all_ctx_d;   /* F32 [5, H] */
    VkDeviceAddress   bda_anc_rms;     /* F32 [1] */
    VkDeviceAddress   bda_h;           /* F32 [7, H] */
    VkDeviceAddress   bda_hn;          /* F32 [7, H] */
    VkDeviceAddress   bda_hn_conv;     /* F32 [7, H] */
    VkDeviceAddress   bda_hq;          /* F32 [7, H] */
    VkDeviceAddress   bda_hkv;         /* F32 [7, H] */
    VkDeviceAddress   bda_q8_a;        /* Q8_1 [7, 12288/32] */
    VkDeviceAddress   bda_q8_b;        /* Q8_1 [7, 6144/32] */
    VkDeviceAddress   bda_conv_k;      /* F32 [7, 512] */
    VkDeviceAddress   bda_res;         /* F32 [7, H] */
    VkDeviceAddress   bda_q_raw;       /* F32 [7, 8192] */
    VkDeviceAddress   bda_k_raw;       /* F32 [7, 512] */
    VkDeviceAddress   bda_v_raw;       /* F32 [7, 512] */
    VkDeviceAddress   bda_q_grp;       /* F32 [7, 16, 256] */
    VkDeviceAddress   bda_k_blk;       /* F32 [7, 2, 256] */
    VkDeviceAddress   bda_v_blk;       /* F32 [7, 2, 256] */
    VkDeviceAddress   bda_ao;          /* F32 [7, 4096] */
    VkDeviceAddress   bda_qsa_stats;   /* F32 [7, 32] */
    VkDeviceAddress   bda_ao_h;        /* F32 [7, H] */
    VkDeviceAddress   bda_oa_lat;      /* F32 [7, 256] */
    VkDeviceAddress   bda_oa_up;       /* F32 [7, H] */
    VkDeviceAddress   bda_gdn_bnd;     /* F32 [2, 3, H] ([0]=L34, [1]=L38) */
    VkDeviceAddress   bda_gdn_bnd_v;   /* U32 [3] */
    VkDeviceAddress   bda_gdn_bnd_qkv; /* F32 [3, 6144] */
    VkDeviceAddress   bda_gdn_q;       /* F32 [7, 2048] */
    VkDeviceAddress   bda_gdn_kv;      /* F32 [7, 6144] */
    VkDeviceAddress   bda_gdn_z;       /* F32 [7, 4096] */
    VkDeviceAddress   bda_gdn_ab;      /* F32 [7, 64] */
    VkDeviceAddress   bda_gdn_og;      /* F32 [7, 4096] */
    VkDeviceAddress   bda_go;          /* F32 [7, H] */
    VkDeviceAddress   bda_g_lat;       /* F32 [7, 128] */
    VkDeviceAddress   bda_g_dyn;       /* F32 [7, H] */
    VkDeviceAddress   bda_mlp_g;       /* F32 [7, 6144] */
    VkDeviceAddress   bda_mlp_u;       /* F32 [7, 6144] */
    VkDeviceAddress   bda_mlp_act;     /* F32 [7, 6144] */
    VkDeviceAddress   bda_sub_out;     /* F32 [7, H] */

    /* QSP-Bridge scratch */
    VkDeviceAddress   bda_hq_n;        /* F32 [6, H] */
    VkDeviceAddress   bda_qsp_rg;      /* F32 [6, 384] */
    VkDeviceAddress   bda_qsp_rd;      /* F32 [6, 384] */
    VkDeviceAddress   bda_qsp_ru;      /* F32 [6, H] */
    VkDeviceAddress   bda_h_q;         /* F32 [6, H] */
    VkDeviceAddress   bda_logits_core; /* F32 [6, 8192] */
    VkDeviceAddress   bda_c_logits;    /* F32 [6, 1024] */
    VkDeviceAddress   bda_dyn_ids;     /* I32 [6, 512] */
    VkDeviceAddress   bda_dyn_nov;     /* U32 [6, 512] */
    VkDeviceAddress   bda_logits_dyn;  /* F32 [6, 512] */
    VkDeviceAddress   bda_p_core;      /* F32 [6, 8192] */
    VkDeviceAddress   bda_p_dyn;       /* F32 [6, 512] */
    VkDeviceAddress   bda_e_in7;       /* F32 [7, H] */
    VkDeviceAddress   bda_en7;         /* F32 [7, H] */
    VkDeviceAddress   bda_hn7;         /* F32 [7, H] */
    VkDeviceAddress   bda_hn_all;      /* F32 [7, 1536] */
    VkDeviceAddress   bda_en_all;      /* F32 [7, 2560] */
    VkDeviceAddress   bda_u_spine;     /* F32 [7, 512] */
    VkDeviceAddress   bda_u_mod;       /* F32 [7, 512] */
    VkDeviceAddress   bda_steer_in;    /* F32 [7, 1024] */
    VkDeviceAddress   bda_wproj_out;   /* F32 [7, H] */
    VkDeviceAddress   bda_q_steer;     /* F32 [7, H] */

    /* Pass-1 & Tail scratch */
    VkDeviceAddress   bda_p1_logits;   /* F32 [7, 248320] */
    VkDeviceAddress   bda_s1_vals;     /* F32 [7, 4096] */
    VkDeviceAddress   bda_s1_ids;      /* I32 [7, 4096] */
    VkDeviceAddress   bda_cand_ids;    /* I32 [7, k_cand_max] */
    VkDeviceAddress   bda_cand_sc;     /* F32 [k_cand_max] */
    VkDeviceAddress   bda_tail_norm_pk;/* F32 [3*D + 512]: en_w | ln_w | in_w | sp_w */
    VkDeviceAddress   bda_tail_lm_row; /* F32 [H] */
    VkDeviceAddress   bda_tail_cat;    /* F32 [6144] */
    VkDeviceAddress   bda_tail_innov;  /* F32 [2560] */
    VkDeviceAddress   bda_tail_in_lat; /* F32 [384] */
    VkDeviceAddress   bda_tail_in_d;   /* F32 [H] */
    VkDeviceAddress   bda_tail_m;      /* F32 [H] */
    VkDeviceAddress   bda_tail_mn;     /* F32 [H] */
    VkDeviceAddress   bda_tail_g;      /* F32 [2048] */
    VkDeviceAddress   bda_tail_u;      /* F32 [2048] */
    VkDeviceAddress   bda_tail_sw;     /* F32 [2048] */
    VkDeviceAddress   bda_tail_swd;    /* F32 [H] */
    VkDeviceAddress   bda_tail_qkv;    /* F32 [6144] */
    VkDeviceAddress   bda_tail_k;      /* F32 [16, 7, 128] */
    VkDeviceAddress   bda_tail_v;      /* F32 [16, 7, 128] */
    VkDeviceAddress   bda_tail_ao;     /* F32 [H] */
    VkDeviceAddress   bda_tail_pfxd;   /* F32 [H] */
    VkDeviceAddress   bda_cur_emb;     /* F32 [H] */
    VkDeviceAddress   bda_cur_tok;     /* I32 [1] */
    VkDeviceAddress   bda_out_toks;    /* I32 [18]: 0..6 toks, 7..13 p1, 14 cum_p, 15 skip, 16 miss_tok, 17 produced */
    VkDeviceAddress   bda_p1_vtrim_ids;/* U32 [248320] optional remap table */
    VkDeviceAddress   bda_emb_core_ht_id;  /* I32 [16384] */
    VkDeviceAddress   bda_emb_core_ht_row; /* U32 [16384] */
    VkDeviceAddress   bda_emb_lru_id;      /* I32 [1024] */
    VkDeviceAddress   bda_emb_lru_q8;      /* Q8_0 [1024, H] */
    VkDeviceAddress   bda_qsp_miss;        /* U32 [32] */
    VkDeviceAddress   bda_tail_top32;      /* I32[32] + F32[32] */
    VkDeviceAddress   bda_p1_core_dyn;     /* F32 [7, 8704] packed core+dyn for native P1 */
    uint64_t          off_p_dyn;
    uint64_t          off_dyn_ids;
    uint64_t          off_out_toks;
    uint64_t          off_emb_core_ht_id;
    uint64_t          off_emb_core_ht_row;
    uint64_t          off_emb_lru_id;
    uint64_t          off_emb_lru_q8;
    uint64_t          off_qsp_miss;
    uint64_t          off_tail_top32;
    uint64_t          off_e_in7;
    uint64_t          off_h;
    uint64_t          off_h_fused;
    uint64_t          off_cand_sc;

    /* Host IO pointers inside io_slab */
    uint8_t          *io_ptr;
    VkDeviceAddress   io_bda;
    uint64_t          io_bytes;

    /* Pipelines */
    sc_vk_pipeline_t  p_quant_q8_1;
    sc_vk_pipeline_t  p_gemm_q4_k;
    sc_vk_pipeline_t  p_gemm_q4_k_soa;
    sc_vk_pipeline_t  p_gemm_q4_k_lds;
    sc_vk_pipeline_t  p_gemm_q8_0;
    sc_vk_pipeline_t  p_mv_q5_k;
    sc_vk_pipeline_t  p_mv_f16;
    sc_vk_pipeline_t  p_mv_f32;
    sc_vk_pipeline_t  p_ds2_prep;
    sc_vk_pipeline_t  p_ds2_qsa[2]; /* 0=F16 KV, 1=Q8_0 SoA KV */
    sc_vk_pipeline_t  p_ds2_gdn;
    sc_vk_pipeline_t  p_ds2_qsp;
    sc_vk_pipeline_t  p_ds2_tail;
    sc_vk_pipeline_t  p_ds2_topk;
    sc_vk_pipeline_t  p_ds2_gather_dot[5]; /* 0=Q4_K, 1=Q4_K_SOA, 2=Q5_K, 3=Q8_0, 4=Q8_0_SOA */

    /* Stage config */
    uint32_t          k_cand;
    uint32_t          k_cand_max;
    uint32_t          lm_vtrim_cap;
    bool              initialized;
    uint64_t          device_bytes_total;
} sc_ds2_vk_t;

/* Optional stage dump buffer offsets for exact parity testing */
typedef struct {
    float *h_fused;
    float *h_init;      /* [7, H] */
    float *h_after_l0;  /* [7, H] */
    float *h_after_l4;  /* [7, H] (h_raw = final norm) */
    float *cand_sc_s0;  /* [k_cand] */
} sc_ds2_debug_dump_t;

int sc_ds2_vk_init(
    sc_vk_ctx_t *vk,
    const char  *scds2_path,
    const char  *spv_dir,
    uint32_t     k_cand,
    sc_ds2_vk_t *out,
    char        *err_buf,
    size_t       err_cap
);

void sc_ds2_vk_free(sc_ds2_vk_t *ds);

/* Populate emb_core [8192, 2048] Q8_0 slab once from target token_embd fetcher */
int sc_ds2_vk_load_emb_core(
    sc_ds2_vk_t        *ds,
    sc_ds2_emb_fetch_fn fetch_emb,
    void               *user,
    char               *err_buf,
    size_t              err_cap
);

/* Optional stochastic sampling options (matching sc_df2_sample_opts_t for exact t > 0 rejection) */
typedef struct {
    float           temperature;
    int32_t         top_k;
    float           top_p;
    float           repeat_penalty;
    float           presence_penalty;
    const uint32_t *pen_bits;
    uint32_t        pen_vocab;
    uint64_t       *rng_state;
} sc_ds2_sample_opts_t;

/* Run full 5-layer backbone + QSP-Bridge + Pass-1 shortlist + Tail walk.
 * Returns 0 on success; out_toks[0..*out_k-1] populated with proposed token IDs.
 */
int sc_ds2_vk_draft_block_ex(
    sc_ds2_vk_t                *ds,
    const sc_ds2_target_view_t *tv,
    int32_t                     anc_tok,
    uint32_t                    max_k,
    float                       conf_thresh,
    const sc_ds2_sample_opts_t *sample_opts,
    int32_t                    *out_toks,
    float                      *out_confs,
    int32_t                    *out_q_ids,
    float                      *out_q_probs,
    uint32_t                   *out_q_n,
    uint32_t                   *out_k,
    sc_ds2_debug_dump_t        *dbg,
    char                       *err_buf,
    size_t                      err_cap
);

int sc_ds2_vk_draft_block(
    sc_ds2_vk_t                *ds,
    const sc_ds2_target_view_t *tv,
    int32_t                     anc_tok,
    uint32_t                    max_k,
    float                       conf_thresh,
    int32_t                    *out_toks,
    float                      *out_confs,
    uint32_t                   *out_k,
    sc_ds2_debug_dump_t        *dbg,
    char                       *err_buf,
    size_t                      err_cap
);

uint64_t sc_ds2_vk_device_bytes(const sc_ds2_vk_t *ds);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_DSPINE2_VK_H */
