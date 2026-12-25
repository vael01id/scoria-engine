#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include "scoria_cache.h"
#include "scoria_cpu_ref.h"
#include "scoria_dflash2_vk.h"
#include "scoria_dspine2_vk.h"
#include "scoria_engine.h"
#include "scoria_gguf.h"
#include "scoria_io.h"
#include "scoria_q4la.h"
#include "scoria_quant.h"
#include "scoria_reap.h"
#include "scoria_types.h"
#include "scoria_vk.h"

#ifdef SCORIA_HAS_REQUANT
#include "scoria_requant.h"
#endif

#include <float.h>
#include <immintrin.h>
#include <intrin.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Constants & Push Constant Structs (1:1 with shaders/*.glsl) ---- */

#define SC_MAX_BATCH_GPU        4U
#define SC_SPEC_MAX_VERIFY_M    17U
#define SC_BURST_LM_MAX         64U
#define SC_PF_SUB               512U
#define SC_PF_QSA_CTRL_SUB      ((SC_PF_SUB * 8U) + (((SC_PF_SUB + SC_MAX_BATCH_GPU - 1U) / SC_MAX_BATCH_GPU) * 192U))
#define SC_PF_GEMM_RPT          2U
#define SC_PF_MAX_CONC          64U
#define SC_PF_BAR_RES_CHUNK     128U
#define SC_MAX_RES_SLABS        6U
#define SC_MAX_KV_SLABS         4U
#define SC_IDX_RAW_RING         1024U
#define SC_IDX_RAW_RING_MASK    (SC_IDX_RAW_RING - 1U)
#define SC_KV_CHUNK_TOK         4096U
#define SC_KV_CHUNK_SHIFT       12U
#define SC_KV_MAX_CHUNKS        16U
#define SC_KV_INIT_CHUNKS       2U
#define SC_RES_SLAB_LIMIT       (1300ULL * 1024ULL * 1024ULL) /* <= 1.27 GiB (< 1.75 GiB) */
#define SC_STAGING_SLOT_BYTES   (4ULL * 1024ULL * 1024ULL)    /* 4 MiB per IoRing slot */
#define SC_STAGING_SLOTS        50U                           /* 200 MiB zero-copy ring (<= 128 IoRing reg bufs) */
#define SC_STAGING_EXP_SLOTS    48U                           /* DF-4: 48 slots for M=8 + L+1 lookahead prefetch */
#define SC_STAGING_PLE_SLOT     48U                           /* slot 48: PLE bounce */
#define SC_STAGING_MISC_SLOT    49U                           /* slot 49: embd / state snap */
#define SC_UPLOAD_CHUNK_BYTES   (64ULL * 1024ULL * 1024ULL)   /* 64 MiB streaming load chunk */
#define SC_MARKOV_SLOTS         8U
#define SC_PF_MAX_SLOTS         24U
#define SC_PF_PER_LAYER         12U
#define SC_MK_GATE_WINDOW       32U
#define SC_MK_GATE_PROBE        16U
#define SC_MK_GATE_PAUSE_CALLS  128U
#define SC_MK_GATE_PAUSE_MAX    512U
#define SC_OPEN_T1B_WAIT_MAX    32U
#define SC_COMP_CMDS            8U
#define SC_XFER_CMDS            2U
#define SC_TS_CAP               64U
#define SC_MOE_TS_MAX_PAIRS     24U
#define SC_MTP_MAX_CKPTS        8U
#define SC_DF2_PF_CHUNK         256U
#define SC_MAX_ACTIVE_EXPS      40U
#define SC_OVL_MAGIC            0x4C564F53U /* "SOVL" */

typedef struct {
    uint64_t y_bda;
    uint64_t r_bda;
    uint32_t D;
    uint32_t M;
    float    scale;
    uint32_t pad0;
} pc_writer_overlay_t;

typedef struct {
    uint64_t desc_bda;
    uint32_t hidden;
    uint32_t ff_dim;
    uint32_t flags;
    uint32_t pad0;
} pc_moe_exl3_t;

typedef struct {
    uint64_t desc_bda;
    uint32_t hidden;
    uint32_t ff_dim;
    uint32_t t0;
    uint32_t pad0;
} pc_moe_pf_exl3_t;

typedef struct {
    uint64_t exp_bda;
    uint64_t x_bda;
    uint64_t xh_g_bda;
    uint64_t xh_u_bda;
    uint64_t xh_d_bda;
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t out_bda;
    uint32_t M;
    uint32_t b2_gu;
    uint32_t b2_dn;
    uint32_t pad0;
    float    rw[4];
} sc_exl3_moe_desc_t;
_Static_assert(sizeof(sc_exl3_moe_desc_t) == 96, "sc_exl3_moe_desc_t must be 96B");

typedef struct {
    uint64_t        exp_bda;
    uint32_t        eid;
    uint32_t        off;
    uint32_t        cnt;
    uint32_t        out_slot_base;
    const uint16_t *tok_m;
    const float    *tok_w;
} sc_exl3_m64_job_t;

typedef struct {
    uint64_t exp_bda;
    uint64_t x_bda;
    uint64_t a_rec_g_bda;
    uint64_t a_rec_u_bda;
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t out_bda;
    uint64_t rw_bda;
    uint32_t M;
    uint32_t b2_gu;
    uint32_t b2_dn;
    uint32_t a_stride;
    uint32_t tok_off;
    uint32_t tok_pack[4];
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} sc_exl3_pf_desc_t;
_Static_assert(sizeof(sc_exl3_pf_desc_t) == 112, "sc_exl3_pf_desc_t must be 112B");

typedef struct {
    uint64_t exp_bda;
    uint64_t shexp_bda;
    uint64_t map_bda;
    uint64_t res_hc_bda;
    uint64_t inj_bda;
    uint32_t D;
    uint32_t hc;
    uint32_t M;
    uint32_t top_k;
    uint32_t mode;
    uint32_t pad0;
} pc_moe_reduce_t;

typedef struct {
    uint64_t k_src_bda;
    uint64_t v_src_bda;
    uint64_t k_dst_bda;
    uint64_t v_dst_bda;
    uint32_t hdim;
    uint32_t n_hkv;
    uint32_t pos;
    uint32_t M;
    uint32_t kv_f16;
    uint32_t pad;
} pc_kv_store_t;

typedef struct {
    uint64_t src_bda;
    uint64_t dst_bda;
    uint32_t K;
    uint32_t M;
} pc_quant_q8_1_t;

typedef struct {
    uint64_t w_bda;
    uint64_t x_bda;
    uint64_t y_bda;
    uint32_t N;
    uint32_t K;
    uint32_t M;
    uint32_t accum;
    float    scale;
    uint32_t pad;
} pc_matvec_t;

typedef struct {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t out_bda;
    uint32_t hidden;
    uint32_t ff_dim;
    uint32_t M;
    uint32_t accum;
    float    rw[4];
} pc_moe_swiglu_t;

typedef struct {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t c_bda;
    uint64_t out_bda;
    uint32_t D;
    uint32_t hc;
    uint32_t M;
    uint32_t mode;
    float    eps;
    uint32_t pad;
} pc_hc_t;

typedef struct {
    uint64_t qkv_in_bda;
    uint64_t qkv_out_bda;
    uint64_t state_bda;
    uint64_t w_conv_or_z;
    uint64_t ba_bda;
    uint64_t ssm_dt_bda;
    uint64_t ssm_a_bda;
    uint64_t ssm_norm_bda;
    uint32_t M;
    uint32_t mode;
    float    eps;
    uint32_t n_k_heads;
} pc_deltanet_t;

typedef struct {
    uint64_t qkv_in_bda;
    uint64_t qkv_out_bda;
    uint64_t state_bda;
    uint64_t w_conv_or_z;
    uint64_t ba_bda;
    uint64_t ssm_dt_bda;
    uint64_t ssm_a_bda;
    uint64_t ssm_norm_bda;
    uint32_t M;
    uint32_t mode;
    float    eps;
    uint32_t n_k_heads;
    uint64_t ckpt_bda;
    uint64_t ckpt_stride;
    uint32_t n_save;
    uint32_t out_q8;
    uint64_t conv_alt_bda;
    int32_t  conv_rel_off;
    uint32_t conv_parity;
    uint64_t replay_bda;
} pc_deltanet_ckpt_t;

typedef struct {
    uint64_t rp_bda;
    uint64_t ck_ssm_bda;
    uint64_t dst_ssm_bda;
    uint64_t ck_conv_bda;
    uint64_t dst_conv_bda;
    uint64_t w_conv_bda;
    uint64_t ssm_dt_bda;
    uint64_t ssm_a_bda;
    uint32_t M;
    float    eps;
    uint32_t n_k_heads;
    uint32_t pad;
} pc_dn_burst_rp_t;

typedef struct {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t c_bda;
    uint64_t d_bda;
    uint64_t e_bda;
    uint32_t n_pool;
    uint32_t top_k_pools;
    uint32_t max_sel;
    uint32_t M;
    uint32_t mode;
    float    eps;
    float    theta_base;
    uint32_t rope_dim;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
} pc_qsa_idx_t;

typedef struct {
    uint64_t q_bda;
    uint64_t gate_bda;
    uint64_t k_cache_bda;
    uint64_t v_cache_bda;
    uint64_t sel_cells_bda;
    uint64_t sel_counts_bda;
    uint64_t out_bda;
    uint32_t n_heads_q;
    uint32_t n_heads_kv;
    uint32_t max_sel;
    uint32_t dense_len;
    uint32_t q_head_stride;
    uint32_t gate_head_stride;
    float    scale;
} pc_qsa_attn_t;

typedef struct {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t c_bda;
    uint64_t d_bda;
    uint64_t e_bda;
    uint64_t f_bda;
    uint64_t g_bda;
    uint64_t h_bda;
    uint32_t M;
    uint32_t mode;
    float    eps;
    uint32_t D;
} pc_ple_t;

typedef struct {
    uint64_t x_bda;
    uint64_t w_router_bda;
    uint64_t w_shexp_gate_bda;
    uint64_t out_ids_bda;
    uint64_t out_weights_bda;
    uint64_t out_shexp_bda;
    uint32_t K;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t M;
    float    weight_scale;
    uint32_t pad;
    uint64_t fence_bda;
    uint64_t fence_cnt_bda;
    uint64_t fence_seq;
} pc_router_t;

typedef struct {
    uint64_t in_bda;
    uint64_t w_bda;
    uint64_t out_bda;
    uint64_t pos_bda;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t in_stride;
    uint32_t out_stride;
    uint32_t M;
    uint32_t flags;
    float    eps;
    float    theta_base;
    uint32_t rope_dim;
    int32_t  pos0;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
    uint32_t pad;
} pc_rmsnorm_rope_t;

typedef struct {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t inter_bda;
    uint64_t inter_q8_bda;
    uint64_t out_bda;
    uint32_t M;
    uint32_t pad;
    float    rw[4];
} sc_moe_desc_t;

typedef struct {
    uint64_t lo_bda;
    uint64_t w_up_bda;
    uint64_t xn_bda;
    uint64_t out_bda;
    uint64_t out_q8_bda;
    uint64_t inject_bda;
    uint32_t D;
    uint32_t hc;
    uint32_t M;
    uint32_t lo_stride;
} pc_hc_up_mix_t;

typedef struct {
    uint64_t w0_bda;
    uint64_t w1_bda;
    uint64_t w2_bda;
    uint64_t x_bda;
    uint64_t y0_bda;
    uint64_t y1_bda;
    uint64_t y2_bda;
    uint32_t N0;
    uint32_t N1;
    uint32_t N2;
    uint32_t K;
    uint32_t M;
    uint32_t pad;
} pc_mv_q4k_multi3_t;

typedef struct {
    uint64_t w0_bda;
    uint64_t w1_bda;
    uint64_t x_bda;
    uint64_t y0_bda;
    uint64_t y1_bda;
    uint32_t N0;
    uint32_t N1;
    uint32_t K;
    uint32_t M;
} pc_mv_f16_dual_t;

typedef struct {
    uint64_t src0_bda;
    uint64_t dst0_bda;
    uint64_t src1_bda;
    uint64_t dst1_bda;
    uint32_t n_blks0;
    uint32_t n_blks1;
} pc_iq4xs_repack_t;

typedef struct {
    uint64_t res_hc_bda;
    uint64_t blk_out_bda;
    uint64_t inj_bda;
    uint64_t w_norm_bda;
    uint64_t xn_bda;
    uint64_t xn_q8_bda;
    uint32_t D;
    uint32_t hc;
    uint32_t M;
    float    eps;
} pc_hc_combine_norm_t;

typedef struct {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t c_bda;
    uint64_t d_bda;
    uint64_t e_bda;
    uint64_t f_bda;
    uint32_t vocab;
    uint32_t r0_len;
    uint32_t r1_start;
    uint32_t r1_len;
    uint32_t mode;
    float    eps;
} pc_argmax_t;

typedef struct {
    uint64_t w_bda;
    uint64_t x_bda;
    uint64_t pval_bda;
    uint64_t pidx_bda;
    uint64_t dval_bda;
    uint32_t N;
    uint32_t K;
    uint32_t M;
    uint32_t r0_len;
    uint32_t r1_start;
    uint32_t r1_len;
    int32_t  d0;
    int32_t  d1;
    int32_t  d2;
    int32_t  d3;
    uint64_t lora_desc_bda;
} pc_lm_argmax_t;

typedef struct {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t x_bda;
    uint64_t z_bda;
    uint64_t y_bda;
    uint32_t N;
    uint32_t K;
    uint32_t R;
    uint32_t M;
    uint32_t mode;
    float    scale;
} pc_lm_lora_t;

typedef struct {
    uint64_t b_bda;
    uint64_t z_bda;
    uint32_t r;
    uint32_t pad;
} sc_lm_lora_desc_t;

#define SC_LM_LORA_MAGIC 0x4D4C4353U
#define SC_LM_LORA_MAX_M 64U
#define SC_ATTN_LORA_MAGIC 0x524C4353U

typedef struct {
    VkDeviceAddress a_bda;
    VkDeviceAddress b_bda;
    uint32_t        N;
    uint32_t        K;
    uint32_t        R;
    uint32_t        pad;
} sc_attn_lora_proj_t;

typedef struct {
    sc_attn_lora_proj_t p[4]; /* 0=q, 1=k, 2=v, 3=o */
} sc_attn_lora_layer_t;

typedef struct {
    uint64_t hc_bda;
    uint64_t z_prev_bda;
    uint64_t feat_bda;
    uint64_t u_i8_bda;
    uint64_t u_scale_bda;
    uint64_t u_out_bda;
    uint64_t v_f16_bda;
    uint64_t bias_bda;
    uint64_t z_anchor_bda;
    uint64_t out_bda;
    uint64_t fence_bda;
    uint64_t fence_cnt_bda;
    uint64_t fence_seq;
    float    x_scale;
    uint32_t M;
    uint32_t mode;
    uint32_t pad;
} pc_q4la_t;

typedef struct {
    uint64_t src_bda[3];
    uint64_t dst_bda[3];
    uint32_t n_blk[3];
    uint32_t pad;
} pc_requant_q4k_t;

typedef struct {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t inter_bda;
    uint64_t inter_q8_bda;
    uint64_t out_bda;
    uint32_t M;
    uint32_t tok_pack[4];
    float    rw[16];
    uint32_t pad;
} sc_pf_gemm_desc_t;

typedef struct {
    uint64_t desc_bda;
    uint64_t cb_bda;
    uint32_t hidden;
    uint32_t ff_dim;
} pc_moe_gemm_pf_t;

typedef struct {
    uint64_t router_ids_bda;
    uint64_t router_w_bda;
    uint64_t shexp_gate_bda;
    uint64_t bda_table_bda;
    uint64_t ace_proxy_bda;
    uint64_t desc_norm_bda;
    uint64_t desc_q2k_bda;
    uint64_t desc_shexp_bda;
    uint64_t ind_cmd_bda;
    uint64_t x_q8_bda;
    uint64_t moe_inter_bda;
    uint64_t moe_inter_q8_bda;
    uint64_t moe_exp_bda;
    uint64_t shexp_down_bda;
    uint64_t shexp_inter_q8_bda;
    uint64_t shexp_out_bda;
    uint32_t hidden;
    uint32_t ff_dim;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t gate_len;
    uint32_t up_len;
    uint32_t q2k_gate_len;
    uint32_t q2k_up_len;
    uint32_t gx0_norm;
    uint32_t gx1_norm;
    uint32_t gx0_q2k;
    uint32_t gx1_q2k;
    uint32_t gx_q8;
    uint32_t ace_min_k;
    float    ace_thresh;
    uint32_t pad0;
} sc_moe_sched_cfg_t;

typedef struct {
    uint64_t cfg_bda;
    uint64_t fence_bda;
    uint64_t fence_seq;
    uint32_t M;
    uint32_t pad;
} pc_moe_sched_t;

typedef struct {
    uint64_t w_bda;
    uint64_t x_bda;
    uint64_t pval_bda;
    uint64_t pidx_bda;
    uint64_t pmzd_bda;
    uint64_t pen_bits_bda;
    uint64_t dval_bda;
    uint32_t N;
    uint32_t K;
    uint32_t M;
    uint32_t r0_len;
    uint32_t r1_start;
    uint32_t r1_len;
    float    inv_temp;
    float    repeat_penalty;
    float    presence_penalty;
    int32_t  pe0;
    int32_t  pe1;
    int32_t  pe2;
    int32_t  d0;
    int32_t  d1;
    int32_t  d2;
    int32_t  d3;
    uint64_t lora_desc_bda;
} pc_lm_topk_t;

typedef struct {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t c_bda;
    uint64_t d_bda;
    uint64_t e_bda;
    uint64_t f_bda;
    uint64_t g_bda;
    uint64_t h_bda;
    uint32_t vocab;
    uint32_t r0_len;
    uint32_t r1_start;
    uint32_t r1_len;
    uint32_t top_k;
    uint32_t mode;
    float    inv_temp;
    float    repeat_penalty;
    float    presence_penalty;
    uint32_t pad;
} pc_topk_reduce_t;

typedef struct {
    const sc_spec_sample_params_t *sp;
    const uint32_t                *pen_bits;
    const int32_t                 *pen_extra;
    sc_gpu_topk_row_t             *out_rows;
} sc_topk_req_t;

_Static_assert(sizeof(sc_moe_sched_cfg_t)    == 192, "sc_moe_sched_cfg_t");
_Static_assert(sizeof(pc_moe_sched_t)        == 32,  "pc_moe_sched_t");
_Static_assert(sizeof(sc_pf_gemm_desc_t)     == 144, "sc_pf_gemm_desc_t");
_Static_assert(sizeof(pc_moe_gemm_pf_t)      == 24,  "pc_moe_gemm_pf_t");
_Static_assert(sizeof(pc_requant_q4k_t)      == 64,  "pc_requant_q4k_t");
_Static_assert(sizeof(pc_argmax_t)           == 72,  "pc_argmax_t");
_Static_assert(sizeof(pc_lm_argmax_t)        == 88,  "pc_lm_argmax_t");
_Static_assert(sizeof(pc_lm_topk_t)          == 128, "pc_lm_topk_t");
_Static_assert(sizeof(pc_lm_lora_t)          == 64,  "pc_lm_lora_t");
_Static_assert(sizeof(sc_lm_lora_desc_t)     == 24,  "sc_lm_lora_desc_t");
_Static_assert(sizeof(pc_q4la_t)             == 120, "pc_q4la_t");
_Static_assert(sizeof(pc_topk_reduce_t)      == 104, "pc_topk_reduce_t");
_Static_assert(sizeof(sc_gpu_topk_row_t)     == 272, "sc_gpu_topk_row_t");
_Static_assert(sizeof(pc_hc_up_mix_t)       == 64, "pc_hc_up_mix_t");
_Static_assert(sizeof(pc_mv_q4k_multi3_t)   == 80, "pc_mv_q4k_multi3_t");
_Static_assert(sizeof(pc_mv_f16_dual_t)     == 56, "pc_mv_f16_dual_t");
_Static_assert(sizeof(pc_iq4xs_repack_t)    == 40, "pc_iq4xs_repack_t");
_Static_assert(sizeof(pc_hc_combine_norm_t) == 64, "pc_hc_combine_norm_t");
_Static_assert(sizeof(sc_moe_desc_t)        == 80, "sc_moe_desc_t");
_Static_assert(sizeof(pc_quant_q8_1_t)   == 24,  "pc_quant_q8_1_t");
_Static_assert(sizeof(pc_matvec_t)      == 48, "pc_matvec_t");
_Static_assert(sizeof(pc_moe_swiglu_t)  == 72, "pc_moe_swiglu_t");
_Static_assert(sizeof(pc_hc_t)          == 56, "pc_hc_t");
_Static_assert(sizeof(pc_deltanet_t)      == 80,  "pc_deltanet_t");
_Static_assert(sizeof(pc_deltanet_ckpt_t) == 128, "pc_deltanet_ckpt_t");
_Static_assert(sizeof(pc_qsa_idx_t)     == 88, "pc_qsa_idx_t");
_Static_assert(sizeof(pc_qsa_attn_t)    == 88, "pc_qsa_attn_t");
_Static_assert(sizeof(pc_ple_t)         == 80, "pc_ple_t");
_Static_assert(sizeof(pc_router_t)      == 96, "pc_router_t");
_Static_assert(sizeof(pc_rmsnorm_rope_t)== 88, "pc_rmsnorm_rope_t");
_Static_assert(sizeof(pc_moe_reduce_t)  == 64, "pc_moe_reduce_t");
_Static_assert(sizeof(pc_kv_store_t)    == 56, "pc_kv_store_t");

/* ---- GPU Tensor & Layer Descriptors ---- */

typedef struct {
    VkDeviceAddress bda;
    uint32_t        type; /* sc_ggml_type_t */
    uint32_t        ne0;  /* K */
    uint32_t        ne1;  /* N */
    uint64_t        row_bytes;
    bool            is_q8_soa;
    bool            is_q4k_soa;
} sc_gpu_mat_t;

typedef struct {
    VkDeviceAddress hc_attn_norm;
    sc_gpu_mat_t    hc_attn_down_inj;
    sc_gpu_mat_t    hc_attn_up;
    VkDeviceAddress hc_ffn_norm;
    sc_gpu_mat_t    hc_ffn_down_inj;
    sc_gpu_mat_t    hc_ffn_up;

    /* DeltaNet */
    sc_gpu_mat_t    attn_qkv_gate;
    sc_gpu_mat_t    ssm_beta_alpha;
    VkDeviceAddress ssm_conv1d;
    VkDeviceAddress ssm_dt;
    VkDeviceAddress ssm_a;
    VkDeviceAddress ssm_norm;
    sc_gpu_mat_t    ssm_out;

    /* QSA */
    sc_gpu_mat_t    attn_q;
    sc_gpu_mat_t    attn_k;
    sc_gpu_mat_t    attn_v;
    sc_gpu_mat_t    attn_output;
    VkDeviceAddress attn_q_norm;
    VkDeviceAddress attn_k_norm;
    sc_gpu_mat_t    idx_q_proj;
    sc_gpu_mat_t    idx_k_proj;
    VkDeviceAddress idx_q_norm;
    VkDeviceAddress idx_k_norm;

    /* PLE (blk.1) */
    bool            has_ple;
    sc_gpu_mat_t    ple_key;
    sc_gpu_mat_t    ple_value;
    VkDeviceAddress ple_norm_key;
    VkDeviceAddress ple_norm_query;
    VkDeviceAddress ple_norm_conv;
    VkDeviceAddress ple_conv1d;

    /* MoE Router & Shared Expert */
    sc_gpu_mat_t    ffn_gate_inp;
    VkDeviceAddress ffn_gate_inp_shexp;
    sc_gpu_mat_t    ffn_gate_shexp;
    sc_gpu_mat_t    ffn_up_shexp;
    sc_gpu_mat_t    ffn_down_shexp;
} sc_gpu_layer_t;

typedef struct {
    VkBuffer        buf;
    uint64_t        k_off, v_off, idx_raw_off, idx_pool_off;
    VkDeviceAddress k_bda, v_bda, idx_raw_bda, idx_pool_bda;
    VkDeviceAddress k_tbl_bda, v_tbl_bda;
    uint64_t       *k_tbl_ptr, *v_tbl_ptr;
    uint32_t        kv_head_bytes;
} sc_gpu_qsa_t;

typedef struct {
    uint64_t        ssm_off, conv_off;
    VkDeviceAddress ssm_bda, conv_bda;
    uint64_t        conv_alt_off;
    VkDeviceAddress conv_alt_bda;
} sc_gpu_recr_t;

typedef struct {
    uint16_t exp[SC_MARKOV_SLOTS];
    uint16_t cnt[SC_MARKOV_SLOTS];
    uint32_t obs;
} sc_markov_entry_t;

typedef struct {
    bool           active;
    uint32_t       layer;
    uint32_t       cache_layer;
    uint32_t       eid;
    uint32_t       st_slot;
    uint64_t       io_tag;
    bool           completed;
    bool           is_q2k;
    bool           is_lookahead;
    bool           is_q4la;
    bool           is_l2;
    bool           skip_gate_pen;
    bool           from_soa;
    sc_slice_loc_t loc[SC_EXP_N_PROJS];
    uint32_t       data_off[SC_EXP_N_PROJS];
} sc_markov_pf_t;

struct sc_engine_state_snap {
    uint32_t pos;
    uint32_t mtp_pos;
    uint32_t kv_f16;
    int32_t  ple_prev_tok[2];
    size_t   state_bytes;
    void    *state_host;   /* VirtualAlloc exact copy of eng->state_slab */
    int32_t *snap_tokens;  /* token IDs [0..pos-1] matching live KV cache */
    uint32_t snap_cap;
};

#define SC_PROMO_WORKERS        3U
#define SC_ASYNC_T2_QCAP        64U
#define SC_DEFER_T1A_T2_MAX     32U
#define SC_T1A1B_COOLDOWN       16U
#define SC_T1A1B_MAX_PER_STEP   2U
#define SC_T2B_MAX_PER_STEP     2U

typedef struct {
    void          *dst;
    const uint8_t *src;
    size_t         nbytes;
    uint32_t       n_segs;
    uint32_t       data_off[3];
    uint32_t       seg_len[3];
    uint32_t       st_slot;
    uint32_t       track_idx;
    bool           is_t1bt2;
    bool           iq4_repack;
} sc_async_t2_job_t;

typedef struct {
    uint32_t st_slot;
    void    *dst;
    uint32_t nbytes;
} sc_deferred_t1a_t2_t;

typedef struct sc_promo_pool sc_promo_pool_t;
typedef struct {
    sc_promo_pool_t *pool;
    uint32_t         wid;
} sc_promo_worker_arg_t;

struct sc_promo_pool {
    SRWLOCK               lock;
    CONDITION_VARIABLE    cv_work;
    CONDITION_VARIABLE    cv_done;
    HANDLE                threads[SC_PROMO_WORKERS];
    sc_promo_worker_arg_t args[SC_PROMO_WORKERS];
    bool                  initialized;
    bool                  stop;

    uint8_t              *sync_dst;
    const uint8_t        *sync_src;
    size_t                sync_n;
    uint64_t              sync_gen;
    uint32_t              sync_remain;

    sc_async_t2_job_t     q[SC_ASYNC_T2_QCAP];
    uint32_t              q_head;
    uint32_t              q_tail;
    volatile LONG         async_inflight;
    volatile LONG         t1b_inflight;
    uint8_t               slot_busy[SC_STAGING_SLOTS];
    void                 *active_dsts[SC_STAGING_SLOTS][2];
    bool                  t1b_busy[SC_ASYNC_T2_QCAP];
    const void           *t1b_src[SC_ASYNC_T2_QCAP];
    void                 *t1b_dst[SC_ASYNC_T2_QCAP];
};

#define SC_PLE_BG_BANKS      2U
#define SC_PLE_BG_ROW_BYTES  80U
#define SC_PLE_BG_BATCH_MAX  256U
#define SC_PLE_BG_BANK_BYTES ((uint64_t)SC_PREFILL_MAX_P * (uint64_t)SC_PLE_N_HEADS * (uint64_t)SC_PLE_BG_ROW_BYTES)

typedef struct {
    uint32_t row_id;
    uint32_t orig_idx;
} sc_ple_bg_sort_t;

typedef struct {
    bool                   initialized;
    bool                   stop;
    bool                   has_job;
    uint32_t               job_bank;
    uint32_t               job_n_tok;
    uint32_t               job_n_heads;
    uint32_t               job_pos0;
    int32_t                job_prev0;
    int32_t                job_prev1;
    uint32_t               job_rows[SC_PREFILL_MAX_P * SC_PLE_N_HEADS];
    bool                   bank_valid[SC_PLE_BG_BANKS];
    bool                   bank_ready[SC_PLE_BG_BANKS];
    bool                   bank_inflight[SC_PLE_BG_BANKS];
    int                    bank_rc[SC_PLE_BG_BANKS];
    uint32_t               bank_pos0[SC_PLE_BG_BANKS];
    uint32_t               bank_n_tok[SC_PLE_BG_BANKS];
    int32_t                bank_prev0[SC_PLE_BG_BANKS];
    int32_t                bank_prev1[SC_PLE_BG_BANKS];
    uint8_t               *bounce_4k;
    sc_ple_bg_sort_t      *sort_buf;
    sc_io_t               *io;
    const sc_gguf_index_t *gguf;
    sc_vk_slab_t           pack_slab;
    SRWLOCK                lock;
    CONDITION_VARIABLE     cv_work;
    CONDITION_VARIABLE     cv_done;
    HANDLE                 thread;
} sc_ple_bg_t;

struct sc_engine {
    sc_engine_config_t cfg;
    sc_gguf_index_t   *gguf;
    sc_hparams_t       hp;
    uint32_t           n_trunk;
    uint32_t           max_ctx;
    bool               has_mtp;

    /* Core subsystems */
    sc_vk_ctx_t        vk;
    sc_io_t           *io;
    sc_cache_t        *cache;
    sc_embd_cache_t   *embd_cache;

    /* LL9 optional dual-NVMe contiguous 1-SQE expert striping (shards 2=even C:, 3=odd D:) */
    bool               has_expert_stripe;
    bool               stripe_is_soa; /* P9-5: true when .scpack v5 pre-repacked IQ4_XS 16B-SoA */
    uint32_t           stripe_shard_base;
    uint64_t           stripe_off[2][SC_N_LAYERS][SC_N_EXPERTS];

    /* P4-5b / P6-4 / P7-5 opt-in HOBBIT Q2_K / KBVQ-MoE / Q3_S shadow miss offload */
    bool               has_hobbit;
    bool               has_kbvq;
    bool               has_q3s;
    bool               pool_b_q3s;
    uint32_t           hobbit_shard_base;
    uint64_t           hobbit_off[2][SC_N_LAYERS][SC_N_EXPERTS];
    uint8_t            in_cache_q2k[SC_N_LAYERS][SC_N_EXPERTS];
    uint8_t            in_cache_soa[SC_N_LAYERS][SC_N_EXPERTS];
    uint8_t            conv_parity[SC_N_LAYERS];
    sc_vk_slab_t       conv_alt_slab;
    uint32_t           kbvq_cb[SC_KBVQ_CB_ENTRIES];
    VkDeviceAddress    kbvq_cb_bda;
    uint64_t           hobbit_q2k_loads;
    uint64_t           hobbit_saved_bytes;

    /* CE-5: Pure-Vulkan EXL3-KFC trellis backend */
    bool               has_exl3;
    uint8_t            exl3_bits2[SC_N_LAYERS][SC_N_EXPERTS];
    uint8_t            exl3_pool_map[SC_N_LAYERS][SC_N_EXPERTS];
    sc_vk_slab_t       exl3_act_slab;
    uint64_t           off_exl3_pf_cur;
    VkDeviceAddress    bda_exl3_pf_cur;
    VkDeviceAddress    bda_exl3_work;
    uint64_t           exl3_work_size;
    sc_vk_slab_t       exl3_desc_slab;
    uint64_t           exl3_desc_cur;
    uint32_t           exl3_pf_cur_layer;
    bool               exl3_pf_exact_only;
    uint16_t           exl3_m4_eid[4096];
    uint16_t           exl3_m16_eid[4096];
    sc_exl3_m64_job_t  exl3_m64_jobs[2048];
    uint32_t           exl3_m64_cnt;

    /* CE-8: Optional rank-1 writer projection overlay (.scovl) */
    bool               has_writer_overlay;
    sc_vk_slab_t       writer_ovl_slab;
    VkDeviceAddress    writer_ovl_bda;
    float             *writer_ovl_host;
    float              writer_ovl_scale;
    uint32_t           writer_ovl_dim;

    /* Pipelines */
    sc_vk_pipeline_t   p_quant_q8_1;
    sc_vk_pipeline_t   p_mv_f32, p_mv_f16, p_mv_iq4_xs;
    sc_vk_pipeline_t   p_mv_q8_0[3], p_mv_q4_k[3], p_mv_q5_k[3]; /* MAX_M = 1, 2, 4 (Wave32) */
    sc_vk_pipeline_t   p_mv_q8_0_w64[3], p_mv_q4_k_w64[3], p_mv_q5_k_w64[3]; /* Wave64 (K >= 2048) */
    sc_vk_pipeline_t   p_mv_q4_k_soa[3], p_mv_q4_k_soa_w64[3];               /* Q4_K 64B-aligned SOA */
    sc_vk_pipeline_t   p_mv_q4_k_multi3[3], p_mv_q4_k_multi3_w64[3];
    sc_vk_pipeline_t   p_mv_f16_dual;
    sc_vk_pipeline_t   p_iq4xs_repack;
    sc_vk_pipeline_t   p_gemm_q4_k, p_gemm_q8_0;                 /* M = 5..16 prefill GEMM (Wave32) */
    sc_vk_pipeline_t   p_gemm_q4_k_w64, p_gemm_q8_0_w64;         /* M = 5..16 prefill GEMM (Wave64) */
    sc_vk_pipeline_t   p_gemm_q4_k_soa, p_gemm_q4_k_soa_w64;     /* M = 5..16 Q4_K SOA GEMM */
    sc_vk_pipeline_t   p_gemm_q4_k_m64, p_gemm_q8_0_m64;         /* M = 17..64 4-Wave shared-weight (Wave32) */
    sc_vk_pipeline_t   p_gemm_q4_k_m64_w64, p_gemm_q8_0_m64_w64; /* M = 17..64 4-Wave shared-weight (Wave64) */
    sc_vk_pipeline_t   p_gemm_q4_k_soa_m64, p_gemm_q4_k_soa_m64_w64; /* M = 17..64 Q4_K SOA */
    sc_vk_pipeline_t   p_gemm_q4_k_lds, p_gemm_q4_k_lds_w64;         /* M = 5..64 LDS-streaming Q4_K AoS */
    sc_vk_pipeline_t   p_gemm_q4_k_soa_lds, p_gemm_q4_k_soa_lds_w64; /* M = 5..64 LDS-streaming Q4_K SOA */
    sc_vk_pipeline_t   p_gemm_q8_0_lds_w64;                          /* M = 5..64 LDS-streaming Q8_0 (W64) */
    sc_vk_pipeline_t   p_gemm_dp4a[4];                               /* OP=0 Q8_0_SOA, 1 Q4_K_SOA, 2 Q8_0_INT, 3 Q4_K_INT */
    sc_vk_pipeline_t   p_gemm_f32_m64, p_gemm_f32_m8;                /* M = 5..64 / 1..8 F32 */
    sc_vk_pipeline_t   p_rmsnorm_rope;
    sc_vk_pipeline_t   p_hc;
    sc_vk_pipeline_t   p_hc_up_mix[3];                           /* MAX_M = 1, 2, 4 */
    sc_vk_pipeline_t   p_hc_up_mix_q4k[3];                       /* MAX_M = 1, 2, 4, W_Q4K=1 */
    sc_vk_pipeline_t   p_hc_up_mix_pf;                           /* M = 5..64 fused HC up + mix */
    sc_vk_pipeline_t   p_hc_combine_norm;
    sc_vk_pipeline_t   p_ple;
    sc_vk_pipeline_t   p_deltanet;
    sc_vk_pipeline_t   p_deltanet_ckpt;
    sc_vk_pipeline_t   p_deltanet_ckpt_m8;
    sc_vk_pipeline_t   p_deltanet_prefill;
    sc_vk_pipeline_t   p_dn_burst_rp;
    sc_vk_pipeline_t   p_qsa_idx;
    sc_vk_pipeline_t   p_qsa_attn[2];        /* 0=F16, 1=Q8_0 (QSA_MODE=0: 16-WG short-ctx + uvec2) */
    sc_vk_pipeline_t   p_qsa_attn_split[2];  /* 0=F16, 1=Q8_0 (QSA_MODE=1: GQA-8 Split-K long-ctx) */
    sc_vk_pipeline_t   p_qsa_combine;        /* QSA_MODE=2 Split-K Combine */
    sc_vk_pipeline_t   p_router;
    sc_vk_pipeline_t   p_moe_sched;
    sc_vk_pipeline_t   p_moe_swiglu[7][2][3]; /* [EXP_CLASS 0..6][STAGE 0..1][MAX_M 1,2,4] */
    sc_vk_pipeline_t   p_moe_gemm_pf[7][2];   /* [EXP_CLASS 0..6][STAGE 0..1] M=5..16 prefill */
    sc_vk_pipeline_t   p_moe_reduce;
    sc_vk_pipeline_t   p_kv_store;
    sc_vk_pipeline_t   p_argmax;
    sc_vk_pipeline_t   p_lm_argmax_q4k[3], p_lm_argmax_q4k_w64[3];
    sc_vk_pipeline_t   p_lm_argmax_q4k_soa[3], p_lm_argmax_q4k_soa_w64[3];
    sc_vk_pipeline_t   p_lm_argmax_q5k[3], p_lm_argmax_q5k_w64[3];
    sc_vk_pipeline_t   p_lm_topk_q4k[3], p_lm_topk_q4k_w64[3];
    sc_vk_pipeline_t   p_lm_topk_q4k_soa[3], p_lm_topk_q4k_soa_w64[3];
    sc_vk_pipeline_t   p_lm_topk_q5k[3], p_lm_topk_q5k_w64[3];
    sc_vk_pipeline_t   p_lm_lora_add;
    sc_vk_pipeline_t   p_lora_add_f16;
    sc_vk_pipeline_t   p_q4la;
    sc_vk_pipeline_t   p_lm_argmax_q4k_lora[3], p_lm_argmax_q4k_w64_lora[3];
    sc_vk_pipeline_t   p_lm_argmax_q4k_soa_lora[3], p_lm_argmax_q4k_soa_w64_lora[3];
    sc_vk_pipeline_t   p_lm_argmax_q5k_lora[3], p_lm_argmax_q5k_w64_lora[3];
    sc_vk_pipeline_t   p_lm_topk_q4k_lora[3], p_lm_topk_q4k_w64_lora[3];
    sc_vk_pipeline_t   p_lm_topk_q4k_soa_lora[3], p_lm_topk_q4k_soa_w64_lora[3];
    sc_vk_pipeline_t   p_lm_topk_q5k_lora[3], p_lm_topk_q5k_w64_lora[3];
    sc_vk_pipeline_t   p_topk_reduce;
    sc_vk_pipeline_t   p_requant_q4k;
    sc_vk_pipeline_t   p_writer_overlay;
    sc_vk_pipeline_t   p_moe_exl3_xf[2];     /* OP=0 xform_gu, OP=1 swiglu_xform_d */
    sc_vk_pipeline_t   p_moe_exl3_g[6][3];   /* OP=2 [BITS2 idx][BATCH_M 1,2,4] */
    sc_vk_pipeline_t   p_moe_exl3_d[6][3];   /* OP=3 [BITS2 idx][BATCH_M 1,2,4] */
    sc_vk_pipeline_t   p_moe_pf_exl3_q[2];   /* OP=0 [STAGE 0,1] */
    sc_vk_pipeline_t   p_moe_pf_exl3_g[6][2];/* OP=1 [BITS2 idx][STAGE 0,1], TM_CFG=16 */
    sc_vk_pipeline_t   p_moe_pf_exl3_g64[6][2];/* OP=1 [BITS2 idx][STAGE 0,1], TM_CFG=64 */

    /* Command buffers & timeline semaphores */
    VkCommandBuffer    comp_cmd[SC_COMP_CMDS];
    uint64_t           comp_cmd_val[SC_COMP_CMDS];
    uint32_t           comp_cur;
    VkSemaphore        comp_sem;
    uint64_t           comp_val;
    VkCommandBuffer    open_cmd;             /* fused cross-layer command buffer (NULL when closed) */
    bool               open_cmd_has_moe_ts;  /* ts 0->1 inside open_cmd holds prev layer MoE_GPU */
    uint32_t           open_moe_ts_pairs;    /* intermediate Wave A/B ts pairs at 16 + 2*k */
    bool               open_has_ind_ts;      /* P6-3: ping-pong indirect Wave A ts at 8/10 */
    uint32_t           open_ind_ts_q0;
    VkCommandPool      phase_a_pool;         /* P6-3: immutable secondary CB pool for Phase-A / Wave-A reuse */
    VkCommandBuffer    cb_pre_attn[SC_N_LAYERS][SC_MAX_BATCH_GPU];
    VkCommandBuffer    cb_post_attn[SC_N_LAYERS][SC_MAX_BATCH_GPU];
    VkCommandBuffer    cb_wave_a_ind[SC_N_LAYERS][SC_MAX_BATCH_GPU];
    bool               has_phase_a_cbs;
    bool               open_promo_slots[SC_STAGING_EXP_SLOTS]; /* staging slots read by open_cmd copies */
    sc_deferred_t1a_t2_t deferred_t1a_t2[SC_DEFER_T1A_T2_MAX];
    uint32_t           n_deferred_t1a_t2;
    const void        *open_t1b_wait_ptrs[SC_OPEN_T1B_WAIT_MAX];
    uint32_t           open_t1b_wait_n;
    sc_promo_pool_t    promo_pool;

    VkCommandBuffer    xfer_cmd[SC_XFER_CMDS];
    uint64_t           xfer_cmd_val[SC_XFER_CMDS];
    uint32_t           xfer_cur;
    VkSemaphore        xfer_sem;
    uint64_t           xfer_val;
    uint64_t           xfer_cpu_done;        /* highest xfer_sem value already waited on by CPU */
    uint64_t           pending_xfer_wait;    /* P6-1: Queue 1 promo val Queue 0 Wave-A must wait on */
    uint64_t           open_cmd_wait_xfer;   /* P6-1: latched wait val for next comp_submit */
    bool               vk_fatal;

    VkQueryPool        ts_pool;

    /* Slabs */
    sc_vk_slab_t       res_slabs[SC_MAX_RES_SLABS];
    uint32_t           n_res_slabs;
    sc_vk_slab_t       kv_slabs[SC_MAX_KV_SLABS];
    uint32_t           n_kv_slabs;
    uint32_t           kv_init_chunks;
    uint32_t           n_kv_chunks;
    uint32_t           kv_alloc_chunks;
    uint32_t           kv_alloc_ctx;
    uint32_t           kv_borrow_sps;
    uint64_t           kv_chunk_layer_bytes;
    uint64_t           kv_chunk_bytes;
    uint8_t            kv_chunk_borrowed[SC_KV_MAX_CHUNKS];
    uint16_t           kv_chunk_slab_id[SC_KV_MAX_CHUNKS];
    sc_vk_slab_t       kv_extra_slabs[SC_KV_MAX_CHUNKS];
    sc_vk_slab_t       state_slab;     /* heap[0]: DeltaNet ssm + conv + PLE conv_hist */
    sc_vk_slab_t       ckpt_slab;      /* GPU checkpoint ring for zero-replay MTP rollback */
    sc_vk_slab_t       dn_replay_slab; /* [n_recr, 8, 16448] F32 for SSM+Conv Reject-Replay */
    uint64_t           dn_replay_layer_stride;
    uint64_t           ckpt_ple_extra_off;
    bool               slim_ckpt;
    bool               dn_replay_valid;
    uint32_t           dn_replay_n_save;
    uint64_t           state_ssm_bytes;
    uint64_t           state_conv_bytes;
    uint64_t           state_ple_bytes;
    sc_vk_slab_t       scratch_slab;   /* heap[0]: compute scratch */
    sc_vk_slab_t       bar_slab;       /* heap[2]: CPU->GPU coherent upload / control */
    sc_vk_slab_t       rb_slab;        /* heap[1] HOST_CACHED: GPU->CPU fast cached readback */
    sc_vk_slab_t       staging_slab;   /* VK_EXT_external_memory_host (128 MiB: 32 x 4 MiB) */
    bool               staging_zero_copy;
    void              *staging_fallback_io; /* non-NULL only if ext_host unavailable */

    sc_vk_slab_t       t1a_slabs[SC_POOL_COUNT][SC_CACHE_MAX_SLABS_PER_TP];
    uint32_t           t1a_n_slabs[SC_POOL_COUNT];
    sc_vk_slab_t       t1b_slabs[SC_POOL_COUNT][SC_CACHE_MAX_SLABS_PER_TP];
    uint32_t           t1b_n_slabs[SC_POOL_COUNT];
    uint32_t           pool_slot_bytes[SC_POOL_COUNT];
    bool               mtp_pool_c_q4k;
    uint8_t           *mtp_rq_tmp;          /* 3 * 589824 B scratch for blk.40 Q8_0->Q4_K */

    /* Staging slot tracking (slots 0..29) */
    uint64_t           st_busy_xfer[SC_STAGING_EXP_SLOTS];
    uint32_t           st_ring_cursor;
    uint64_t           io_tag_seq;

    /* Resident weights */
    sc_gpu_layer_t     layers[SC_N_LAYERS];
    VkDeviceAddress    output_hc_norm;
    sc_gpu_mat_t       output_hc_down;
    sc_gpu_mat_t       output_hc_up;
    sc_gpu_mat_t       output_weight;

    /* MTP extras */
    sc_gpu_mat_t       mtp_eh_proj;
    VkDeviceAddress    mtp_hc_head_norm;
    sc_gpu_mat_t       mtp_hc_head_down;
    sc_gpu_mat_t       mtp_hc_head_up;
    float             *mtp_enorm_host; /* [hidden] */
    float             *mtp_hnorm_host; /* [hc_width] */
    VkDeviceAddress    mtp_enorm_bda;
    VkDeviceAddress    mtp_hnorm_bda;

    /* Streamed token_embd info */
    uint64_t           tok_embd_off;
    uint32_t           tok_embd_type;
    uint32_t           tok_embd_row_bytes;

    /* Per-layer GPU state views */
    uint32_t           n_recr;
    uint32_t           n_qsa;
    int8_t             recr_slot[SC_N_LAYERS];
    int8_t             qsa_slot[SC_N_LAYERS];
    sc_gpu_recr_t      recr[SC_N_LAYERS];
    sc_gpu_qsa_t       qsa[SC_N_LAYERS];
    uint64_t           ple_hist_off;
    VkDeviceAddress    ple_hist_bda;

    /* Fixed sub-allocations in scratch_slab (heap[0]) */
    uint64_t           off_res_hc, off_b0, off_b2, off_b5;
    VkDeviceAddress    bda_res_hc;
    VkDeviceAddress    bda_b0, bda_b1, bda_b2, bda_b3, bda_b4, bda_b5;
    uint64_t           off_cur;
    VkDeviceAddress    bda_cur, bda_out, bda_cur_q8, bda_tmp_q8, bda_inject;
    VkDeviceAddress    bda_ple_emb;
    VkDeviceAddress    bda_qsa_scores, bda_qsa_sel_cells, bda_qsa_sel_cnts;
    uint32_t           qsa_scores_u32;
    VkDeviceAddress    bda_moe_inter;      /* [SC_MAX_ACTIVE_EXPS + 1, SC_MAX_BATCH_GPU, moe_ff_dim] */
    VkDeviceAddress    bda_moe_inter_q8;   /* [SC_MAX_ACTIVE_EXPS + 1, SC_MAX_BATCH_GPU, moe_ff_dim/32] */
    VkDeviceAddress    bda_moe_exp;        /* DEVICE_LOCAL [SC_MAX_ACTIVE_EXPS, SC_MAX_BATCH_GPU, D] */
    VkDeviceAddress    bda_moe_shexp;      /* DEVICE_LOCAL [SC_MAX_BATCH_GPU, D] */
    VkDeviceAddress    bda_shexp_g;        /* DEVICE_LOCAL [SC_MAX_BATCH_GPU, shared_ff_dim] */
    VkDeviceAddress    bda_shexp_u;        /* DEVICE_LOCAL [SC_MAX_BATCH_GPU, shared_ff_dim] */
    /* P=64 batched expert-grouped prefill sub-allocations inside existing 32 MiB scratch_slab */
    uint64_t           off_pf_res_hc;
    VkDeviceAddress    bda_pf_res_hc;      /* [SC_PREFILL_MAX_P, hc, D] */
    VkDeviceAddress    bda_pf_cur_q8;      /* [SC_PREFILL_MAX_P, D/32] BlockQ8_1 */
    VkDeviceAddress    bda_pf_inject;      /* [SC_PREFILL_MAX_P, hc] */
    VkDeviceAddress    bda_pf_shexp;       /* [SC_PREFILL_MAX_P, D] */
    VkDeviceAddress    bda_pf_shexp_q8;    /* [SC_PF_SUB, Fsh/32] BlockQ8_1 */
    uint64_t           off_pf_moe_exp;
    VkDeviceAddress    bda_pf_moe_exp;     /* [SC_PREFILL_MAX_P * top_k, D] */
    VkDeviceAddress    bda_pf_moe_inter;   /* [SC_PF_MAX_CONC, 16, max(moe_ff_dim,512)] */
    VkDeviceAddress    bda_pf_moe_inter_q8;/* [SC_PF_MAX_CONC, 16, max(moe_ff_dim,512)/32] */
    uint64_t           pf_descs_off;
    uint64_t           pf_gdescs_off;
    uint64_t           pf_qsa_ctrl_off;
    uint32_t           pf_descs_cap;
    uint32_t           pf_gdescs_cap;
    /* G6: GPU-resident MTP h_nextn + GPU argmax scratch inside existing 32 MiB scratch_slab */
    uint64_t           off_mtp_h_trunk;
    VkDeviceAddress    bda_mtp_h_trunk;    /* [6, hc * D] */
    uint64_t           off_mtp_h_saved;
    VkDeviceAddress    bda_mtp_h_saved;    /* [2, hc * D] */
    VkDeviceAddress    bda_mtp_cat;        /* [hc, 2 * D] */
    VkDeviceAddress    bda_argmax_val;     /* [SC_MAX_BATCH_GPU, 256, 3] */
    VkDeviceAddress    bda_argmax_idx;     /* [SC_MAX_BATCH_GPU, 256, 3] */
    VkDeviceAddress    bda_topk_val;       /* [SC_SPEC_MAX_VERIFY_M, 256, 32] */
    VkDeviceAddress    bda_topk_idx;       /* [SC_SPEC_MAX_VERIFY_M, 256, 32] */
    VkDeviceAddress    bda_topk_mzd;       /* [SC_SPEC_MAX_VERIFY_M, 256, 2] */
    VkDeviceAddress    bda_qsa_split;      /* P1 Split-K partials: 1 MiB o + 8 KiB (m,l) */
    VkDeviceAddress    bda_moe_ind_desc_norm;  /* P6-3: DEVICE_LOCAL ExpDesc[SC_MAX_ACTIVE_EXPS] */
    VkDeviceAddress    bda_moe_ind_desc_q2k;   /* P6-3: DEVICE_LOCAL ExpDesc[SC_MAX_ACTIVE_EXPS] */
    VkDeviceAddress    bda_moe_ind_desc_shexp; /* P6-3: DEVICE_LOCAL ExpDesc[1] for fused shexp Stage 1 */
    uint64_t           off_moe_ind_cmd;        /* P6-3: scratch_slab offset for 6 x VkDispatchIndirectCommand */
    VkDeviceAddress    bda_moe_ind_cmd;
    /* DFlash2 DF-2/DF-3: trunk hidden-state tap buffer + integrated Vulkan drafter */
    uint64_t           off_df2_taps;
    VkDeviceAddress    bda_df2_taps;
    uint32_t           df2_tap_layers[5];
    uint32_t           df2_n_taps;
    bool               df2_taps_enabled;
    char               spv_dir[512];
    sc_df2_vk_t        df2;
    bool               df2_loaded;
    uint32_t           df2_synced_pos;
    uint32_t           df2_max_k;
    float             *df2_taps_host;
    float             *df2_blk_emb_host;
    float             *df2_draft_hid_host;
    float             *df2_mask_emb;
    bool               df2_mask_ready;
    sc_vk_slab_t       df2_pf_slab;
    uint32_t           df2_pf_cap;
    bool               df2_pf_active;
    sc_vk_slab_t       df2_vtrim_slab;
    sc_gpu_mat_t       df2_vtrim_mat;
    uint32_t          *df2_vtrim_ids;
    uint32_t           df2_vtrim_n;
    /* Track 4 opt-in DSpine2-b8 lossless drafter (mutually exclusive with df2_loaded) */
    sc_ds2_vk_t        ds2;
    bool               ds2_loaded;
    uint64_t           off_ds2_h_prev;
    uint64_t           off_ds2_bnd34;
    uint64_t           off_ds2_bnd38;
    float             *ds2_h_prev_host;
    float             *ds2_bnd34_host;
    float             *ds2_bnd38_host;
    uint32_t           ds2_bnd_valid[3];
    uint32_t           ds2_synced_pos;
    bool               ds2_h_prev_ready;
    uint32_t           ds2_last_h_m;
    uint32_t           ds2_pf_n;
    bool               ds2_pf_active;
    /* Track 6 burst speculative editing capture layout inside ckpt_slab[1..] (0 extra VRAM) */
    bool               burst_cap_active;
    uint32_t           burst_cap_p;
    uint64_t           burst_rp_off;
    uint64_t           burst_rp_layer_stride;
    uint64_t           burst_ple_off;
    uint64_t           burst_taps_off;
    uint64_t           burst_bnd34_off;
    uint64_t           burst_bnd38_off;
    uint64_t           burst_hprev_off;
    /* Track 1 opt-in target lm_head LoRA (.sclm, zero alloc when NULL) */
    sc_vk_slab_t       lm_lora_slab;
    VkDeviceAddress    lm_lora_a_bda;
    VkDeviceAddress    lm_lora_b_bda;
    VkDeviceAddress    lm_lora_z_bda;
    VkDeviceAddress    lm_lora_desc_bda;
    uint32_t           lm_lora_vocab;
    uint32_t           lm_lora_hidden;
    uint32_t           lm_lora_rank;
    float              lm_lora_scale;
    bool               lm_lora_loaded;
    /* Track 2 opt-in attention q/k/v/o LoRA (.sclora, zero alloc when NULL) */
    sc_vk_slab_t       attn_lora_slab;
    VkDeviceAddress    attn_lora_z_bda[3];
    sc_attn_lora_layer_t attn_lora[SC_N_LAYERS];
    float              attn_lora_scale;
    bool               attn_lora_loaded;
    /* Track 3b opt-in Qwen4-Lookahead 4-stream HC router (.scq4la, zero alloc when NULL) */
    sc_vk_slab_t       q4la_slab;
    VkDeviceAddress    q4la_u_i8_bda[SC_Q4LA_N_LAYERS];
    VkDeviceAddress    q4la_u_scale_bda[SC_Q4LA_N_LAYERS];
    VkDeviceAddress    q4la_v_f16_bda[SC_Q4LA_N_LAYERS];
    VkDeviceAddress    q4la_bias_bda[SC_Q4LA_N_LAYERS];
    VkDeviceAddress    q4la_feat_bda;
    VkDeviceAddress    q4la_u_out_bda;
    float              q4la_x_scale[SC_Q4LA_N_LAYERS];
    float              q4la_cal_scale[SC_Q4LA_N_LAYERS];
    float              q4la_cal_bias[SC_Q4LA_N_LAYERS];
    uint8_t            q4la_valid[SC_Q4LA_N_LAYERS];
    bool               q4la_loaded;
    sc_q4la_cb_t       q4la_cb;
    bool               df2_governor;
    bool               df2_turbo;
    float              df2_al_ema;
    uint32_t           df2_fallback_left;
    uint64_t           df2_gov_trunc;
    uint64_t           df2_fallback_steps;
    /* DF-4 Mod #1: L36-39 zero-cost pipeline overlap */
    uint32_t           df2_last_tap_il;
    bool               df2_taps_ready;
    bool               df2_prep_valid;
    uint32_t           df2_prep_pos;
    uint32_t           df2_prep_m;
    uint64_t           df2_prep_overlaps;
    uint64_t           df2_prep_commits;
    /* DF-4 Mod #3: calibrated confidence + roofline truncation */
    float              df2_pos_acc_ema[8];
    float              df2_draft_ms_ema;
    float              df2_uniq_exp_ema[9];
    float              df2_miss_ms_ema;
    float              df2_moe_gpu_per_u_ema;
    float              df2_dense_base_ms_ema;
    float              df2_m_verify_ms_ema[9];
    double             df2_step_io_ms0;
    double             df2_step_gpu_ms0;
    double             df2_step_t0_ms;
    struct { uint8_t cl, eid, min_m, cnt; } df2_step_refs[2048];
    uint32_t           df2_step_refs_n;
    const sc_df2_tree_t *active_tree;

    /* Fixed sub-allocations in bar_slab (heap[2], CPU->GPU) */
    uint64_t           bar_res_off;
    VkDeviceAddress    bar_res_bda;
    uint8_t           *bar_res_ptr;

    uint64_t           bar_pf_res_off;
    VkDeviceAddress    bar_pf_res_bda;
    uint8_t           *bar_pf_res_ptr;

    VkDeviceAddress    bar_pf_ctrl_bda;
    uint8_t           *bar_pf_ctrl_ptr;

    uint64_t           bar_kv_off;
    VkDeviceAddress    bar_kv_bda;
    uint8_t           *bar_kv_ptr;

    uint64_t           bar_ctrl_off;
    VkDeviceAddress    bar_ctrl_bda;
    uint8_t           *bar_ctrl_ptr;

    uint64_t           bar_shexp_h_off;
    VkDeviceAddress    bar_shexp_h_bda;
    float             *bar_shexp_h_ptr;

    uint64_t           bar_mtp_cat_off;
    VkDeviceAddress    bar_mtp_cat_bda;
    float             *bar_mtp_cat_ptr;

    VkDeviceAddress    bar_asd_draft_bda;
    int32_t           *bar_asd_draft_ptr;

    VkDeviceAddress    bar_pen_bits_bda;
    uint32_t          *bar_pen_bits_ptr;
    VkDeviceAddress    bar_pen_extra_bda;
    int32_t           *bar_pen_extra_ptr;

    VkDeviceAddress    bar_gpu_exp_bda;        /* P6-3: [SC_N_LAYERS][SC_N_EXPERTS] coherent BDA table */
    uint64_t          *gpu_exp_bda_ptr;
    VkDeviceAddress    bar_moe_sched_cfg_bda;  /* P6-3: [SC_N_LAYERS] static scheduler configs */
    sc_moe_sched_cfg_t *moe_sched_cfg_ptr;
    VkDeviceAddress    bar_ace_proxy_bda;      /* P6-3: optional [n_trunk][SC_N_EXPERTS] ACE proxies */

    /* Fixed sub-allocations in rb_slab (heap[1] HOST_CACHED, GPU->CPU) */
    VkDeviceAddress    rb_router_ids_bda;   uint32_t *rb_router_ids;
    VkDeviceAddress    rb_router_w_bda;     float    *rb_router_w;
    VkDeviceAddress    rb_router_logits_bda; float   *rb_router_logits;
    uint64_t           rb_router_logits_off;
    VkDeviceAddress    rb_q4la_logits_bda;   float   *rb_q4la_logits;
    VkDeviceAddress    rb_shexp_gate_bda;   float    *rb_shexp_gate;
    VkDeviceAddress    rb_shexp_g_bda;      float    *rb_shexp_g;
    VkDeviceAddress    rb_shexp_u_bda;      float    *rb_shexp_u;
    VkDeviceAddress    rb_k_cur_bda;        float    *rb_k_cur;
    VkDeviceAddress    rb_v_cur_bda;        float    *rb_v_cur;
    VkDeviceAddress    rb_logits_bda;       float    *rb_logits;
    uint64_t           rb_logits_off;
    VkDeviceAddress    rb_argmax_bda;       int32_t  *rb_argmax; /* [SC_MAX_BATCH_GPU, 3] */
    VkDeviceAddress    rb_argmax_vals_bda;  float    *rb_argmax_vals; /* [2 * SC_SPEC_MAX_VERIFY_M] */
    VkDeviceAddress    rb_topk_bda;         sc_gpu_topk_row_t *rb_topk; /* [SC_SPEC_MAX_VERIFY_M] */
    VkDeviceAddress    rb_topk_dval_bda;    float    *rb_topk_dval;     /* [SC_SPEC_MAX_VERIFY_M] */
    VkDeviceAddress    rb_h_nextn_bda;      float    *rb_h_nextn;
    uint64_t           rb_h_nextn_off;
    VkDeviceAddress    rb_moe_shexp_bda;    float    *rb_moe_shexp;
    VkDeviceAddress    rb_moe_sum_bda;      float    *rb_moe_sum;
    VkDeviceAddress    rb_moe_exp_bda;      float    *rb_moe_exp;
    VkDeviceAddress    rb_reap_norms_bda;   float    *rb_reap_norms;
    VkDeviceAddress    rb_fence_bda;        volatile uint64_t *rb_fence_ptr;
    VkDeviceAddress    rb_fence_cnt_bda;    uint32_t *rb_fence_cnt;
    VkDeviceAddress    rb_la_fence_bda;     volatile uint64_t *rb_la_fence_ptr;
    VkDeviceAddress    rb_la_fence_cnt_bda; uint32_t *rb_la_fence_cnt;
    uint64_t           tutti_seq;
    bool               pending_ffn_combine;
    uint32_t           pending_ffn_M;

    /* Live decoding state */
    uint32_t           pos;
    uint32_t           mtp_pos;
    int32_t            ple_prev_tok[2];
    int32_t           *kv_tokens;  /* [max_ctx] token IDs currently resident in QSA KV cache */
    uint32_t           kv_len;
    uint8_t            in_cache[SC_N_LAYERS][SC_N_EXPERTS];
    uint32_t           exp_freq[SC_N_LAYERS][SC_N_EXPERTS];
    uint32_t           exp_swap_epoch[SC_N_LAYERS][SC_N_EXPERTS];
    uint32_t           decode_step_epoch;
    uint32_t           step_t1a1b_swaps;
    uint32_t           step_t2b_promos;
    uint64_t           exp_freq_tokens;
    struct sc_reap_state *reap; /* P4-6a opt-in REAP calibration collector (NULL when disabled) */
    float             *ace_proxies; /* P5-2 opt-in [n_trunk, SC_N_EXPERTS] L2 proxies (NULL when OFF) */

    /* Per-position GPU MTP checkpoint tracking */
    uint32_t           ckpt_cap;
    uint32_t           live_state_slot;
    uint32_t           ckpt_count;
    uint32_t           ckpt_pos[SC_MTP_MAX_CKPTS];
    uint32_t           ckpt_ring_slot[SC_MTP_MAX_CKPTS];
    int32_t            ckpt_ple_prev[SC_MTP_MAX_CKPTS][2];
    uint32_t           ckpt_pre_pos;
    uint32_t           ckpt_mtp_base;
    bool               ckpt_had_mtp_draft;
    bool               in_mtp_draft;
    uint32_t           mtp_draft_base;

    /* Phase 6 Markov + Lookahead Router cross-layer prefetch & PLE async IoRing state */
    sc_markov_entry_t *markov; /* [SC_N_LAYERS * SC_N_EXPERTS] */
    sc_markov_pf_t     pf_inflight[SC_PF_MAX_SLOTS];
    uint32_t           pf_count;
    bool               markov_active;
    bool               draft_cache_only; /* P7-2: cache-only self-draft mode (0 NVMe I/O, no cache mutation) */
    uint32_t           step_act_exps;    /* P8-3D per-step active expert stats for tier-aware draft depth */
    uint32_t           step_miss_exps;
    uint32_t           step_mk_checked;
    uint32_t           step_mk_uncached;
    float              step_miss_rate_ema;
    float              last_mtp_miss_rate;
    float              last_markov_miss_risk;
    bool               ple_inflight;
    bool               ple_completed;
    uint64_t           ple_io_tag;
    sc_ple_bg_t        ple_bg;
    const int32_t     *ple_next_tokens;
    uint32_t           ple_next_n;
    uint32_t           ple_next_pos0;
    int32_t            ple_next_prev0;
    int32_t            ple_next_prev1;

    /* Telemetry & timing */
    double             qpc_to_ms;
    double             backbone_mib;
    double             requant_ms;
    double             peak_vk_mb;
    double             peak_host_mb;
    double             init_avail_phys_mb;
    double             total_phys_mb;
    uint64_t           prefill_tokens;
    uint64_t           decode_tokens;
    uint64_t           decode_forwarded_tokens;
    double             prefill_ms;
    double             decode_ms;
    uint64_t           total_expert_lookups;
    uint64_t           experts_pruned;
    uint64_t           toll_subs;
    uint64_t           toll_miss_seen;
    uint64_t           moe_spec_dropped;
    uint64_t           moe_spec_layers;
    uint64_t           moe_spec_hits_sum;
    uint64_t           moe_spec_miss_pre_sum;
    uint64_t           ace_k_sum;
    uint64_t           ace_k_cnt;
    uint64_t           markov_pf_submitted;
    uint64_t           markov_pf_hits;
    uint64_t           markov_l2_submitted;
    uint64_t           markov_l2_hits;
    uint64_t           la_pf_submitted;
    uint64_t           la_pf_hits;
    uint64_t           q4la_pf_submitted;
    uint64_t           q4la_pf_hits;
    uint64_t           q4la_pf_wasted;
    uint32_t           mk_gate_win_done;
    uint32_t           mk_gate_win_hit;
    uint32_t           mk_gate_obs;
    float              mk_gate_hit_ema;
    uint32_t           mk_gate_probe_sub;
    uint32_t           mk_gate_pause_left;
    uint32_t           mk_gate_pause_cur;
    bool               mk_gate_paused;
    bool               mk_gate_probing;
    uint64_t           mk_gate_pauses;
    uint64_t           mk_gate_resumes;
    double             prof_ple_ms;
    double             prof_hc_ms;
    double             prof_deltanet_ms;
    double             prof_qsa_ms;
    double             prof_router_ms;
    double             prof_moe_gpu_ms;
    double             prof_moe_io_ms;
    double             prof_lm_head_ms;
    double             prof_mtp_ms;
    double             prof_embd_ms;
    double             prof_wave_b_gpu_ms;
    double             prof_pf_reduce_ms;
    double             prof_pf_sync_ms;
    double             prof_df2_ms;
    double             prof_df2_blk_ms;
    double             prof_df2_lm_ms;
    double             prof_df2_sel_ms;
    double             prof_promo_ms;
    double             prof_promo_scan_ms;
    double             prof_promo_step_a_ms;
    double             prof_promo_gpu_ms;
    double             prof_promo_sync_ms;
    double             prof_promo_q1_ms;
    double             prof_promo_t1bt2_ms;
    double             prof_promo_st_ms;
    uint64_t           prof_promo_syncs;
    uint64_t           prof_promo_sync_gpu_st;
    uint64_t           prof_promo_sync_t1a_cap;
    uint64_t           prof_promo_sync_t1b_alias;
    uint64_t           prof_promo_sync_dem_alias;
    uint64_t           prof_promo_sync_no_st;
    uint64_t           prof_promo_t1bt2;
    uint64_t           prof_promo_t1at1b;
    uint64_t           prof_promo_repromo_1b1a;
    uint64_t           prof_promo_repromo_2b;
    uint64_t           prof_promo_q1_cnt;
    sc_logits_cb_t     eval_logits_cb;
    void              *eval_logits_user;
};

static void iq4xs_repack_soa_cpu(uint8_t *dst, const uint8_t *src, size_t nbytes) {
    size_t n_blks = nbytes / 136U;
    uint8_t *d_qs = dst;
    uint8_t *d_hd = dst + n_blks * 128U;
    for (size_t b = 0U; b < n_blks; ++b) {
        const uint8_t *sb = src + b * 136U;
        memcpy(d_hd + b * 8U,   sb,      8U);
        memcpy(d_qs + b * 128U, sb + 8U, 128U);
    }
}

static void sc_stream_copy(void *dst, const void *src, size_t n) {
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if ((((uintptr_t)d | (uintptr_t)s) & 31U) == 0U && n >= 128U) {
        size_t n128 = n & ~(size_t)127U;
        for (size_t i = 0; i < n128; i += 128U) {
            __m256i v0 = _mm256_stream_load_si256((const __m256i *)(s + i +  0));
            __m256i v1 = _mm256_stream_load_si256((const __m256i *)(s + i + 32));
            __m256i v2 = _mm256_stream_load_si256((const __m256i *)(s + i + 64));
            __m256i v3 = _mm256_stream_load_si256((const __m256i *)(s + i + 96));
            _mm256_stream_si256((__m256i *)(d + i +  0), v0);
            _mm256_stream_si256((__m256i *)(d + i + 32), v1);
            _mm256_stream_si256((__m256i *)(d + i + 64), v2);
            _mm256_stream_si256((__m256i *)(d + i + 96), v3);
        }
        _mm_sfence();
        if (n > n128) memcpy(d + n128, s + n128, n - n128);
        return;
    }
    memcpy(d, s, n);
}

static DWORD WINAPI promo_worker_proc(LPVOID arg) {
    sc_promo_worker_arg_t *wa = (sc_promo_worker_arg_t *)arg;
    sc_promo_pool_t *p = wa->pool;
    const uint32_t wid = wa->wid;
    uint64_t my_gen = 0ULL;

    AcquireSRWLockExclusive(&p->lock);
    for (;;) {
        if (p->sync_gen != my_gen) {
            my_gen = p->sync_gen;
            uint8_t       *d = p->sync_dst;
            const uint8_t *s = p->sync_src;
            size_t         n = p->sync_n;
            ReleaseSRWLockExclusive(&p->lock);

            size_t chunk = ((n / (SC_PROMO_WORKERS + 1U)) + 63U) & ~(size_t)63U;
            size_t off   = (size_t)(wid + 1U) * chunk;
            size_t end   = (wid == SC_PROMO_WORKERS - 1U) ? n : (off + chunk);
            if (off < n) {
                if (end > n) end = n;
                if (end > off) sc_stream_copy(d + off, s + off, end - off);
            }

            AcquireSRWLockExclusive(&p->lock);
            if (--p->sync_remain == 0U) WakeAllConditionVariable(&p->cv_done);
            continue;
        }
        if (p->q_head != p->q_tail) {
            sc_async_t2_job_t job = p->q[p->q_head];
            p->q_head = (p->q_head + 1U) & (SC_ASYNC_T2_QCAP - 1U);
            ReleaseSRWLockExclusive(&p->lock);

            if (job.is_t1bt2) {
                sc_stream_copy(job.dst, job.src, job.nbytes);
            } else {
                uint8_t *dst_p = (uint8_t *)job.dst;
                for (uint32_t seg = 0U; seg < job.n_segs; ++seg) {
                    if (job.iq4_repack && seg < 2U && (job.seg_len[seg] % 136U) == 0U) {
                        iq4xs_repack_soa_cpu(dst_p, job.src + job.data_off[seg], job.seg_len[seg]);
                    } else {
                        sc_stream_copy(dst_p, job.src + job.data_off[seg], job.seg_len[seg]);
                    }
                    dst_p += job.seg_len[seg];
                }
            }

            AcquireSRWLockExclusive(&p->lock);
            if (job.is_t1bt2) {
                p->t1b_busy[job.track_idx] = false;
                p->t1b_src[job.track_idx]  = NULL;
                p->t1b_dst[job.track_idx]  = NULL;
                InterlockedDecrement(&p->t1b_inflight);
            } else {
                if (p->slot_busy[job.st_slot] > 0U) p->slot_busy[job.st_slot]--;
                if (p->active_dsts[job.st_slot][0] == job.dst) p->active_dsts[job.st_slot][0] = NULL;
                else if (p->active_dsts[job.st_slot][1] == job.dst) p->active_dsts[job.st_slot][1] = NULL;
            }
            InterlockedDecrement(&p->async_inflight);
            WakeAllConditionVariable(&p->cv_done);
            continue;
        }
        if (p->stop) break;
        SleepConditionVariableSRW(&p->cv_work, &p->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&p->lock);
    return 0;
}

static void promo_pool_init(sc_promo_pool_t *p) {
    memset(p, 0, sizeof(*p));
    InitializeSRWLock(&p->lock);
    InitializeConditionVariable(&p->cv_work);
    InitializeConditionVariable(&p->cv_done);
    bool ok = true;
    for (uint32_t w = 0U; w < SC_PROMO_WORKERS; ++w) {
        p->args[w].pool = p;
        p->args[w].wid  = w;
        p->threads[w]   = CreateThread(NULL, 0, promo_worker_proc, &p->args[w], 0, NULL);
        if (!p->threads[w]) ok = false;
    }
    p->initialized = ok;
    if (!ok) {
        AcquireSRWLockExclusive(&p->lock);
        p->stop = true;
        WakeAllConditionVariable(&p->cv_work);
        ReleaseSRWLockExclusive(&p->lock);
        for (uint32_t w = 0U; w < SC_PROMO_WORKERS; ++w) {
            if (p->threads[w]) {
                WaitForSingleObject(p->threads[w], INFINITE);
                CloseHandle(p->threads[w]);
                p->threads[w] = NULL;
            }
        }
    }
}

static void promo_pool_wait_all(sc_promo_pool_t *p) {
    if (!p->initialized) return;
    if (InterlockedCompareExchange(&p->async_inflight, 0, 0) == 0) return;
    AcquireSRWLockExclusive(&p->lock);
    while (p->async_inflight > 0) {
        SleepConditionVariableSRW(&p->cv_done, &p->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&p->lock);
}

static void promo_pool_destroy(sc_promo_pool_t *p) {
    if (!p->initialized) return;
    promo_pool_wait_all(p);
    AcquireSRWLockExclusive(&p->lock);
    p->stop = true;
    WakeAllConditionVariable(&p->cv_work);
    ReleaseSRWLockExclusive(&p->lock);
    for (uint32_t w = 0U; w < SC_PROMO_WORKERS; ++w) {
        if (p->threads[w]) {
            WaitForSingleObject(p->threads[w], INFINITE);
            CloseHandle(p->threads[w]);
            p->threads[w] = NULL;
        }
    }
    p->initialized = false;
}

static int cmp_ple_bg_sort_asc(const void *pa, const void *pb) {
    const sc_ple_bg_sort_t *a = (const sc_ple_bg_sort_t *)pa;
    const sc_ple_bg_sort_t *b = (const sc_ple_bg_sort_t *)pb;
    return (a->row_id < b->row_id) ? -1 : ((a->row_id > b->row_id) ? 1 : 0);
}

static DWORD WINAPI ple_bg_worker_proc(LPVOID param) {
    sc_ple_bg_t *bg = (sc_ple_bg_t *)param;
    uint64_t tag_seq = 1ULL;
    uint32_t uniq[SC_PLE_BG_BATCH_MAX];
    uint32_t run_s[SC_PLE_BG_BATCH_MAX];
    uint32_t run_e[SC_PLE_BG_BATCH_MAX];

    AcquireSRWLockExclusive(&bg->lock);
    for (;;) {
        if (bg->has_job) {
            uint32_t bank    = bg->job_bank;
            uint32_t n_tok   = bg->job_n_tok;
            uint32_t n_heads = bg->job_n_heads;
            uint32_t nr      = n_tok * n_heads;
            sc_ple_bg_sort_t *ps = bg->sort_buf;
            for (uint32_t i = 0U; i < nr; ++i) {
                ps[i].row_id   = bg->job_rows[i];
                ps[i].orig_idx = i;
            }
            bg->has_job = false;
            ReleaseSRWLockExclusive(&bg->lock);

            int rc = 0;
            uint8_t *dst_bank = (uint8_t *)bg->pack_slab.mapped + (uint64_t)bank * SC_PLE_BG_BANK_BYTES;
            if (nr > 1U) qsort(ps, nr, sizeof(sc_ple_bg_sort_t), cmp_ple_bg_sort_asc);

            uint32_t i = 0U;
            while (i < nr && rc == 0) {
                uint32_t nu = 0U;
                while (i < nr && nu < SC_PLE_BG_BATCH_MAX) {
                    uint32_t rid = ps[i].row_id;
                    uint32_t s = i;
                    while (i < nr && ps[i].row_id == rid) ++i;
                    uniq[nu]  = rid;
                    run_s[nu] = s;
                    run_e[nu] = i;
                    nu++;
                }
                uint64_t tag = tag_seq++;
                if (sc_io_submit_ple_rows(bg->io, bg->gguf, uniq, nu, bg->bounce_4k, 0U, tag) != SC_IO_OK ||
                    sc_io_flush(bg->io) != SC_IO_OK) {
                    rc = -10;
                    break;
                }
                bool done = false;
                while (!done) {
                    uint64_t tags[16];
                    int32_t  sts[16];
                    int got = sc_io_poll_completions_ex(bg->io, tags, sts, 16U, 1U, INFINITE);
                    if (got <= 0) { rc = -10; break; }
                    for (int g = 0; g < got; ++g) {
                        if (sts[g] != SC_IO_OK) { rc = -10; break; }
                        if (tags[g] == tag) done = true;
                    }
                    if (rc != 0) break;
                }
                if (rc != 0) break;
                for (uint32_t u = 0U; u < nu; ++u) {
                    sc_slice_loc_t loc = sc_gguf_ple_row_loc(bg->gguf, uniq[u]);
                    const uint8_t *src80 = bg->bounce_4k + (size_t)u * SC_IO_PLE_SLOT_BYTES + loc.head_pad;
                    for (uint32_t k = run_s[u]; k < run_e[u]; ++k) {
                        memcpy(dst_bank + (size_t)ps[k].orig_idx * SC_PLE_BG_ROW_BYTES, src80, SC_PLE_BG_ROW_BYTES);
                    }
                }
            }

            AcquireSRWLockExclusive(&bg->lock);
            bg->bank_inflight[bank] = false;
            bg->bank_ready[bank]    = true;
            bg->bank_rc[bank]       = rc;
            WakeAllConditionVariable(&bg->cv_done);
            continue;
        }
        if (bg->stop) break;
        SleepConditionVariableSRW(&bg->cv_work, &bg->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&bg->lock);
    return 0;
}

static void ple_bg_destroy(sc_ple_bg_t *bg, sc_vk_ctx_t *vk) {
    if (!bg) return;
    if (bg->thread) {
        AcquireSRWLockExclusive(&bg->lock);
        bg->stop = true;
        WakeAllConditionVariable(&bg->cv_work);
        ReleaseSRWLockExclusive(&bg->lock);
        WaitForSingleObject(bg->thread, INFINITE);
        CloseHandle(bg->thread);
        bg->thread = NULL;
    }
    if (bg->io) {
        sc_io_close(bg->io);
        bg->io = NULL;
    }
    if (bg->bounce_4k) {
        sc_io_free_4k(bg->bounce_4k);
        bg->bounce_4k = NULL;
    }
    free(bg->sort_buf);
    bg->sort_buf = NULL;
    if (vk && bg->pack_slab.buffer != VK_NULL_HANDLE) {
        sc_vk_slab_free(vk, &bg->pack_slab);
    }
    bg->initialized = false;
}

static void ple_bg_init(sc_ple_bg_t *bg, sc_engine_t *eng,
                        const char *shard1_path, const char *shard2_path, bool force_fallback) {
    memset(bg, 0, sizeof(*bg));
    if (!eng || !eng->gguf || eng->hp.n_ple_layers == 0U || !eng->gguf->ple_table.present ||
        eng->gguf->ple_table.row_bytes != SC_PLE_BG_ROW_BYTES) {
        return;
    }
    if (getenv("SC_NO_PLE_BG") && getenv("SC_NO_PLE_BG")[0] == '1') return;
    if (!shard1_path || !shard2_path) return;
    bg->gguf = eng->gguf;
    uint32_t blen = SC_PLE_BG_BATCH_MAX * SC_IO_PLE_SLOT_BYTES;
    bg->bounce_4k = (uint8_t *)sc_io_alloc_4k(blen);
    bg->sort_buf  = (sc_ple_bg_sort_t *)malloc((size_t)SC_PREFILL_MAX_P * SC_PLE_N_HEADS * sizeof(sc_ple_bg_sort_t));
    if (!bg->bounce_4k || !bg->sort_buf) { ple_bg_destroy(bg, &eng->vk); return; }
    if (!sc_vk_slab_alloc(&eng->vk, SC_PLE_BG_BANKS * SC_PLE_BG_BANK_BYTES,
                          SC_VK_MEM_HOST_CACHED, 0, &bg->pack_slab)) {
        ple_bg_destroy(bg, &eng->vk);
        return;
    }
    const char *paths[2] = { shard1_path, shard2_path };
    sc_io_opts_t opts = { .sq_entries = 256U, .cq_entries = 512U, .force_fallback = force_fallback };
    char ebuf[128];
    if (sc_io_open_shards(&bg->io, paths, 2U, &opts, ebuf, sizeof(ebuf)) != SC_IO_OK) {
        ple_bg_destroy(bg, &eng->vk);
        return;
    }
    void *reg_addr[1] = { bg->bounce_4k };
    uint32_t reg_len[1] = { blen };
    if (sc_io_register_buffers(bg->io, reg_addr, reg_len, 1U) != SC_IO_OK) {
        ple_bg_destroy(bg, &eng->vk);
        return;
    }
    InitializeSRWLock(&bg->lock);
    InitializeConditionVariable(&bg->cv_work);
    InitializeConditionVariable(&bg->cv_done);
    bg->thread = CreateThread(NULL, 0, ple_bg_worker_proc, bg, 0, NULL);
    if (!bg->thread) {
        ple_bg_destroy(bg, &eng->vk);
        return;
    }
    bg->initialized = true;
}

static void ple_bg_invalidate(sc_ple_bg_t *bg) {
    if (!bg || !bg->initialized) return;
    AcquireSRWLockExclusive(&bg->lock);
    while (bg->has_job || bg->bank_inflight[0] || bg->bank_inflight[1]) {
        SleepConditionVariableSRW(&bg->cv_done, &bg->lock, INFINITE, 0);
    }
    for (uint32_t b = 0U; b < SC_PLE_BG_BANKS; ++b) {
        bg->bank_valid[b] = false;
        bg->bank_ready[b] = false;
    }
    ReleaseSRWLockExclusive(&bg->lock);
}

static int ple_bg_find_match(sc_ple_bg_t *bg, uint32_t pos0, uint32_t n_tok, int32_t prev0, int32_t prev1) {
    if (!bg || !bg->initialized) return -1;
    int hit = -1;
    AcquireSRWLockExclusive(&bg->lock);
    for (uint32_t b = 0U; b < SC_PLE_BG_BANKS; ++b) {
        if (bg->bank_valid[b] && bg->bank_pos0[b] == pos0 && bg->bank_n_tok[b] == n_tok &&
            bg->bank_prev0[b] == prev0 && bg->bank_prev1[b] == prev1) {
            hit = (int)b;
            break;
        }
    }
    ReleaseSRWLockExclusive(&bg->lock);
    return hit;
}

static void ple_bg_submit(sc_ple_bg_t *bg, uint32_t bank, uint32_t pos0, uint32_t n_tok,
                          int32_t prev0, int32_t prev1, const uint32_t *rows, uint32_t n_heads) {
    if (!bg || !bg->initialized || bank >= SC_PLE_BG_BANKS || n_tok == 0U || n_tok > SC_PREFILL_MAX_P) return;
    AcquireSRWLockExclusive(&bg->lock);
    while (bg->has_job || bg->bank_inflight[bank]) {
        SleepConditionVariableSRW(&bg->cv_done, &bg->lock, INFINITE, 0);
    }
    bg->job_bank    = bank;
    bg->job_n_tok   = n_tok;
    bg->job_n_heads = n_heads;
    bg->job_pos0    = pos0;
    bg->job_prev0   = prev0;
    bg->job_prev1   = prev1;
    memcpy(bg->job_rows, rows, (size_t)n_tok * n_heads * sizeof(uint32_t));
    bg->bank_valid[bank]    = true;
    bg->bank_ready[bank]    = false;
    bg->bank_inflight[bank] = true;
    bg->bank_rc[bank]       = 0;
    bg->bank_pos0[bank]     = pos0;
    bg->bank_n_tok[bank]    = n_tok;
    bg->bank_prev0[bank]    = prev0;
    bg->bank_prev1[bank]    = prev1;
    bg->has_job             = true;
    WakeConditionVariable(&bg->cv_work);
    ReleaseSRWLockExclusive(&bg->lock);
}

static int ple_bg_wait_and_consume(sc_ple_bg_t *bg, uint32_t bank) {
    if (!bg || !bg->initialized || bank >= SC_PLE_BG_BANKS) return -1;
    AcquireSRWLockExclusive(&bg->lock);
    while (bg->bank_inflight[bank] || (bg->has_job && bg->job_bank == bank)) {
        SleepConditionVariableSRW(&bg->cv_done, &bg->lock, INFINITE, 0);
    }
    int rc = bg->bank_rc[bank];
    bg->bank_valid[bank] = false;
    bg->bank_ready[bank] = false;
    ReleaseSRWLockExclusive(&bg->lock);
    return rc;
}

static void promo_pool_sync_copy(sc_promo_pool_t *p, void *dst, const void *src, size_t n) {
    if (!p->initialized || n < 262144U) {
        sc_stream_copy(dst, src, n);
        return;
    }
    size_t chunk = ((n / (SC_PROMO_WORKERS + 1U)) + 63U) & ~(size_t)63U;
    if (chunk >= n) {
        sc_stream_copy(dst, src, n);
        return;
    }
    AcquireSRWLockExclusive(&p->lock);
    p->sync_dst    = (uint8_t *)dst;
    p->sync_src    = (const uint8_t *)src;
    p->sync_n      = n;
    p->sync_remain = SC_PROMO_WORKERS;
    p->sync_gen++;
    WakeAllConditionVariable(&p->cv_work);
    ReleaseSRWLockExclusive(&p->lock);

    sc_stream_copy(dst, src, chunk);

    AcquireSRWLockExclusive(&p->lock);
    while (p->sync_remain > 0U) {
        SleepConditionVariableSRW(&p->cv_done, &p->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&p->lock);
}

static void promo_pool_wait_slot(sc_promo_pool_t *p, const void *ptr) {
    if (!p->initialized || !ptr) return;
    if (InterlockedCompareExchange(&p->async_inflight, 0, 0) == 0) return;
    AcquireSRWLockExclusive(&p->lock);
    for (;;) {
        bool hit = false;
        for (uint32_t s = 0U; s < SC_STAGING_SLOTS; ++s) {
            if (p->slot_busy[s] > 0U &&
                (p->active_dsts[s][0] == ptr || p->active_dsts[s][1] == ptr)) { hit = true; break; }
        }
        if (!hit && p->t1b_inflight > 0) {
            for (uint32_t i = 0U; i < SC_ASYNC_T2_QCAP; ++i) {
                if (p->t1b_busy[i] && (p->t1b_dst[i] == ptr || p->t1b_src[i] == ptr)) { hit = true; break; }
            }
        }
        if (!hit) break;
        SleepConditionVariableSRW(&p->cv_done, &p->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&p->lock);
}

static void promo_pool_wait_dst(sc_promo_pool_t *p, const void *dst) {
    promo_pool_wait_slot(p, dst);
}

static void promo_pool_submit_copy(sc_promo_pool_t *p, void *dst, const void *src, size_t nbytes) {
    if (!p->initialized) {
        sc_stream_copy(dst, src, nbytes);
        return;
    }
    promo_pool_wait_slot(p, dst);
    promo_pool_wait_slot(p, src);
    AcquireSRWLockExclusive(&p->lock);
    uint32_t tidx = UINT32_MAX;
    for (;;) {
        if (((p->q_tail + 1U) & (SC_ASYNC_T2_QCAP - 1U)) != p->q_head) {
            for (uint32_t i = 0U; i < SC_ASYNC_T2_QCAP; ++i) {
                if (!p->t1b_busy[i]) { tidx = i; break; }
            }
            if (tidx != UINT32_MAX) break;
        }
        SleepConditionVariableSRW(&p->cv_done, &p->lock, INFINITE, 0);
    }
    sc_async_t2_job_t *j = &p->q[p->q_tail];
    j->dst       = dst;
    j->src       = (const uint8_t *)src;
    j->nbytes    = nbytes;
    j->n_segs    = 0U;
    j->st_slot   = UINT32_MAX;
    j->track_idx  = tidx;
    j->is_t1bt2   = true;
    j->iq4_repack = false;
    p->t1b_busy[tidx] = true;
    p->t1b_src[tidx]  = src;
    p->t1b_dst[tidx]  = dst;
    p->q_tail = (p->q_tail + 1U) & (SC_ASYNC_T2_QCAP - 1U);
    InterlockedIncrement(&p->t1b_inflight);
    InterlockedIncrement(&p->async_inflight);
    WakeConditionVariable(&p->cv_work);
    ReleaseSRWLockExclusive(&p->lock);
}

static void promo_pool_wait_range(sc_promo_pool_t *p, uint32_t base, uint32_t cnt) {
    if (!p->initialized || cnt == 0U) return;
    if (InterlockedCompareExchange(&p->async_inflight, 0, 0) == 0) return;
    AcquireSRWLockExclusive(&p->lock);
    for (;;) {
        bool hit = false;
        for (uint32_t k = 0U; k < cnt; ++k) {
            if (p->slot_busy[base + k] > 0U) { hit = true; break; }
        }
        if (!hit) break;
        SleepConditionVariableSRW(&p->cv_done, &p->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&p->lock);
}

static bool promo_pool_slot_busy(sc_promo_pool_t *p, uint32_t s) {
    if (!p->initialized) return false;
    if (InterlockedCompareExchange(&p->async_inflight, 0, 0) == 0) return false;
    AcquireSRWLockExclusive(&p->lock);
    bool b = (p->slot_busy[s] > 0U);
    ReleaseSRWLockExclusive(&p->lock);
    return b;
}

static void promo_pool_enqueue_async(
    sc_promo_pool_t *p,
    void            *dst,
    const uint8_t   *src,
    uint32_t         n_segs,
    const uint32_t  *data_off,
    const uint32_t  *seg_len,
    uint32_t         st_slot,
    bool             iq4_repack
) {
    if (!p->initialized) {
        uint8_t *dst_p = (uint8_t *)dst;
        for (uint32_t seg = 0U; seg < n_segs; ++seg) {
            if (iq4_repack && seg < 2U && (seg_len[seg] % 136U) == 0U) {
                iq4xs_repack_soa_cpu(dst_p, src + data_off[seg], seg_len[seg]);
            } else {
                sc_stream_copy(dst_p, src + data_off[seg], seg_len[seg]);
            }
            dst_p += seg_len[seg];
        }
        return;
    }
    AcquireSRWLockExclusive(&p->lock);
    while (p->slot_busy[st_slot] >= 2U || (((p->q_tail + 1U) & (SC_ASYNC_T2_QCAP - 1U)) == p->q_head)) {
        SleepConditionVariableSRW(&p->cv_done, &p->lock, INFINITE, 0);
    }
    sc_async_t2_job_t *j = &p->q[p->q_tail];
    j->dst        = dst;
    j->src        = src;
    j->nbytes     = 0U;
    j->n_segs     = n_segs;
    j->st_slot    = st_slot;
    j->track_idx  = 0U;
    j->is_t1bt2   = false;
    j->iq4_repack = iq4_repack;
    for (uint32_t seg = 0U; seg < n_segs; ++seg) {
        j->data_off[seg] = data_off[seg];
        j->seg_len[seg]  = seg_len[seg];
    }
    p->slot_busy[st_slot]++;
    if (!p->active_dsts[st_slot][0]) p->active_dsts[st_slot][0] = dst;
    else                             p->active_dsts[st_slot][1] = dst;
    p->q_tail = (p->q_tail + 1U) & (SC_ASYNC_T2_QCAP - 1U);
    InterlockedIncrement(&p->async_inflight);
    WakeConditionVariable(&p->cv_work);
    ReleaseSRWLockExclusive(&p->lock);
}

/* ---- Utility Helpers ---- */

static void cmd_barrier_ckpt_post_copy(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                         VK_ACCESS_2_TRANSFER_READ_BIT |
                         VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1U,
        .pMemoryBarriers    = &mb
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double now_ms(const sc_engine_t *eng) {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * eng->qpc_to_ms;
}

static bool file_exists(const char *path) {
    DWORD attr = GetFileAttributesA(path);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

static bool resolve_spv_dir(const char *cfg_dir, char *out, size_t cap) {
    char probe[512];
    if (cfg_dir && cfg_dir[0]) {
        snprintf(probe, sizeof(probe), "%s/matvec_q8_0.spv", cfg_dir);
        if (file_exists(probe)) { snprintf(out, cap, "%s", cfg_dir); return true; }
    }
    char exe[512];
    DWORD len = GetModuleFileNameA(NULL, exe, (DWORD)sizeof(exe));
    if (len > 0 && len < sizeof(exe)) {
        char *slash = strrchr(exe, '\\');
        if (!slash) slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            snprintf(probe, sizeof(probe), "%s/spv/matvec_q8_0.spv", exe);
            if (file_exists(probe)) { snprintf(out, cap, "%s/spv", exe); return true; }
        }
    }
    if (file_exists("spv/matvec_q8_0.spv"))       { snprintf(out, cap, "spv");       return true; }
    if (file_exists("build/spv/matvec_q8_0.spv")) { snprintf(out, cap, "build/spv"); return true; }
    return false;
}

static bool is_streamed_tensor(const char *name) {
    if (strcmp(name, "token_embd.weight") == 0) return true;
    if (strcmp(name, "per_layer_token_embd.weight") == 0) return true;
    if (strstr(name, ".ffn_gate_exps.weight") != NULL) return true;
    if (strstr(name, ".ffn_up_exps.weight") != NULL) return true;
    if (strstr(name, ".ffn_down_exps.weight") != NULL) return true;
    return false;
}

static bool is_f32_vector_tensor(const char *name) {
    if (strstr(name, "_norm.weight") != NULL) return true;
    if (strstr(name, ".enorm.weight") != NULL) return true;
    if (strstr(name, ".hnorm.weight") != NULL) return true;
    if (strstr(name, ".ple_norm_") != NULL) return true;
    if (strstr(name, ".ple_conv1d.weight") != NULL) return true;
    if (strstr(name, ".ssm_conv1d.weight") != NULL) return true;
    if (strstr(name, ".ssm_dt.bias") != NULL) return true;
    if (strstr(name, ".ssm_a") != NULL) return true;
    if (strstr(name, ".ssm_norm.weight") != NULL) return true;
    if (strstr(name, ".ffn_gate_inp.weight") != NULL) return true;
    if (strstr(name, ".ffn_gate_inp_shexp.weight") != NULL) return true;
    return false;
}

static uint32_t cache_layer_id(const sc_engine_t *eng, uint32_t il) {
    if (eng->has_mtp && il == eng->hp.n_layers - 1U) return 40U;
    return il;
}

static uint32_t exp_class_for_types(uint32_t gate_type, uint32_t down_type) {
    if (gate_type == SC_TYPE_IQ4_XS && down_type == SC_TYPE_Q4_K) return 0U;
    if (gate_type == SC_TYPE_Q5_K   && down_type == SC_TYPE_Q5_K) return 1U;
    return 2U; /* Q8_0 */
}

static const uint32_t k_exl3_bits2[6] = { 4U, 5U, 6U, 7U, 8U, 10U };

static inline int exl3_b2_idx(uint32_t b2) {
    switch (b2) {
        case 4U:  return 0;
        case 5U:  return 1;
        case 6U:  return 2;
        case 7U:  return 3;
        case 8U:  return 4;
        case 10U: return 5;
        default:  return -1;
    }
}

static inline sc_pool_id_t eng_pool_for(const sc_engine_t *eng, uint32_t cl, uint32_t eid) {
    if (eng && eng->has_exl3 && cl < SC_N_LAYERS && eid < SC_N_EXPERTS) {
        return (sc_pool_id_t)eng->exl3_pool_map[cl][eid];
    }
    return sc_cache_pool_for_layer(cl);
}

static uint8_t *exl3_alloc_desc(sc_engine_t *eng, uint64_t bytes, VkDeviceAddress *out_bda) {
    uint64_t aligned = (bytes + 255ULL) & ~255ULL;
    if (!eng->exl3_desc_slab.mapped || aligned > eng->exl3_desc_slab.size) return NULL;
    if (eng->exl3_desc_cur + aligned > (eng->exl3_desc_slab.size - (512ULL * 1024ULL))) {
        eng->exl3_desc_cur = 0ULL;
    }
    uint64_t off = eng->exl3_desc_cur;
    eng->exl3_desc_cur += aligned;
    if (out_bda) *out_bda = eng->exl3_desc_slab.bda + off;
    return (uint8_t *)eng->exl3_desc_slab.mapped + off;
}

static inline void cmd_writer_overlay(const sc_engine_t *eng, VkCommandBuffer cmd, VkDeviceAddress y_bda, uint32_t M) {
    if (!eng->has_writer_overlay || M == 0U || !eng->p_writer_overlay.pipeline) return;
    pc_writer_overlay_t p = {
        .y_bda = y_bda, .r_bda = eng->writer_ovl_bda,
        .D = eng->writer_ovl_dim, .M = M, .scale = eng->writer_ovl_scale, .pad0 = 0U
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_writer_overlay, &p, M, 1U, 1U);
}

/* ---- Command Buffer / Sync Helpers ---- */

static VkCommandBuffer comp_begin(sc_engine_t *eng) {
    uint32_t idx = eng->comp_cur;
    eng->comp_cur = (eng->comp_cur + 1U) % SC_COMP_CMDS;
    if (eng->comp_cmd_val[idx] > 0) {
        sc_vk_timeline_wait(&eng->vk, eng->comp_sem, eng->comp_cmd_val[idx], UINT64_MAX);
    }
    VkCommandBuffer cmd = eng->comp_cmd[idx];
    vkResetCommandBuffer(cmd, 0);
    sc_vk_cmd_begin_one_time(cmd);
    return cmd;
}

static void eng_wait_open_t1b(sc_engine_t *eng) {
    if (eng->open_t1b_wait_n == 0U) return;
    for (uint32_t i = 0U; i < eng->open_t1b_wait_n; ++i) {
        promo_pool_wait_slot(&eng->promo_pool, eng->open_t1b_wait_ptrs[i]);
    }
    eng->open_t1b_wait_n = 0U;
}

static void eng_record_t1b_wait(sc_engine_t *eng, const void *ptr) {
    if (!ptr || InterlockedCompareExchange(&eng->promo_pool.t1b_inflight, 0, 0) == 0) return;
    for (uint32_t i = 0U; i < eng->open_t1b_wait_n; ++i) {
        if (eng->open_t1b_wait_ptrs[i] == ptr) return;
    }
    if (eng->open_t1b_wait_n >= SC_OPEN_T1B_WAIT_MAX) eng_wait_open_t1b(eng);
    eng->open_t1b_wait_ptrs[eng->open_t1b_wait_n++] = ptr;
}

static uint64_t comp_submit(sc_engine_t *eng, VkCommandBuffer cmd, VkSemaphore wait_sem, uint64_t wait_val) {
    eng_wait_open_t1b(eng);
    vkEndCommandBuffer(cmd);
    _mm_sfence();
    if (wait_sem == VK_NULL_HANDLE && eng->open_cmd_wait_xfer > 0ULL) {
        wait_sem = eng->xfer_sem;
        wait_val = eng->open_cmd_wait_xfer;
        eng->open_cmd_wait_xfer = 0ULL;
    }
    uint64_t sig = ++eng->comp_val;
    uint32_t idx = (eng->comp_cur + SC_COMP_CMDS - 1U) % SC_COMP_CMDS;
    for (uint32_t i = 0; i < SC_COMP_CMDS; ++i) {
        if (eng->comp_cmd[i] == cmd) { idx = i; break; }
    }
    eng->comp_cmd_val[idx] = sig;
    if (!sc_vk_submit_timeline(&eng->vk, false, cmd, wait_sem, wait_val, eng->comp_sem, sig)) {
        fprintf(stderr, "[vk_engine] vkQueueSubmit2(compute) failed (sig=%llu)\n", (unsigned long long)sig);
        eng->vk_fatal = true;
    }
    return sig;
}

static void comp_wait(sc_engine_t *eng, uint64_t val) {
    if (val > 0 && !eng->vk_fatal) {
        if (!sc_vk_timeline_wait(&eng->vk, eng->comp_sem, val, UINT64_MAX)) {
            fprintf(stderr, "[vk_engine] timeline wait failed (val=%llu)\n", (unsigned long long)val);
            eng->vk_fatal = true;
        }
    }
}

static void comp_wait_tutti(sc_engine_t *eng, uint64_t fence_seq, uint64_t vr) {
    if (eng->vk_fatal) return;
    if (eng->rb_fence_ptr && fence_seq > 0ULL && eng->qpc_to_ms > 0.0) {
        LARGE_INTEGER t0, now;
        QueryPerformanceCounter(&t0);
        const int64_t limit_ticks = (int64_t)(8.0 / eng->qpc_to_ms); /* 8 ms coherent spin after hardware L2->Host flush */
        for (;;) {
            if (*eng->rb_fence_ptr >= fence_seq) {
                _ReadBarrier();
                return;
            }
            for (int p = 0; p < 8; ++p) _mm_pause();
            QueryPerformanceCounter(&now);
            if (now.QuadPart - t0.QuadPart >= limit_ticks) break;
        }
    }
    comp_wait(eng, vr);
}

static void xfer_wait(sc_engine_t *eng, uint64_t val) {
    if (val > 0ULL && val > eng->xfer_cpu_done) {
        sc_vk_timeline_wait(&eng->vk, eng->xfer_sem, val, UINT64_MAX);
        eng->xfer_cpu_done = val;
    }
}

static VkCommandBuffer xfer_begin(sc_engine_t *eng) {
    uint32_t idx = eng->xfer_cur;
    eng->xfer_cur = (eng->xfer_cur + 1U) % SC_XFER_CMDS;
    if (eng->xfer_cmd_val[idx] > 0ULL) {
        xfer_wait(eng, eng->xfer_cmd_val[idx]);
    }
    VkCommandBuffer cmd = eng->xfer_cmd[idx];
    vkResetCommandBuffer(cmd, 0);
    sc_vk_cmd_begin_one_time(cmd);
    return cmd;
}

static uint64_t xfer_submit(sc_engine_t *eng, VkCommandBuffer cmd, VkSemaphore wait_sem, uint64_t wait_val) {
    vkEndCommandBuffer(cmd);
    _mm_sfence();
    uint64_t sig = ++eng->xfer_val;
    uint32_t idx = (eng->xfer_cur + SC_XFER_CMDS - 1U) % SC_XFER_CMDS;
    for (uint32_t i = 0; i < SC_XFER_CMDS; ++i) {
        if (eng->xfer_cmd[i] == cmd) { idx = i; break; }
    }
    eng->xfer_cmd_val[idx] = sig;
    if (!sc_vk_submit_timeline(&eng->vk, true, cmd, wait_sem, wait_val, eng->xfer_sem, sig)) {
        fprintf(stderr, "[vk_engine] vkQueueSubmit2(transfer) failed (sig=%llu)\n", (unsigned long long)sig);
        eng->vk_fatal = true;
    }
    return sig;
}

static void latch_pending_xfer(sc_engine_t *eng, VkCommandBuffer cmd) {
    if (eng->pending_xfer_wait > 0ULL) {
        sc_vk_cmd_barrier_transfer_to_compute(cmd);
        eng->open_cmd_wait_xfer = eng->pending_xfer_wait;
        eng->pending_xfer_wait  = 0ULL;
    }
}

static void cmd_barrier_transfer(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT
    };
    VkDependencyInfo dep = {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &mb
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void cmd_barrier_compute_to_all(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_HOST_READ_BIT
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1U,
        .pMemoryBarriers    = &mb
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void cmd_barrier_transfer_to_host(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1U,
        .pMemoryBarriers    = &mb
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void cmd_barrier_host_to_gpu(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1U,
        .pMemoryBarriers    = &mb
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void cmd_ts_reset_range(const sc_engine_t *eng, VkCommandBuffer cmd, uint32_t first, uint32_t count) {
    if (!eng->cfg.enable_profile || !eng->ts_pool) return;
    vkCmdResetQueryPool(cmd, eng->ts_pool, first, count);
}

static void cmd_ts_reset_begin(const sc_engine_t *eng, VkCommandBuffer cmd, uint32_t count) {
    cmd_ts_reset_range(eng, cmd, 0U, count);
}

static void cmd_ts_mark(const sc_engine_t *eng, VkCommandBuffer cmd, uint32_t idx) {
    if (!eng->cfg.enable_profile || !eng->ts_pool) return;
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, eng->ts_pool, idx);
}

static double ts_delta_ms(sc_engine_t *eng, uint32_t a, uint32_t b) {
    if (!eng->cfg.enable_profile || !eng->ts_pool) return 0.0;
    double ns = 0.0;
    if (!sc_vk_ts_elapsed_ns(&eng->vk, eng->ts_pool, a, b, &ns)) return 0.0;
    return ns * 1e-6;
}

static void collect_prev_moe_ts(sc_engine_t *eng, bool has_main_ts, uint32_t n_pairs, bool has_ind_ts, uint32_t ind_q0) {
    if (!eng->cfg.enable_profile || !eng->ts_pool) return;
    if (has_ind_ts) {
        eng->prof_moe_gpu_ms += ts_delta_ms(eng, ind_q0, ind_q0 + 1U);
    }
    for (uint32_t p = 0U; p < n_pairs; ++p) {
        eng->prof_moe_gpu_ms += ts_delta_ms(eng, 16U + 2U * p, 16U + 2U * p + 1U);
    }
    if (has_main_ts) {
        eng->prof_moe_gpu_ms += ts_delta_ms(eng, 0U, 1U);
    }
}

static bool is_iq4xs_class_a(const sc_engine_t *eng, uint32_t il, uint32_t eid, bool is_q2k);
static bool eng_expert_is_soa_stripe(const sc_engine_t *eng, uint32_t il, uint32_t eid, bool is_q2k);

static void finish_open_promo_gpu(sc_engine_t *eng) {
    memset(eng->open_promo_slots, 0, sizeof(eng->open_promo_slots));
    for (uint32_t i = 0U; i < eng->n_deferred_t1a_t2; ++i) {
        const sc_deferred_t1a_t2_t *d = &eng->deferred_t1a_t2[i];
        uint32_t off0 = 0U;
        uint32_t len0 = d->nbytes;
        promo_pool_wait_dst(&eng->promo_pool, d->dst);
        promo_pool_enqueue_async(&eng->promo_pool, d->dst,
                                 (const uint8_t *)eng->staging_slab.mapped + (size_t)d->st_slot * SC_STAGING_SLOT_BYTES,
                                 1U, &off0, &len0, d->st_slot, false);
    }
    eng->n_deferred_t1a_t2 = 0U;
}

typedef struct sc_reap_state {
    sc_reap_calib_file_t file;
    bool                 pend_valid;
    uint32_t             pend_il;
    uint32_t             pend_M_collect;
    uint32_t             pend_top_k;
    uint32_t             pend_eids[SC_PREFILL_MAX_P * 16U];
    float                pend_rw[SC_PREFILL_MAX_P * 16U];
} sc_reap_state_t;

static inline uint32_t layer_n_experts(const sc_engine_t *eng, uint32_t il) {
    if (eng && eng->gguf && il < SC_N_LAYERS && eng->gguf->layer_n_experts[il] > 0U) {
        return eng->gguf->layer_n_experts[il];
    }
    return eng ? eng->hp.n_experts : SC_N_EXPERTS;
}

static void reap_stage_pending(
    sc_engine_t    *eng,
    uint32_t        il,
    uint32_t        M_collect,
    uint32_t        top_k,
    const uint32_t *ids,
    const float    *rw,
    uint32_t        row_stride
) {
    if (!eng || !eng->reap || il >= eng->n_trunk) return;
    sc_reap_state_t *rs = eng->reap;
    if (M_collect > SC_PREFILL_MAX_P) M_collect = SC_PREFILL_MAX_P;
    if (top_k > 16U) top_k = 16U;
    rs->pend_valid     = true;
    rs->pend_il        = il;
    rs->pend_M_collect = M_collect;
    rs->pend_top_k     = top_k;
    for (uint32_t m = 0U; m < M_collect; ++m) {
        memcpy(&rs->pend_eids[m * top_k], &ids[m * row_stride], (size_t)top_k * sizeof(uint32_t));
        memcpy(&rs->pend_rw[m * top_k],   &rw[m * row_stride],  (size_t)top_k * sizeof(float));
    }
}

static void reap_flush_pending(sc_engine_t *eng) {
    if (!eng || !eng->reap || !eng->reap->pend_valid || !eng->rb_reap_norms) return;
    sc_reap_state_t *rs = eng->reap;
    rs->pend_valid = false;
    const uint32_t il = rs->pend_il;
    const uint32_t M  = rs->pend_M_collect;
    const uint32_t tk = rs->pend_top_k;
    if (il >= eng->n_trunk || il >= SC_N_LAYERS) return;
    if (il == 0U) rs->file.total_tokens += (uint64_t)M;
    for (uint32_t m = 0U; m < M; ++m) {
        for (uint32_t k = 0U; k < tk; ++k) {
            uint32_t idx = m * tk + k;
            uint32_t eid = rs->pend_eids[idx];
            float    rw  = rs->pend_rw[idx];
            uint32_t n_exp_il = layer_n_experts(eng, il);
            if (eid >= n_exp_il || eid >= SC_N_EXPERTS || rw <= 0.0f) continue;
            float norm_w = eng->rb_reap_norms[idx];
            if (!isfinite(norm_w) || norm_w < 0.0f) continue;
            sc_reap_expert_stat_t *st = &rs->file.stats[il][eid];
            st->count++;
            st->sum_reap     += (double)norm_w;
            st->sum_act_norm += (double)norm_w / (double)rw;
            st->sum_rw       += (double)rw;
        }
    }
}

static VkCommandBuffer take_or_begin_cmd(
    sc_engine_t *eng,
    bool        *out_has_moe_ts,
    uint32_t    *out_moe_pairs,
    bool        *out_has_ind_ts,
    uint32_t    *out_ind_q0
) {
    *out_has_moe_ts = false;
    *out_moe_pairs  = 0U;
    if (out_has_ind_ts) *out_has_ind_ts = false;
    if (out_ind_q0)     *out_ind_q0     = 0U;
    if (eng->open_cmd != VK_NULL_HANDLE) {
        VkCommandBuffer cmd = eng->open_cmd;
        eng->open_cmd            = VK_NULL_HANDLE;
        *out_has_moe_ts          = eng->open_cmd_has_moe_ts;
        *out_moe_pairs           = eng->open_moe_ts_pairs;
        if (out_has_ind_ts) *out_has_ind_ts = eng->open_has_ind_ts;
        if (out_ind_q0)     *out_ind_q0     = eng->open_ind_ts_q0;
        eng->open_cmd_has_moe_ts = false;
        eng->open_moe_ts_pairs   = 0U;
        eng->open_has_ind_ts     = false;
        eng->open_ind_ts_q0      = 0U;
        return cmd;
    }
    VkCommandBuffer cmd = comp_begin(eng);
    if (eng->open_cmd_has_moe_ts || eng->open_has_ind_ts) {
        *out_has_moe_ts          = eng->open_cmd_has_moe_ts;
        *out_moe_pairs           = eng->open_moe_ts_pairs;
        if (out_has_ind_ts) *out_has_ind_ts = eng->open_has_ind_ts;
        if (out_ind_q0)     *out_ind_q0     = eng->open_ind_ts_q0;
        eng->open_cmd_has_moe_ts = false;
        eng->open_moe_ts_pairs   = 0U;
        eng->open_has_ind_ts     = false;
        eng->open_ind_ts_q0      = 0U;
        cmd_ts_reset_range(eng, cmd, 2U, 6U);
    } else {
        cmd_ts_reset_begin(eng, cmd, 8U);
    }
    return cmd;
}

static void flush_open_cmd(sc_engine_t *eng) {
    if (eng->open_cmd != VK_NULL_HANDLE) {
        VkCommandBuffer cmd = eng->open_cmd;
        eng->open_cmd = VK_NULL_HANDLE;
        bool has_ts = eng->open_cmd_has_moe_ts;
        uint32_t n_pairs = eng->open_moe_ts_pairs;
        bool has_ind = eng->open_has_ind_ts;
        uint32_t ind_q0 = eng->open_ind_ts_q0;
        eng->open_cmd_has_moe_ts = false;
        eng->open_moe_ts_pairs   = 0U;
        eng->open_has_ind_ts     = false;
        eng->open_ind_ts_q0      = 0U;
        uint64_t v = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, v);
        collect_prev_moe_ts(eng, has_ts, n_pairs, has_ind, ind_q0);
        finish_open_promo_gpu(eng);
        reap_flush_pending(eng);
    } else if (eng->open_cmd_has_moe_ts || eng->open_has_ind_ts) {
        bool has_ts = eng->open_cmd_has_moe_ts;
        uint32_t n_pairs = eng->open_moe_ts_pairs;
        bool has_ind = eng->open_has_ind_ts;
        uint32_t ind_q0 = eng->open_ind_ts_q0;
        eng->open_cmd_has_moe_ts = false;
        eng->open_moe_ts_pairs   = 0U;
        eng->open_has_ind_ts     = false;
        eng->open_ind_ts_q0      = 0U;
        comp_wait(eng, eng->comp_val);
        collect_prev_moe_ts(eng, has_ts, n_pairs, has_ind, ind_q0);
    }
    if (eng->pending_xfer_wait > 0ULL) {
        xfer_wait(eng, eng->pending_xfer_wait);
        eng->pending_xfer_wait = 0ULL;
    }
}

/* ---- GPU Kernel Dispatch Helpers ---- */

static void cmd_quant_q8_1(const sc_engine_t *eng, VkCommandBuffer cmd,
                           VkDeviceAddress src_f32, VkDeviceAddress dst_q8, uint32_t K, uint32_t M) {
    pc_quant_q8_1_t pc = { src_f32, dst_q8, K, M };
    sc_vk_cmd_dispatch(cmd, &eng->p_quant_q8_1, &pc, K >> 5U, M, 1U);
}

static inline uint32_t m_spec_idx(uint32_t M) {
    return (M <= 1U) ? 0U : ((M <= 2U) ? 1U : 2U);
}

static inline uint32_t moe_s1_rpw(uint32_t ec, uint32_t F, uint32_t sg) {
    if ((F >> 5U) == 16U && sg == 32U && (ec == 0U || ec == 1U || ec == 3U)) return 8U;
    return ((F >> 5U) <= 16U && sg == 32U) ? (128U / sg) : (64U / sg);
}

static inline int shexp_fused_ec(const sc_gpu_layer_t *L) {
    if (!L || L->ffn_gate_shexp.bda == 0ULL) return -1;
    uint32_t t = L->ffn_gate_shexp.type;
    if (L->ffn_up_shexp.type != t || L->ffn_down_shexp.type != t) return -1;
    if (t == SC_TYPE_Q8_0) return 2;
    if (t == SC_TYPE_Q4_K) return 3;
    return -1;
}

static const sc_vk_pipeline_t *matvec_pipe(const sc_engine_t *eng, uint32_t type, bool is_q4k_soa, uint32_t M, uint32_t K) {
    uint32_t ms = m_spec_idx(M);
    /* Q4_K / Q5_K use 64 elems/lane -> K=2048 saturates 32 lanes (Wave64 leaves 32 lanes idle). */
    const uint32_t w64_k = (type == SC_TYPE_Q4_K || type == SC_TYPE_Q5_K) ? 4096U : 2048U;
    bool w64 = (K >= w64_k) && (eng->vk.max_subgroup_size >= 64U);
    switch (type) {
        case SC_TYPE_F32:    return &eng->p_mv_f32;
        case SC_TYPE_F16:    return &eng->p_mv_f16;
        case SC_TYPE_Q8_0:   return w64 ? &eng->p_mv_q8_0_w64[ms] : &eng->p_mv_q8_0[ms];
        case SC_TYPE_Q4_K:
            if (is_q4k_soa) return w64 ? &eng->p_mv_q4_k_soa_w64[ms] : &eng->p_mv_q4_k_soa[ms];
            return w64 ? &eng->p_mv_q4_k_w64[ms] : &eng->p_mv_q4_k[ms];
        case SC_TYPE_Q5_K:   return w64 ? &eng->p_mv_q5_k_w64[ms] : &eng->p_mv_q5_k[ms];
        case SC_TYPE_IQ4_XS: return &eng->p_mv_iq4_xs;
        default:             return NULL;
    }
}

static bool mat_needs_q8_1(uint32_t type) {
    return type == SC_TYPE_Q8_0 || type == SC_TYPE_Q4_K || type == SC_TYPE_Q5_K || type == SC_TYPE_IQ4_XS;
}

static void cmd_matvec_rows(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    const sc_gpu_mat_t *mat,
    uint32_t            row_start,
    uint32_t            row_count,
    VkDeviceAddress     x_f32,
    VkDeviceAddress     x_q8,
    VkDeviceAddress     y_f32,
    uint32_t            M,
    uint32_t            accum,
    float               scale
) {
    VkDeviceAddress x_use = x_f32;
    if (mat_needs_q8_1(mat->type)) {
        if (x_q8 == 0) {
            cmd_quant_q8_1(eng, cmd, x_f32, eng->bda_tmp_q8, mat->ne0, M);
            sc_vk_cmd_barrier_compute(cmd);
            x_use = eng->bda_tmp_q8;
        } else {
            x_use = x_q8;
        }
    }
    uint64_t w_bda;
    uint32_t pad = 0U;
    if (mat->is_q8_soa) {
        uint32_t q8_nb = mat->ne0 >> 5U;
        w_bda = mat->bda + (uint64_t)row_start * (uint64_t)q8_nb * 32ULL;
        pad   = mat->ne1 * 16U - row_start * 15U;
    } else if (mat->is_q4k_soa) {
        uint32_t q4_nb = mat->ne0 >> 8U;
        w_bda = mat->bda + (uint64_t)row_start * (uint64_t)q4_nb * 128ULL;
        pad   = mat->ne1 * 8U - row_start * 7U;
    } else {
        w_bda = mat->bda + (uint64_t)row_start * mat->row_bytes;
    }
    if (M > SC_MAX_BATCH_GPU) {
        if (!eng->burst_cap_active && !eng->eval_logits_cb && M >= 130U && M <= SC_PF_SUB && (mat->ne0 & 127U) == 0U &&
            (mat->type == SC_TYPE_Q8_0 || mat->type == SC_TYPE_Q4_K) &&
            !(getenv("SC_NO_DP4A_GEMM") && getenv("SC_NO_DP4A_GEMM")[0] == '1')) {
            uint32_t op = (mat->type == SC_TYPE_Q4_K) ? (mat->is_q4k_soa ? 1U : 3U) : (mat->is_q8_soa ? 0U : 2U);
            pc_matvec_t pc = {
                .w_bda = w_bda,
                .x_bda = x_use,
                .y_bda = y_f32,
                .N     = row_count,
                .K     = mat->ne0,
                .M     = M,
                .accum = accum,
                .scale = scale,
                .pad   = pad
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_gemm_dp4a[op], &pc, (row_count + 63U) / 64U, (M + 63U) / 64U, 1U);
            return;
        }
        if (mat->type == SC_TYPE_Q4_K && M <= SC_PF_SUB &&
            (mat->ne0 == 2048U || (mat->ne0 == 4096U && eng->vk.max_subgroup_size >= 64U))) {
            bool w64 = (mat->ne0 == 4096U);
            const sc_vk_pipeline_t *pg = mat->is_q4k_soa
                ? (w64 ? &eng->p_gemm_q4_k_soa_lds_w64 : &eng->p_gemm_q4_k_soa_lds)
                : (w64 ? &eng->p_gemm_q4_k_lds_w64     : &eng->p_gemm_q4_k_lds);
            pc_matvec_t pc = {
                .w_bda = w_bda,
                .x_bda = x_use,
                .y_bda = y_f32,
                .N     = row_count,
                .K     = mat->ne0,
                .M     = M,
                .accum = accum,
                .scale = scale,
                .pad   = pad
            };
            uint32_t rows_per_wg = w64 ? 8U : 16U;
            uint32_t gx = (row_count + rows_per_wg - 1U) / rows_per_wg;
            sc_vk_cmd_dispatch(cmd, pg, &pc, gx, 1U, 1U);
            return;
        }
        if (mat->type == SC_TYPE_Q8_0 && M <= SC_PF_SUB &&
            mat->ne0 >= 2048U && (mat->ne0 % 2048U) == 0U && eng->vk.max_subgroup_size >= 64U) {
            pc_matvec_t pc = {
                .w_bda = w_bda,
                .x_bda = x_use,
                .y_bda = y_f32,
                .N     = row_count,
                .K     = mat->ne0,
                .M     = M,
                .accum = accum,
                .scale = scale,
                .pad   = pad
            };
            uint32_t gx = (row_count + 7U) / 8U;
            uint32_t gy = (M + 31U) / 32U;
            sc_vk_cmd_dispatch(cmd, &eng->p_gemm_q8_0_lds_w64, &pc, gx, gy, 1U);
            return;
        }
        if ((mat->type == SC_TYPE_Q4_K || mat->type == SC_TYPE_Q8_0) && M <= SC_PF_SUB) {
            const uint64_t x_stride = (uint64_t)(mat->ne0 >> 5U) * 36ULL;
            const uint64_t y_stride = (uint64_t)row_count * 4ULL;
            for (uint32_t m0 = 0U; m0 < M; m0 += 64U) {
                uint32_t sm = M - m0;
                if (sm > 64U) sm = 64U;
                bool w64 = (eng->vk.max_subgroup_size >= 64U) &&
                           ((mat->type == SC_TYPE_Q4_K) ? (mat->ne0 >= 4096U) : (mat->ne0 >= 2048U));
                bool m64 = (sm > 16U);
                const sc_vk_pipeline_t *pg;
                if (m64) {
                    pg = (mat->type == SC_TYPE_Q4_K)
                        ? (mat->is_q4k_soa
                            ? (w64 ? &eng->p_gemm_q4_k_soa_m64_w64 : &eng->p_gemm_q4_k_soa_m64)
                            : (w64 ? &eng->p_gemm_q4_k_m64_w64     : &eng->p_gemm_q4_k_m64))
                        : (w64 ? &eng->p_gemm_q8_0_m64_w64 : &eng->p_gemm_q8_0_m64);
                } else {
                    pg = (mat->type == SC_TYPE_Q4_K)
                        ? (mat->is_q4k_soa
                            ? (w64 ? &eng->p_gemm_q4_k_soa_w64 : &eng->p_gemm_q4_k_soa)
                            : (w64 ? &eng->p_gemm_q4_k_w64     : &eng->p_gemm_q4_k))
                        : (w64 ? &eng->p_gemm_q8_0_w64 : &eng->p_gemm_q8_0);
                }
                pc_matvec_t pc = {
                    .w_bda = w_bda,
                    .x_bda = x_use + (uint64_t)m0 * x_stride,
                    .y_bda = y_f32 + (uint64_t)m0 * y_stride,
                    .N     = row_count,
                    .K     = mat->ne0,
                    .M     = sm,
                    .accum = accum,
                    .scale = scale,
                    .pad   = pad
                };
                uint32_t rows_per_wg = m64 ? SC_PF_GEMM_RPT : (128U / (pg->subgroup_size ? pg->subgroup_size : 32U));
                uint32_t gx = (row_count + rows_per_wg - 1U) / rows_per_wg;
                sc_vk_cmd_dispatch(cmd, pg, &pc, gx, 1U, 1U);
            }
            return;
        }
        if (mat->type == SC_TYPE_F32 && M <= SC_PF_SUB) {
            const uint64_t x_stride = (uint64_t)mat->ne0 * 4ULL;
            const uint64_t y_stride = (uint64_t)row_count * 4ULL;
            for (uint32_t m0 = 0U; m0 < M; m0 += 64U) {
                uint32_t sm = M - m0;
                if (sm > 64U) sm = 64U;
                pc_matvec_t pc = {
                    .w_bda = w_bda,
                    .x_bda = x_use + (uint64_t)m0 * x_stride,
                    .y_bda = y_f32 + (uint64_t)m0 * y_stride,
                    .N     = row_count,
                    .K     = mat->ne0,
                    .M     = sm,
                    .accum = accum,
                    .scale = scale,
                    .pad   = pad
                };
                if (sm <= 8U && eng->p_gemm_f32_m8.pipeline != VK_NULL_HANDLE) {
                    uint32_t sg8 = eng->p_gemm_f32_m8.subgroup_size ? eng->p_gemm_f32_m8.subgroup_size : 32U;
                    uint32_t rpw8 = 128U / sg8;
                    sc_vk_cmd_dispatch(cmd, &eng->p_gemm_f32_m8, &pc, (row_count + rpw8 - 1U) / rpw8, 1U, 1U);
                } else {
                    sc_vk_cmd_dispatch(cmd, &eng->p_gemm_f32_m64, &pc, row_count, 1U, 1U);
                }
            }
            return;
        }
        const uint64_t x_stride = mat_needs_q8_1(mat->type)
                                ? ((uint64_t)(mat->ne0 >> 5U) * 36ULL)
                                : ((uint64_t)mat->ne0 * 4ULL);
        const uint64_t y_stride = (uint64_t)row_count * 4ULL;
        for (uint32_t m0 = 0U; m0 < M; m0 += SC_MAX_BATCH_GPU) {
            uint32_t sm = M - m0;
            if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
            cmd_matvec_rows(eng, cmd, mat, row_start, row_count,
                            mat_needs_q8_1(mat->type) ? 0ULL : (x_use + (uint64_t)m0 * x_stride),
                            mat_needs_q8_1(mat->type) ? (x_use + (uint64_t)m0 * x_stride) : 0ULL,
                            y_f32 + (uint64_t)m0 * y_stride, sm, accum, scale);
        }
        return;
    }
    const sc_vk_pipeline_t *p = matvec_pipe(eng, mat->type, mat->is_q4k_soa, M, mat->ne0);
    pc_matvec_t pc = {
        .w_bda = w_bda,
        .x_bda = x_use,
        .y_bda = y_f32,
        .N     = row_count,
        .K     = mat->ne0,
        .M     = M,
        .accum = accum,
        .scale = scale,
        .pad   = pad
    };
    uint32_t rows_per_wg = 128U / (p->subgroup_size ? p->subgroup_size : 32U);
    uint32_t gx = (row_count + rows_per_wg - 1U) / rows_per_wg;
    sc_vk_cmd_dispatch(cmd, p, &pc, gx, 1U, 1U);
}

static void cmd_matvec(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    const sc_gpu_mat_t *mat,
    VkDeviceAddress     x_f32,
    VkDeviceAddress     x_q8,
    VkDeviceAddress     y_f32,
    uint32_t            M,
    uint32_t            accum,
    float               scale
) {
    cmd_matvec_rows(eng, cmd, mat, 0U, mat->ne1, x_f32, x_q8, y_f32, M, accum, scale);
}

static void emit_idx_k_proj_ring(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    const sc_gpu_mat_t *mat,
    VkDeviceAddress     x_f32,
    VkDeviceAddress     x_q8,
    VkDeviceAddress     idx_raw_bda,
    uint32_t            key_len,
    uint32_t            pos,
    uint32_t            M
) {
    const uint64_t row_b = (uint64_t)key_len * 4ULL;
    const uint32_t off   = pos & SC_IDX_RAW_RING_MASK;
    if (off + M <= SC_IDX_RAW_RING) {
        cmd_matvec(eng, cmd, mat, x_f32, x_q8, idx_raw_bda + (uint64_t)off * row_b, M, 0U, 1.0f);
        return;
    }
    const uint32_t n0 = SC_IDX_RAW_RING - off;
    const uint32_t n1 = M - n0;
    const uint64_t xf_step = (uint64_t)mat->ne0 * 4ULL;
    const uint64_t xq_step = (uint64_t)(mat->ne0 >> 5U) * 36ULL;
    cmd_matvec(eng, cmd, mat, x_f32, x_q8, idx_raw_bda + (uint64_t)off * row_b, n0, 0U, 1.0f);
    cmd_matvec(eng, cmd, mat,
               x_f32 ? (x_f32 + (uint64_t)n0 * xf_step) : 0ULL,
               x_q8  ? (x_q8  + (uint64_t)n0 * xq_step) : 0ULL,
               idx_raw_bda, n1, 0U, 1.0f);
}

static void cmd_argmax_stage2_vals(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           M,
    uint32_t           vocab,
    VkDeviceAddress    logits_bda,
    bool               write_regret,
    bool               write_margin
) {
    const bool write_vals = write_regret || write_margin;
    sc_vk_cmd_barrier_compute(cmd);
    pc_argmax_t pa1 = {
        .a_bda  = eng->bda_argmax_val,
        .b_bda  = eng->bda_argmax_idx,
        .c_bda  = eng->rb_argmax_bda,
        .d_bda  = (write_regret && logits_bda != 0ULL) ? logits_bda : 0ULL,
        .e_bda  = write_vals ? eng->rb_argmax_vals_bda : 0ULL,
        .f_bda  = write_regret ? eng->bar_asd_draft_bda : 0ULL,
        .vocab  = vocab,
        .r0_len = write_vals ? SC_SPEC_MAX_VERIFY_M : 0U,
        .mode   = 1U
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_argmax, &pa1, 1U, M, 1U);
}

static void cmd_argmax_stage2_ex(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           M,
    uint32_t           vocab,
    VkDeviceAddress    logits_bda,
    bool               write_regret
) {
    cmd_argmax_stage2_vals(eng, cmd, M, vocab, logits_bda, write_regret, false);
}

static void cmd_argmax_logits_bda_ex(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    VkDeviceAddress    logits_bda,
    uint32_t           M,
    uint32_t           vocab,
    uint32_t           r0_len,
    uint32_t           r1_start,
    uint32_t           r1_len,
    bool               write_regret
) {
    sc_vk_cmd_barrier_compute(cmd);
    pc_argmax_t pa0 = {
        .a_bda    = logits_bda,
        .b_bda    = eng->bda_argmax_val,
        .c_bda    = eng->bda_argmax_idx,
        .vocab    = vocab,
        .r0_len   = r0_len,
        .r1_start = r1_start,
        .r1_len   = r1_len,
        .mode     = 0U
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_argmax, &pa0, 256U, M, 1U);
    cmd_argmax_stage2_ex(eng, cmd, M, vocab, logits_bda, write_regret);
}

static void cmd_argmax_logits(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           M,
    uint32_t           vocab,
    uint32_t           r0_len,
    uint32_t           r1_start,
    uint32_t           r1_len
) {
    cmd_argmax_logits_bda_ex(eng, cmd, eng->rb_logits_bda, M, vocab, r0_len, r1_start, r1_len, false);
}

static void cmd_argmax_logits_margin(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           M,
    uint32_t           vocab,
    uint32_t           r0_len,
    uint32_t           r1_start,
    uint32_t           r1_len
) {
    sc_vk_cmd_barrier_compute(cmd);
    pc_argmax_t pa0 = {
        .a_bda    = eng->rb_logits_bda,
        .b_bda    = eng->bda_argmax_val,
        .c_bda    = eng->bda_argmax_idx,
        .vocab    = vocab,
        .r0_len   = r0_len,
        .r1_start = r1_start,
        .r1_len   = r1_len,
        .mode     = 0U
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_argmax, &pa0, 256U, M, 1U);
    cmd_argmax_stage2_vals(eng, cmd, M, vocab, 0ULL, false, true);
}

static inline bool lm_head_supports_fused_argmax(uint32_t type) {
    return type == SC_TYPE_Q4_K || type == SC_TYPE_Q5_K;
}

static void cmd_lm_lora_compute_z(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    VkDeviceAddress    x_f32,
    uint32_t           M
) {
    if (!eng->lm_lora_loaded || M == 0U) return;
    pc_lm_lora_t pc = {
        .a_bda = eng->lm_lora_a_bda,
        .b_bda = eng->lm_lora_b_bda,
        .x_bda = x_f32,
        .z_bda = eng->lm_lora_z_bda,
        .y_bda = 0ULL,
        .N     = eng->lm_lora_vocab,
        .K     = eng->lm_lora_hidden,
        .R     = eng->lm_lora_rank,
        .M     = M,
        .mode  = 0U,
        .scale = eng->lm_lora_scale
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_lm_lora_add, &pc, eng->lm_lora_rank, M, 1U);
}

static void cmd_lm_lora_add_y(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    VkDeviceAddress    y_f32,
    uint32_t           M
) {
    if (!eng->lm_lora_loaded || M == 0U) return;
    pc_lm_lora_t pc = {
        .a_bda = eng->lm_lora_a_bda,
        .b_bda = eng->lm_lora_b_bda,
        .x_bda = 0ULL,
        .z_bda = eng->lm_lora_z_bda,
        .y_bda = y_f32,
        .N     = eng->lm_lora_vocab,
        .K     = eng->lm_lora_hidden,
        .R     = eng->lm_lora_rank,
        .M     = M,
        .mode  = 1U,
        .scale = eng->lm_lora_scale
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_lm_lora_add, &pc, (eng->lm_lora_vocab + 255U) >> 8U, M, 1U);
}

static void cmd_attn_lora_qkv(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           il,
    VkDeviceAddress    x_f32,
    VkDeviceAddress    q_out,
    VkDeviceAddress    k_out,
    VkDeviceAddress    v_out,
    uint32_t           M
) {
    if (!eng->attn_lora_loaded || il >= SC_N_LAYERS || M == 0U || M > SC_PF_SUB) return;
    const sc_attn_lora_layer_t *al = &eng->attn_lora[il];
    const VkDeviceAddress ys[3] = { q_out, k_out, v_out };
    bool any = false;
    for (uint32_t p = 0U; p < 3U; ++p) {
        const sc_attn_lora_proj_t *pr = &al->p[p];
        if (!pr->a_bda) continue;
        pc_lm_lora_t pc = {
            .a_bda = pr->a_bda, .b_bda = pr->b_bda,
            .x_bda = x_f32, .z_bda = eng->attn_lora_z_bda[p], .y_bda = ys[p],
            .N = pr->N, .K = pr->K, .R = pr->R, .M = M, .mode = 0U,
            .scale = eng->attn_lora_scale
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_lora_add_f16, &pc, pr->R, M, 1U);
        any = true;
    }
    if (!any) return;
    sc_vk_cmd_barrier_compute(cmd);
    for (uint32_t p = 0U; p < 3U; ++p) {
        const sc_attn_lora_proj_t *pr = &al->p[p];
        if (!pr->a_bda) continue;
        pc_lm_lora_t pc = {
            .a_bda = pr->a_bda, .b_bda = pr->b_bda,
            .x_bda = x_f32, .z_bda = eng->attn_lora_z_bda[p], .y_bda = ys[p],
            .N = pr->N, .K = pr->K, .R = pr->R, .M = M, .mode = 1U,
            .scale = eng->attn_lora_scale
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_lora_add_f16, &pc, (pr->N + 255U) >> 8U, (M + 7U) >> 3U, 1U);
    }
    sc_vk_cmd_barrier_compute(cmd);
}

static void cmd_attn_lora_o(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           il,
    VkDeviceAddress    x_f32,
    VkDeviceAddress    y_out,
    uint32_t           M
) {
    if (!eng->attn_lora_loaded || il >= SC_N_LAYERS || M == 0U || M > SC_PF_SUB) return;
    const sc_attn_lora_proj_t *pr = &eng->attn_lora[il].p[3];
    if (!pr->a_bda) return;
    pc_lm_lora_t pc = {
        .a_bda = pr->a_bda, .b_bda = pr->b_bda,
        .x_bda = x_f32, .z_bda = eng->attn_lora_z_bda[0], .y_bda = y_out,
        .N = pr->N, .K = pr->K, .R = pr->R, .M = M, .mode = 0U,
        .scale = eng->attn_lora_scale
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_lora_add_f16, &pc, pr->R, M, 1U);
    sc_vk_cmd_barrier_compute(cmd);
    pc.mode = 1U;
    sc_vk_cmd_dispatch(cmd, &eng->p_lora_add_f16, &pc, (pr->N + 255U) >> 8U, (M + 7U) >> 3U, 1U);
}

static void cmd_lm_head_argmax_q4k_ex(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    const sc_gpu_mat_t *mat,
    VkDeviceAddress     x_q8,
    uint32_t            M,
    uint32_t            r0_len,
    uint32_t            r1_start,
    uint32_t            r1_len,
    const int32_t       draft_ids[4],
    bool                write_regret,
    bool                use_lora
) {
    const uint32_t ms = m_spec_idx(M);
    const bool w64 = (mat->ne0 >= 4096U) && (eng->vk.max_subgroup_size >= 64U);
    const bool lr  = use_lora && eng->lm_lora_loaded;
    const sc_vk_pipeline_t *p = lr
        ? ((mat->type == SC_TYPE_Q5_K)
            ? (w64 ? &eng->p_lm_argmax_q5k_w64_lora[ms]     : &eng->p_lm_argmax_q5k_lora[ms])
            : (mat->is_q4k_soa
                ? (w64 ? &eng->p_lm_argmax_q4k_soa_w64_lora[ms] : &eng->p_lm_argmax_q4k_soa_lora[ms])
                : (w64 ? &eng->p_lm_argmax_q4k_w64_lora[ms]     : &eng->p_lm_argmax_q4k_lora[ms])))
        : ((mat->type == SC_TYPE_Q5_K)
            ? (w64 ? &eng->p_lm_argmax_q5k_w64[ms]     : &eng->p_lm_argmax_q5k[ms])
            : (mat->is_q4k_soa
                ? (w64 ? &eng->p_lm_argmax_q4k_soa_w64[ms] : &eng->p_lm_argmax_q4k_soa[ms])
                : (w64 ? &eng->p_lm_argmax_q4k_w64[ms]     : &eng->p_lm_argmax_q4k[ms])));
    pc_lm_argmax_t plm = {
        .w_bda         = mat->bda,
        .x_bda         = x_q8,
        .pval_bda      = eng->bda_argmax_val,
        .pidx_bda      = eng->bda_argmax_idx,
        .dval_bda      = write_regret ? (eng->rb_argmax_vals_bda + (uint64_t)SC_SPEC_MAX_VERIFY_M * sizeof(float)) : 0ULL,
        .N             = mat->ne1,
        .K             = mat->ne0,
        .M             = M,
        .r0_len        = r0_len,
        .r1_start      = r1_start,
        .r1_len        = r1_len,
        .d0            = (write_regret && draft_ids) ? draft_ids[0] : -1,
        .d1            = (write_regret && draft_ids) ? draft_ids[1] : -1,
        .d2            = (write_regret && draft_ids) ? draft_ids[2] : -1,
        .d3            = (write_regret && draft_ids) ? draft_ids[3] : -1,
        .lora_desc_bda = lr ? eng->lm_lora_desc_bda : 0ULL
    };
    sc_vk_cmd_dispatch(cmd, p, &plm, 256U, 1U, 1U);
    cmd_argmax_stage2_ex(eng, cmd, M, mat->ne1, 0ULL, write_regret);
}

static void cmd_lm_head_argmax_q4k_margin(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    const sc_gpu_mat_t *mat,
    VkDeviceAddress     x_q8,
    uint32_t            M,
    uint32_t            r0_len,
    uint32_t            r1_start,
    uint32_t            r1_len,
    bool                use_lora
) {
    const uint32_t ms = m_spec_idx(M);
    const bool w64 = (mat->ne0 >= 4096U) && (eng->vk.max_subgroup_size >= 64U);
    const bool lr  = use_lora && eng->lm_lora_loaded;
    const sc_vk_pipeline_t *p = lr
        ? ((mat->type == SC_TYPE_Q5_K)
            ? (w64 ? &eng->p_lm_argmax_q5k_w64_lora[ms]     : &eng->p_lm_argmax_q5k_lora[ms])
            : (mat->is_q4k_soa
                ? (w64 ? &eng->p_lm_argmax_q4k_soa_w64_lora[ms] : &eng->p_lm_argmax_q4k_soa_lora[ms])
                : (w64 ? &eng->p_lm_argmax_q4k_w64_lora[ms]     : &eng->p_lm_argmax_q4k_lora[ms])))
        : ((mat->type == SC_TYPE_Q5_K)
            ? (w64 ? &eng->p_lm_argmax_q5k_w64[ms]     : &eng->p_lm_argmax_q5k[ms])
            : (mat->is_q4k_soa
                ? (w64 ? &eng->p_lm_argmax_q4k_soa_w64[ms] : &eng->p_lm_argmax_q4k_soa[ms])
                : (w64 ? &eng->p_lm_argmax_q4k_w64[ms]     : &eng->p_lm_argmax_q4k[ms])));
    pc_lm_argmax_t plm = {
        .w_bda         = mat->bda,
        .x_bda         = x_q8,
        .pval_bda      = eng->bda_argmax_val,
        .pidx_bda      = eng->bda_argmax_idx,
        .dval_bda      = 0ULL,
        .N             = mat->ne1,
        .K             = mat->ne0,
        .M             = M,
        .r0_len        = r0_len,
        .r1_start      = r1_start,
        .r1_len        = r1_len,
        .d0            = -1,
        .d1            = -1,
        .d2            = -1,
        .d3            = -1,
        .lora_desc_bda = lr ? eng->lm_lora_desc_bda : 0ULL
    };
    sc_vk_cmd_dispatch(cmd, p, &plm, 256U, 1U, 1U);
    cmd_argmax_stage2_vals(eng, cmd, M, mat->ne1, 0ULL, false, true);
}

static void cmd_lm_head_argmax_q4k(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    const sc_gpu_mat_t *mat,
    VkDeviceAddress     x_q8,
    uint32_t            M,
    uint32_t            r0_len,
    uint32_t            r1_start,
    uint32_t            r1_len
) {
    cmd_lm_head_argmax_q4k_ex(eng, cmd, mat, x_q8, M, r0_len, r1_start, r1_len, NULL, false, false);
}

static bool prep_asd_regret_inputs(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       lm_M,
    int32_t        d_ids[4]
) {
    d_ids[0] = d_ids[1] = d_ids[2] = d_ids[3] = -1;
    if (lm_M <= 1U || lm_M > SC_SPEC_MAX_VERIFY_M) return false;
    for (uint32_t m = 0U; m < lm_M; ++m) {
        int32_t dt = (m + 1U < lm_M) ? tokens[m + 1U] : -1;
        if (m < 4U) d_ids[m] = dt;
        eng->bar_asd_draft_ptr[m]                     = dt;
        eng->rb_argmax_vals[m]                        = -1e30f;
        eng->rb_argmax_vals[SC_SPEC_MAX_VERIFY_M + m] = -1e30f;
    }
    return true;
}

static uint64_t prep_topk_inputs(
    sc_engine_t         *eng,
    const int32_t       *tokens,
    uint32_t             lm_M,
    const sc_topk_req_t *req,
    uint32_t             n_extra_m1,
    int32_t              pe_out[3],
    int32_t              d_ids[4],
    bool                *out_has_pen,
    bool                *out_has_draft
) {
    pe_out[0] = pe_out[1] = pe_out[2] = -1;
    d_ids[0] = d_ids[1] = d_ids[2] = d_ids[3] = -1;
    const sc_spec_sample_params_t *sp = req->sp;
    const bool has_pen = (sp->repeat_penalty > 1.0f || sp->presence_penalty > 0.0f);
    const uint32_t pen_words = (eng->hp.vocab_size + 31U) >> 5U;
    uint64_t pen_bits_bda = 0ULL;

    if (has_pen && eng->bar_pen_bits_ptr) {
        if (req->pen_bits) {
            memcpy(eng->bar_pen_bits_ptr, req->pen_bits, (size_t)pen_words * sizeof(uint32_t));
            pen_bits_bda = eng->bar_pen_bits_bda;
        } else if (n_extra_m1 > 0U && req->pen_extra) {
            memset(eng->bar_pen_bits_ptr, 0, (size_t)pen_words * sizeof(uint32_t));
            pen_bits_bda = eng->bar_pen_bits_bda;
        }
        if (n_extra_m1 > 0U && req->pen_extra && pen_bits_bda != 0ULL) {
            for (uint32_t k = 0U; k < n_extra_m1; ++k) {
                int32_t t = req->pen_extra[k];
                if (t >= 0 && (uint32_t)t < eng->hp.vocab_size) {
                    eng->bar_pen_bits_ptr[(uint32_t)t >> 5U] |= (1U << ((uint32_t)t & 31U));
                }
            }
        }
    }
    if (has_pen && req->pen_extra && n_extra_m1 == 0U && lm_M > 1U) {
        for (uint32_t j = 0U; j + 1U < lm_M; ++j) {
            int32_t pe = req->pen_extra[j];
            if (j < 3U) pe_out[j] = pe;
            if (eng->bar_pen_extra_ptr && j < SC_SPEC_MAX_VERIFY_M) {
                eng->bar_pen_extra_ptr[j] = pe;
            }
        }
    } else if (eng->bar_pen_extra_ptr) {
        for (uint32_t j = 0U; j < lm_M && j < SC_SPEC_MAX_VERIFY_M; ++j) {
            eng->bar_pen_extra_ptr[j] = -1;
        }
    }

    bool has_draft = false;
    if (tokens != NULL && lm_M > 1U) {
        for (uint32_t m = 0U; m < lm_M; ++m) {
            int32_t dt = (m + 1U < lm_M) ? tokens[m + 1U] : -1;
            if (m < 4U) d_ids[m] = dt;
            if (eng->bar_asd_draft_ptr) eng->bar_asd_draft_ptr[m] = dt;
            eng->rb_topk_dval[m] = -FLT_MAX;
            if (dt >= 0) has_draft = true;
        }
    } else {
        for (uint32_t m = 0U; m < lm_M; ++m) {
            eng->rb_topk_dval[m] = -FLT_MAX;
        }
    }
    if (out_has_pen)   *out_has_pen   = has_pen;
    if (out_has_draft) *out_has_draft = has_draft;
    return pen_bits_bda;
}

static void cmd_topk_stage2(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           M,
    uint32_t           vocab,
    uint32_t           top_k,
    bool               has_draft
) {
    sc_vk_cmd_barrier_compute(cmd);
    pc_topk_reduce_t p1 = {
        .a_bda = eng->bda_topk_val,
        .b_bda = eng->bda_topk_idx,
        .c_bda = eng->bda_topk_mzd,
        .d_bda = eng->rb_topk_bda,
        .e_bda = has_draft ? eng->rb_topk_dval_bda : 0ULL,
        .vocab = vocab,
        .top_k = (top_k > 0U && top_k <= SC_GPU_TOPK_MAX) ? top_k : SC_GPU_TOPK_MAX,
        .mode  = 1U
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_topk_reduce, &p1, M, 1U, 1U);
}

static void cmd_lm_head_topk_q4k(
    const sc_engine_t             *eng,
    VkCommandBuffer                cmd,
    const sc_gpu_mat_t            *mat,
    VkDeviceAddress                x_q8,
    uint32_t                       M,
    uint32_t                       r0_len,
    uint32_t                       r1_start,
    uint32_t                       r1_len,
    const sc_spec_sample_params_t *sp,
    uint64_t                       pen_bits_bda,
    const int32_t                  pe[3],
    const int32_t                  d_ids[4],
    bool                           has_draft,
    bool                           use_lora
) {
    const uint32_t ms = m_spec_idx(M);
    const bool w64 = (mat->ne0 >= 4096U) && (eng->vk.max_subgroup_size >= 64U);
    const bool lr  = use_lora && eng->lm_lora_loaded;
    const sc_vk_pipeline_t *p = lr
        ? ((mat->type == SC_TYPE_Q5_K)
            ? (w64 ? &eng->p_lm_topk_q5k_w64_lora[ms]     : &eng->p_lm_topk_q5k_lora[ms])
            : (mat->is_q4k_soa
                ? (w64 ? &eng->p_lm_topk_q4k_soa_w64_lora[ms] : &eng->p_lm_topk_q4k_soa_lora[ms])
                : (w64 ? &eng->p_lm_topk_q4k_w64_lora[ms]     : &eng->p_lm_topk_q4k_lora[ms])))
        : ((mat->type == SC_TYPE_Q5_K)
            ? (w64 ? &eng->p_lm_topk_q5k_w64[ms]     : &eng->p_lm_topk_q5k[ms])
            : (mat->is_q4k_soa
                ? (w64 ? &eng->p_lm_topk_q4k_soa_w64[ms] : &eng->p_lm_topk_q4k_soa[ms])
                : (w64 ? &eng->p_lm_topk_q4k_w64[ms]     : &eng->p_lm_topk_q4k[ms])));
    pc_lm_topk_t plm = {
        .w_bda            = mat->bda,
        .x_bda            = x_q8,
        .pval_bda         = eng->bda_topk_val,
        .pidx_bda         = eng->bda_topk_idx,
        .pmzd_bda         = eng->bda_topk_mzd,
        .pen_bits_bda     = pen_bits_bda,
        .dval_bda         = has_draft ? eng->rb_topk_dval_bda : 0ULL,
        .N                = mat->ne1,
        .K                = mat->ne0,
        .M                = M,
        .r0_len           = r0_len,
        .r1_start         = r1_start,
        .r1_len           = r1_len,
        .inv_temp         = (sp->temperature > 0.0f) ? (1.0f / sp->temperature) : 0.0f,
        .repeat_penalty   = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f,
        .presence_penalty = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f,
        .pe0              = pe[0],
        .pe1              = pe[1],
        .pe2              = pe[2],
        .d0               = has_draft ? d_ids[0] : -1,
        .d1               = has_draft ? d_ids[1] : -1,
        .d2               = has_draft ? d_ids[2] : -1,
        .d3               = has_draft ? d_ids[3] : -1,
        .lora_desc_bda    = lr ? eng->lm_lora_desc_bda : 0ULL
    };
    sc_vk_cmd_dispatch(cmd, p, &plm, 256U, 1U, 1U);
    cmd_topk_stage2(eng, cmd, M, mat->ne1, (sp->top_k > 0) ? (uint32_t)sp->top_k : SC_GPU_TOPK_MAX, has_draft);
}

static void cmd_topk_logits_bda(
    const sc_engine_t             *eng,
    VkCommandBuffer                cmd,
    VkDeviceAddress                logits_bda,
    uint32_t                       M,
    uint32_t                       vocab,
    uint32_t                       r0_len,
    uint32_t                       r1_start,
    uint32_t                       r1_len,
    const sc_spec_sample_params_t *sp,
    uint64_t                       pen_bits_bda,
    bool                           use_pen_extra,
    bool                           has_draft
) {
    sc_vk_cmd_barrier_compute(cmd);
    pc_topk_reduce_t p0 = {
        .a_bda            = logits_bda,
        .b_bda            = eng->bda_topk_val,
        .c_bda            = eng->bda_topk_idx,
        .d_bda            = eng->bda_topk_mzd,
        .e_bda            = pen_bits_bda,
        .f_bda            = use_pen_extra ? eng->bar_pen_extra_bda : 0ULL,
        .g_bda            = has_draft ? eng->rb_topk_dval_bda : 0ULL,
        .h_bda            = has_draft ? eng->bar_asd_draft_bda : 0ULL,
        .vocab            = vocab,
        .r0_len           = r0_len,
        .r1_start         = r1_start,
        .r1_len           = r1_len,
        .top_k            = (sp->top_k > 0) ? (uint32_t)sp->top_k : SC_GPU_TOPK_MAX,
        .mode             = 0U,
        .inv_temp         = (sp->temperature > 0.0f) ? (1.0f / sp->temperature) : 0.0f,
        .repeat_penalty   = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f,
        .presence_penalty = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_topk_reduce, &p0, 256U, M, 1U);
    cmd_topk_stage2(eng, cmd, M, vocab, p0.top_k, has_draft);
}

static void readback_argmax_results(
    const sc_engine_t *eng,
    uint32_t           lm_M,
    bool               argmax_top3,
    int32_t           *out_argmax_ids,
    float             *out_regrets
) {
    if (argmax_top3) {
        memcpy(out_argmax_ids, eng->rb_argmax, (size_t)lm_M * 3U * sizeof(int32_t));
    } else {
        for (uint32_t m = 0U; m < lm_M; ++m) {
            out_argmax_ids[m] = eng->rb_argmax[m * 3U];
        }
    }
    if (out_regrets != NULL && lm_M > 1U && lm_M <= SC_SPEC_MAX_VERIFY_M) {
        for (uint32_t m = 0U; m + 1U < lm_M; ++m) {
            float t1 = eng->rb_argmax_vals[m];
            float dv = eng->rb_argmax_vals[SC_SPEC_MAX_VERIFY_M + m];
            out_regrets[m] = (dv > -1e29f) ? ((t1 > dv) ? (t1 - dv) : 0.0f) : 1e30f;
        }
    }
}

static void cmd_hc_mix_ex(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    VkDeviceAddress     res_hc,
    VkDeviceAddress     combine_blk_out, /* optional: fuse post-combine(res_hc += 2*sig(inj)*blk) */
    VkDeviceAddress     combine_inj,
    VkDeviceAddress     w_norm,
    const sc_gpu_mat_t *w_down_inj,
    const sc_gpu_mat_t *w_down_only,
    const sc_gpu_mat_t *w_up,
    VkDeviceAddress     out_mixed,
    VkDeviceAddress     out_mixed_q8, /* optional BlockQ8_1 [M, D/32] (0 = skip) */
    VkDeviceAddress     out_inject,   /* 0 if head mix */
    uint32_t            M
) {
    const uint32_t D     = eng->hp.hidden_size;
    const uint32_t hc    = eng->hp.hc_count;
    const uint32_t hc_lr = eng->hp.hc_low_rank;
    const float    eps   = eng->hp.rms_eps;
    const float    inv_hc = 1.0f / (float)hc;

    VkDeviceAddress xn   = eng->bda_b0;
    VkDeviceAddress lo   = eng->bda_b1;
    VkDeviceAddress gate = eng->bda_b2;

    const sc_gpu_mat_t *wd = w_down_inj ? w_down_inj : w_down_only;
    const bool wd_q8 = mat_needs_q8_1(wd->type);
    const bool wu_q8 = mat_needs_q8_1(w_up->type);
    const uint32_t down_rows = (w_down_inj && out_inject != 0ULL) ? (hc_lr + hc) : hc_lr;

    /* 1. Grouped RMSNorm (+ fused inline post-combine & BlockQ8_1 quantize!) */
    VkDeviceAddress xn_q8 = wd_q8 ? eng->bda_tmp_q8 : 0ULL;
    if (combine_blk_out != 0ULL && combine_inj != 0ULL) {
        pc_hc_combine_norm_t pcn = {
            .res_hc_bda  = res_hc,
            .blk_out_bda = combine_blk_out,
            .inj_bda     = combine_inj,
            .w_norm_bda  = w_norm,
            .xn_bda      = xn,
            .xn_q8_bda   = xn_q8,
            .D = D, .hc = hc, .M = M, .eps = eps
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_hc_combine_norm, &pcn, hc * M, 1U, 1U);
    } else {
        pc_hc_t pc0 = { res_hc, w_norm, xn_q8, xn, D, hc, M, wd_q8 ? 5U : 0U, eps, 0U };
        sc_vk_cmd_dispatch(cmd, &eng->p_hc, &pc0, hc * M, 1U, 1U);
    }
    sc_vk_cmd_barrier_compute(cmd);

    /* 2. Single combined matvec for hc_down (+ hc_inject when present) with scale = 1/hc */
    cmd_matvec_rows(eng, cmd, wd, 0U, down_rows, xn, xn_q8, lo, M, 0U, inv_hc);
    sc_vk_cmd_barrier_compute(cmd);

    /* 3. Fused SiLU(lo) + inject + W_up(Q8_0 SOA, 0 dead lanes) + Pre-gated mean + Q8_1 in ONE dispatch! */
    if (hc_lr == 256U && (D & 31U) == 0U && hc <= 4U && M <= SC_PF_SUB) {
        bool up_q8  = (w_up->type == SC_TYPE_Q8_0 && w_up->is_q8_soa);
        bool up_q4k = (w_up->type == SC_TYPE_Q4_K && w_up->is_q4k_soa && M <= SC_MAX_BATCH_GPU);
        if (up_q8 || up_q4k) {
            pc_hc_up_mix_t pum = {
                .lo_bda     = lo,
                .w_up_bda   = w_up->bda,
                .xn_bda     = xn,
                .out_bda    = out_mixed,
                .out_q8_bda = out_mixed_q8,
                .inject_bda = out_inject,
                .D          = D,
                .hc         = hc,
                .M          = M,
                .lo_stride  = down_rows
            };
            const sc_vk_pipeline_t *pup = up_q4k
                ? &eng->p_hc_up_mix_q4k[m_spec_idx(M)]
                : ((M <= SC_MAX_BATCH_GPU) ? &eng->p_hc_up_mix[m_spec_idx(M)] : &eng->p_hc_up_mix_pf);
            sc_vk_cmd_dispatch(cmd, pup, &pum, D >> 5U, 1U, 1U);
            return;
        }
    }

    /* Fallback for non-Q8_0 w_up or non-256 hc_low_rank */
    VkDeviceAddress lo_f32 = eng->bda_b3;
    VkDeviceAddress lo_q8  = wu_q8 ? eng->bda_tmp_q8 : 0ULL;
    pc_hc_t pc6 = { lo, out_inject, lo_q8, lo_f32, hc_lr, hc, M, 6U, eps, down_rows };
    sc_vk_cmd_dispatch(cmd, &eng->p_hc, &pc6, (hc_lr + 127U) / 128U, M, 1U);
    sc_vk_cmd_barrier_compute(cmd);

    cmd_matvec(eng, cmd, w_up, lo_f32, lo_q8, gate, M, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);

    pc_hc_t pc1 = { xn, gate, out_mixed_q8, out_mixed, D, hc, M, 1U, eps, 0U };
    sc_vk_cmd_dispatch(cmd, &eng->p_hc, &pc1, (D + 127U) / 128U, M, 1U);
}

static void cmd_hc_mix(
    const sc_engine_t  *eng,
    VkCommandBuffer     cmd,
    VkDeviceAddress     res_hc,
    VkDeviceAddress     w_norm,
    const sc_gpu_mat_t *w_down_inj,
    const sc_gpu_mat_t *w_down_only,
    const sc_gpu_mat_t *w_up,
    VkDeviceAddress     out_mixed,
    VkDeviceAddress     out_mixed_q8,
    VkDeviceAddress     out_inject,
    uint32_t            M
) {
    cmd_hc_mix_ex(eng, cmd, res_hc, 0ULL, 0ULL, w_norm, w_down_inj, w_down_only, w_up,
                  out_mixed, out_mixed_q8, out_inject, M);
}

/* ---- Staging Slot & Slab Helpers ---- */

static uint8_t *staging_slot_ptr(const sc_engine_t *eng, uint32_t slot) {
    return (uint8_t *)eng->staging_slab.mapped + (size_t)slot * SC_STAGING_SLOT_BYTES;
}

static VkDeviceAddress staging_slot_bda(const sc_engine_t *eng, uint32_t slot) {
    return eng->staging_slab.bda + (uint64_t)slot * SC_STAGING_SLOT_BYTES;
}

static inline uint32_t shadow_exp_class(const sc_engine_t *eng) {
    return (eng && eng->has_q3s) ? 6U : ((eng && eng->has_kbvq) ? 5U : 4U);
}

static inline uint32_t shadow_proj_len(const sc_engine_t *eng, const sc_slice_loc_t *loc) {
    sc_type_traits_t tr = sc_ggml_type_traits(loc->ggml_type);
    if (tr.type_size == 0U) return 0U;
    uint64_t n_elems = ((uint64_t)loc->logical_len / (uint64_t)tr.type_size) * (uint64_t)tr.block_size;
    uint64_t blk_sz  = (eng && eng->has_q3s) ? 112ULL : ((eng && eng->has_kbvq) ? 80ULL : 84ULL);
    return (uint32_t)((n_elems / 256ULL) * blk_sz);
}

static inline int eng_submit_expert_io(
    sc_engine_t    *eng,
    uint32_t        layer,
    uint32_t        eid,
    sc_slice_loc_t  loc[SC_EXP_N_PROJS],
    uint32_t        data_off[SC_EXP_N_PROJS],
    uint32_t        slot_idx,
    uint64_t        user_tag,
    bool            use_q2k
) {
    if (use_q2k && eng->has_hobbit && layer < SC_N_LAYERS && eid < SC_N_EXPERTS) {
        uint32_t parity = eid & 1U;
        uint64_t foff   = eng->hobbit_off[parity][layer][eid];
        if (foff != UINT64_MAX) {
            uint32_t qg = shadow_proj_len(eng, &loc[SC_EXP_GATE]);
            uint32_t qu = shadow_proj_len(eng, &loc[SC_EXP_UP]);
            uint32_t qd = shadow_proj_len(eng, &loc[SC_EXP_DOWN]);
            loc[SC_EXP_GATE].logical_len = qg;
            loc[SC_EXP_UP].logical_len   = qu;
            loc[SC_EXP_DOWN].logical_len = qd;
            data_off[SC_EXP_GATE] = 0U;
            data_off[SC_EXP_UP]   = qg;
            data_off[SC_EXP_DOWN] = qg + qu;
            return sc_io_submit_expert_contig(
                eng->io, eng->hobbit_shard_base + parity, foff, qg + qu + qd,
                staging_slot_ptr(eng, slot_idx), slot_idx, user_tag);
        }
    }
    if (eng->has_expert_stripe && layer < SC_N_LAYERS && eid < SC_N_EXPERTS) {
        uint32_t parity = eid & 1U;
        uint64_t foff   = eng->stripe_off[parity][layer][eid];
        if (foff != UINT64_MAX) {
            uint32_t g_len = loc[SC_EXP_GATE].logical_len;
            uint32_t u_len = loc[SC_EXP_UP].logical_len;
            uint32_t d_len = loc[SC_EXP_DOWN].logical_len;
            data_off[SC_EXP_GATE] = 0U;
            data_off[SC_EXP_UP]   = g_len;
            data_off[SC_EXP_DOWN] = g_len + u_len;
            return sc_io_submit_expert_contig(
                eng->io, eng->stripe_shard_base + parity, foff, g_len + u_len + d_len,
                staging_slot_ptr(eng, slot_idx), slot_idx, user_tag);
        }
    }
    sc_io_expert_layout(loc, NULL, data_off);
    return sc_io_submit_expert(eng->io, loc[0].shard_id, loc,
                               staging_slot_ptr(eng, slot_idx), slot_idx, user_tag);
}

static inline int eng_submit_expert_io_off(
    sc_engine_t    *eng,
    uint32_t        layer,
    uint32_t        eid,
    sc_slice_loc_t  loc[SC_EXP_N_PROJS],
    uint32_t        data_off[SC_EXP_N_PROJS],
    uint32_t        slot_idx,
    uint32_t        slot_off,
    uint64_t        user_tag,
    bool            use_q2k,
    uint32_t       *out_total_len
) {
    uint8_t *dst_ptr = staging_slot_ptr(eng, slot_idx) + slot_off;
    if (use_q2k && eng->has_hobbit && layer < SC_N_LAYERS && eid < SC_N_EXPERTS) {
        uint32_t parity = eid & 1U;
        uint64_t foff   = eng->hobbit_off[parity][layer][eid];
        if (foff != UINT64_MAX) {
            uint32_t qg = shadow_proj_len(eng, &loc[SC_EXP_GATE]);
            uint32_t qu = shadow_proj_len(eng, &loc[SC_EXP_UP]);
            uint32_t qd = shadow_proj_len(eng, &loc[SC_EXP_DOWN]);
            uint32_t tot = qg + qu + qd;
            if ((uint64_t)slot_off + ((tot + 4095ULL) & ~4095ULL) > SC_STAGING_SLOT_BYTES) return SC_IO_EINVAL;
            loc[SC_EXP_GATE].logical_len = qg;
            loc[SC_EXP_UP].logical_len   = qu;
            loc[SC_EXP_DOWN].logical_len = qd;
            data_off[SC_EXP_GATE] = 0U;
            data_off[SC_EXP_UP]   = qg;
            data_off[SC_EXP_DOWN] = qg + qu;
            if (out_total_len) *out_total_len = tot;
            return sc_io_submit_expert_contig(
                eng->io, eng->hobbit_shard_base + parity, foff, tot,
                dst_ptr, slot_idx, user_tag);
        }
    }
    if (eng->has_expert_stripe && layer < SC_N_LAYERS && eid < SC_N_EXPERTS) {
        uint32_t parity = eid & 1U;
        uint64_t foff   = eng->stripe_off[parity][layer][eid];
        if (foff != UINT64_MAX) {
            uint32_t g_len = loc[SC_EXP_GATE].logical_len;
            uint32_t u_len = loc[SC_EXP_UP].logical_len;
            uint32_t d_len = loc[SC_EXP_DOWN].logical_len;
            uint32_t tot   = g_len + u_len + d_len;
            if ((uint64_t)slot_off + ((tot + 4095ULL) & ~4095ULL) > SC_STAGING_SLOT_BYTES) return SC_IO_EINVAL;
            data_off[SC_EXP_GATE] = 0U;
            data_off[SC_EXP_UP]   = g_len;
            data_off[SC_EXP_DOWN] = g_len + u_len;
            if (out_total_len) *out_total_len = tot;
            return sc_io_submit_expert_contig(
                eng->io, eng->stripe_shard_base + parity, foff, tot,
                dst_ptr, slot_idx, user_tag);
        }
    }
    if (slot_off != 0U) return SC_IO_EINVAL;
    uint32_t tot = sc_io_expert_layout(loc, NULL, data_off);
    if (out_total_len) *out_total_len = tot;
    return sc_io_submit_expert(eng->io, loc[0].shard_id, loc,
                               dst_ptr, slot_idx, user_tag);
}

static inline uint32_t eng_expert_est_bytes(
    const sc_engine_t *eng,
    uint32_t           layer,
    uint32_t           eid,
    bool               use_q2k
) {
    uint32_t tot = 0U;
    for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) {
        const sc_slice_loc_t *lc = &eng->gguf->expert_loc[layer][eid][p];
        tot += use_q2k ? shadow_proj_len(eng, lc) : lc->logical_len;
    }
    return tot;
}

static inline int eng_submit_expert_io_split(
    sc_engine_t    *eng,
    uint32_t        layer,
    uint32_t        eid,
    sc_slice_loc_t  loc[SC_EXP_N_PROJS],
    uint32_t        data_off[SC_EXP_N_PROJS],
    uint32_t        slot_idx,
    uint64_t        tag_gu,
    uint64_t        tag_d,
    bool            use_q2k,
    bool           *out_split
) {
    if (out_split) *out_split = false;
    if (!eng->has_exl3 && eng->cfg.split_proj_io && layer < eng->n_trunk && eid < SC_N_EXPERTS) {
        uint32_t parity = eid & 1U;
        bool is_hob = use_q2k && eng->has_hobbit && eng->hobbit_off[parity][layer][eid] != UINT64_MAX;
        bool is_str = !is_hob && eng->has_expert_stripe && eng->stripe_off[parity][layer][eid] != UINT64_MAX;
        if (is_hob || is_str) {
            uint64_t foff  = is_hob ? eng->hobbit_off[parity][layer][eid] : eng->stripe_off[parity][layer][eid];
            uint32_t shard = (is_hob ? eng->hobbit_shard_base : eng->stripe_shard_base) + parity;
            uint32_t g_len = is_hob ? shadow_proj_len(eng, &loc[SC_EXP_GATE]) : loc[SC_EXP_GATE].logical_len;
            uint32_t u_len = is_hob ? shadow_proj_len(eng, &loc[SC_EXP_UP])   : loc[SC_EXP_UP].logical_len;
            uint32_t d_len = is_hob ? shadow_proj_len(eng, &loc[SC_EXP_DOWN]) : loc[SC_EXP_DOWN].logical_len;
            uint32_t gu_len = g_len + u_len;
            if ((foff & 4095ULL) == 0ULL && (gu_len & 4095U) == 0U && (d_len & 4095U) == 0U &&
                gu_len > 0U && d_len > 0U) {
                if (is_hob) {
                    loc[SC_EXP_GATE].logical_len = g_len;
                    loc[SC_EXP_UP].logical_len   = u_len;
                    loc[SC_EXP_DOWN].logical_len = d_len;
                }
                data_off[SC_EXP_GATE] = 0U;
                data_off[SC_EXP_UP]   = g_len;
                data_off[SC_EXP_DOWN] = gu_len;
                uint8_t *slot_ptr = (uint8_t *)staging_slot_ptr(eng, slot_idx);
                int rc = sc_io_submit_expert_contig(eng->io, shard, foff, gu_len, slot_ptr, slot_idx, tag_gu);
                if (rc != SC_IO_OK) return rc;
                rc = sc_io_submit_expert_contig(eng->io, shard, foff + gu_len, d_len, slot_ptr + gu_len, slot_idx, tag_d);
                if (rc != SC_IO_OK) return rc;
                if (out_split) *out_split = true;
                return SC_IO_OK;
            }
        }
    }
    return eng_submit_expert_io(eng, layer, eid, loc, data_off, slot_idx, tag_gu, use_q2k);
}

static uint32_t alloc_staging_slot(sc_engine_t *eng, const bool *in_use_mask) {
    uint64_t done_xfer = 0;
    sc_vk_timeline_value(&eng->vk, eng->xfer_sem, &done_xfer);
    for (uint32_t attempt = 0U; attempt < 2U; ++attempt) {
        for (uint32_t pass = 0; pass < 2U; ++pass) {
            for (uint32_t k = 0; k < SC_STAGING_EXP_SLOTS; ++k) {
                uint32_t s = (eng->st_ring_cursor + k) % SC_STAGING_EXP_SLOTS;
                if (in_use_mask && in_use_mask[s]) continue;
                if (eng->open_promo_slots[s]) continue;
                if (promo_pool_slot_busy(&eng->promo_pool, s)) continue;
                if (pass == 0 && eng->st_busy_xfer[s] > done_xfer) continue;
                if (eng->st_busy_xfer[s] > done_xfer) xfer_wait(eng, eng->st_busy_xfer[s]);
                eng->st_ring_cursor = (s + 1U) % SC_STAGING_EXP_SLOTS;
                return s;
            }
        }
        if (attempt == 0U && InterlockedCompareExchange(&eng->promo_pool.async_inflight, 0, 0) > 0) {
            promo_pool_wait_all(&eng->promo_pool);
        } else {
            break;
        }
    }
    return UINT32_MAX;
}

static const sc_vk_slab_t *cache_slab_for(const sc_engine_t *eng, sc_tier_t tier, sc_pool_id_t pool, uint16_t slab_id) {
    if (tier == SC_TIER_1A && slab_id < eng->t1a_n_slabs[pool]) return &eng->t1a_slabs[pool][slab_id];
    if (tier == SC_TIER_1B && slab_id < eng->t1b_n_slabs[pool]) return &eng->t1b_slabs[pool][slab_id];
    return NULL;
}

/* ---- Cache Plan Execution (Async Queue 1 + Safe Demotion) ---- */

typedef struct {
    sc_cache_plan_t plan;
    uint32_t        st_slot;
    bool            src_is_padded;
    sc_slice_loc_t  loc[SC_EXP_N_PROJS];
    uint32_t        data_off[SC_EXP_N_PROJS];
    uint32_t        cache_layer;
    uint32_t        eid;
    bool            is_repromote;
    bool            stage_src_from_t1b;
    bool            gpu_written_staging;
    bool            t1bt2_done;
    bool            from_soa;
} sc_pending_promo_t;

static bool copy_buf_on_compute(
    sc_engine_t *eng,
    VkBuffer     src,
    uint64_t     src_off,
    VkBuffer     dst,
    uint64_t     dst_off,
    uint64_t     size_bytes
) {
    VkCommandBuffer cmd = comp_begin(eng);
    sc_vk_cmd_barrier_compute_to_transfer(cmd);
    VkBufferCopy reg = { src_off, dst_off, size_bytes };
    vkCmdCopyBuffer(cmd, src, dst, 1U, &reg);
    sc_vk_cmd_barrier_transfer_to_compute(cmd);
    uint64_t v = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
    comp_wait(eng, v);
    return !eng->vk_fatal;
}

static void execute_promotions(
    sc_engine_t            *eng,
    sc_pending_promo_t     *promos,
    uint32_t                n_promos,
    uint64_t                wait_comp_val
) {
    if (n_promos == 0) return;
    /* Run sync fallback cache transfers on Queue 0 after waiting for any in-flight Queue 1 promos. */
    if (eng->xfer_val > 0ULL) {
        xfer_wait(eng, eng->xfer_val);
        eng->pending_xfer_wait = 0ULL;
    }
    comp_wait(eng, wait_comp_val);
    promo_pool_wait_all(&eng->promo_pool);
    eng->open_t1b_wait_n = 0U;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t gpu_copies = 0;
    for (uint32_t i = 0; i < n_promos; ++i) {
        const sc_pending_promo_t *pr = &promos[i];
        const sc_cache_plan_t    *pl = &pr->plan;
        uint32_t st = pr->st_slot;
        uint64_t st_base = (uint64_t)st * SC_STAGING_SLOT_BYTES;

        if (pr->stage_src_from_t1b && pl->n_xfers > 0U) {
            const sc_cache_xfer_t *xf0 = &pl->xfers[0];
            const sc_vk_slab_t *ss = cache_slab_for(eng, xf0->src.tier, xf0->src.pool, xf0->src.slab_id);
            if (ss) {
                if (!cmd) cmd = comp_begin(eng);
                if (gpu_copies > 0) cmd_barrier_transfer(cmd);
                VkBufferCopy reg = { xf0->src.slot_offset, st_base, xf0->nbytes };
                vkCmdCopyBuffer(cmd, ss->buffer, eng->staging_slab.buffer, 1U, &reg);
                gpu_copies++;
            }
        }

        /* Order of xfers: if stage_src_first (repromote), xfers[1..] first, then xfers[0] from staging */
        uint32_t order[SC_CACHE_MAX_PLAN_XFERS];
        uint32_t n_ord = 0;
        if (pl->stage_src_first && pl->n_xfers > 1U) {
            for (uint32_t j = 1U; j < pl->n_xfers; ++j) order[n_ord++] = j;
            order[n_ord++] = 0U;
        } else {
            for (uint32_t j = 0U; j < pl->n_xfers; ++j) order[n_ord++] = j;
        }

        for (uint32_t oi = 0; oi < n_ord; ++oi) {
            const sc_cache_xfer_t *xf = &pl->xfers[order[oi]];
            if (xf->kind == SC_XFER_DEMOTE) {
                if (xf->src.tier == SC_TIER_1B && xf->dst.tier == SC_TIER_2) {
                    if (pr->t1bt2_done) continue;
                    if (gpu_copies > 0) {
                        sc_vk_cmd_barrier_transfer_to_compute(cmd);
                        uint64_t sv = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                        comp_wait(eng, sv);
                        cmd = VK_NULL_HANDLE;
                        gpu_copies = 0;
                    }
                    if (xf->src.host_ptr && xf->dst.host_ptr) {
                        memcpy(xf->dst.host_ptr, xf->src.host_ptr, xf->nbytes);
                    }
                } else if (xf->src.tier == SC_TIER_1A && xf->dst.tier == SC_TIER_2) {
                    const sc_vk_slab_t *ss = cache_slab_for(eng, SC_TIER_1A, xf->src.pool, xf->src.slab_id);
                    if (ss && xf->dst.host_ptr) {
                        if (gpu_copies > 0) {
                            sc_vk_cmd_barrier_transfer_to_compute(cmd);
                            uint64_t sv = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                            comp_wait(eng, sv);
                            cmd = VK_NULL_HANDLE;
                            gpu_copies = 0;
                        }
                        copy_buf_on_compute(eng, ss->buffer, xf->src.slot_offset,
                                            eng->staging_slab.buffer,
                                            (uint64_t)SC_STAGING_MISC_SLOT * SC_STAGING_SLOT_BYTES,
                                            xf->nbytes);
                        memcpy(xf->dst.host_ptr, staging_slot_ptr(eng, SC_STAGING_MISC_SLOT), xf->nbytes);
                    }
                } else {
                    const sc_vk_slab_t *ss = cache_slab_for(eng, xf->src.tier, xf->src.pool, xf->src.slab_id);
                    const sc_vk_slab_t *ds = cache_slab_for(eng, xf->dst.tier, xf->dst.pool, xf->dst.slab_id);
                    if (ss && ds) {
                        if (!cmd) cmd = comp_begin(eng);
                        if (gpu_copies > 0) cmd_barrier_transfer(cmd);
                        VkBufferCopy reg = { xf->src.slot_offset, xf->dst.slot_offset, xf->nbytes };
                        vkCmdCopyBuffer(cmd, ss->buffer, ds->buffer, 1U, &reg);
                        gpu_copies++;
                    }
                }
            } else if (xf->kind == SC_XFER_LOAD_NVME) {
                bool is_soa_src = pr->from_soa;
                bool do_rp = !is_soa_src && is_iq4xs_class_a(eng, pr->cache_layer, pr->eid,
                                                             eng->in_cache_q2k[pr->cache_layer][pr->eid] != 0U);
                if (xf->dst.tier == SC_TIER_2) {
                    if (xf->dst.host_ptr) {
                        uint8_t *dst_p = (uint8_t *)xf->dst.host_ptr;
                        const uint8_t *src_p = staging_slot_ptr(eng, st);
                        for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) {
                            if (do_rp && p < 2U) {
                                iq4xs_repack_soa_cpu(dst_p, src_p + pr->data_off[p], pr->loc[p].logical_len);
                            } else {
                                memcpy(dst_p, src_p + pr->data_off[p], pr->loc[p].logical_len);
                            }
                            dst_p += pr->loc[p].logical_len;
                        }
                        if (do_rp || is_soa_src) eng->in_cache_soa[pr->cache_layer][pr->eid] = 1U;
                    }
                } else {
                    const sc_vk_slab_t *ds = cache_slab_for(eng, xf->dst.tier, xf->dst.pool, xf->dst.slab_id);
                    if (ds) {
                        if (!cmd) cmd = comp_begin(eng);
                        if (gpu_copies > 0) cmd_barrier_compute_to_all(cmd);
                        if (do_rp) {
                            uint32_t l0 = pr->loc[SC_EXP_GATE].logical_len;
                            uint32_t l1 = pr->loc[SC_EXP_UP].logical_len;
                            uint32_t nb0 = l0 / 136U, nb1 = l1 / 136U;
                            uint32_t nbm = (nb0 > nb1) ? nb0 : nb1;
                            VkDeviceAddress sb = staging_slot_bda(eng, st);
                            VkDeviceAddress db = ds->bda + xf->dst.slot_offset;
                            pc_iq4xs_repack_t rp = {
                                .src0_bda = sb + pr->data_off[SC_EXP_GATE], .dst0_bda = db,
                                .src1_bda = sb + pr->data_off[SC_EXP_UP],   .dst1_bda = db + l0,
                                .n_blks0  = nb0, .n_blks1 = nb1
                            };
                            sc_vk_cmd_dispatch(cmd, &eng->p_iq4xs_repack, &rp, (nbm + 7U) / 8U, 2U, 1U);
                            VkBufferCopy rdown = {
                                st_base + pr->data_off[SC_EXP_DOWN],
                                xf->dst.slot_offset + l0 + l1,
                                pr->loc[SC_EXP_DOWN].logical_len
                            };
                            vkCmdCopyBuffer(cmd, eng->staging_slab.buffer, ds->buffer, 1U, &rdown);
                            eng->in_cache_soa[pr->cache_layer][pr->eid] = 1U;
                            if (eng->gpu_exp_bda_ptr) {
                                eng->gpu_exp_bda_ptr[pr->cache_layer * SC_N_EXPERTS + pr->eid] |= 2ULL;
                            }
                        } else {
                            VkBufferCopy regs[SC_EXP_N_PROJS];
                            uint64_t dst_cur = xf->dst.slot_offset;
                            for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) {
                                regs[p].srcOffset = st_base + pr->data_off[p];
                                regs[p].dstOffset = dst_cur;
                                regs[p].size      = pr->loc[p].logical_len;
                                dst_cur += pr->loc[p].logical_len;
                            }
                            vkCmdCopyBuffer(cmd, eng->staging_slab.buffer, ds->buffer, SC_EXP_N_PROJS, regs);
                            if (is_soa_src) {
                                eng->in_cache_soa[pr->cache_layer][pr->eid] = 1U;
                                if (eng->gpu_exp_bda_ptr) {
                                    eng->gpu_exp_bda_ptr[pr->cache_layer * SC_N_EXPERTS + pr->eid] |= 2ULL;
                                }
                            }
                        }
                        gpu_copies++;
                    }
                }
            } else if (xf->kind == SC_XFER_PROMOTE) {
                const sc_vk_slab_t *ds = cache_slab_for(eng, xf->dst.tier, xf->dst.pool, xf->dst.slab_id);
                if (ds) {
                    if (!cmd) cmd = comp_begin(eng);
                    if (gpu_copies > 0) cmd_barrier_transfer(cmd);
                    /* Data was already copied dense into staging_slab[st] for GPU compute */
                    VkBufferCopy reg = { st_base, xf->dst.slot_offset, xf->nbytes };
                    vkCmdCopyBuffer(cmd, eng->staging_slab.buffer, ds->buffer, 1U, &reg);
                    gpu_copies++;
                }
            }
        }
    }

    if (gpu_copies > 0 && cmd) {
        cmd_barrier_compute_to_all(cmd);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);
        uint64_t sv = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, sv);
    }
}

/* ---- Phase 6 Markov Cross-Layer Prefetch Helpers ---- */

static void markov_observe(sc_engine_t *eng, uint32_t prev_layer, uint32_t prev_exp) {
    if (!eng->markov || prev_layer >= SC_N_LAYERS || prev_exp >= SC_N_EXPERTS) return;
    sc_markov_entry_t *me = &eng->markov[prev_layer * SC_N_EXPERTS + prev_exp];
    if (me->obs < 60000U) me->obs++;
}

static void markov_update(sc_engine_t *eng, uint32_t prev_layer, uint32_t prev_exp, uint32_t cur_exp) {
    if (!eng->markov || prev_layer >= SC_N_LAYERS || prev_exp >= SC_N_EXPERTS) return;
    sc_markov_entry_t *me = &eng->markov[prev_layer * SC_N_EXPERTS + prev_exp];
    for (uint32_t i = 0; i < SC_MARKOV_SLOTS; ++i) {
        if (me->cnt[i] > 0 && me->exp[i] == (uint16_t)cur_exp) {
            if (me->cnt[i] < 60000U) me->cnt[i]++;
            return;
        }
    }
    uint32_t min_i = 0;
    for (uint32_t i = 1; i < SC_MARKOV_SLOTS; ++i) {
        if (me->cnt[i] < me->cnt[min_i]) min_i = i;
    }
    me->exp[min_i] = (uint16_t)cur_exp;
    me->cnt[min_i] = 1U;
}

static uint32_t markov_predict_uncached(
    const sc_engine_t *eng,
    uint32_t           layer,
    uint32_t           next_cl,
    uint32_t           exp_id,
    uint32_t          *out,
    uint32_t           max_out
) {
    if (!eng->markov || layer >= SC_N_LAYERS || exp_id >= SC_N_EXPERTS || max_out == 0U) return 0U;
    const sc_markov_entry_t *me = &eng->markov[layer * SC_N_EXPERTS + exp_id];
    uint32_t n = 0U;
    bool picked[SC_MARKOV_SLOTS] = { false };
    while (n < max_out) {
        uint32_t best_i = UINT32_MAX;
        uint16_t best_c = 1U; /* require count >= 2 */
        for (uint32_t i = 0; i < SC_MARKOV_SLOTS; ++i) {
            if (picked[i]) continue;
            uint32_t eid = me->exp[i];
            /* High-confidence filter: count >= 2 AND P(next | cur) >= 0.50 */
            if (me->cnt[i] > best_c &&
                (me->obs == 0U || (uint32_t)me->cnt[i] * 2U >= me->obs) &&
                eid < SC_N_EXPERTS && !eng->in_cache[next_cl][eid]) {
                best_c = me->cnt[i];
                best_i = i;
            }
        }
        if (best_i == UINT32_MAX) break;
        picked[best_i] = true;
        out[n++] = me->exp[best_i];
    }
    return n;
}

static uint32_t markov_predict_top_any(
    const sc_engine_t *eng,
    uint32_t           layer,
    uint32_t           exp_id,
    uint32_t          *out,
    uint32_t           max_out
) {
    if (!eng->markov || layer >= SC_N_LAYERS || exp_id >= SC_N_EXPERTS || max_out == 0U) return 0U;
    const sc_markov_entry_t *me = &eng->markov[layer * SC_N_EXPERTS + exp_id];
    uint32_t n = 0U;
    bool picked[SC_MARKOV_SLOTS] = { false };
    while (n < max_out) {
        uint32_t best_i = UINT32_MAX;
        uint16_t best_c = 1U;
        for (uint32_t i = 0; i < SC_MARKOV_SLOTS; ++i) {
            if (picked[i]) continue;
            uint32_t eid = me->exp[i];
            if (me->cnt[i] > best_c &&
                (me->obs == 0U || (uint32_t)me->cnt[i] * 2U >= me->obs) &&
                eid < SC_N_EXPERTS) {
                best_c = me->cnt[i];
                best_i = i;
            }
        }
        if (best_i == UINT32_MAX) break;
        picked[best_i] = true;
        out[n++] = me->exp[best_i];
    }
    return n;
}

static bool pf_is_inflight(const sc_engine_t *eng, uint32_t layer, uint32_t eid) {
    for (uint32_t p = 0U; p < eng->pf_count; ++p) {
        if (eng->pf_inflight[p].active && eng->pf_inflight[p].layer == layer && eng->pf_inflight[p].eid == eid) {
            return true;
        }
    }
    return false;
}

static void handle_bg_io_tag(sc_engine_t *eng, uint64_t tag) {
    if (eng->ple_inflight && !eng->ple_completed && tag == eng->ple_io_tag) {
        eng->ple_completed = true;
        return;
    }
    for (uint32_t i = 0; i < eng->pf_count; ++i) {
        if (eng->pf_inflight[i].active && !eng->pf_inflight[i].completed &&
            eng->pf_inflight[i].io_tag == tag) {
            eng->pf_inflight[i].completed = true;
            return;
        }
    }
}

static void markov_gate_record(sc_engine_t *eng, bool hit) {
    eng->mk_gate_win_done++;
    if (hit) eng->mk_gate_win_hit++;
    if (eng->mk_gate_obs == 0U) eng->mk_gate_hit_ema = hit ? 1.0f : 0.0f;
    else                        eng->mk_gate_hit_ema = 0.85f * eng->mk_gate_hit_ema + (hit ? 0.15f : 0.0f);
    if (eng->mk_gate_obs < 1000000U) eng->mk_gate_obs++;
    if (eng->mk_gate_probing) {
        if (eng->mk_gate_win_done >= SC_MK_GATE_PROBE) {
            if (eng->mk_gate_win_hit * 5U >= eng->mk_gate_win_done) {
                eng->mk_gate_paused    = false;
                eng->mk_gate_probing   = false;
                eng->mk_gate_pause_cur = SC_MK_GATE_PAUSE_CALLS;
                eng->mk_gate_resumes++;
            } else {
                uint32_t next_p = eng->mk_gate_pause_cur ? (eng->mk_gate_pause_cur << 1) : SC_MK_GATE_PAUSE_CALLS;
                if (next_p > SC_MK_GATE_PAUSE_MAX) next_p = SC_MK_GATE_PAUSE_MAX;
                eng->mk_gate_probing    = false;
                eng->mk_gate_pause_cur  = next_p;
                eng->mk_gate_pause_left = next_p;
            }
            eng->mk_gate_win_done  = 0U;
            eng->mk_gate_win_hit   = 0U;
            eng->mk_gate_probe_sub = 0U;
        }
    } else if (!eng->mk_gate_paused) {
        if (eng->mk_gate_win_done >= SC_MK_GATE_WINDOW) {
            if (eng->mk_gate_win_hit * 5U < eng->mk_gate_win_done && eng->mk_gate_hit_ema < 0.25f) {
                uint32_t cur_p = eng->mk_gate_pause_cur ? eng->mk_gate_pause_cur : SC_MK_GATE_PAUSE_CALLS;
                eng->mk_gate_paused     = true;
                eng->mk_gate_pause_cur  = cur_p;
                eng->mk_gate_pause_left = cur_p;
                eng->mk_gate_pauses++;
            }
            eng->mk_gate_win_done = 0U;
            eng->mk_gate_win_hit  = 0U;
        }
    }
}

static void markov_drain_layer(sc_engine_t *eng, uint32_t target_layer, bool drain_all) {
    /* Non-blocking reap first so already-completed prefetches release staging slots with 0 stall */
    if (!drain_all && eng->pf_count > 0U) {
        uint64_t tags[16];
        int got = sc_io_poll_completions(eng->io, tags, 16U, 0U);
        for (int g = 0; g < got; ++g) handle_bg_io_tag(eng, tags[g]);
    }
    uint32_t need = 0U;
    uint32_t pending_total = 0U;
    for (uint32_t i = 0; i < eng->pf_count; ++i) {
        if (eng->pf_inflight[i].active && !eng->pf_inflight[i].completed) {
            pending_total++;
            if (drain_all || eng->pf_inflight[i].layer <= target_layer) need++;
        }
    }
    /* When !drain_all, only block-wait if pending prefetches risk filling staging slots (>=4) */
    if (drain_all || pending_total >= 4U) {
        while (need > 0U) {
            uint64_t tags[16];
            int got = sc_io_poll_completions(eng->io, tags, 16U, 1U);
            if (got <= 0) break;
            for (int g = 0; g < got; ++g) {
                bool mine = false;
                for (uint32_t i = 0; i < eng->pf_count; ++i) {
                    if (eng->pf_inflight[i].active && !eng->pf_inflight[i].completed &&
                        eng->pf_inflight[i].io_tag == tags[g]) {
                        eng->pf_inflight[i].completed = true;
                        if (drain_all || eng->pf_inflight[i].layer <= target_layer) need--;
                        mine = true;
                        break;
                    }
                }
                if (!mine) handle_bg_io_tag(eng, tags[g]);
            }
        }
    }
    if (drain_all) {
        for (uint32_t i = 0; i < eng->pf_count; ++i) {
            if (eng->pf_inflight[i].active) {
                if (eng->pf_inflight[i].is_q4la) {
                    eng->q4la_pf_wasted++;
                    sc_q4la_cb_record(&eng->q4la_cb, 0U, 1U);
                } else if (!eng->pf_inflight[i].is_lookahead &&
                           !eng->pf_inflight[i].skip_gate_pen && eng->decode_step_epoch > 4U) {
                    markov_gate_record(eng, false);
                }
            }
        }
        eng->pf_count = 0;
        return;
    }
    uint32_t keep = 0U;
    for (uint32_t i = 0; i < eng->pf_count; ++i) {
        bool expired_done = (eng->pf_inflight[i].layer <= target_layer && eng->pf_inflight[i].completed);
        if (eng->pf_inflight[i].active && expired_done) {
            if (eng->pf_inflight[i].is_q4la) {
                eng->q4la_pf_wasted++;
                sc_q4la_cb_record(&eng->q4la_cb, 0U, 1U);
            } else if (!eng->pf_inflight[i].is_lookahead &&
                       !eng->pf_inflight[i].skip_gate_pen && eng->decode_step_epoch > 4U) {
                markov_gate_record(eng, false);
            }
        }
        if (eng->pf_inflight[i].active && !expired_done) {
            if (keep != i) eng->pf_inflight[keep] = eng->pf_inflight[i];
            keep++;
        }
    }
    eng->pf_count = keep;
}

static void markov_drain_unused(sc_engine_t *eng) {
    markov_drain_layer(eng, 0U, true);
}

static bool try_read_async_la(
    const sc_engine_t *eng,
    uint32_t           M,
    uint32_t           top_k,
    uint64_t           fseq,
    uint32_t           pf_ids[SC_MAX_BATCH_GPU][16],
    float              pf_w[SC_MAX_BATCH_GPU][16]
) {
    if (!eng->rb_la_fence_ptr || *eng->rb_la_fence_ptr < fseq) return false;
    _ReadBarrier();
    const uint32_t la_off = SC_MAX_BATCH_GPU * 16U;
    for (uint32_t m = 0U; m < M; ++m) {
        for (uint32_t k = 0U; k < top_k; ++k) {
            pf_ids[m][k] = eng->rb_router_ids[la_off + m * top_k + k];
            pf_w[m][k]   = eng->rb_router_w[la_off + m * top_k + k];
        }
    }
    return true;
}

static void cmd_q4la_predict(
    sc_engine_t    *eng,
    VkCommandBuffer cmd,
    uint32_t        target_il,
    VkDeviceAddress res_hc_bda,
    VkDeviceAddress z_prev_bda,
    VkDeviceAddress z_anchor_bda,
    VkDeviceAddress out_bda,
    uint32_t        M,
    VkDeviceAddress fence_bda,
    VkDeviceAddress fence_cnt_bda,
    uint64_t        fence_seq
) {
    if (!eng->q4la_loaded || target_il == 0U || target_il >= SC_Q4LA_N_LAYERS ||
        !eng->q4la_valid[target_il] || M == 0U) {
        return;
    }
    for (uint32_t m0 = 0U; m0 < M; m0 += SC_MAX_BATCH_GPU) {
        uint32_t cm = M - m0;
        if (cm > SC_MAX_BATCH_GPU) cm = SC_MAX_BATCH_GPU;
        if (m0 > 0U) sc_vk_cmd_barrier_compute(cmd);
        const bool is_last = (m0 + cm >= M);
        pc_q4la_t pc = {
            .hc_bda        = res_hc_bda   + (uint64_t)m0 * SC_Q4LA_HC * SC_Q4LA_HIDDEN * 4ULL,
            .z_prev_bda    = z_prev_bda   + (uint64_t)m0 * SC_Q4LA_EXPERTS * 4ULL,
            .feat_bda      = eng->q4la_feat_bda,
            .u_i8_bda      = eng->q4la_u_i8_bda[target_il],
            .u_scale_bda   = eng->q4la_u_scale_bda[target_il],
            .u_out_bda     = eng->q4la_u_out_bda,
            .v_f16_bda     = eng->q4la_v_f16_bda[target_il],
            .bias_bda      = eng->q4la_bias_bda[target_il],
            .z_anchor_bda  = z_anchor_bda + (uint64_t)m0 * SC_Q4LA_EXPERTS * 4ULL,
            .out_bda       = out_bda      + (uint64_t)m0 * SC_Q4LA_EXPERTS * 4ULL,
            .fence_bda     = is_last ? fence_bda : 0ULL,
            .fence_cnt_bda = is_last ? fence_cnt_bda : 0ULL,
            .fence_seq     = is_last ? fence_seq : 0ULL,
            .x_scale       = eng->q4la_x_scale[target_il],
            .M             = cm,
            .mode          = 0U,
            .pad           = 0U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_q4la, &pc, cm, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        pc.mode = 1U;
        sc_vk_cmd_dispatch(cmd, &eng->p_q4la, &pc, 16U, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        pc.mode = 2U;
        sc_vk_cmd_dispatch(cmd, &eng->p_q4la, &pc, cm, 1U, 1U);
    }
}

static uint32_t q4la_select_and_submit_prefetches(
    sc_engine_t *eng,
    uint32_t     il,
    uint32_t     M,
    const float *logits_m256,
    uint32_t     cur_miss_io,
    bool        *st_used,
    bool         is_pf_m8
) {
    if (!eng->q4la_loaded || eng->q4la_cb.bypassed || il + 1U >= eng->n_trunk ||
        M == 0U || eng->pf_count >= SC_PF_MAX_SLOTS) {
        return 0U;
    }
    const uint32_t next_il = il + 1U;
    if (next_il >= SC_Q4LA_N_LAYERS || !eng->q4la_valid[next_il]) return 0U;
    const uint32_t next_cl = cache_layer_id(eng, next_il);
    const uint32_t n_exp   = layer_n_experts(eng, next_il);
    const float    cs      = eng->q4la_cal_scale[next_il];
    const float    cb      = eng->q4la_cal_bias[next_il];
    const float    m_thr   = sc_q4la_margin_thresh(eng->q4la_cb.active_tau, cs, cb);

    float    best_exc[SC_Q4LA_EXPERTS];
    uint8_t  seen[SC_Q4LA_EXPERTS];
    memset(seen, 0, sizeof(seen));
    uint32_t cands[16];
    float    cand_exc[16];
    float    cand_p[16];
    uint32_t n_cand = 0U;
    const uint32_t la_cap = is_pf_m8 ? SC_PF_PER_LAYER : ((M >= 4U) ? 8U : 4U);

    for (uint32_t m = 0U; m < M; ++m) {
        const float *row = logits_m256 + (size_t)m * SC_Q4LA_EXPERTS;
        uint32_t ids9[9];
        float    vals9[9];
        float cutoff = sc_q4la_top9(row, ids9, vals9);
        float thresh = cutoff + m_thr;
        for (uint32_t k = 0U; k < 8U; ++k) {
            uint32_t e = ids9[k];
            if (e >= n_exp) continue;
            float p = sc_q4la_platt_prob(vals9[k], cutoff, cs, cb);
            int pu = (int)(p * 255.0f + 0.5f);
            if (pu < 0) pu = 0;
            if (pu > 255) pu = 255;
            sc_cache_set_keep_prob(eng->cache, next_cl, e, (uint8_t)pu);

            float exc = vals9[k] - thresh;
            if (exc < 0.0f) continue;
            sc_cache_protect(eng->cache, next_cl, e, 2U);
            if (eng->in_cache[next_cl][e] || pf_is_inflight(eng, next_il, e)) continue;
            if (!seen[e] || exc > best_exc[e]) {
                if (!seen[e]) {
                    seen[e] = 1U;
                    best_exc[e] = exc;
                    uint32_t ins = n_cand;
                    if (ins < 16U) {
                        n_cand++;
                    } else if (exc <= cand_exc[15]) {
                        continue;
                    } else {
                        ins = 15U;
                    }
                    while (ins > 0U && exc > cand_exc[ins - 1U]) {
                        cand_exc[ins] = cand_exc[ins - 1U];
                        cand_p[ins]   = cand_p[ins - 1U];
                        cands[ins]    = cands[ins - 1U];
                        ins--;
                    }
                    cand_exc[ins] = exc;
                    cand_p[ins]   = p;
                    cands[ins]    = e;
                } else {
                    best_exc[e] = exc;
                    for (uint32_t j = 0U; j < n_cand; ++j) {
                        if (cands[j] == e) {
                            cand_exc[j] = exc;
                            if (p > cand_p[j]) cand_p[j] = p;
                            while (j > 0U && cand_exc[j] > cand_exc[j - 1U]) {
                                float te = cand_exc[j]; cand_exc[j] = cand_exc[j - 1U]; cand_exc[j - 1U] = te;
                                float tp = cand_p[j];   cand_p[j]   = cand_p[j - 1U];   cand_p[j - 1U]   = tp;
                                uint32_t tc = cands[j]; cands[j]    = cands[j - 1U];    cands[j - 1U]    = tc;
                                j--;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    if (n_cand > la_cap) n_cand = la_cap;
    if (n_cand == 0U) return 0U;

    bool slot_busy[SC_STAGING_EXP_SLOTS];
    if (is_pf_m8) {
        memset(slot_busy, 0, sizeof(slot_busy));
        for (uint32_t i = 0U; i < eng->pf_count; ++i) {
            if (eng->pf_inflight[i].active && eng->pf_inflight[i].st_slot < SC_STAGING_EXP_SLOTS) {
                slot_busy[eng->pf_inflight[i].st_slot] = true;
            }
        }
    }

    uint32_t pf_sub = 0U;
    for (uint32_t i = 0U; i < n_cand && eng->pf_count < SC_PF_MAX_SLOTS; ++i) {
        uint32_t s = UINT32_MAX;
        if (is_pf_m8) {
            for (uint32_t k = 36U; k < SC_STAGING_EXP_SLOTS; ++k) {
                if (!slot_busy[k]) { s = k; break; }
            }
            if (s == UINT32_MAX) break;
            promo_pool_wait_range(&eng->promo_pool, s, 1U);
        } else {
            s = alloc_staging_slot(eng, st_used);
            if (s == UINT32_MAX) break;
            st_used[s] = true;
        }
        uint32_t pe = cands[i];
        sc_markov_pf_t *pf = &eng->pf_inflight[eng->pf_count];
        memset(pf, 0, sizeof(*pf));
        pf->active        = true;
        pf->layer         = next_il;
        pf->cache_layer   = next_cl;
        pf->eid           = pe;
        pf->st_slot       = s;
        pf->io_tag        = ++eng->io_tag_seq;
        pf->is_lookahead  = true;
        pf->is_q4la       = true;
        pf->is_l2         = false;
        pf->skip_gate_pen = (is_pf_m8 || cur_miss_io >= 4U || eng->decode_step_epoch <= 4U);
        for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) {
            pf->loc[p] = eng->gguf->expert_loc[next_il][pe][p];
        }
        bool use_q2k = eng->has_hobbit && (next_il < eng->n_trunk) &&
                       (eng->hobbit_off[pe & 1U][next_il][pe] != UINT64_MAX);
        bool force_b = use_q2k && eng->pool_b_q3s && (sc_cache_pool_for_layer(next_cl) == SC_POOL_B);
        if (use_q2k && !force_b && eng->cfg.hobbit_full_thresh > 0.0f &&
            cand_p[i] >= eng->cfg.hobbit_full_thresh * 0.70f) {
            use_q2k = false;
        }
        pf->is_q2k   = use_q2k;
        pf->from_soa = eng_expert_is_soa_stripe(eng, next_il, pe, use_q2k);
        uint32_t orig_len = pf->loc[0].logical_len + pf->loc[1].logical_len + pf->loc[2].logical_len;
        if (eng_submit_expert_io(eng, next_il, pe, pf->loc, pf->data_off, s, pf->io_tag, use_q2k) == SC_IO_OK) {
            if (use_q2k) {
                uint32_t q2_len = pf->loc[0].logical_len + pf->loc[1].logical_len + pf->loc[2].logical_len;
                eng->hobbit_q2k_loads++;
                if (orig_len > q2_len) eng->hobbit_saved_bytes += (uint64_t)(orig_len - q2_len);
            }
            if (is_pf_m8) slot_busy[s] = true;
            eng->pf_count++;
            eng->la_pf_submitted++;
            eng->q4la_pf_submitted++;
            pf_sub++;
        } else {
            pf->active = false;
        }
    }
    if (is_pf_m8 && pf_sub > 0U) sc_io_flush(eng->io);
    return pf_sub;
}

static uint32_t submit_next_layer_prefetches(
    sc_engine_t   *eng,
    uint32_t       il,
    uint32_t       M,
    uint32_t       top_k,
    const uint32_t top_ids[SC_MAX_BATCH_GPU][16],
    const uint32_t pf_ids[SC_MAX_BATCH_GPU][16],
    const float    pf_w[SC_MAX_BATCH_GPU][16],
    bool           has_lookahead,
    uint32_t       cur_miss_io,
    bool          *st_used,
    uint32_t       budget
) {
    if ((!eng->markov_active && !has_lookahead) || il + 1U >= eng->n_trunk || budget == 0U) return 0U;
    const uint32_t next_il = il + 1U;
    const uint32_t next_cl = cache_layer_id(eng, next_il);
    const uint32_t n_exp   = eng->hp.n_experts;

    /* P9-3: protect predicted L+1 experts (both cached hits and prefetched misses) for 2 layers */
    uint32_t top_l1_any[2] = { UINT32_MAX, UINT32_MAX };
    uint32_t n_l1_any = 0U;
    if (eng->markov && top_ids[0][0] < n_exp) {
        n_l1_any = markov_predict_top_any(eng, il, top_ids[0][0], top_l1_any, 2U);
        for (uint32_t i = 0U; i < n_l1_any; ++i) {
            sc_cache_protect(eng->cache, next_cl, top_l1_any[i], 2U);
            sc_cache_set_keep_prob(eng->cache, next_cl, top_l1_any[i], 192U);
        }
    }

    uint32_t cands[16], n_cand = 0U;
    float    cand_w[16] = { 0.0f };
    /* 1. High-confidence Residual-Lookahead Router uncached experts (handles cold misses too!) */
    if (has_lookahead) {
        static int s_la_init = 0; static float s_la_min_w = 0.25f; static uint32_t s_la_topk = 2U;
        if (!s_la_init) {
            const char *ev = getenv("SC_LA_MIN_W"); if (ev && ev[0]) s_la_min_w = (float)atof(ev);
            const char *ek = getenv("SC_LA_TOPK");  if (ek && ek[0]) s_la_topk  = (uint32_t)atoi(ek);
            s_la_init = 1;
        }
        const uint32_t la_cap    = (M >= 4U) ? 8U : 2U;
        const uint32_t la_budget = (budget < la_cap) ? budget : la_cap;
        const uint32_t la_topk   = (top_k < s_la_topk) ? top_k : s_la_topk;
        for (uint32_t k = 0; k < la_topk && n_cand < la_budget; ++k) {
            for (uint32_t m = 0; m < M && n_cand < la_budget; ++m) {
                uint32_t pe = pf_ids[m][k];
                if (pe >= n_exp || pf_w[m][k] < s_la_min_w) continue;
                sc_cache_protect(eng->cache, next_cl, pe, 2U);
                {
                    int pu = (int)(pf_w[m][k] * 255.0f + 0.5f);
                    if (pu > 255) pu = 255;
                    sc_cache_set_keep_prob(eng->cache, next_cl, pe, (uint8_t)pu);
                }
                if (eng->in_cache[next_cl][pe] || pf_is_inflight(eng, next_il, pe)) continue;
                bool dup = false;
                for (uint32_t j = 0; j < n_cand; ++j) {
                    if (cands[j] == pe) {
                        if (pf_w[m][k] > cand_w[j]) cand_w[j] = pf_w[m][k];
                        dup = true;
                        break;
                    }
                }
                if (!dup) { cand_w[n_cand] = pf_w[m][k]; cands[n_cand++] = pe; }
            }
        }
    } else if (eng->markov_active) {
        /* 2. Fallback to multi-rank uncached Markov transitions when lookahead is inactive */
        if (eng->mk_gate_paused) {
            if (!eng->mk_gate_probing) {
                if (eng->mk_gate_pause_left > 0U) {
                    eng->mk_gate_pause_left--;
                    return 0U;
                }
                eng->mk_gate_probing   = true;
                eng->mk_gate_win_done  = 0U;
                eng->mk_gate_win_hit   = 0U;
                eng->mk_gate_probe_sub = 0U;
            }
            if (eng->mk_gate_probe_sub >= SC_MK_GATE_PROBE) return 0U;
            uint32_t probe_rem = SC_MK_GATE_PROBE - eng->mk_gate_probe_sub;
            if (budget > probe_rem) budget = probe_rem;
        }
        for (uint32_t m = 0; m < M && n_cand < budget; ++m) {
            uint32_t mp[SC_PF_PER_LAYER];
            uint32_t nm = markov_predict_uncached(eng, il, next_cl, top_ids[m][0], mp, budget - n_cand);
            for (uint32_t i = 0; i < nm && n_cand < budget; ++i) {
                if (pf_is_inflight(eng, next_il, mp[i])) continue;
                bool dup = false;
                for (uint32_t j = 0; j < n_cand; ++j) if (cands[j] == mp[i]) { dup = true; break; }
                if (!dup) { cand_w[n_cand] = 0.0f; cands[n_cand++] = mp[i]; }
            }
        }
    }

    uint32_t pf_sub = 0U;
    for (uint32_t i = 0; i < n_cand && eng->pf_count < SC_PF_MAX_SLOTS; ++i) {
        uint32_t pe = cands[i];
        uint32_t s = alloc_staging_slot(eng, st_used);
        if (s == UINT32_MAX) break;
        st_used[s] = true;
        sc_markov_pf_t *pf = &eng->pf_inflight[eng->pf_count];
        memset(pf, 0, sizeof(*pf));
        pf->active        = true;
        pf->layer         = next_il;
        pf->cache_layer   = next_cl;
        pf->eid           = pe;
        pf->st_slot       = s;
        pf->io_tag        = ++eng->io_tag_seq;
        pf->is_lookahead  = has_lookahead;
        pf->is_l2         = false;
        pf->skip_gate_pen = (cur_miss_io >= 4U) || (eng->decode_step_epoch <= 4U);
        for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) {
            pf->loc[p] = eng->gguf->expert_loc[next_il][pe][p];
        }
        bool use_q2k = eng->has_hobbit && (next_il < eng->n_trunk) &&
                       (eng->hobbit_off[pe & 1U][next_il][pe] != UINT64_MAX);
        bool force_b = use_q2k && eng->pool_b_q3s && (sc_cache_pool_for_layer(next_cl) == SC_POOL_B);
        if (use_q2k && !force_b && eng->cfg.hobbit_full_thresh > 0.0f) {
            if (!has_lookahead || cand_w[i] >= eng->cfg.hobbit_full_thresh * 0.70f) use_q2k = false;
        }
        pf->is_q2k   = use_q2k;
        pf->from_soa = eng_expert_is_soa_stripe(eng, next_il, pe, use_q2k);
        uint32_t orig_len = pf->loc[0].logical_len + pf->loc[1].logical_len + pf->loc[2].logical_len;
        if (eng_submit_expert_io(eng, next_il, pe, pf->loc, pf->data_off, s, pf->io_tag, use_q2k) == SC_IO_OK) {
            if (use_q2k) {
                uint32_t q2_len = pf->loc[0].logical_len + pf->loc[1].logical_len + pf->loc[2].logical_len;
                eng->hobbit_q2k_loads++;
                if (orig_len > q2_len) eng->hobbit_saved_bytes += (uint64_t)(orig_len - q2_len);
            }
            eng->pf_count++;
            if (has_lookahead) eng->la_pf_submitted++;
            else {
                eng->markov_pf_submitted++;
                if (eng->mk_gate_probing) eng->mk_gate_probe_sub++;
            }
            pf_sub++;
        } else {
            pf->active = false;
        }
    }

    /* P9-3 SP-MoE bounded L+2 cutoff-layer prefetch when current layer is hit-only (NVMe idle) */
    if (cur_miss_io == 0U && il + 2U < eng->n_trunk && eng->markov && !eng->mk_gate_paused &&
        eng->mk_gate_obs >= 8U && eng->mk_gate_hit_ema >= 0.35f && eng->pf_count < SC_PF_MAX_SLOTS) {
        uint32_t free_st = 0U;
        for (uint32_t k = 0U; k < SC_STAGING_EXP_SLOTS; ++k) if (!st_used[k]) free_st++;
        uint32_t l1_anchor = (n_l1_any > 0U) ? top_l1_any[0] : (has_lookahead ? pf_ids[0][0] : UINT32_MAX);
        if (free_st >= 2U && l1_anchor < n_exp) {
            const uint32_t l2_il = il + 2U;
            const uint32_t l2_cl = cache_layer_id(eng, l2_il);
            uint32_t l2_any[2] = { UINT32_MAX, UINT32_MAX };
            uint32_t nl2_any = markov_predict_top_any(eng, next_il, l1_anchor, l2_any, 2U);
            for (uint32_t i = 0U; i < nl2_any; ++i) {
                sc_cache_protect(eng->cache, l2_cl, l2_any[i], 3U);
                sc_cache_set_keep_prob(eng->cache, l2_cl, l2_any[i], 140U);
            }
            uint32_t l2_cands[2];
            uint32_t nl2 = markov_predict_uncached(eng, next_il, l2_cl, l1_anchor, l2_cands, 2U);
            for (uint32_t i = 0U; i < nl2 && eng->pf_count < SC_PF_MAX_SLOTS && free_st >= 2U; ++i) {
                uint32_t pe = l2_cands[i];
                if (pf_is_inflight(eng, l2_il, pe)) continue;
                uint32_t s = alloc_staging_slot(eng, st_used);
                if (s == UINT32_MAX) break;
                st_used[s] = true;
                free_st--;
                sc_markov_pf_t *pf = &eng->pf_inflight[eng->pf_count];
                memset(pf, 0, sizeof(*pf));
                pf->active        = true;
                pf->layer         = l2_il;
                pf->cache_layer   = l2_cl;
                pf->eid           = pe;
                pf->st_slot       = s;
                pf->io_tag        = ++eng->io_tag_seq;
                pf->is_lookahead  = false;
                pf->is_l2         = true;
                pf->skip_gate_pen = false;
                for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) {
                    pf->loc[p] = eng->gguf->expert_loc[l2_il][pe][p];
                }
                bool use_q2k = eng->has_hobbit && (l2_il < eng->n_trunk) &&
                               (eng->hobbit_off[pe & 1U][l2_il][pe] != UINT64_MAX);
                bool force_b = use_q2k && eng->pool_b_q3s && (sc_cache_pool_for_layer(l2_cl) == SC_POOL_B);
                if (use_q2k && !force_b && eng->cfg.hobbit_full_thresh > 0.0f) use_q2k = false;
                pf->is_q2k   = use_q2k;
                pf->from_soa = eng_expert_is_soa_stripe(eng, l2_il, pe, use_q2k);
                if (eng_submit_expert_io(eng, l2_il, pe, pf->loc, pf->data_off, s, pf->io_tag, use_q2k) == SC_IO_OK) {
                    eng->pf_count++;
                    eng->markov_l2_submitted++;
                    eng->markov_pf_submitted++;
                    pf_sub++;
                } else {
                    pf->active = false;
                }
            }
        }
    }
    return pf_sub;
}

/* ---- Token Embedding Fetch (IoRing + Hot 4,096-Row S3-FIFO Cache) ---- */

static bool fetch_token_embeddings(sc_engine_t *eng, const int32_t *tokens, uint32_t M, float *dst_emb) {
    const uint32_t D = eng->hp.hidden_size;
    const uint32_t row_bytes = eng->tok_embd_row_bytes;
    const bool use_ec = (eng->embd_cache != NULL &&
                         eng->tok_embd_type == SC_TYPE_Q8_0 &&
                         row_bytes == SC_EMBD_ROW_BYTES);

    bool missed[SC_MAX_BATCH_GPU] = { false };
    sc_slice_loc_t locs[SC_MAX_BATCH_GPU];
    uint64_t tags[SC_MAX_BATCH_GPU];
    uint32_t n_miss = 0;
    uint8_t *base_ptr = staging_slot_ptr(eng, SC_STAGING_MISC_SLOT);
    const uint32_t stride = 8192U; /* 2 x 4KB sectors covers any 2,176 B row straddle */

    for (uint32_t m = 0; m < M; ++m) {
        uint32_t tid = (uint32_t)tokens[m];
        if (tid >= eng->hp.vocab_size) return false;
        if (use_ec) {
            const void *cached = sc_embd_cache_lookup(eng->embd_cache, tid);
            if (cached) {
                sc_dequant_row_q8_0((const sc_block_q8_0_t *)cached, dst_emb + (size_t)m * D, D);
                continue;
            }
        }
        uint64_t foff = eng->tok_embd_off + (uint64_t)tid * row_bytes;
        locs[m] = sc_make_slice_loc(foff, row_bytes, 0U, (uint8_t)eng->tok_embd_type);
        tags[m] = ++eng->io_tag_seq;
        /* Map all M cold token misses onto pre-registered misc staging sub-offsets (stride = 8 KiB) */
        uint32_t ridx = ((size_t)m * stride + locs[m].aligned_len <= SC_STAGING_SLOT_BYTES)
                            ? SC_STAGING_MISC_SLOT : SC_IO_UNREGISTERED_BUF;
        if (sc_io_submit_slice(eng->io, &locs[m], base_ptr + (size_t)m * stride, ridx, tags[m]) != SC_IO_OK) {
            return false;
        }
        missed[m] = true;
        n_miss++;
    }

    if (n_miss > 0) {
        if (sc_io_flush(eng->io) != SC_IO_OK) return false;
        uint32_t remain = n_miss;
        while (remain > 0) {
            uint64_t done[16];
            int got = sc_io_poll_completions(eng->io, done, 16U, 1U);
            if (got <= 0) return false;
            for (int g = 0; g < got; ++g) {
                bool mine = false;
                for (uint32_t m = 0; m < M; ++m) {
                    if (missed[m] && tags[m] == done[g]) {
                        tags[m] = 0ULL;
                        remain--;
                        mine = true;
                        break;
                    }
                }
                if (!mine) handle_bg_io_tag(eng, done[g]);
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            if (!missed[m]) continue;
            const uint8_t *row_p = base_ptr + (size_t)m * stride + locs[m].head_pad;
            sc_dequant_row(eng->tok_embd_type, row_p, dst_emb + (size_t)m * D, D);
            if (use_ec) sc_embd_cache_insert(eng->embd_cache, (uint32_t)tokens[m], row_p);
        }
    }
    if (eng->has_writer_overlay && eng->writer_ovl_host && D == eng->writer_ovl_dim) {
        const float *rv = eng->writer_ovl_host;
        const float sc = eng->writer_ovl_scale;
        for (uint32_t m = 0; m < M; ++m) {
            float *yv = dst_emb + (size_t)m * D;
            float dot = 0.0f;
            for (uint32_t i = 0; i < D; ++i) dot += rv[i] * yv[i];
            float alpha = sc * dot;
            for (uint32_t i = 0; i < D; ++i) yv[i] -= alpha * rv[i];
        }
    }
    return true;
}

static bool ds2_fetch_emb_cb(void *user, const int32_t *ids, uint32_t count, float *out_f32) {
    sc_engine_t *eng = (sc_engine_t *)user;
    const uint32_t D = eng->hp.hidden_size;
    for (uint32_t i0 = 0U; i0 < count; i0 += SC_MAX_BATCH_GPU) {
        uint32_t cm = count - i0;
        if (cm > SC_MAX_BATCH_GPU) cm = SC_MAX_BATCH_GPU;
        if (!fetch_token_embeddings(eng, ids + i0, cm, out_f32 + (size_t)i0 * D)) return false;
    }
    return true;
}

/* ---- Resident Backbone Loader (Zero mmap, Chunked <= 64 MiB Upload, Hybrid-Q4 Hook) ---- */

typedef struct {
    uint32_t        src_type;
    uint32_t        dst_type;
    uint64_t        dst_bytes;
    uint32_t        slab_idx;
    uint64_t        slab_off;
    VkDeviceAddress bda;
    bool            is_q8_soa;
    bool            is_q4k_soa;
} sc_res_loc_t;

static int load_resident_weights(sc_engine_t *eng, char *err_buf, size_t err_cap) {
    const sc_gguf_index_t *idx = eng->gguf;
    const uint32_t nt = idx->n_tensors;
    sc_res_loc_t *locs = (sc_res_loc_t *)calloc(nt, sizeof(sc_res_loc_t));
    if (!locs) { set_err(err_buf, err_cap, "OOM locs"); return -1; }

    /* 1. Compute target type, byte size, and pack into <= 1.3 GiB heap[0] slabs */
    uint64_t slab_sizes[SC_MAX_RES_SLABS];
    memset(slab_sizes, 0, sizeof(slab_sizes));
    uint32_t cur_slab = 0;
    uint64_t total_res_bytes = 0;

    char mtp_skip_pfx[24] = { 0 };
    size_t mtp_skip_len = 0U;
    if (eng->cfg.no_mtp_load && eng->hp.nextn_predict_layers > 0U && eng->hp.n_layers >= 2U) {
        int wn = snprintf(mtp_skip_pfx, sizeof(mtp_skip_pfx), "blk.%u.", eng->hp.n_layers - 1U);
        if (wn > 0) mtp_skip_len = (size_t)wn;
        fprintf(stderr, "[scoria] --no-mtp-load: skipping %s* (redirecting VRAM to trunk cache)\n", mtp_skip_pfx);
    }

    for (uint32_t i = 0; i < nt; ++i) {
        const sc_tensor_info_t *t = &idx->tensors[i];
        if (t->shard_id != 0U || is_streamed_tensor(t->name) ||
            (mtp_skip_len > 0U && strncmp(t->name, mtp_skip_pfx, mtp_skip_len) == 0)) {
            locs[i].slab_idx = UINT32_MAX;
            continue;
        }
        uint32_t st = t->ggml_type;
        uint32_t dt = st;
        uint64_t db = t->nbytes;
        uint64_t n_el = 1;
        for (uint32_t d = 0; d < t->n_dims; ++d) n_el *= t->dims[d];

        if (is_f32_vector_tensor(t->name)) {
            dt = SC_TYPE_F32;
            db = n_el * 4ULL;
        } else if (st == SC_TYPE_BF16) {
            dt = SC_TYPE_F16;
            db = n_el * 2ULL;
        } else if ((eng->cfg.backbone_hybrid_q4 ||
                    (eng->cfg.lm_q4k && strcmp(t->name, "output.weight") == 0) ||
                    (eng->cfg.hc_q4k && (strstr(t->name, "hc_attn_up.weight") ||
                                         strstr(t->name, "hc_ffn_up.weight") ||
                                         strcmp(t->name, "output_hc_up.weight") == 0))) &&
                   st == SC_TYPE_Q8_0) {
#ifdef SCORIA_HAS_REQUANT
            if (eng->cfg.hc_q4k && (strstr(t->name, "hc_attn_up.weight") ||
                                    strstr(t->name, "hc_ffn_up.weight") ||
                                    strcmp(t->name, "output_hc_up.weight") == 0)) {
                dt = SC_TYPE_Q4_K;
            } else {
                dt = (uint32_t)sc_requant_target_type_ex(t->name, st, eng->cfg.backbone_hybrid_q4,
                                                         eng->cfg.ssm_q5k_fallback, eng->cfg.lm_q4k);
            }
            if (dt != st) {
                uint64_t row_elems = t->dims[0];
                uint64_t n_rows    = (t->n_dims >= 2U) ? t->dims[1] : 1ULL;
                db = sc_requant_output_bytes((sc_ggml_type_t)dt, n_rows, row_elems);
            }
#else
            free(locs);
            set_err(err_buf, err_cap, "--backbone-hybrid-q4 requested but scoria_requant.c not linked");
            return -2;
#endif
        }

        uint64_t aligned = (slab_sizes[cur_slab] + 127ULL) & ~127ULL;
        if (aligned + db > SC_RES_SLAB_LIMIT) {
            if (cur_slab + 1U >= SC_MAX_RES_SLABS) {
                free(locs);
                set_err(err_buf, err_cap, "resident backbone exceeds max %u slabs", SC_MAX_RES_SLABS);
                return -3;
            }
            cur_slab++;
            aligned = 0;
        }
        locs[i].src_type  = st;
        locs[i].dst_type  = dt;
        locs[i].dst_bytes = db;
        locs[i].slab_idx  = cur_slab;
        locs[i].slab_off  = aligned;
        slab_sizes[cur_slab] = aligned + db;
        total_res_bytes += db;
    }

    eng->n_res_slabs = (total_res_bytes > 0) ? (cur_slab + 1U) : 0U;
    eng->backbone_mib = (double)total_res_bytes / (1024.0 * 1024.0);

    for (uint32_t s = 0; s < eng->n_res_slabs; ++s) {
        uint64_t sz = (slab_sizes[s] + 4095ULL) & ~4095ULL;
        if (!sc_vk_slab_alloc(&eng->vk, sz, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->res_slabs[s])) {
            free(locs);
            set_err(err_buf, err_cap, "heap[0] resident slab %u alloc (%llu B) failed", s, (unsigned long long)sz);
            return -4;
        }
    }

    for (uint32_t i = 0; i < nt; ++i) {
        if (locs[i].slab_idx != UINT32_MAX) {
            locs[i].bda = eng->res_slabs[locs[i].slab_idx].bda + locs[i].slab_off;
        }
    }

    /* Optional DF2/DS2/MTP VocabTrim ID table (draft-only compact LM head, 100% lossless) */
    if (((eng->cfg.dflash2_path && eng->cfg.dflash2_path[0] != '\0') ||
         (eng->cfg.dspine2_path && eng->cfg.dspine2_path[0] != '\0') ||
         !eng->cfg.no_mtp_load) &&
        !(eng->cfg.dflash2_vtrim_path && strcmp(eng->cfg.dflash2_vtrim_path, "0") == 0)) {
        char vt_path[512] = {0};
        if (eng->cfg.dflash2_vtrim_path && eng->cfg.dflash2_vtrim_path[0] != '\0') {
            snprintf(vt_path, sizeof(vt_path), "%s", eng->cfg.dflash2_vtrim_path);
        } else {
            const char *dp = (eng->cfg.dflash2_path && eng->cfg.dflash2_path[0] != '\0')
                           ? eng->cfg.dflash2_path
                           : ((eng->cfg.dspine2_path && eng->cfg.dspine2_path[0] != '\0')
                              ? eng->cfg.dspine2_path : eng->cfg.shard1_path);
            snprintf(vt_path, sizeof(vt_path), "%s", dp ? dp : "");
            char *sl = strrchr(vt_path, '\\');
            char *fs = strrchr(vt_path, '/');
            char *sep = (fs && (!sl || fs > sl)) ? fs : sl;
            if (sep) {
                snprintf(sep + 1, sizeof(vt_path) - (size_t)(sep + 1 - vt_path), "df2_vtrim_48k.bin");
                if (GetFileAttributesA(vt_path) == INVALID_FILE_ATTRIBUTES) {
                    snprintf(sep + 1, sizeof(vt_path) - (size_t)(sep + 1 - vt_path), "df2_vtrim_32k.bin");
                }
            } else {
                vt_path[0] = '\0';
            }
        }
        if (vt_path[0] != '\0') {
            FILE *vf = fopen(vt_path, "rb");
            if (vf) {
                uint32_t vhdr[3] = {0};
                if (fread(vhdr, sizeof(vhdr), 1U, vf) == 1U &&
                    vhdr[0] == 0x54564644U && vhdr[1] == 1U &&
                    vhdr[2] >= 256U && (vhdr[2] & 255U) == 0U && vhdr[2] <= eng->hp.vocab_size) {
                    uint32_t *ids = (uint32_t *)malloc((size_t)vhdr[2] * sizeof(uint32_t));
                    if (ids && fread(ids, sizeof(uint32_t), vhdr[2], vf) == vhdr[2]) {
                        bool ok_asc = true;
                        for (uint32_t k = 1U; k < vhdr[2]; ++k) {
                            if (ids[k] <= ids[k - 1U] || ids[k] >= eng->hp.vocab_size) { ok_asc = false; break; }
                        }
                        if (ok_asc && ids[0] < eng->hp.vocab_size) {
                            eng->df2_vtrim_ids = ids;
                            eng->df2_vtrim_n   = vhdr[2];
                            ids = NULL;
                        }
                    }
                    free(ids);
                }
                fclose(vf);
            }
        }
    }

    /* 2. Stream resident tensors from Shard 1 via buffered FILE* (ZERO mmap) in <= 64 MiB chunks */
    FILE *fp1 = fopen(eng->cfg.shard1_path, "rb");
    if (!fp1) {
        free(locs);
        set_err(err_buf, err_cap, "failed to open shard1: %s", eng->cfg.shard1_path);
        return -5;
    }

    uint8_t *io_tmp = (uint8_t *)VirtualAlloc(NULL, (SIZE_T)SC_UPLOAD_CHUNK_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!io_tmp) {
        fclose(fp1); free(locs);
        set_err(err_buf, err_cap, "OOM 64 MiB upload chunk buffer");
        return -6;
    }

    double req_t0 = now_ms(eng);
    uint64_t total_requant_ms_accum = 0;
    (void)total_requant_ms_accum;
    double rq_ms = 0.0;

    for (uint32_t i = 0; i < nt; ++i) {
        if (locs[i].slab_idx == UINT32_MAX) continue;
        const sc_tensor_info_t *t = &idx->tensors[i];
        sc_vk_slab_t *dst_slab = &eng->res_slabs[locs[i].slab_idx];

        if (_fseeki64(fp1, (int64_t)t->file_off, SEEK_SET) != 0) {
            VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
            set_err(err_buf, err_cap, "seek failed for %s", t->name);
            return -7;
        }

        if (locs[i].src_type == locs[i].dst_type) {
            bool do_q8_soa = (locs[i].src_type == SC_TYPE_Q8_0 &&
                              t->n_dims >= 2U &&
                              t->dims[0] >= 256ULL &&
                              (t->dims[0] & 255ULL) == 0ULL &&
                              !strstr(t->name, "_shexp"));
            bool do_q4k_soa = (locs[i].src_type == SC_TYPE_Q4_K &&
                               t->n_dims >= 2U &&
                               t->dims[0] >= 256ULL &&
                               (t->dims[0] & 255ULL) == 0ULL &&
                               !strstr(t->name, "_shexp"));
            if (do_q8_soa) {
                /* Tensor-level 64B-aligned SOA repack (0 extra bytes: [N*nb*32B qs | N*nb*2B f16 d]) */
                uint64_t nb = t->dims[0] >> 5U;
                uint64_t rb = nb * 34ULL;
                uint64_t n_rows = t->nbytes / rb;
                uint64_t total_qs_bytes = n_rows * nb * 32ULL;
                uint64_t rows_per_chunk = SC_UPLOAD_CHUNK_BYTES / rb;
                if (rows_per_chunk == 0ULL) rows_per_chunk = 1ULL;
                uint64_t r_done = 0ULL;
                while (r_done < n_rows) {
                    uint64_t rc = n_rows - r_done;
                    if (rc > rows_per_chunk) rc = rows_per_chunk;
                    uint64_t cbytes   = rc * rb;
                    uint64_t qs_bytes = rc * nb * 32ULL;
                    uint64_t d_bytes  = rc * nb * 2ULL;
                    if (fread(io_tmp, 1U, (size_t)cbytes, fp1) != (size_t)cbytes) {
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        set_err(err_buf, err_cap, "read failed for %s", t->name);
                        return -8;
                    }
                    uint8_t  *dst_qs = (uint8_t *)eng->staging_slab.mapped;
                    uint16_t *dst_d  = (uint16_t *)(dst_qs + qs_bytes);
                    for (uint64_t r = 0ULL; r < rc; ++r) {
                        const uint8_t *sr = io_tmp + r * rb;
                        uint8_t       *dq = dst_qs + r * nb * 32ULL;
                        uint16_t      *dd = dst_d  + r * nb;
                        for (uint64_t b = 0ULL; b < nb; ++b) {
                            const uint8_t *sb = sr + b * 34ULL;
                            memcpy(&dd[b], sb, 2U);
                            memcpy(dq + b * 32ULL, sb + 2ULL, 32U);
                        }
                    }
                    if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                dst_slab->buffer, locs[i].slab_off + r_done * nb * 32ULL, qs_bytes) ||
                        !sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, qs_bytes,
                                                dst_slab->buffer, locs[i].slab_off + total_qs_bytes + r_done * nb * 2ULL, d_bytes)) {
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        set_err(err_buf, err_cap, "vk copy failed for %s", t->name);
                        return -9;
                    }
                    r_done += rc;
                }
                locs[i].is_q8_soa = true;
            } else if (do_q4k_soa) {
                /* Tensor-level 128B-aligned Q4_K SOA repack (0 extra bytes: [N*nb*128B qs | N*nb*16B hdr]) */
                uint64_t nb = t->dims[0] >> 8U;
                uint64_t rb = nb * 144ULL;
                uint64_t n_rows = t->nbytes / rb;
                uint64_t total_qs_bytes = n_rows * nb * 128ULL;
                uint64_t rows_per_chunk = SC_UPLOAD_CHUNK_BYTES / rb;
                if (rows_per_chunk == 0ULL) rows_per_chunk = 1ULL;
                uint64_t r_done = 0ULL;
                while (r_done < n_rows) {
                    uint64_t rc = n_rows - r_done;
                    if (rc > rows_per_chunk) rc = rows_per_chunk;
                    uint64_t cbytes    = rc * rb;
                    uint64_t qs_bytes  = rc * nb * 128ULL;
                    uint64_t hdr_bytes = rc * nb * 16ULL;
                    if (fread(io_tmp, 1U, (size_t)cbytes, fp1) != (size_t)cbytes) {
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        set_err(err_buf, err_cap, "read failed for %s", t->name);
                        return -8;
                    }
                    uint8_t *dst_qs  = (uint8_t *)eng->staging_slab.mapped;
                    uint8_t *dst_hdr = dst_qs + qs_bytes;
                    uint64_t n_blks  = rc * nb;
                    for (uint64_t b = 0ULL; b < n_blks; ++b) {
                        const uint8_t *sb = io_tmp + b * 144ULL;
                        memcpy(dst_hdr + b * 16ULL, sb, 16U);
                        memcpy(dst_qs + b * 128ULL, sb + 16ULL, 128U);
                    }
                    if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                dst_slab->buffer, locs[i].slab_off + r_done * nb * 128ULL, qs_bytes) ||
                        !sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, qs_bytes,
                                                dst_slab->buffer, locs[i].slab_off + total_qs_bytes + r_done * nb * 16ULL, hdr_bytes)) {
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        set_err(err_buf, err_cap, "vk copy failed for %s", t->name);
                        return -9;
                    }
                    r_done += rc;
                }
                locs[i].is_q4k_soa = true;
            } else {
                /* Direct chunked copy via staging_slab (128 MiB -> 64 MiB chunks) */
                uint64_t done = 0;
                while (done < t->nbytes) {
                    uint64_t chunk = t->nbytes - done;
                    if (chunk > SC_UPLOAD_CHUNK_BYTES) chunk = SC_UPLOAD_CHUNK_BYTES;
                    if (fread(eng->staging_slab.mapped, 1U, (size_t)chunk, fp1) != (size_t)chunk) {
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        set_err(err_buf, err_cap, "read failed for %s", t->name);
                        return -8;
                    }
                    /* Also capture host copies of mtp.enorm / mtp.hnorm */
                    if (strstr(t->name, ".nextn.enorm.weight") && done == 0) {
                        eng->mtp_enorm_host = (float *)malloc((size_t)t->nbytes);
                        if (eng->mtp_enorm_host) memcpy(eng->mtp_enorm_host, eng->staging_slab.mapped, (size_t)t->nbytes);
                    } else if (strstr(t->name, ".nextn.hnorm.weight") && done == 0) {
                        eng->mtp_hnorm_host = (float *)malloc((size_t)t->nbytes);
                        if (eng->mtp_hnorm_host) memcpy(eng->mtp_hnorm_host, eng->staging_slab.mapped, (size_t)t->nbytes);
                    }
                    if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                dst_slab->buffer, locs[i].slab_off + done, chunk)) {
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        set_err(err_buf, err_cap, "vk copy failed for %s", t->name);
                        return -9;
                    }
                    done += chunk;
                }
            }
        } else if (locs[i].dst_type == SC_TYPE_F32) {
            /* BF16 / F16 / quant -> F32 (vectors / ple_conv1d, always small <= few MiB) */
            if (t->nbytes > SC_UPLOAD_CHUNK_BYTES || locs[i].dst_bytes > eng->staging_slab.size) {
                VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                set_err(err_buf, err_cap, "f32 convert tensor too large: %s", t->name);
                return -10;
            }
            if (fread(io_tmp, 1U, (size_t)t->nbytes, fp1) != (size_t)t->nbytes) {
                VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                set_err(err_buf, err_cap, "read failed for %s", t->name);
                return -11;
            }
            size_t n_el = (size_t)(locs[i].dst_bytes / 4ULL);
            sc_dequant_row(locs[i].src_type, io_tmp, (float *)eng->staging_slab.mapped, n_el);
            if (strstr(t->name, ".nextn.enorm.weight")) {
                eng->mtp_enorm_host = (float *)malloc((size_t)locs[i].dst_bytes);
                if (eng->mtp_enorm_host) memcpy(eng->mtp_enorm_host, eng->staging_slab.mapped, (size_t)locs[i].dst_bytes);
            } else if (strstr(t->name, ".nextn.hnorm.weight")) {
                eng->mtp_hnorm_host = (float *)malloc((size_t)locs[i].dst_bytes);
                if (eng->mtp_hnorm_host) memcpy(eng->mtp_hnorm_host, eng->staging_slab.mapped, (size_t)locs[i].dst_bytes);
            }
            if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                        dst_slab->buffer, locs[i].slab_off, locs[i].dst_bytes)) {
                VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                return -12;
            }
        } else if (locs[i].src_type == SC_TYPE_BF16 && locs[i].dst_type == SC_TYPE_F16) {
            uint64_t done_b = 0;
            while (done_b < t->nbytes) {
                uint64_t chunk = t->nbytes - done_b;
                if (chunk > SC_UPLOAD_CHUNK_BYTES) chunk = SC_UPLOAD_CHUNK_BYTES;
                if (fread(io_tmp, 1U, (size_t)chunk, fp1) != (size_t)chunk) {
                    VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                    return -13;
                }
                size_t n_el = (size_t)(chunk / 2ULL);
                const uint16_t *src16 = (const uint16_t *)io_tmp;
                uint16_t       *dst16 = (uint16_t *)eng->staging_slab.mapped;
#ifdef SCORIA_HAS_REQUANT
                sc_bf16_to_f16_buf(src16, dst16, n_el);
#else
                for (size_t k = 0; k < n_el; ++k) dst16[k] = sc_fp32_to_fp16(sc_bf16_to_fp32(src16[k]));
#endif
                if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                            dst_slab->buffer, locs[i].slab_off + done_b, chunk)) {
                    VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                    return -14;
                }
                done_b += chunk;
            }
        }
#ifdef SCORIA_HAS_REQUANT
        else if (locs[i].src_type == SC_TYPE_Q8_0 &&
                 (locs[i].dst_type == SC_TYPE_Q4_K || locs[i].dst_type == SC_TYPE_Q5_K)) {
            uint64_t row_elems = t->dims[0];
            uint64_t n_rows    = (t->n_dims >= 2U) ? t->dims[1] : 1ULL;
            uint64_t src_rb    = (uint64_t)sc_quant_row_bytes(SC_TYPE_Q8_0, (size_t)row_elems);
            uint64_t dst_rb    = (uint64_t)sc_quant_row_bytes(locs[i].dst_type, (size_t)row_elems);
            uint64_t rows_per_chunk = SC_UPLOAD_CHUNK_BYTES / src_rb;
            if (rows_per_chunk == 0) rows_per_chunk = 1;
            bool do_q4k_soa = (locs[i].dst_type == SC_TYPE_Q4_K &&
                               t->n_dims >= 2U &&
                               row_elems >= 256ULL &&
                               (row_elems & 255ULL) == 0ULL &&
                               !strstr(t->name, "_shexp"));
            uint64_t nb = row_elems >> 8U;
            uint64_t total_qs_bytes = n_rows * nb * 128ULL;
            bool build_vt = (eng->df2_vtrim_n > 0U && eng->df2_vtrim_ids != NULL &&
                             !(eng->cfg.dspine2_path && eng->cfg.dspine2_path[0] != '\0' && !getenv("SC_DS2_P1_VTRIM")) &&
                             strcmp(t->name, "output.weight") == 0 &&
                             locs[i].dst_type == SC_TYPE_Q4_K &&
                             row_elems >= 256ULL && (row_elems & 255ULL) == 0ULL &&
                             (uint64_t)eng->df2_vtrim_n * dst_rb <= eng->staging_slab.size);
            uint8_t *vt_q8 = build_vt ? (uint8_t *)VirtualAlloc(NULL, (SIZE_T)((uint64_t)eng->df2_vtrim_n * src_rb), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : NULL;
            uint32_t vt_cur = 0U;
            uint64_t r_done = 0;
            while (r_done < n_rows) {
                uint64_t rc = n_rows - r_done;
                if (rc > rows_per_chunk) rc = rows_per_chunk;
                uint64_t sbytes = rc * src_rb;
                uint64_t dbytes = rc * dst_rb;
                if (fread(io_tmp, 1U, (size_t)sbytes, fp1) != (size_t)sbytes) {
                    if (vt_q8) VirtualFree(vt_q8, 0, MEM_RELEASE);
                    VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                    return -15;
                }
                if (vt_q8) {
                    while (vt_cur < eng->df2_vtrim_n && eng->df2_vtrim_ids[vt_cur] < r_done + rc) {
                        uint64_t lr = (uint64_t)eng->df2_vtrim_ids[vt_cur] - r_done;
                        memcpy(vt_q8 + (uint64_t)vt_cur * src_rb, io_tmp + lr * src_rb, (size_t)src_rb);
                        vt_cur++;
                    }
                }
                double t0 = now_ms(eng);
                int rrc;
                if (do_q4k_soa) {
                    uint64_t qs_bytes = rc * nb * 128ULL;
                    uint8_t *dst_qs   = (uint8_t *)eng->staging_slab.mapped;
                    uint8_t *dst_hdr  = dst_qs + qs_bytes;
                    rrc = sc_requant_q8_0_to_q4_k_soa_mt(
                        io_tmp, dst_qs, dst_hdr, rc, row_elems, eng->cfg.n_threads);
                } else {
                    rrc = sc_requant_q8_0_to_qk_mt(
                        io_tmp, eng->staging_slab.mapped, (sc_ggml_type_t)locs[i].dst_type,
                        rc, row_elems, eng->cfg.n_threads);
                }
                rq_ms += now_ms(eng) - t0;
                if (rrc != 0) {
                    if (vt_q8) VirtualFree(vt_q8, 0, MEM_RELEASE);
                    VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                    set_err(err_buf, err_cap, "requant failed for %s (rc=%d)", t->name, rrc);
                    return -16;
                }
                if (do_q4k_soa) {
                    uint64_t qs_bytes  = rc * nb * 128ULL;
                    uint64_t hdr_bytes = rc * nb * 16ULL;
                    if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                dst_slab->buffer, locs[i].slab_off + r_done * nb * 128ULL, qs_bytes) ||
                        !sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, qs_bytes,
                                                dst_slab->buffer, locs[i].slab_off + total_qs_bytes + r_done * nb * 16ULL, hdr_bytes)) {
                        if (vt_q8) VirtualFree(vt_q8, 0, MEM_RELEASE);
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        return -17;
                    }
                } else {
                    if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                dst_slab->buffer, locs[i].slab_off + r_done * dst_rb, dbytes)) {
                        if (vt_q8) VirtualFree(vt_q8, 0, MEM_RELEASE);
                        VirtualFree(io_tmp, 0, MEM_RELEASE); fclose(fp1); free(locs);
                        return -17;
                    }
                }
                r_done += rc;
            }
            if (vt_q8 && vt_cur == eng->df2_vtrim_n) {
                uint64_t vt_bytes = ((uint64_t)vt_cur * dst_rb + 4095ULL) & ~4095ULL;
                uint64_t vt_qs    = (uint64_t)vt_cur * nb * 128ULL;
                uint64_t vt_hdr   = (uint64_t)vt_cur * nb * 16ULL;
                if (sc_vk_slab_alloc(&eng->vk, vt_bytes, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->df2_vtrim_slab)) {
                    uint8_t *dq = (uint8_t *)eng->staging_slab.mapped;
                    if (sc_requant_q8_0_to_q4_k_soa_mt(vt_q8, dq, dq + vt_qs, vt_cur, row_elems, eng->cfg.n_threads) == 0 &&
                        sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0, eng->df2_vtrim_slab.buffer, 0, vt_qs + vt_hdr)) {
                        eng->df2_vtrim_mat.bda        = eng->df2_vtrim_slab.bda;
                        eng->df2_vtrim_mat.type       = SC_TYPE_Q4_K;
                        eng->df2_vtrim_mat.ne0        = (uint32_t)row_elems;
                        eng->df2_vtrim_mat.ne1        = vt_cur;
                        eng->df2_vtrim_mat.row_bytes  = dst_rb;
                        eng->df2_vtrim_mat.is_q8_soa  = false;
                        eng->df2_vtrim_mat.is_q4k_soa = true;
                        fprintf(stderr, "[scoria] df2 VocabTrim loaded: %u rows (%.1f MiB Q4_K SOA)\n",
                                vt_cur, (double)(vt_qs + vt_hdr) / 1048576.0);
                    } else {
                        sc_vk_slab_free(&eng->vk, &eng->df2_vtrim_slab);
                    }
                }
            }
            if (vt_q8) VirtualFree(vt_q8, 0, MEM_RELEASE);
            if (do_q4k_soa) locs[i].is_q4k_soa = true;
        }
#endif
    }

    (void)req_t0;
    eng->requant_ms = rq_ms;
    VirtualFree(io_tmp, 0, MEM_RELEASE);
    fclose(fp1);

    /* 3. Bind GPU tensor descriptors */
#define FIND_MAT(tname, out_m) do { \
    const sc_tensor_info_t *_ti = sc_gguf_find_tensor(idx, (tname)); \
    if (_ti) { \
        size_t _k = (size_t)(_ti - idx->tensors); \
        if (locs[_k].slab_idx != UINT32_MAX) { \
            (out_m).bda       = locs[_k].bda; \
            (out_m).type      = locs[_k].dst_type; \
            (out_m).ne0       = (uint32_t)_ti->dims[0]; \
            (out_m).ne1       = (_ti->n_dims >= 2U) ? (uint32_t)_ti->dims[1] : 1U; \
            (out_m).row_bytes = (uint64_t)sc_quant_row_bytes(locs[_k].dst_type, (size_t)_ti->dims[0]); \
            (out_m).is_q8_soa  = locs[_k].is_q8_soa; \
            (out_m).is_q4k_soa = locs[_k].is_q4k_soa; \
        } \
    } \
} while (0)

#define FIND_BDA(tname, out_b) do { \
    const sc_tensor_info_t *_ti = sc_gguf_find_tensor(idx, (tname)); \
    if (_ti) { \
        size_t _k = (size_t)(_ti - idx->tensors); \
        if (locs[_k].slab_idx != UINT32_MAX) (out_b) = locs[_k].bda; \
    } \
} while (0)

    FIND_BDA("output_hc_norm.weight", eng->output_hc_norm);
    FIND_MAT("output_hc_down.weight", eng->output_hc_down);
    FIND_MAT("output_hc_up.weight",   eng->output_hc_up);
    FIND_MAT("output.weight",         eng->output_weight);

    if (!eng->output_hc_norm || !eng->output_hc_down.bda || !eng->output_hc_up.bda || !eng->output_weight.bda) {
        free(locs);
        set_err(err_buf, err_cap, "missing global output_hc or output.weight tensors");
        return -18;
    }

    char nm[96];
    for (uint32_t il = 0; il < eng->hp.n_layers; ++il) {
        sc_gpu_layer_t *L = &eng->layers[il];
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_norm.weight", il);         FIND_BDA(nm, L->hc_attn_norm);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_down_inject.weight", il);  FIND_MAT(nm, L->hc_attn_down_inj);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_up.weight", il);           FIND_MAT(nm, L->hc_attn_up);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_norm.weight", il);          FIND_BDA(nm, L->hc_ffn_norm);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_down_inject.weight", il);   FIND_MAT(nm, L->hc_ffn_down_inj);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_up.weight", il);            FIND_MAT(nm, L->hc_ffn_up);

        if (eng->hp.recurrent_layers[il]) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv_gate.weight", il);    FIND_MAT(nm, L->attn_qkv_gate);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta_alpha.weight", il);   FIND_MAT(nm, L->ssm_beta_alpha);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", il);       FIND_BDA(nm, L->ssm_conv1d);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", il);             FIND_BDA(nm, L->ssm_dt);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", il);                   FIND_BDA(nm, L->ssm_a);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", il);         FIND_BDA(nm, L->ssm_norm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", il);          FIND_MAT(nm, L->ssm_out);
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", il);           FIND_MAT(nm, L->attn_q);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", il);           FIND_MAT(nm, L->attn_k);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", il);           FIND_MAT(nm, L->attn_v);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il);      FIND_MAT(nm, L->attn_output);
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il);      FIND_BDA(nm, L->attn_q_norm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il);      FIND_BDA(nm, L->attn_k_norm);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_proj.weight", il);   FIND_MAT(nm, L->idx_q_proj);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_proj.weight", il);   FIND_MAT(nm, L->idx_k_proj);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_norm.weight", il);   FIND_BDA(nm, L->idx_q_norm);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_norm.weight", il);   FIND_BDA(nm, L->idx_k_norm);
        }

        for (uint32_t p = 0; p < eng->hp.n_ple_layers; ++p) {
            if ((uint32_t)eng->hp.ple_layers[p] == il) {
                L->has_ple = true;
                snprintf(nm, sizeof(nm), "blk.%u.ple_key.weight", il);        FIND_MAT(nm, L->ple_key);
                snprintf(nm, sizeof(nm), "blk.%u.ple_value.weight", il);      FIND_MAT(nm, L->ple_value);
                snprintf(nm, sizeof(nm), "blk.%u.ple_norm_key.weight", il);   FIND_BDA(nm, L->ple_norm_key);
                snprintf(nm, sizeof(nm), "blk.%u.ple_norm_query.weight", il); FIND_BDA(nm, L->ple_norm_query);
                snprintf(nm, sizeof(nm), "blk.%u.ple_norm_conv.weight", il);  FIND_BDA(nm, L->ple_norm_conv);
                snprintf(nm, sizeof(nm), "blk.%u.ple_conv1d.weight", il);     FIND_BDA(nm, L->ple_conv1d);
            }
        }

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", il);         FIND_MAT(nm, L->ffn_gate_inp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", il);   FIND_BDA(nm, L->ffn_gate_inp_shexp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", il);       FIND_MAT(nm, L->ffn_gate_shexp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", il);         FIND_MAT(nm, L->ffn_up_shexp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", il);       FIND_MAT(nm, L->ffn_down_shexp);
    }

    if (!eng->cfg.no_mtp_load && eng->hp.nextn_predict_layers > 0U && eng->hp.n_layers >= 2U) {
        const uint32_t il = eng->hp.n_layers - 1U;
        snprintf(nm, sizeof(nm), "blk.%u.nextn.eh_proj.weight", il);      FIND_MAT(nm, eng->mtp_eh_proj);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.enorm.weight", il);        FIND_BDA(nm, eng->mtp_enorm_bda);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hnorm.weight", il);        FIND_BDA(nm, eng->mtp_hnorm_bda);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_norm.weight", il); FIND_BDA(nm, eng->mtp_hc_head_norm);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_down.weight", il); FIND_MAT(nm, eng->mtp_hc_head_down);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_up.weight", il);   FIND_MAT(nm, eng->mtp_hc_head_up);
        if (eng->mtp_eh_proj.bda && eng->mtp_enorm_host && eng->mtp_hnorm_host) {
            eng->has_mtp = true;
        }
    }

#undef FIND_MAT
#undef FIND_BDA
    free(locs);

    if (eng->cfg.lm_lora_path && eng->cfg.lm_lora_path[0] != '\0') {
        const char *lp = eng->cfg.lm_lora_path;
        HANDLE hf = CreateFileA(lp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, NULL);
        if (hf == INVALID_HANDLE_VALUE) {
            set_err(err_buf, err_cap, "lm-lora open failed: %s", lp);
            return -19;
        }
        uint32_t hdr[8] = {0};
        DWORD got = 0;
        if (!ReadFile(hf, hdr, sizeof(hdr), &got, NULL) || got != sizeof(hdr) ||
            hdr[0] != SC_LM_LORA_MAGIC || hdr[1] != 1U) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "lm-lora invalid header: %s", lp);
            return -19;
        }
        const uint32_t l_vocab  = hdr[2];
        const uint32_t l_hidden = hdr[3];
        const uint32_t l_rank   = hdr[4];
        float l_scale = 0.0f;
        memcpy(&l_scale, &hdr[5], sizeof(float));
        if (l_vocab != eng->hp.vocab_size || l_hidden != eng->hp.hidden_size ||
            l_rank == 0U || l_rank > 256U || !isfinite(l_scale)) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "lm-lora shape mismatch (v=%u h=%u r=%u s=%.3f vs model v=%u h=%u)",
                    l_vocab, l_hidden, l_rank, (double)l_scale, eng->hp.vocab_size, eng->hp.hidden_size);
            return -19;
        }
        const uint64_t a_bytes = (uint64_t)l_rank * l_hidden * 2ULL;
        const uint64_t a_pad   = (16ULL - (a_bytes & 15ULL)) & 15ULL;
        const uint64_t b_bytes = (uint64_t)l_vocab * l_rank * 2ULL;
        const uint64_t z_bytes = (uint64_t)SC_LM_LORA_MAX_M * l_rank * 4ULL;
        const uint64_t b_off   = (a_bytes + 15ULL) & ~15ULL;
        const uint64_t z_off   = (b_off + b_bytes + 15ULL) & ~15ULL;
        const uint64_t d_off   = (z_off + z_bytes + 15ULL) & ~15ULL;
        const uint64_t tot_sz  = (d_off + 32ULL + 4095ULL) & ~4095ULL;
        if (!sc_vk_slab_alloc(&eng->vk, tot_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->lm_lora_slab)) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "lm-lora DEVICE_LOCAL alloc (%llu B) failed", (unsigned long long)tot_sz);
            return -19;
        }
        const uint64_t file_payload = a_bytes + a_pad + b_bytes;
        const uint64_t chunk_cap = (eng->staging_slab.size < (16ULL << 20)) ? eng->staging_slab.size : (16ULL << 20);
        uint64_t f_done = 0ULL;
        bool ok_io = true;
        while (f_done < file_payload) {
            uint64_t want = file_payload - f_done;
            if (want > chunk_cap) want = chunk_cap;
            uint64_t off_in_chunk = 0ULL;
            while (off_in_chunk < want) {
                DWORD nread = 0;
                DWORD req = (DWORD)(want - off_in_chunk);
                if (!ReadFile(hf, (uint8_t *)eng->staging_slab.mapped + off_in_chunk, req, &nread, NULL) || nread == 0) {
                    ok_io = false;
                    break;
                }
                off_in_chunk += nread;
            }
            if (!ok_io || !sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                  eng->lm_lora_slab.buffer, f_done, want)) {
                ok_io = false;
                break;
            }
            f_done += want;
        }
        CloseHandle(hf);
        if (!ok_io) {
            sc_vk_slab_free(&eng->vk, &eng->lm_lora_slab);
            set_err(err_buf, err_cap, "lm-lora read/upload failed: %s", lp);
            return -19;
        }
        eng->lm_lora_a_bda    = eng->lm_lora_slab.bda;
        eng->lm_lora_b_bda    = eng->lm_lora_slab.bda + b_off;
        eng->lm_lora_z_bda    = eng->lm_lora_slab.bda + z_off;
        eng->lm_lora_desc_bda = eng->lm_lora_slab.bda + d_off;
        eng->lm_lora_vocab    = l_vocab;
        eng->lm_lora_hidden   = l_hidden;
        eng->lm_lora_rank     = l_rank;
        eng->lm_lora_scale    = l_scale;
        sc_lm_lora_desc_t desc = {
            .b_bda = eng->lm_lora_b_bda,
            .z_bda = eng->lm_lora_z_bda,
            .r     = l_rank,
            .pad   = 0U
        };
        memcpy(eng->staging_slab.mapped, &desc, sizeof(desc));
        if (!sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                    eng->lm_lora_slab.buffer, d_off, sizeof(desc))) {
            sc_vk_slab_free(&eng->vk, &eng->lm_lora_slab);
            set_err(err_buf, err_cap, "lm-lora desc upload failed");
            return -19;
        }
        eng->lm_lora_loaded = true;
        fprintf(stderr, "[scoria] lm-lora loaded: %s (vocab=%u hidden=%u r=%u scale=%.4f, %.2f MiB)\n",
                lp, l_vocab, l_hidden, l_rank, (double)l_scale, (double)tot_sz / 1048576.0);
    }

    if (eng->cfg.attn_lora_path && eng->cfg.attn_lora_path[0] != '\0') {
        const char *lp = eng->cfg.attn_lora_path;
        HANDLE hf = CreateFileA(lp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, NULL);
        if (hf == INVALID_HANDLE_VALUE) {
            set_err(err_buf, err_cap, "lora open failed: %s", lp);
            return -20;
        }
        LARGE_INTEGER fsz = {0};
        uint32_t hdr[8] = {0};
        DWORD got = 0;
        if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 32 ||
            !ReadFile(hf, hdr, sizeof(hdr), &got, NULL) || got != sizeof(hdr) ||
            hdr[0] != SC_ATTN_LORA_MAGIC || hdr[1] != 1U) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "lora invalid header: %s", lp);
            return -20;
        }
        const uint32_t n_ent    = hdr[2];
        const uint32_t max_rank = hdr[3];
        float f_scale = 0.0f;
        memcpy(&f_scale, &hdr[4], sizeof(float));
        const float eff_scale = eng->cfg.attn_lora_scale_set ? (f_scale * eng->cfg.attn_lora_scale) : f_scale;
        if (n_ent == 0U || n_ent > SC_N_LAYERS * 4U || max_rank == 0U || max_rank > 256U || !isfinite(eff_scale)) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "lora bad meta (n=%u r=%u s=%.3f)", n_ent, max_rank, (double)eff_scale);
            return -20;
        }
        const uint64_t tbl_bytes = (uint64_t)n_ent * 32ULL;
        if ((uint64_t)fsz.QuadPart <= 32ULL + tbl_bytes) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "lora truncated table: %s", lp);
            return -20;
        }
        const uint64_t payload_bytes = (uint64_t)fsz.QuadPart - 32ULL - tbl_bytes;
        uint32_t *tbl = (uint32_t *)malloc((size_t)tbl_bytes);
        if (!tbl || !ReadFile(hf, tbl, (DWORD)tbl_bytes, &got, NULL) || got != (DWORD)tbl_bytes) {
            free(tbl);
            CloseHandle(hf);
            set_err(err_buf, err_cap, "lora read table failed: %s", lp);
            return -20;
        }
        memset(eng->attn_lora, 0, sizeof(eng->attn_lora));
        uint64_t z_stride = ((uint64_t)SC_PF_SUB * max_rank * 4ULL + 15ULL) & ~15ULL;
        uint64_t z_off    = (payload_bytes + 15ULL) & ~15ULL;
        uint64_t tot_sz   = (z_off + 3ULL * z_stride + 4095ULL) & ~4095ULL;
        for (uint32_t ei = 0U; ei < n_ent; ++ei) {
            const uint32_t *e = tbl + (size_t)ei * 8U;
            const uint32_t il = e[0], pj = e[1], N = e[2], K = e[3], R = e[4], a_off = e[6], b_off = e[7];
            if (il >= eng->hp.n_layers || il >= SC_N_LAYERS || eng->hp.recurrent_layers[il] ||
                pj >= 4U || R == 0U || R > max_rank || (a_off & 15U) || (b_off & 15U) ||
                eng->attn_lora[il].p[pj].a_bda != 0ULL) {
                free(tbl); CloseHandle(hf);
                set_err(err_buf, err_cap, "lora invalid entry %u (L%u p%u r=%u)", ei, il, pj, R);
                return -20;
            }
            const sc_gpu_layer_t *L = &eng->layers[il];
            const sc_gpu_mat_t *m = (pj == 0U) ? &L->attn_q : (pj == 1U) ? &L->attn_k
                                  : (pj == 2U) ? &L->attn_v : &L->attn_output;
            const uint64_t a_bytes = (uint64_t)R * K * 2ULL;
            const uint64_t b_bytes = (uint64_t)N * R * 2ULL;
            if (N != m->ne1 || K != m->ne0 ||
                (uint64_t)a_off + a_bytes > payload_bytes ||
                (uint64_t)b_off + b_bytes > payload_bytes) {
                free(tbl); CloseHandle(hf);
                set_err(err_buf, err_cap, "lora shape/bounds mismatch L%u p%u (%ux%u vs %ux%u)",
                        il, pj, N, K, m->ne1, m->ne0);
                return -20;
            }
        }
        if (!sc_vk_slab_alloc(&eng->vk, tot_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->attn_lora_slab)) {
            free(tbl); CloseHandle(hf);
            set_err(err_buf, err_cap, "lora DEVICE_LOCAL alloc (%llu B) failed", (unsigned long long)tot_sz);
            return -20;
        }
        const uint64_t chunk_cap = (eng->staging_slab.size < (16ULL << 20)) ? eng->staging_slab.size : (16ULL << 20);
        uint64_t f_done = 0ULL;
        bool ok_io = true;
        while (f_done < payload_bytes) {
            uint64_t want = payload_bytes - f_done;
            if (want > chunk_cap) want = chunk_cap;
            uint64_t off_in_chunk = 0ULL;
            while (off_in_chunk < want) {
                DWORD nread = 0;
                DWORD req = (DWORD)(want - off_in_chunk);
                if (!ReadFile(hf, (uint8_t *)eng->staging_slab.mapped + off_in_chunk, req, &nread, NULL) || nread == 0) {
                    ok_io = false; break;
                }
                off_in_chunk += nread;
            }
            if (!ok_io || !sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                  eng->attn_lora_slab.buffer, f_done, want)) {
                ok_io = false; break;
            }
            f_done += want;
        }
        CloseHandle(hf);
        if (!ok_io) {
            free(tbl);
            sc_vk_slab_free(&eng->vk, &eng->attn_lora_slab);
            set_err(err_buf, err_cap, "lora read/upload failed: %s", lp);
            return -20;
        }
        for (uint32_t ei = 0U; ei < n_ent; ++ei) {
            const uint32_t *e = tbl + (size_t)ei * 8U;
            eng->attn_lora[e[0]].p[e[1]] = (sc_attn_lora_proj_t){
                .a_bda = eng->attn_lora_slab.bda + (uint64_t)e[6],
                .b_bda = eng->attn_lora_slab.bda + (uint64_t)e[7],
                .N = e[2], .K = e[3], .R = e[4], .pad = 0U
            };
        }
        free(tbl);
        for (uint32_t p = 0U; p < 3U; ++p) {
            eng->attn_lora_z_bda[p] = eng->attn_lora_slab.bda + z_off + (uint64_t)p * z_stride;
        }
        eng->attn_lora_scale  = eff_scale;
        eng->attn_lora_loaded = true;
        fprintf(stderr, "[scoria] lora loaded: %s (entries=%u max_r=%u scale=%.4f, %.2f MiB)\n",
                lp, n_ent, max_rank, (double)eff_scale, (double)tot_sz / 1048576.0);
    }
    if (eng->cfg.writer_overlay_path && eng->cfg.writer_overlay_path[0] != '\0') {
        const char *op = eng->cfg.writer_overlay_path;
        FILE *of = fopen(op, "rb");
        uint32_t hdr[8] = { 0 };
        if (!of || fread(hdr, sizeof(hdr), 1U, of) != 1U ||
            hdr[0] != SC_OVL_MAGIC || hdr[1] != 1U || hdr[2] != eng->hp.hidden_size) {
            if (of) fclose(of);
            set_err(err_buf, err_cap, "writer overlay invalid header: %s", op);
            return -21;
        }
        float hscale = 0.0f;
        memcpy(&hscale, &hdr[3], sizeof(float));
        float eff_scale = (eng->cfg.writer_overlay_scale > 0.0f) ? eng->cfg.writer_overlay_scale : hscale;
        const uint32_t odim = hdr[2];
        const size_t vbytes = (size_t)odim * sizeof(float);
        float *hv = (float *)malloc(vbytes);
        if (!hv || fread(hv, 1U, vbytes, of) != vbytes || !isfinite(eff_scale)) {
            free(hv);
            fclose(of);
            set_err(err_buf, err_cap, "writer overlay read failed: %s", op);
            return -21;
        }
        fclose(of);
        if (!sc_vk_slab_alloc(&eng->vk, 16384ULL, SC_VK_MEM_HOST_CACHED, 0, &eng->writer_ovl_slab)) {
            free(hv);
            set_err(err_buf, err_cap, "writer overlay slab alloc failed");
            return -21;
        }
        memcpy(eng->writer_ovl_slab.mapped, hv, vbytes);
        eng->writer_ovl_host    = hv;
        eng->writer_ovl_bda     = eng->writer_ovl_slab.bda;
        eng->writer_ovl_dim     = odim;
        eng->writer_ovl_scale   = eff_scale;
        eng->has_writer_overlay = true;
        fprintf(stderr, "[scoria] writer overlay loaded: %s (dim=%u scale=%.4f)\n",
                op, odim, (double)eff_scale);
    }
    return 0;
}

/* ---- Pipeline Loader ---- */

static bool load_all_pipelines(sc_engine_t *eng, const char *spv_dir, char *err_buf, size_t err_cap) {
    char p[512];
#define LOAD_PIPE(dst, fname, pcsz, sg, spec) do { \
    snprintf(p, sizeof(p), "%s/%s", spv_dir, (fname)); \
    if (!sc_vk_pipeline_create_file(&eng->vk, p, (uint32_t)(pcsz), (sg), (spec), &(dst))) { \
        set_err(err_buf, err_cap, "failed creating pipeline %s", p); \
        return false; \
    } \
} while (0)

    const bool build_w64 = (eng->vk.max_subgroup_size >= 64U);

    static const uint32_t k_max_m[3] = { 1U, 2U, 4U };
    LOAD_PIPE(eng->p_quant_q8_1,  "quantize_q8_1.spv",  sizeof(pc_quant_q8_1_t),   32U, NULL);
    LOAD_PIPE(eng->p_mv_f32,      "matvec_f32.spv",     sizeof(pc_matvec_t),       32U, NULL);
    LOAD_PIPE(eng->p_mv_f16,      "matvec_f16.spv",     sizeof(pc_matvec_t),       32U, NULL);
    for (uint32_t ms = 0U; ms < 3U; ++ms) {
        uint32_t mm = k_max_m[ms];
        VkSpecializationMapEntry em = { 2, 0, sizeof(uint32_t) };
        VkSpecializationInfo sim = { 1, &em, sizeof(uint32_t), &mm };
        uint32_t sv_soa[2] = { mm, 1U };
        VkSpecializationMapEntry em_soa[2] = {
            { 2, 0, sizeof(uint32_t) },
            { 3, sizeof(uint32_t), sizeof(uint32_t) }
        };
        VkSpecializationInfo sim_soa = { 2, em_soa, sizeof(sv_soa), sv_soa };
        uint32_t sv_q5k[3] = { mm, 0U, 1U };
        VkSpecializationMapEntry em_q5k[3] = {
            { 2, 0, sizeof(uint32_t) },
            { 3, sizeof(uint32_t), sizeof(uint32_t) },
            { 4, 2U * sizeof(uint32_t), sizeof(uint32_t) }
        };
        VkSpecializationInfo sim_q5k = { 3, em_q5k, sizeof(sv_q5k), sv_q5k };
        LOAD_PIPE(eng->p_mv_q8_0[ms],          "matvec_q8_0.spv",        sizeof(pc_matvec_t),    32U, &sim);
        LOAD_PIPE(eng->p_mv_q4_k[ms],          "matvec_q4_k.spv",        sizeof(pc_matvec_t),    32U, &sim);
        LOAD_PIPE(eng->p_mv_q4_k_soa[ms],      "matvec_q4_k.spv",        sizeof(pc_matvec_t),    32U, &sim_soa);
        LOAD_PIPE(eng->p_mv_q5_k[ms],          "matvec_q5_k.spv",        sizeof(pc_matvec_t),    32U, &sim);
        LOAD_PIPE(eng->p_lm_argmax_q4k[ms],    "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 32U, &sim);
        LOAD_PIPE(eng->p_lm_argmax_q4k_soa[ms],"lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 32U, &sim_soa);
        LOAD_PIPE(eng->p_lm_argmax_q5k[ms],    "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 32U, &sim_q5k);
        LOAD_PIPE(eng->p_lm_topk_q4k[ms],      "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   32U, &sim);
        LOAD_PIPE(eng->p_lm_topk_q4k_soa[ms],  "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   32U, &sim_soa);
        LOAD_PIPE(eng->p_lm_topk_q5k[ms],      "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   32U, &sim_q5k);
        if (build_w64) {
            LOAD_PIPE(eng->p_mv_q8_0_w64[ms],          "matvec_q8_0.spv",        sizeof(pc_matvec_t),    64U, &sim);
            LOAD_PIPE(eng->p_mv_q4_k_w64[ms],          "matvec_q4_k.spv",        sizeof(pc_matvec_t),    64U, &sim);
            LOAD_PIPE(eng->p_mv_q4_k_soa_w64[ms],      "matvec_q4_k.spv",        sizeof(pc_matvec_t),    64U, &sim_soa);
            LOAD_PIPE(eng->p_mv_q4_k_multi3_w64[ms],   "matvec_q4_k_multi3.spv", sizeof(pc_mv_q4k_multi3_t), 64U, &sim);
            LOAD_PIPE(eng->p_mv_q5_k_w64[ms],          "matvec_q5_k.spv",        sizeof(pc_matvec_t),    64U, &sim);
            LOAD_PIPE(eng->p_lm_argmax_q4k_w64[ms],    "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 64U, &sim);
            LOAD_PIPE(eng->p_lm_argmax_q4k_soa_w64[ms],"lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 64U, &sim_soa);
            LOAD_PIPE(eng->p_lm_argmax_q5k_w64[ms],    "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 64U, &sim_q5k);
            LOAD_PIPE(eng->p_lm_topk_q4k_w64[ms],      "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   64U, &sim);
            LOAD_PIPE(eng->p_lm_topk_q4k_soa_w64[ms],  "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   64U, &sim_soa);
            LOAD_PIPE(eng->p_lm_topk_q5k_w64[ms],      "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   64U, &sim_q5k);
        }
        if (eng->cfg.lm_lora_path && eng->cfg.lm_lora_path[0] != '\0') {
            uint32_t sv_l[2] = { mm, 1U };
            VkSpecializationMapEntry em_l[2] = {
                { 2, 0, sizeof(uint32_t) },
                { 5, sizeof(uint32_t), sizeof(uint32_t) }
            };
            VkSpecializationInfo sim_l = { 2, em_l, sizeof(sv_l), sv_l };
            uint32_t sv_sl[3] = { mm, 1U, 1U };
            VkSpecializationMapEntry em_sl[3] = {
                { 2, 0, sizeof(uint32_t) },
                { 3, sizeof(uint32_t), sizeof(uint32_t) },
                { 5, 2U * sizeof(uint32_t), sizeof(uint32_t) }
            };
            VkSpecializationInfo sim_sl = { 3, em_sl, sizeof(sv_sl), sv_sl };
            uint32_t sv_q5l[4] = { mm, 0U, 1U, 1U };
            VkSpecializationMapEntry em_q5l[4] = {
                { 2, 0, sizeof(uint32_t) },
                { 3, sizeof(uint32_t), sizeof(uint32_t) },
                { 4, 2U * sizeof(uint32_t), sizeof(uint32_t) },
                { 5, 3U * sizeof(uint32_t), sizeof(uint32_t) }
            };
            VkSpecializationInfo sim_q5l = { 4, em_q5l, sizeof(sv_q5l), sv_q5l };
            LOAD_PIPE(eng->p_lm_argmax_q4k_lora[ms],     "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 32U, &sim_l);
            LOAD_PIPE(eng->p_lm_argmax_q4k_soa_lora[ms], "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 32U, &sim_sl);
            LOAD_PIPE(eng->p_lm_argmax_q5k_lora[ms],     "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 32U, &sim_q5l);
            LOAD_PIPE(eng->p_lm_topk_q4k_lora[ms],       "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   32U, &sim_l);
            LOAD_PIPE(eng->p_lm_topk_q4k_soa_lora[ms],   "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   32U, &sim_sl);
            LOAD_PIPE(eng->p_lm_topk_q5k_lora[ms],       "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   32U, &sim_q5l);
            if (build_w64) {
                LOAD_PIPE(eng->p_lm_argmax_q4k_w64_lora[ms],     "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 64U, &sim_l);
                LOAD_PIPE(eng->p_lm_argmax_q4k_soa_w64_lora[ms], "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 64U, &sim_sl);
                LOAD_PIPE(eng->p_lm_argmax_q5k_w64_lora[ms],     "lm_head_argmax_q4k.spv", sizeof(pc_lm_argmax_t), 64U, &sim_q5l);
                LOAD_PIPE(eng->p_lm_topk_q4k_w64_lora[ms],       "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   64U, &sim_l);
                LOAD_PIPE(eng->p_lm_topk_q4k_soa_w64_lora[ms],   "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   64U, &sim_sl);
                LOAD_PIPE(eng->p_lm_topk_q5k_w64_lora[ms],       "lm_head_topk_q4k.spv",   sizeof(pc_lm_topk_t),   64U, &sim_q5l);
            }
        }
        LOAD_PIPE(eng->p_mv_q4_k_multi3[ms], "matvec_q4_k_multi3.spv", sizeof(pc_mv_q4k_multi3_t), 32U, &sim);
        LOAD_PIPE(eng->p_hc_up_mix[ms],      "hc_up_mix.spv",          sizeof(pc_hc_up_mix_t),     32U, &sim);
        LOAD_PIPE(eng->p_hc_up_mix_q4k[ms],  "hc_up_mix.spv",          sizeof(pc_hc_up_mix_t),     32U, &sim_soa);
    }
    LOAD_PIPE(eng->p_mv_f16_dual,  "matvec_f16_dual.spv",   sizeof(pc_mv_f16_dual_t),   32U, NULL);
    if (eng->cfg.lm_lora_path && eng->cfg.lm_lora_path[0] != '\0') {
        LOAD_PIPE(eng->p_lm_lora_add, "lm_lora_add.spv", sizeof(pc_lm_lora_t), 32U, NULL);
    }
    if (eng->cfg.attn_lora_path && eng->cfg.attn_lora_path[0] != '\0') {
        LOAD_PIPE(eng->p_lora_add_f16, "lora_add_f16.spv", sizeof(pc_lm_lora_t), 32U, NULL);
    }
    LOAD_PIPE(eng->p_iq4xs_repack, "iq4xs_repack_soa.spv",  sizeof(pc_iq4xs_repack_t), 32U, NULL);
    LOAD_PIPE(eng->p_hc_up_mix_pf, "hc_up_mix_prefill.spv", sizeof(pc_hc_up_mix_t),     32U, NULL);
    LOAD_PIPE(eng->p_mv_iq4_xs,   "matvec_iq4_xs.spv",  sizeof(pc_matvec_t),       32U, NULL);
    LOAD_PIPE(eng->p_gemm_q4_k,   "gemm_q4_k.spv",      sizeof(pc_matvec_t),       32U, NULL);
    LOAD_PIPE(eng->p_gemm_q8_0,   "gemm_q8_0.spv",      sizeof(pc_matvec_t),       32U, NULL);
    {
        uint32_t soa1 = 1U;
        VkSpecializationMapEntry e_soa = { 3, 0, sizeof(uint32_t) };
        VkSpecializationInfo si_soa = { 1, &e_soa, sizeof(uint32_t), &soa1 };
        LOAD_PIPE(eng->p_gemm_q4_k_soa, "gemm_q4_k.spv", sizeof(pc_matvec_t),      32U, &si_soa);
        LOAD_PIPE(eng->p_gemm_q4_k_lds,     "gemm_q4_k_lds.spv", sizeof(pc_matvec_t), 32U, NULL);
        LOAD_PIPE(eng->p_gemm_q4_k_soa_lds, "gemm_q4_k_lds.spv", sizeof(pc_matvec_t), 32U, &si_soa);
        for (uint32_t op = 0U; op < 4U; ++op) {
            VkSpecializationMapEntry de = { 0, 0, sizeof(uint32_t) };
            VkSpecializationInfo dsi = { 1, &de, sizeof(uint32_t), &op };
            LOAD_PIPE(eng->p_gemm_dp4a[op], "gemm_q4k_q80_dp4a.spv", sizeof(pc_matvec_t), 32U, &dsi);
        }
        if (build_w64) {
            LOAD_PIPE(eng->p_gemm_q4_k_soa_w64,     "gemm_q4_k.spv",     sizeof(pc_matvec_t), 64U, &si_soa);
            LOAD_PIPE(eng->p_gemm_q4_k_lds_w64,     "gemm_q4_k_lds.spv", sizeof(pc_matvec_t), 64U, NULL);
            LOAD_PIPE(eng->p_gemm_q4_k_soa_lds_w64, "gemm_q4_k_lds.spv", sizeof(pc_matvec_t), 64U, &si_soa);
            LOAD_PIPE(eng->p_gemm_q8_0_lds_w64,     "gemm_q8_0_lds.spv", sizeof(pc_matvec_t), 64U, NULL);
        }
    }
    if (build_w64) {
        LOAD_PIPE(eng->p_gemm_q4_k_w64, "gemm_q4_k.spv", sizeof(pc_matvec_t),      64U, NULL);
        LOAD_PIPE(eng->p_gemm_q8_0_w64, "gemm_q8_0.spv", sizeof(pc_matvec_t),      64U, NULL);
    }
    {
        /* M = 17..64 4-Wave shared-weight GEMM: W32 uses lsz=128 (4xW32), W64 uses lsz=256 (4xW64) */
        VkSpecializationMapEntry e_q4[4] = {
            { 3, 0U * sizeof(uint32_t), sizeof(uint32_t) }, /* SOA_Q4K */
            { 4, 1U * sizeof(uint32_t), sizeof(uint32_t) }, /* local_size_x */
            { 5, 2U * sizeof(uint32_t), sizeof(uint32_t) }, /* TILE_M64 */
            { 6, 3U * sizeof(uint32_t), sizeof(uint32_t) }  /* ROWS_PER_TILE */
        };
        VkSpecializationMapEntry e_q8[3] = {
            { 4, 0U * sizeof(uint32_t), sizeof(uint32_t) }, /* local_size_x */
            { 5, 1U * sizeof(uint32_t), sizeof(uint32_t) }, /* TILE_M64 */
            { 6, 2U * sizeof(uint32_t), sizeof(uint32_t) }  /* ROWS_PER_TILE */
        };
        uint32_t v_q4_a32[4] = { 0U, 128U, 1U, SC_PF_GEMM_RPT };
        uint32_t v_q4_s32[4] = { 1U, 128U, 1U, SC_PF_GEMM_RPT };
        uint32_t v_q8_32[3]  = {     128U, 1U, SC_PF_GEMM_RPT };
        VkSpecializationInfo si_q4_a32 = { 4, e_q4, sizeof(v_q4_a32), v_q4_a32 };
        VkSpecializationInfo si_q4_s32 = { 4, e_q4, sizeof(v_q4_s32), v_q4_s32 };
        VkSpecializationInfo si_q8_32  = { 3, e_q8, sizeof(v_q8_32),  v_q8_32  };
        LOAD_PIPE(eng->p_gemm_q4_k_m64,     "gemm_q4_k.spv", sizeof(pc_matvec_t), 32U, &si_q4_a32);
        LOAD_PIPE(eng->p_gemm_q4_k_soa_m64, "gemm_q4_k.spv", sizeof(pc_matvec_t), 32U, &si_q4_s32);
        LOAD_PIPE(eng->p_gemm_q8_0_m64,     "gemm_q8_0.spv", sizeof(pc_matvec_t), 32U, &si_q8_32);
        {
            uint32_t tm64 = 1U;
            VkSpecializationMapEntry e_tm = { 5, 0, sizeof(uint32_t) };
            VkSpecializationInfo si_tm = { 1, &e_tm, sizeof(uint32_t), &tm64 };
            LOAD_PIPE(eng->p_gemm_f32_m64, "matvec_f32.spv", sizeof(pc_matvec_t), 32U, &si_tm);
            uint32_t tm8 = 2U;
            VkSpecializationInfo si_tm8 = { 1, &e_tm, sizeof(uint32_t), &tm8 };
            LOAD_PIPE(eng->p_gemm_f32_m8,  "matvec_f32.spv", sizeof(pc_matvec_t), 32U, &si_tm8);
        }
        if (build_w64) {
            uint32_t v_q4_a64[4] = { 0U, 256U, 1U, SC_PF_GEMM_RPT };
            uint32_t v_q4_s64[4] = { 1U, 256U, 1U, SC_PF_GEMM_RPT };
            uint32_t v_q8_64[3]  = {     256U, 1U, SC_PF_GEMM_RPT };
            VkSpecializationInfo si_q4_a64 = { 4, e_q4, sizeof(v_q4_a64), v_q4_a64 };
            VkSpecializationInfo si_q4_s64 = { 4, e_q4, sizeof(v_q4_s64), v_q4_s64 };
            VkSpecializationInfo si_q8_64  = { 3, e_q8, sizeof(v_q8_64),  v_q8_64  };
            LOAD_PIPE(eng->p_gemm_q4_k_m64_w64,     "gemm_q4_k.spv", sizeof(pc_matvec_t), 64U, &si_q4_a64);
            LOAD_PIPE(eng->p_gemm_q4_k_soa_m64_w64, "gemm_q4_k.spv", sizeof(pc_matvec_t), 64U, &si_q4_s64);
            LOAD_PIPE(eng->p_gemm_q8_0_m64_w64,     "gemm_q8_0.spv", sizeof(pc_matvec_t), 64U, &si_q8_64);
        }
    }
    LOAD_PIPE(eng->p_rmsnorm_rope,"rmsnorm_rope.spv",   sizeof(pc_rmsnorm_rope_t), 32U, NULL);
    LOAD_PIPE(eng->p_hc,              "hc_mix_combine.spv",  sizeof(pc_hc_t),              32U, NULL);
    LOAD_PIPE(eng->p_hc_combine_norm, "hc_combine_norm.spv", sizeof(pc_hc_combine_norm_t), 32U, NULL);
    LOAD_PIPE(eng->p_ple,         "ple_engram.spv",     sizeof(pc_ple_t),          32U, NULL);
    LOAD_PIPE(eng->p_deltanet,    "deltanet_step.spv",  sizeof(pc_deltanet_t),     32U, NULL);
    LOAD_PIPE(eng->p_deltanet_ckpt,"deltanet_ckpt.spv", sizeof(pc_deltanet_ckpt_t),32U, NULL);
    LOAD_PIPE(eng->p_deltanet_ckpt_m8,"deltanet_ckpt_m8.spv", sizeof(pc_deltanet_ckpt_t),32U, NULL);
    LOAD_PIPE(eng->p_deltanet_prefill,"deltanet_prefill.spv", sizeof(pc_deltanet_ckpt_t),32U, NULL);
    LOAD_PIPE(eng->p_dn_burst_rp,     "deltanet_burst_replay.spv", sizeof(pc_dn_burst_rp_t), 32U, NULL);
    LOAD_PIPE(eng->p_qsa_idx,     "qsa_indexer.spv",    sizeof(pc_qsa_idx_t),      32U, NULL);
    LOAD_PIPE(eng->p_router,      "moe_router.spv",     sizeof(pc_router_t),       32U, NULL);
    LOAD_PIPE(eng->p_q4la,        "q4la_lookahead.spv", sizeof(pc_q4la_t),         32U, NULL);
    LOAD_PIPE(eng->p_moe_sched,   "moe_schedule.spv",   sizeof(pc_moe_sched_t),    32U, NULL);
    LOAD_PIPE(eng->p_moe_reduce,  "moe_reduce.spv",     sizeof(pc_moe_reduce_t),   32U, NULL);
    LOAD_PIPE(eng->p_kv_store,    "kv_quant_store.spv", sizeof(pc_kv_store_t),     32U, NULL);
    LOAD_PIPE(eng->p_argmax,      "argmax_vocab.spv",   sizeof(pc_argmax_t),       32U, NULL);
    LOAD_PIPE(eng->p_topk_reduce, "topk_vocab_reduce.spv", sizeof(pc_topk_reduce_t), 32U, NULL);
    LOAD_PIPE(eng->p_requant_q4k, "requant_q8_to_q4k.spv", sizeof(pc_requant_q4k_t), 32U, NULL);
    if (eng->cfg.writer_overlay_path && eng->cfg.writer_overlay_path[0] != '\0') {
        LOAD_PIPE(eng->p_writer_overlay, "writer_overlay.spv", sizeof(pc_writer_overlay_t), 32U, NULL);
    }
    if (eng->hp.is_exl3) {
        for (uint32_t op = 0U; op < 2U; ++op) {
            uint32_t xfv[4] = { op, 6U, 1U, 1U };
            VkSpecializationMapEntry xfe[4] = {
                { 0, 0U, 4U }, { 1, 4U, 4U }, { 2, 8U, 4U }, { 3, 12U, 4U }
            };
            VkSpecializationInfo xfsi = { 4, xfe, sizeof(xfv), xfv };
            LOAD_PIPE(eng->p_moe_exl3_xf[op], "moe_expert_exl3.spv", sizeof(pc_moe_exl3_t), 32U, &xfsi);
        }
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            for (uint32_t ms = 0U; ms < 3U; ++ms) {
                VkSpecializationMapEntry me[4] = {
                    { 0, 0U, 4U }, { 1, 4U, 4U }, { 2, 8U, 4U }, { 3, 12U, 4U }
                };
                uint32_t vg[4] = { 2U, k_exl3_bits2[bi], k_max_m[ms], 1U };
                uint32_t vd[4] = { 3U, k_exl3_bits2[bi], k_max_m[ms], 1U };
                VkSpecializationInfo sig = { 4, me, sizeof(vg), vg };
                VkSpecializationInfo sid = { 4, me, sizeof(vd), vd };
                LOAD_PIPE(eng->p_moe_exl3_g[bi][ms], "moe_expert_exl3.spv", sizeof(pc_moe_exl3_t), 32U, &sig);
                LOAD_PIPE(eng->p_moe_exl3_d[bi][ms], "moe_expert_exl3.spv", sizeof(pc_moe_exl3_t), 32U, &sid);
            }
        }
        for (uint32_t stg = 0U; stg < 2U; ++stg) {
            VkSpecializationMapEntry pe[4] = { { 0, 0U, 4U }, { 1, 4U, 4U }, { 2, 8U, 4U }, { 3, 12U, 4U } };
            uint32_t qv[3] = { 0U, 6U, stg };
            VkSpecializationInfo qsi = { 3, pe, sizeof(qv), qv };
            LOAD_PIPE(eng->p_moe_pf_exl3_q[stg], "moe_gemm_prefill_exl3.spv", sizeof(pc_moe_pf_exl3_t), 32U, &qsi);
            for (uint32_t bi = 0U; bi < 6U; ++bi) {
                uint32_t gv[4] = { 1U, k_exl3_bits2[bi], stg, 16U };
                uint32_t gv64[4] = { 1U, k_exl3_bits2[bi], stg, 64U };
                VkSpecializationInfo gsi = { 4, pe, sizeof(gv), gv };
                VkSpecializationInfo gsi64 = { 4, pe, sizeof(gv64), gv64 };
                LOAD_PIPE(eng->p_moe_pf_exl3_g[bi][stg], "moe_gemm_prefill_exl3.spv", sizeof(pc_moe_pf_exl3_t), 32U, &gsi);
                LOAD_PIPE(eng->p_moe_pf_exl3_g64[bi][stg], "moe_gemm_prefill_exl3.spv", sizeof(pc_moe_pf_exl3_t), 32U, &gsi64);
            }
        }
    }

    for (uint32_t kv_mode = 0; kv_mode < 2U; ++kv_mode) {
        uint32_t qv0[2] = { kv_mode, 0U };
        uint32_t qv1[2] = { kv_mode, 1U };
        VkSpecializationMapEntry qe[2] = { { 0, 0, sizeof(uint32_t) }, { 1, sizeof(uint32_t), sizeof(uint32_t) } };
        VkSpecializationInfo si0 = { 2, qe, sizeof(qv0), qv0 };
        VkSpecializationInfo si1 = { 2, qe, sizeof(qv1), qv1 };
        LOAD_PIPE(eng->p_qsa_attn[kv_mode],       "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32U, &si0);
        LOAD_PIPE(eng->p_qsa_attn_split[kv_mode], "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32U, &si1);
    }
    {
        uint32_t qv[2] = { 0U, 2U };
        VkSpecializationMapEntry qe[2] = { { 0, 0, sizeof(uint32_t) }, { 1, sizeof(uint32_t), sizeof(uint32_t) } };
        VkSpecializationInfo si = { 2, qe, sizeof(qv), qv };
        LOAD_PIPE(eng->p_qsa_combine, "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32U, &si);
    }

    for (uint32_t ec = 0; ec < 7U; ++ec) {
        for (uint32_t stg = 0; stg < 2U; ++stg) {
            {
                uint32_t gvals[2] = { ec, stg };
                VkSpecializationMapEntry gentr[2] = {
                    { 0, 0, sizeof(uint32_t) },
                    { 1, sizeof(uint32_t), sizeof(uint32_t) }
                };
                VkSpecializationInfo gsi = { 2, gentr, sizeof(gvals), gvals };
                LOAD_PIPE(eng->p_moe_gemm_pf[ec][stg], "moe_gemm_prefill.spv", sizeof(pc_moe_gemm_pf_t), 32U, &gsi);
            }
            for (uint32_t ms = 0; ms < 3U; ++ms) {
                uint32_t vals[3] = { ec, stg, k_max_m[ms] };
                VkSpecializationMapEntry entries[3] = {
                    { 0, 0, sizeof(uint32_t) },
                    { 1, sizeof(uint32_t), sizeof(uint32_t) },
                    { 2, 2U * sizeof(uint32_t), sizeof(uint32_t) }
                };
                VkSpecializationInfo si = { 3, entries, sizeof(vals), vals };
                LOAD_PIPE(eng->p_moe_swiglu[ec][stg][ms], "moe_expert_swiglu_fast.spv", sizeof(pc_moe_swiglu_t), 32U, &si);
            }
        }
    }
#undef LOAD_PIPE
    return true;
}

/* ---- Runtime Slabs + Dynamic <= 10.0 GB S3-FIFO Cache Allocation ---- */

static int alloc_runtime_and_cache(sc_engine_t *eng, char *err_buf, size_t err_cap) {
    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D      = hp->hidden_size;
    const uint32_t hc     = hp->hc_count;
    const uint32_t hc_dim = hc * D;

    /* 1. Count QSA & recurrent layers */
    eng->n_recr = 0;
    eng->n_qsa  = 0;
    for (uint32_t il = 0; il < hp->n_layers; ++il) {
        if (eng->cfg.no_mtp_load && il >= eng->n_trunk) {
            eng->recr_slot[il] = -1;
            eng->qsa_slot[il]  = -1;
            continue;
        }
        if (hp->recurrent_layers[il]) {
            eng->recr_slot[il] = (int8_t)eng->n_recr++;
            eng->qsa_slot[il]  = -1;
        } else {
            eng->qsa_slot[il]  = (int8_t)eng->n_qsa++;
            eng->recr_slot[il] = -1;
        }
    }

    /* 2. Allocate initial KV Cache chunks + ring-buffer idx_raw in heap[0] (chunked 4096-tok slabs) */
    uint32_t kv_hb = (uint32_t)sc_quant_row_bytes(eng->cfg.kv_f16 ? SC_TYPE_F16 : SC_TYPE_Q8_0, hp->key_length);
    uint32_t n_chunks = (eng->max_ctx + SC_KV_CHUNK_TOK - 1U) / SC_KV_CHUNK_TOK;
    if (n_chunks == 0U) n_chunks = 1U;
    if (n_chunks > SC_KV_MAX_CHUNKS) {
        set_err(err_buf, err_cap, "KV cache chunks %u exceed SC_KV_MAX_CHUNKS for ctx=%u", n_chunks, eng->max_ctx);
        return -1;
    }
    bool tiny_kv_test = (eng->cfg.max_cache_mib >= 48.0 && eng->cfg.max_cache_mib <= 128.0);
    eng->n_kv_chunks    = n_chunks;
    eng->kv_init_chunks = (n_chunks > SC_KV_INIT_CHUNKS && !tiny_kv_test) ? SC_KV_INIT_CHUNKS : n_chunks;
    uint32_t chunk_tok  = (n_chunks == 1U) ? eng->max_ctx : SC_KV_CHUNK_TOK;
    eng->kv_chunk_layer_bytes = ((uint64_t)chunk_tok * hp->n_heads_kv * kv_hb + 63ULL) & ~63ULL;
    eng->kv_chunk_bytes       = ((uint64_t)eng->n_qsa * 2ULL * eng->kv_chunk_layer_bytes + 4095ULL) & ~4095ULL;
    eng->kv_alloc_chunks      = eng->kv_init_chunks;
    eng->kv_alloc_ctx         = (n_chunks == 1U) ? eng->max_ctx : (eng->kv_init_chunks * SC_KV_CHUNK_TOK);
    memset(eng->kv_chunk_borrowed, 0, sizeof(eng->kv_chunk_borrowed));
    memset(eng->kv_chunk_slab_id, 0, sizeof(eng->kv_chunk_slab_id));

    uint64_t kv_one_layer = (uint64_t)eng->kv_init_chunks * eng->kv_chunk_layer_bytes;
    uint64_t idx_raw_one  = (uint64_t)SC_IDX_RAW_RING * hp->idx_key_length * 4ULL;
    uint64_t idx_pool_one = (uint64_t)((eng->max_ctx + 3U) / 4U) * hp->idx_key_length * 2ULL;
    uint64_t qsa_layer_bytes = ((kv_one_layer + 63ULL) & ~63ULL) * 2ULL
                             + ((idx_raw_one + 63ULL) & ~63ULL)
                             + ((idx_pool_one + 63ULL) & ~63ULL);

    uint32_t per_slab = (uint32_t)(SC_RES_SLAB_LIMIT / (qsa_layer_bytes ? qsa_layer_bytes : 1ULL));
    if (per_slab == 0) per_slab = 1;
    eng->n_kv_slabs = (eng->n_qsa + per_slab - 1U) / per_slab;
    if (eng->n_kv_slabs > SC_MAX_KV_SLABS) {
        set_err(err_buf, err_cap, "KV cache exceeds max slabs for ctx=%u", eng->max_ctx);
        return -1;
    }

    uint32_t q_cur = 0;
    for (uint32_t s = 0; s < eng->n_kv_slabs; ++s) {
        uint32_t cnt = eng->n_qsa - q_cur;
        if (cnt > per_slab) cnt = per_slab;
        uint64_t sz = (cnt * qsa_layer_bytes + 4095ULL) & ~4095ULL;
        if (!sc_vk_slab_alloc(&eng->vk, sz, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->kv_slabs[s])) {
            set_err(err_buf, err_cap, "KV slab %u alloc (%llu B) failed", s, (unsigned long long)sz);
            return -2;
        }
        uint64_t off = 0;
        for (uint32_t j = 0; j < cnt; ++j, ++q_cur) {
            sc_gpu_qsa_t *q = &eng->qsa[q_cur];
            q->buf           = eng->kv_slabs[s].buffer;
            q->kv_head_bytes = kv_hb;
            q->k_off         = off; q->k_bda        = eng->kv_slabs[s].bda + off; off += (kv_one_layer + 63ULL) & ~63ULL;
            q->v_off         = off; q->v_bda        = eng->kv_slabs[s].bda + off; off += (kv_one_layer + 63ULL) & ~63ULL;
            q->idx_raw_off   = off; q->idx_raw_bda  = eng->kv_slabs[s].bda + off; off += (idx_raw_one + 63ULL) & ~63ULL;
            q->idx_pool_off  = off; q->idx_pool_bda = eng->kv_slabs[s].bda + off; off += (idx_pool_one + 63ULL) & ~63ULL;
        }
    }

    /* 3. Allocate Recurrent State slab in heap[0] (DeltaNet ssm + conv + PLE conv_hist) */
    uint64_t ssm_one  = (uint64_t)hp->ssm_time_step_rank * hp->ssm_state_size * hp->ssm_state_size * 4ULL;
    uint32_t conv_dim = hp->ssm_state_size * hp->ssm_group_count * 2U + hp->ssm_state_size * hp->ssm_time_step_rank;
    uint64_t conv_one = (uint64_t)(hp->ssm_conv_kernel - 1U) * conv_dim * 4ULL;
    uint32_t ple_hist_len = (hp->ple_conv_kernel > 1U ? hp->ple_conv_kernel - 1U : 3U) * (hp->ple_ngram_size ? hp->ple_ngram_size : 3U);
    uint64_t ple_hist_bytes = (uint64_t)ple_hist_len * hc_dim * 4ULL;

    uint64_t st_off = 0;
    for (uint32_t r = 0; r < eng->n_recr; ++r) {
        eng->recr[r].ssm_off  = st_off; st_off += (ssm_one + 63ULL) & ~63ULL;
        eng->recr[r].conv_off = st_off; st_off += (conv_one + 63ULL) & ~63ULL;
    }
    eng->ple_hist_off = st_off;
    st_off += (ple_hist_bytes + 63ULL) & ~63ULL;
    uint64_t st_total = (st_off + 4095ULL) & ~4095ULL;
    if (st_total < 4096ULL) st_total = 4096ULL;

    eng->state_ssm_bytes  = ssm_one;
    eng->state_conv_bytes = conv_one;
    eng->kv_tokens        = (int32_t *)calloc(eng->max_ctx, sizeof(int32_t));
    eng->kv_len           = 0U;
    eng->state_ple_bytes  = ple_hist_bytes;

    if (!sc_vk_slab_alloc(&eng->vk, st_total, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->state_slab)) {
        set_err(err_buf, err_cap, "state_slab alloc (%llu B) failed", (unsigned long long)st_total);
        return -3;
    }
    /* P8-5B: Q/K conv ping-pong buffer (3 * 4096 * 4 = 48 KiB/layer -> 1.44 MiB total) */
    uint64_t qk_one = (uint64_t)(hp->ssm_conv_kernel - 1U) * (hp->ssm_state_size * hp->ssm_group_count * 2U) * 4ULL;
    uint64_t qk_step = (qk_one + 63ULL) & ~63ULL;
    uint64_t qk_total = (qk_step * (uint64_t)eng->n_recr + 4095ULL) & ~4095ULL;
    if (qk_total < 4096ULL) qk_total = 4096ULL;
    if (!sc_vk_slab_alloc(&eng->vk, qk_total, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->conv_alt_slab)) {
        set_err(err_buf, err_cap, "conv_alt_slab alloc (%llu B) failed", (unsigned long long)qk_total);
        return -3;
    }
    for (uint32_t r = 0; r < eng->n_recr; ++r) {
        eng->recr[r].ssm_bda      = eng->state_slab.bda + eng->recr[r].ssm_off;
        eng->recr[r].conv_bda     = eng->state_slab.bda + eng->recr[r].conv_off;
        eng->recr[r].conv_alt_off = (uint64_t)r * qk_step;
        eng->recr[r].conv_alt_bda = eng->conv_alt_slab.bda + eng->recr[r].conv_alt_off;
    }
    memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
    eng->ple_hist_bda = eng->state_slab.bda + eng->ple_hist_off;

    /* 3b. Allocate GPU MTP Checkpoint Ring (exact spec depth, 0 = disabled) in DEVICE_LOCAL */
    if (eng->cfg.max_ckpt_slots < 0) {
        eng->ckpt_cap = SC_MTP_MAX_CKPTS;
    } else if ((uint32_t)eng->cfg.max_ckpt_slots > SC_MTP_MAX_CKPTS) {
        eng->ckpt_cap = SC_MTP_MAX_CKPTS;
    } else {
        eng->ckpt_cap = (uint32_t)eng->cfg.max_ckpt_slots;
    }
    eng->slim_ckpt = false;
    eng->ckpt_ple_extra_off = 0ULL;
    eng->dn_replay_valid = false;
    eng->dn_replay_n_save = 0U;
    if (eng->n_recr > 0U && eng->ckpt_cap > 0U) {
        eng->dn_replay_layer_stride = 8ULL * 16448ULL * 4ULL;
        uint64_t rp_total = ((uint64_t)eng->n_recr * eng->dn_replay_layer_stride + 4095ULL) & ~4095ULL;
        (void)sc_vk_slab_alloc(&eng->vk, rp_total, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->dn_replay_slab);
    }
    if (eng->ckpt_cap > 1U && eng->cfg.slim_ckpt && !eng->cfg.dflash2_tree &&
        eng->n_recr > 0U && eng->dn_replay_slab.buffer != VK_NULL_HANDLE) {
        const uint32_t orig_cap = eng->ckpt_cap;
        const uint64_t ple_extra = ((uint64_t)(SC_MTP_MAX_CKPTS - 1U) * eng->state_ple_bytes + 4095ULL) & ~4095ULL;
        const uint64_t ckpt_total = eng->state_slab.size + ple_extra;
        if (sc_vk_slab_alloc(&eng->vk, ckpt_total, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->ckpt_slab) ||
            sc_vk_slab_alloc(&eng->vk, ckpt_total, SC_VK_MEM_HOST_CACHED, 0, &eng->ckpt_slab)) {
            eng->ckpt_cap = 1U;
            eng->slim_ckpt = true;
            eng->ckpt_ple_extra_off = eng->state_slab.size;
            double old_mib = (double)((uint64_t)orig_cap * eng->state_slab.size) / (1024.0 * 1024.0);
            double new_mib = (double)ckpt_total / (1024.0 * 1024.0);
            double rp_add  = (double)(eng->n_recr * 8ULL * 8192ULL * 4ULL) / (1024.0 * 1024.0);
            fprintf(stderr, "[scoria] INF-2 slim ckpt_slab ON: 1/%u slots (%.1f vs %.1f MiB, net +%.1f MiB -> T1A)\n",
                    orig_cap, new_mib, old_mib, old_mib - new_mib - rp_add);
        } else {
            eng->ckpt_cap = 0U;
        }
    } else if (eng->ckpt_cap > 0U) {
        uint64_t ckpt_total = (uint64_t)eng->ckpt_cap * eng->state_slab.size;
        if (!sc_vk_slab_alloc(&eng->vk, ckpt_total, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->ckpt_slab)) {
            if (!sc_vk_slab_alloc(&eng->vk, ckpt_total, SC_VK_MEM_HOST_CACHED, 0, &eng->ckpt_slab)) {
                eng->ckpt_cap = 0U;
            }
        }
    }
    eng->live_state_slot = eng->ckpt_cap;

    /* 4. Allocate Compute Scratch slab (heap[0], dynamically sized for SC_PREFILL_MAX_P + SC_PF_MAX_CONC=64) */
    uint64_t max_act   = (uint64_t)SC_MAX_BATCH_GPU * 16384ULL * 4ULL; /* 256 KiB */
    uint64_t qsa_od    = (uint64_t)hp->n_heads_q * (uint64_t)hp->key_length;
    uint64_t b2_dim    = (qsa_od > hc_dim) ? qsa_od : hc_dim;
    if (b2_dim < 4096ULL) b2_dim = 4096ULL;
    uint64_t tq8_dim   = (hc_dim > 4096ULL) ? hc_dim : 4096ULL;
    if (qsa_od > tq8_dim) tq8_dim = qsa_od;
    uint64_t pf_b0_sz  = (uint64_t)SC_PF_SUB * 12288ULL * 4ULL;
    uint64_t pf_b1_sz  = (uint64_t)SC_PF_SUB * 2048ULL * 4ULL;
    uint64_t pf_b2_sz  = (uint64_t)SC_PF_SUB * b2_dim * 4ULL;
    uint64_t pf_b3_sz  = (uint64_t)SC_PF_SUB * 8192ULL * 4ULL;
    uint64_t pf_b4_sz  = (uint64_t)SC_PF_SUB * 4096ULL * 4ULL;
    uint64_t pf_cur_sz = (uint64_t)SC_PF_SUB * D * 4ULL;
    uint64_t pf_q8_sz  = (uint64_t)SC_PF_SUB * (D >> 5U) * 36ULL;
    uint64_t pf_tq8_sz = (uint64_t)SC_PF_SUB * (tq8_dim >> 5U) * 36ULL;
    if (pf_b1_sz  < max_act) pf_b1_sz  = max_act;
    if (pf_b2_sz  < max_act) pf_b2_sz  = max_act;
    if (pf_b3_sz  < max_act) pf_b3_sz  = max_act;
    if (pf_b4_sz  < max_act) pf_b4_sz  = max_act;
    if (pf_cur_sz < max_act) pf_cur_sz = max_act;
    if (pf_q8_sz  < max_act) pf_q8_sz  = max_act;
    if (pf_tq8_sz < max_act) pf_tq8_sz = max_act;
    uint64_t scores_sz       = (uint64_t)SC_MAX_BATCH_GPU * ((eng->max_ctx + 3U) / 4U) * 4ULL + 4096ULL;
    if (scores_sz < (2ULL * 1024ULL * 1024ULL)) scores_sz = 2ULL * 1024ULL * 1024ULL;
    eng->qsa_scores_u32      = (uint32_t)((scores_sz - 4096ULL) / 4ULL);
    uint64_t sel_sz          = 64ULL * 2056ULL * 4ULL;
    uint64_t moe_f_max       = (hp->moe_ff_dim > 512U ? hp->moe_ff_dim : 512U);
    uint64_t inter_one_sz    = (uint64_t)SC_MAX_BATCH_GPU * moe_f_max * 4ULL;
    uint64_t inter_q8_one_sz = (uint64_t)SC_MAX_BATCH_GPU * (moe_f_max / 32ULL) * 36ULL;
    uint64_t pf_inter_sz     = (uint64_t)SC_PF_MAX_CONC * 16ULL * moe_f_max * 4ULL;
    uint64_t pf_inter_q8_sz  = (uint64_t)SC_PF_MAX_CONC * 16ULL * (moe_f_max / 32ULL) * 36ULL;
    uint64_t exp_one_sz      = (uint64_t)SC_MAX_BATCH_GPU * D * 4ULL;
    uint64_t sh_f_max        = (hp->shared_ff_dim > 512U ? hp->shared_ff_dim : 512U);
    uint64_t shexp_pf_sz     = (uint64_t)SC_PF_SUB * sh_f_max * 4ULL;
    uint64_t shexp_pf_q8_sz  = (uint64_t)SC_PF_SUB * (sh_f_max / 32ULL) * 36ULL;
    uint64_t pf_res_sz       = (uint64_t)SC_PREFILL_MAX_P * hc_dim * 4ULL;
    uint64_t pf_cur_q8_sz    = (uint64_t)SC_PREFILL_MAX_P * (D >> 5U) * 36ULL;
    uint64_t pf_inj_sz       = (uint64_t)SC_PREFILL_MAX_P * hc * 4ULL;
    uint64_t pf_shexp_sz     = (uint64_t)SC_PREFILL_MAX_P * D * 4ULL;
    uint32_t pf_topk         = (hp->n_experts_used > 0U && hp->n_experts_used <= 16U) ? hp->n_experts_used : 8U;
    uint64_t pf_moe_sz       = (uint64_t)SC_PREFILL_MAX_P * pf_topk * D * 4ULL;
    uint64_t pf_inj_tmp_sz   = (uint64_t)SC_PF_SUB * hc * 4ULL;
    if (pf_inj_tmp_sz < 4096ULL) pf_inj_tmp_sz = 4096ULL;
    uint64_t df2_taps_sz = 5ULL * (uint64_t)SC_SPEC_MAX_VERIFY_M * (uint64_t)D * 4ULL;
    uint64_t ds2_cap_sz  = (uint64_t)SC_SPEC_MAX_VERIFY_M * (uint64_t)D * 4ULL;
    uint64_t scratch_need =
        max_act + pf_b0_sz + pf_b1_sz + pf_b2_sz + pf_b3_sz + pf_b4_sz + max_act +
        2ULL * pf_cur_sz + pf_q8_sz + pf_tq8_sz + pf_inj_tmp_sz + max_act + scores_sz + sel_sz + 256ULL +
        (uint64_t)(SC_MAX_ACTIVE_EXPS + 1U) * (inter_one_sz + inter_q8_one_sz) +
        pf_inter_sz + pf_inter_q8_sz +
        (uint64_t)SC_MAX_ACTIVE_EXPS * exp_one_sz + exp_one_sz +
        2ULL * shexp_pf_sz + shexp_pf_q8_sz +
        pf_res_sz + pf_cur_q8_sz + pf_inj_sz + pf_shexp_sz + pf_moe_sz +
        (uint64_t)(SC_SPEC_MAX_VERIFY_M + 2U) * hc_dim * 4ULL + (uint64_t)hc * 2ULL * D * 4ULL +
        (uint64_t)SC_BURST_LM_MAX * 256ULL * 6ULL * 4ULL +
        (uint64_t)SC_SPEC_MAX_VERIFY_M * 256ULL * (2ULL * SC_GPU_TOPK_MAX + 2ULL) * 4ULL +
        2ULL * (uint64_t)SC_MAX_ACTIVE_EXPS * sizeof(sc_moe_desc_t) + 128ULL + 256ULL +
        df2_taps_sz + 3ULL * ds2_cap_sz + 256ULL +
        1572864ULL + 16384ULL + 1024ULL * 1024ULL;
    uint64_t scratch_sz = (scratch_need + 4095ULL) & ~4095ULL;
    if (!sc_vk_slab_alloc(&eng->vk, scratch_sz, SC_VK_MEM_DEVICE_LOCAL, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &eng->scratch_slab)) {
        set_err(err_buf, err_cap, "scratch_slab alloc failed");
        return -4;
    }
    sc_vk_slab_suballoc(&eng->scratch_slab, max_act,   64, &eng->off_res_hc, &eng->bda_res_hc, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_b0_sz,  64, &eng->off_b0, &eng->bda_b0, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_b1_sz,  64, NULL, &eng->bda_b1, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_b2_sz,  64, &eng->off_b2, &eng->bda_b2, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_b3_sz,  64, NULL, &eng->bda_b3, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_b4_sz,  64, NULL, &eng->bda_b4, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, max_act,   64, &eng->off_b5, &eng->bda_b5, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_cur_sz, 64, &eng->off_cur, &eng->bda_cur, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_cur_sz, 64, NULL, &eng->bda_out, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_q8_sz,  64, NULL, &eng->bda_cur_q8, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_tq8_sz, 64, NULL, &eng->bda_tmp_q8, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_inj_tmp_sz, 64, NULL, &eng->bda_inject, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, max_act, 64, NULL, &eng->bda_ple_emb, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, scores_sz, 64, NULL, &eng->bda_qsa_scores, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, sel_sz, 64, NULL, &eng->bda_qsa_sel_cells, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, 256ULL, 64, NULL, &eng->bda_qsa_sel_cnts, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)(SC_MAX_ACTIVE_EXPS + 1U) * inter_one_sz,    64, NULL, &eng->bda_moe_inter, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)(SC_MAX_ACTIVE_EXPS + 1U) * inter_q8_one_sz, 64, NULL, &eng->bda_moe_inter_q8, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_inter_sz,                                            64, NULL, &eng->bda_pf_moe_inter, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_inter_q8_sz,                                         64, NULL, &eng->bda_pf_moe_inter_q8, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_MAX_ACTIVE_EXPS * exp_one_sz,             64, NULL, &eng->bda_moe_exp, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, exp_one_sz,                                             64, NULL, &eng->bda_moe_shexp, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, shexp_pf_sz,                                            64, NULL, &eng->bda_shexp_g, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, shexp_pf_sz,                                            64, NULL, &eng->bda_shexp_u, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, shexp_pf_q8_sz,                                         64, NULL, &eng->bda_pf_shexp_q8, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_res_sz,    64, &eng->off_pf_res_hc, &eng->bda_pf_res_hc, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_cur_q8_sz, 64, NULL, &eng->bda_pf_cur_q8, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_inj_sz,    64, NULL, &eng->bda_pf_inject, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_shexp_sz,  64, NULL, &eng->bda_pf_shexp, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, pf_moe_sz,    64, &eng->off_pf_moe_exp, &eng->bda_pf_moe_exp, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_SPEC_MAX_VERIFY_M * hc_dim * 4ULL, 64, &eng->off_mtp_h_trunk, &eng->bda_mtp_h_trunk, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, 2ULL * hc_dim * 4ULL, 64, &eng->off_mtp_h_saved, &eng->bda_mtp_h_saved, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)hc * 2ULL * D * 4ULL, 64, NULL, &eng->bda_mtp_cat, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_BURST_LM_MAX * 256ULL * 3ULL * 4ULL, 64, NULL, &eng->bda_argmax_val, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_BURST_LM_MAX * 256ULL * 3ULL * 4ULL, 64, NULL, &eng->bda_argmax_idx, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_SPEC_MAX_VERIFY_M * 256ULL * SC_GPU_TOPK_MAX * 4ULL, 64, NULL, &eng->bda_topk_val, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_SPEC_MAX_VERIFY_M * 256ULL * SC_GPU_TOPK_MAX * 4ULL, 64, NULL, &eng->bda_topk_idx, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_SPEC_MAX_VERIFY_M * 256ULL * 2ULL * 4ULL, 64, NULL, &eng->bda_topk_mzd, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_MAX_ACTIVE_EXPS * sizeof(sc_moe_desc_t), 64, NULL, &eng->bda_moe_ind_desc_norm, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, (uint64_t)SC_MAX_ACTIVE_EXPS * sizeof(sc_moe_desc_t), 64, NULL, &eng->bda_moe_ind_desc_q2k, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, 128ULL, 64, NULL, &eng->bda_moe_ind_desc_shexp, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, 256ULL, 64, &eng->off_moe_ind_cmd, &eng->bda_moe_ind_cmd, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, df2_taps_sz, 64, &eng->off_df2_taps, &eng->bda_df2_taps, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, ds2_cap_sz,  64, &eng->off_ds2_h_prev, NULL, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, ds2_cap_sz,  64, &eng->off_ds2_bnd34, NULL, NULL);
    sc_vk_slab_suballoc(&eng->scratch_slab, ds2_cap_sz,  64, &eng->off_ds2_bnd38, NULL, NULL);
    if (!sc_vk_slab_suballoc(&eng->scratch_slab, 1572864ULL + 16384ULL, 64, NULL, &eng->bda_qsa_split, NULL)) {
        set_err(err_buf, err_cap, "scratch_slab suballoc overflow");
        return -4;
    }

    /* 5. Allocate Control/Upload slab in coherent HOST_CACHED (chunked bar_pf_res=128 tok + dynamic pf_ctrl) */
    uint64_t bar_pf_res_sz  = (uint64_t)SC_PF_BAR_RES_CHUNK * hc_dim * 4ULL;
    uint64_t pf_map_sz      = (((uint64_t)SC_PREFILL_MAX_P * 16ULL * 4ULL) + 63ULL) & ~63ULL;
    eng->pf_descs_cap       = (SC_PREFILL_MAX_P * 4U > 4096U) ? (SC_PREFILL_MAX_P * 4U) : 4096U;
    eng->pf_gdescs_cap      = ((SC_PREFILL_MAX_P * 16U) / 5U) + 256U;
    uint64_t pf_descs_sz    = (((uint64_t)eng->pf_descs_cap * sizeof(sc_moe_desc_t)) + 63ULL) & ~63ULL;
    uint64_t pf_gdescs_sz   = (((uint64_t)eng->pf_gdescs_cap * sizeof(sc_pf_gemm_desc_t)) + 63ULL) & ~63ULL;
    uint64_t pf_qsa_ctrl_sz = (uint64_t)((SC_PREFILL_MAX_P + SC_PF_SUB - 1U) / SC_PF_SUB) * (uint64_t)SC_PF_QSA_CTRL_SUB;
    eng->pf_descs_off       = pf_map_sz;
    eng->pf_gdescs_off      = eng->pf_descs_off + pf_descs_sz;
    eng->pf_qsa_ctrl_off    = eng->pf_gdescs_off + pf_gdescs_sz;
    uint64_t bar_pf_ctrl_sz = eng->pf_qsa_ctrl_off + pf_qsa_ctrl_sz;
    uint64_t pen_bytes      = ((((uint64_t)hp->vocab_size + 31ULL) >> 5U) * 4ULL + 63ULL) & ~63ULL;
    uint64_t bda_tbl_sz     = (uint64_t)SC_N_LAYERS * SC_N_EXPERTS * sizeof(uint64_t);
    uint64_t scfg_sz        = (uint64_t)SC_N_LAYERS * sizeof(sc_moe_sched_cfg_t);
    uint64_t ap_sz          = eng->ace_proxies ? ((uint64_t)eng->n_trunk * SC_N_EXPERTS * sizeof(float)) : 0ULL;
    uint64_t cb_sz          = eng->has_kbvq ? sizeof(eng->kbvq_cb) : 0ULL;
    uint64_t bar_sz = (max_act + bar_pf_res_sz + bar_pf_ctrl_sz + 327680ULL + pen_bytes +
                       bda_tbl_sz + scfg_sz + ap_sz + cb_sz + 512ULL * 1024ULL + 4095ULL) & ~4095ULL;
    sc_vk_mem_kind_t bar_kind = (eng->vk.mem_type_idx[SC_VK_MEM_HOST_CACHED] >= 0) ? SC_VK_MEM_HOST_CACHED : SC_VK_MEM_BAR;
    if (!sc_vk_slab_alloc(&eng->vk, bar_sz, bar_kind, 0, &eng->bar_slab)) {
        set_err(err_buf, err_cap, "bar_slab alloc failed");
        return -5;
    }
    void *p_tmp = NULL;
    bool ok_bar = true;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, max_act, 64, &eng->bar_res_off, &eng->bar_res_bda, &p_tmp);
    eng->bar_res_ptr = (uint8_t *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, bar_pf_res_sz, 64, &eng->bar_pf_res_off, &eng->bar_pf_res_bda, &p_tmp);
    eng->bar_pf_res_ptr = (uint8_t *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, bar_pf_ctrl_sz, 64, NULL, &eng->bar_pf_ctrl_bda, &p_tmp);
    eng->bar_pf_ctrl_ptr = (uint8_t *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, 65536ULL, 64, &eng->bar_kv_off, &eng->bar_kv_bda, &p_tmp);
    eng->bar_kv_ptr = (uint8_t *)p_tmp;
    if (eng->bar_kv_ptr) {
        memset(eng->bar_kv_ptr, 0, 65536U);
        for (uint32_t j = 0U; j < eng->n_qsa; ++j) {
            sc_gpu_qsa_t *q = &eng->qsa[j];
            uint64_t off = (uint64_t)j * 256ULL;
            q->k_tbl_bda = eng->bar_kv_bda + off;
            q->k_tbl_ptr = (uint64_t *)(eng->bar_kv_ptr + off);
            q->v_tbl_bda = eng->bar_kv_bda + off + 128ULL;
            q->v_tbl_ptr = (uint64_t *)(eng->bar_kv_ptr + off + 128ULL);
            for (uint32_t c = 0U; c < eng->kv_init_chunks; ++c) {
                q->k_tbl_ptr[c] = q->k_bda + (uint64_t)c * eng->kv_chunk_layer_bytes;
                q->v_tbl_ptr[c] = q->v_bda + (uint64_t)c * eng->kv_chunk_layer_bytes;
            }
        }
    }
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, 65536ULL, 64, &eng->bar_ctrl_off, &eng->bar_ctrl_bda, &p_tmp);
    eng->bar_ctrl_ptr = (uint8_t *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, 65536ULL, 64, &eng->bar_shexp_h_off, &eng->bar_shexp_h_bda, &p_tmp);
    eng->bar_shexp_h_ptr = (float *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, 131072ULL, 64, &eng->bar_mtp_cat_off, &eng->bar_mtp_cat_bda, &p_tmp);
    eng->bar_mtp_cat_ptr = (float *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, 256ULL, 64, NULL, &eng->bar_asd_draft_bda, &p_tmp);
    eng->bar_asd_draft_ptr = (int32_t *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, pen_bytes, 64, NULL, &eng->bar_pen_bits_bda, &p_tmp);
    eng->bar_pen_bits_ptr = (uint32_t *)p_tmp;
    ok_bar &= sc_vk_slab_suballoc(&eng->bar_slab, 128ULL, 64, NULL, &eng->bar_pen_extra_bda, &p_tmp);
    eng->bar_pen_extra_ptr = (int32_t *)p_tmp;
    if (sc_vk_slab_suballoc(&eng->bar_slab, bda_tbl_sz, 64, NULL, &eng->bar_gpu_exp_bda, &p_tmp)) {
        eng->gpu_exp_bda_ptr = (uint64_t *)p_tmp;
        memset(eng->gpu_exp_bda_ptr, 0, (size_t)bda_tbl_sz);
    } else {
        ok_bar = false;
    }
    if (sc_vk_slab_suballoc(&eng->bar_slab, scfg_sz, 64, NULL, &eng->bar_moe_sched_cfg_bda, &p_tmp)) {
        eng->moe_sched_cfg_ptr = (sc_moe_sched_cfg_t *)p_tmp;
        memset(eng->moe_sched_cfg_ptr, 0, (size_t)scfg_sz);
    } else {
        ok_bar = false;
    }
    if (eng->ace_proxies) {
        if (sc_vk_slab_suballoc(&eng->bar_slab, ap_sz, 64, NULL, &eng->bar_ace_proxy_bda, &p_tmp)) {
            memcpy(p_tmp, eng->ace_proxies, (size_t)ap_sz);
        } else {
            ok_bar = false;
        }
    }
    if (eng->has_kbvq) {
        if (sc_vk_slab_suballoc(&eng->bar_slab, cb_sz, 64, NULL, &eng->kbvq_cb_bda, &p_tmp)) {
            memcpy(p_tmp, eng->kbvq_cb, (size_t)cb_sz);
        } else {
            ok_bar = false;
        }
    }
    if (!ok_bar) {
        set_err(err_buf, err_cap, "bar_slab suballoc overflow");
        return -5;
    }

    uint64_t logits_bytes     = (uint64_t)SC_MAX_BATCH_GPU * hp->vocab_size * 4ULL;
    uint64_t moe_one_sz       = (uint64_t)SC_MAX_BATCH_GPU * D * 4ULL;
    uint64_t moe_exp_sz       = (uint64_t)(SC_MAX_BATCH_GPU * 16U) * moe_one_sz;
    uint64_t rb_router_sz     = (uint64_t)SC_PREFILL_MAX_P * 16ULL * 4ULL;
    uint64_t rb_shexp_gate_sz = (uint64_t)SC_PREFILL_MAX_P * 4ULL;
    uint64_t kv_cur_sz        = (uint64_t)SC_PF_SUB * (uint64_t)hp->n_heads_kv * (uint64_t)hp->key_length * 4ULL;
    if (kv_cur_sz < 131072ULL) kv_cur_sz = 131072ULL;
    uint64_t rb_h_sz          = (uint64_t)SC_SPEC_MAX_VERIFY_M * hc_dim * 4ULL;
    if (rb_h_sz < max_act) rb_h_sz = max_act;
    uint64_t rb_topk_sz       = (((uint64_t)SC_SPEC_MAX_VERIFY_M * sizeof(sc_gpu_topk_row_t)) + 63ULL) & ~63ULL;
    uint64_t rb_router_logits_sz = (uint64_t)SC_SPEC_MAX_VERIFY_M * SC_N_EXPERTS * 4ULL;
    uint64_t rb_q4la_logits_sz   = (uint64_t)SC_SPEC_MAX_VERIFY_M * SC_Q4LA_EXPERTS * 4ULL;
    uint64_t rb_misc_sz       = 1024ULL + 512ULL + rb_topk_sz + rb_router_logits_sz + rb_q4la_logits_sz + 128ULL + 4ULL * 64ULL;
    uint64_t reap_sz          = eng->reap ? ((uint64_t)SC_PREFILL_MAX_P * 16ULL * 4ULL) : 0ULL;
    uint64_t rb_sz = (logits_bytes + moe_exp_sz + 2ULL * moe_one_sz +
                      2ULL * rb_router_sz + rb_shexp_gate_sz + 2ULL * 65536ULL +
                      2ULL * kv_cur_sz + rb_h_sz + reap_sz + rb_misc_sz +
                      256ULL * 1024ULL + 4095ULL) & ~4095ULL;
    if (!sc_vk_slab_alloc(&eng->vk, rb_sz, SC_VK_MEM_HOST_CACHED, 0, &eng->rb_slab)) {
        set_err(err_buf, err_cap, "rb_slab alloc failed");
        return -6;
    }
    bool ok_rb = true;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, rb_router_sz,     64, NULL, &eng->rb_router_ids_bda, &p_tmp); eng->rb_router_ids = (uint32_t *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, rb_router_sz,     64, NULL, &eng->rb_router_w_bda, &p_tmp);   eng->rb_router_w   = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, rb_router_logits_sz, 64, &eng->rb_router_logits_off, &eng->rb_router_logits_bda, &p_tmp);
    eng->rb_router_logits = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, rb_q4la_logits_sz, 64, NULL, &eng->rb_q4la_logits_bda, &p_tmp);
    eng->rb_q4la_logits = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, rb_shexp_gate_sz, 64, NULL, &eng->rb_shexp_gate_bda, &p_tmp); eng->rb_shexp_gate = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 65536ULL,64, NULL, &eng->rb_shexp_g_bda, &p_tmp);   eng->rb_shexp_g    = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 65536ULL,64, NULL, &eng->rb_shexp_u_bda, &p_tmp);   eng->rb_shexp_u    = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, kv_cur_sz, 64, NULL, &eng->rb_k_cur_bda, &p_tmp);   eng->rb_k_cur      = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, kv_cur_sz, 64, NULL, &eng->rb_v_cur_bda, &p_tmp);   eng->rb_v_cur      = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, rb_h_sz, 64, &eng->rb_h_nextn_off, &eng->rb_h_nextn_bda, &p_tmp);
    eng->rb_h_nextn = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, moe_one_sz, 64, NULL, &eng->rb_moe_shexp_bda, &p_tmp); eng->rb_moe_shexp = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, moe_one_sz, 64, NULL, &eng->rb_moe_sum_bda, &p_tmp);   eng->rb_moe_sum   = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, moe_exp_sz, 64, NULL, &eng->rb_moe_exp_bda, &p_tmp);   eng->rb_moe_exp   = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, logits_bytes, 64, &eng->rb_logits_off, &eng->rb_logits_bda, &p_tmp);
    eng->rb_logits = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 1024ULL, 64, NULL, &eng->rb_argmax_bda, &p_tmp);
    eng->rb_argmax = (int32_t *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 512ULL, 64, NULL, &eng->rb_argmax_vals_bda, &p_tmp);
    eng->rb_argmax_vals = (float *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, (uint64_t)SC_SPEC_MAX_VERIFY_M * sizeof(sc_gpu_topk_row_t), 64, NULL, &eng->rb_topk_bda, &p_tmp);
    eng->rb_topk = (sc_gpu_topk_row_t *)p_tmp;
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 128ULL, 64, NULL, &eng->rb_topk_dval_bda, &p_tmp);
    eng->rb_topk_dval = (float *)p_tmp;
    if (eng->reap) {
        ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, reap_sz, 64, NULL, &eng->rb_reap_norms_bda, &p_tmp);
        eng->rb_reap_norms = (float *)p_tmp;
    }
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 64ULL, 64, NULL, &eng->rb_fence_bda, &p_tmp);
    eng->rb_fence_ptr = (volatile uint64_t *)p_tmp;
    if (p_tmp) memset(p_tmp, 0, 64U);
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 64ULL, 64, NULL, &eng->rb_fence_cnt_bda, &p_tmp);
    eng->rb_fence_cnt = (uint32_t *)p_tmp;
    if (p_tmp) memset(p_tmp, 0, 64U);
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 64ULL, 64, NULL, &eng->rb_la_fence_bda, &p_tmp);
    eng->rb_la_fence_ptr = (volatile uint64_t *)p_tmp;
    if (p_tmp) memset(p_tmp, 0, 64U);
    ok_rb &= sc_vk_slab_suballoc(&eng->rb_slab, 64ULL, 64, NULL, &eng->rb_la_fence_cnt_bda, &p_tmp);
    eng->rb_la_fence_cnt = (uint32_t *)p_tmp;
    if (p_tmp) memset(p_tmp, 0, 64U);
    if (!ok_rb) {
        set_err(err_buf, err_cap, "rb_slab suballoc overflow");
        return -6;
    }
    eng->tutti_seq = 0ULL;

    /* 5b. DFlash2 DF-3: initialize packed .scdf2 drafter BEFORE cache budget sizing */
    if (eng->cfg.dflash2_path && eng->cfg.dflash2_path[0] != '\0') {
        if (sc_df2_vk_init(&eng->vk, eng->cfg.dflash2_path, eng->spv_dir,
                           &eng->df2, err_buf, err_cap) != 0) {
            return -6;
        }
        eng->df2_loaded = true;
        if (eng->df2.hdr.hidden_size != D || eng->df2.hdr.vocab_size != hp->vocab_size ||
            eng->df2.hdr.n_taps == 0U || eng->df2.hdr.n_taps > 5U ||
            eng->df2.hdr.block_size < 2U || eng->df2.hdr.block_size > 8U) {
            set_err(err_buf, err_cap, "DFlash2 checkpoint incompatible with trunk (H=%u V=%u taps=%u B=%u)",
                    eng->df2.hdr.hidden_size, eng->df2.hdr.vocab_size,
                    eng->df2.hdr.n_taps, eng->df2.hdr.block_size);
            return -6;
        }
        if (sc_engine_df2_enable_taps(eng, eng->df2.hdr.target_layer_ids, eng->df2.hdr.n_taps) != 0) {
            set_err(err_buf, err_cap, "sc_engine_df2_enable_taps failed");
            return -6;
        }
        uint32_t max_blk_k = eng->df2.hdr.block_size - 1U;
        uint32_t req_k = eng->cfg.dflash2_max_k ? eng->cfg.dflash2_max_k : max_blk_k;
        eng->df2_max_k = (req_k > max_blk_k) ? max_blk_k : req_k;
        eng->df2_taps_host      = (float *)malloc((size_t)SC_SPEC_MAX_VERIFY_M * eng->df2.hdr.n_taps * D * sizeof(float));
        eng->df2_blk_emb_host   = (float *)malloc((size_t)eng->df2.hdr.block_size * D * sizeof(float));
        eng->df2_draft_hid_host = (float *)malloc((size_t)eng->df2.hdr.block_size * D * sizeof(float));
        eng->df2_mask_emb       = (float *)malloc((size_t)D * sizeof(float));
        if (!eng->df2_taps_host || !eng->df2_blk_emb_host ||
            !eng->df2_draft_hid_host || !eng->df2_mask_emb) {
            set_err(err_buf, err_cap, "DFlash2 host scratch alloc failed");
            return -6;
        }
        eng->df2_governor = eng->cfg.dflash2_governor;
        eng->df2_turbo    = eng->cfg.dflash2_turbo;
        eng->df2_al_ema   = 3.5f;
        {
            static const float k_pos_prior[8] = { 0.80f, 0.72f, 0.65f, 0.58f, 0.52f, 0.46f, 0.40f, 0.35f };
            static const float k_u_prior[9]   = { 0.0f, 8.0f, 13.5f, 18.0f, 22.0f, 25.5f, 28.5f, 31.2f, 33.8f };
            static const float k_vms_prior[9] = { 0.0f, 95.0f, 118.0f, 140.0f, 162.0f, 190.0f, 212.0f, 228.0f, 245.0f };
            memcpy(eng->df2_pos_acc_ema,     k_pos_prior, sizeof(k_pos_prior));
            memcpy(eng->df2_uniq_exp_ema,    k_u_prior,   sizeof(k_u_prior));
            memcpy(eng->df2_m_verify_ms_ema, k_vms_prior, sizeof(k_vms_prior));
        }
        eng->df2_draft_ms_ema      = 11.0f;
        eng->df2_miss_ms_ema       = 1.6f;
        eng->df2_moe_gpu_per_u_ema = 0.045f;
        eng->df2_dense_base_ms_ema = 162.0f;
        fprintf(stderr, "[scoria] dflash2 loaded: dev=%.1f MiB host=%.1f MiB (block=%u max_k=%u taps=%u gov=%d turbo=%d)\n",
                (double)sc_df2_vk_device_bytes(&eng->df2) / 1048576.0,
                (double)sc_df2_vk_host_bytes(&eng->df2) / 1048576.0,
                eng->df2.hdr.block_size, eng->df2_max_k, eng->df2.hdr.n_taps,
                eng->df2_governor ? 1 : 0, eng->df2_turbo ? 1 : 0);
    }

    /* 5b2. Track 4: DSpine2-b8 lossless drafter (.scds2, mutually exclusive with --dflash2) */
    if (eng->cfg.dspine2_path && eng->cfg.dspine2_path[0] != '\0') {
        if (eng->df2_loaded) {
            set_err(err_buf, err_cap, "--dflash2 and --dspine2 are mutually exclusive");
            return -6;
        }
        if (sc_ds2_vk_init(&eng->vk, eng->cfg.dspine2_path, eng->spv_dir,
                           1024U, &eng->ds2, err_buf, err_cap) != 0) {
            return -6;
        }
        if (eng->ds2.hdr.hidden_size != D || eng->ds2.hdr.vocab_size != hp->vocab_size ||
            eng->ds2.hdr.n_taps != 5U || eng->ds2.hdr.num_proposals > 7U) {
            set_err(err_buf, err_cap, "DSpine2 checkpoint incompatible with trunk");
            sc_ds2_vk_free(&eng->ds2);
            return -6;
        }
        for (uint32_t i = 0; i < SC_DS2_N_LAYERS; ++i) {
            int32_t ql = eng->ds2.hdr.qsa_target_layers[i];
            if (ql < 0 || (uint32_t)ql >= hp->n_layers || eng->qsa_slot[ql] < 0) {
                set_err(err_buf, err_cap, "DSpine2 QSA target layer %d missing", ql);
                sc_ds2_vk_free(&eng->ds2);
                return -6;
            }
        }
        if (eng->recr_slot[34] < 0 || eng->recr_slot[38] < 0) {
            set_err(err_buf, err_cap, "DSpine2 requires DeltaNet layers 34 and 38");
            sc_ds2_vk_free(&eng->ds2);
            return -6;
        }
        if (sc_ds2_vk_load_emb_core(&eng->ds2, ds2_fetch_emb_cb, eng, err_buf, err_cap) != 0) {
            sc_ds2_vk_free(&eng->ds2);
            return -6;
        }
        if (sc_engine_df2_enable_taps(eng, eng->ds2.hdr.target_layer_ids, eng->ds2.hdr.n_taps) != 0) {
            set_err(err_buf, err_cap, "sc_engine_df2_enable_taps failed for DSpine2");
            sc_ds2_vk_free(&eng->ds2);
            return -6;
        }
        eng->df2_taps_host   = (float *)calloc((size_t)eng->ds2.hdr.n_taps * D, sizeof(float));
        eng->ds2_h_prev_host = (float *)calloc((size_t)D, sizeof(float));
        eng->ds2_bnd34_host  = (float *)calloc(3ULL * D, sizeof(float));
        eng->ds2_bnd38_host  = (float *)calloc(3ULL * D, sizeof(float));
        if (!eng->df2_taps_host || !eng->ds2_h_prev_host || !eng->ds2_bnd34_host || !eng->ds2_bnd38_host) {
            set_err(err_buf, err_cap, "DSpine2 host scratch alloc failed");
            sc_ds2_vk_free(&eng->ds2);
            return -6;
        }
        eng->df2_max_k = eng->cfg.dflash2_max_k ? eng->cfg.dflash2_max_k : eng->ds2.hdr.num_proposals;
        if (eng->df2_max_k > eng->ds2.hdr.num_proposals) eng->df2_max_k = eng->ds2.hdr.num_proposals;
        eng->df2_governor = false;
        eng->ds2_loaded   = true;
        fprintf(stderr, "[scoria] dspine2 loaded: dev=%.1f MiB (block=%u max_k=%u taps=%u vtrim=%u)\n",
                (double)sc_ds2_vk_device_bytes(&eng->ds2) / 1048576.0,
                eng->ds2.hdr.block_size, eng->df2_max_k, eng->ds2.hdr.n_taps,
                eng->df2_vtrim_n);
    }

    /* 5c. Track 3b: optional Qwen4-Lookahead 4-stream HC router (.scq4la, zero mmap) BEFORE cache sizing */
    if (eng->cfg.q4la_path && eng->cfg.q4la_path[0] != '\0') {
        const char *qp = eng->cfg.q4la_path;
        HANDLE hf = CreateFileA(qp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, NULL);
        if (hf == INVALID_HANDLE_VALUE) {
            set_err(err_buf, err_cap, "q4la open failed: %s", qp);
            return -6;
        }
        sc_q4la_hdr_t qh;
        DWORD nread = 0;
        if (!ReadFile(hf, &qh, sizeof(qh), &nread, NULL) || nread != sizeof(qh) ||
            qh.magic != SC_Q4LA_MAGIC || qh.version != SC_Q4LA_VERSION ||
            qh.n_layers != SC_Q4LA_N_LAYERS || qh.rank != SC_Q4LA_RANK ||
            qh.hc_count != SC_Q4LA_HC || qh.hidden != SC_Q4LA_HIDDEN ||
            qh.n_experts != SC_Q4LA_EXPERTS || qh.feat_dim != SC_Q4LA_FEAT_DIM ||
            qh.meta_bytes != (uint64_t)SC_Q4LA_N_LAYERS * sizeof(sc_q4la_meta_t)) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "q4la invalid header: %s", qp);
            return -6;
        }
        const uint64_t u_i8_sz    = (uint64_t)SC_Q4LA_PACKED * SC_Q4LA_RANK * SC_Q4LA_FEAT_DIM;
        const uint64_t u_scale_sz = (uint64_t)SC_Q4LA_PACKED * SC_Q4LA_RANK * 4ULL;
        const uint64_t v_f16_sz   = (uint64_t)SC_Q4LA_PACKED * SC_Q4LA_EXPERTS * SC_Q4LA_RANK * 2ULL;
        const uint64_t bias_sz    = (uint64_t)SC_Q4LA_PACKED * SC_Q4LA_EXPERTS * 4ULL;
        const uint64_t expect_pay = u_i8_sz + u_scale_sz + v_f16_sz + bias_sz;
        if (qh.payload_bytes != expect_pay) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "q4la payload mismatch: got %llu expect %llu",
                    (unsigned long long)qh.payload_bytes, (unsigned long long)expect_pay);
            return -6;
        }
        sc_q4la_meta_t meta[SC_Q4LA_N_LAYERS];
        if (!ReadFile(hf, meta, sizeof(meta), &nread, NULL) || nread != sizeof(meta)) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "q4la meta read failed: %s", qp);
            return -6;
        }
        const uint64_t feat_sz  = (uint64_t)SC_MAX_BATCH_GPU * SC_Q4LA_FEAT_DIM * 2ULL;
        const uint64_t u_out_sz = (uint64_t)SC_MAX_BATCH_GPU * SC_Q4LA_RANK * 4ULL;
        const uint64_t feat_off = (expect_pay + 63ULL) & ~63ULL;
        const uint64_t uout_off = (feat_off + feat_sz + 63ULL) & ~63ULL;
        const uint64_t tot_sz   = (uout_off + u_out_sz + 4095ULL) & ~4095ULL;
        if (!sc_vk_slab_alloc(&eng->vk, tot_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->q4la_slab)) {
            CloseHandle(hf);
            set_err(err_buf, err_cap, "q4la DEVICE_LOCAL alloc (%llu B) failed", (unsigned long long)tot_sz);
            return -6;
        }
        const uint64_t chunk_cap = (eng->staging_slab.size < (16ULL << 20)) ? eng->staging_slab.size : (16ULL << 20);
        uint64_t f_done = 0ULL;
        bool ok_io = true;
        while (f_done < expect_pay) {
            uint64_t want = expect_pay - f_done;
            if (want > chunk_cap) want = chunk_cap;
            uint64_t off_c = 0ULL;
            while (off_c < want) {
                DWORD req = (DWORD)(want - off_c);
                if (!ReadFile(hf, (uint8_t *)eng->staging_slab.mapped + off_c, req, &nread, NULL) || nread == 0) {
                    ok_io = false;
                    break;
                }
                off_c += nread;
            }
            if (!ok_io || !sc_vk_copy_buffer_sync(&eng->vk, eng->staging_slab.buffer, 0,
                                                  eng->q4la_slab.buffer, f_done, want)) {
                ok_io = false;
                break;
            }
            f_done += want;
        }
        CloseHandle(hf);
        if (!ok_io) {
            sc_vk_slab_free(&eng->vk, &eng->q4la_slab);
            set_err(err_buf, err_cap, "q4la read/upload failed: %s", qp);
            return -6;
        }
        const uint64_t base_bda = eng->q4la_slab.bda;
        const uint64_t u_s_off  = u_i8_sz;
        const uint64_t v_off    = u_s_off + u_scale_sz;
        const uint64_t b_off    = v_off + v_f16_sz;
        for (uint32_t il = 1U; il < SC_Q4LA_N_LAYERS; ++il) {
            uint32_t idx = il - 1U;
            eng->q4la_u_i8_bda[il]    = base_bda + (uint64_t)idx * SC_Q4LA_RANK * SC_Q4LA_FEAT_DIM;
            eng->q4la_u_scale_bda[il] = base_bda + u_s_off + (uint64_t)idx * SC_Q4LA_RANK * 4ULL;
            eng->q4la_v_f16_bda[il]   = base_bda + v_off + (uint64_t)idx * SC_Q4LA_EXPERTS * SC_Q4LA_RANK * 2ULL;
            eng->q4la_bias_bda[il]    = base_bda + b_off + (uint64_t)idx * SC_Q4LA_EXPERTS * 4ULL;
            eng->q4la_x_scale[il]     = meta[il].x_scale;
            eng->q4la_cal_scale[il]   = meta[il].cal_scale;
            eng->q4la_cal_bias[il]    = meta[il].cal_bias;
            eng->q4la_valid[il]       = (meta[il].valid > 0.5f) ? 1U : 0U;
        }
        eng->q4la_feat_bda  = base_bda + feat_off;
        eng->q4la_u_out_bda = base_bda + uout_off;
        sc_q4la_cb_init(&eng->q4la_cb, eng->cfg.q4la_tau);
        eng->q4la_loaded = true;
        fprintf(stderr, "[scoria] q4la loaded: %s (dev=%.2f MiB tau=%.3f, 64-step OOD CB)\n",
                qp, (double)tot_sz / 1048576.0, (double)eng->q4la_cb.base_tau);
    }

    /* 6. Dynamic S3-FIFO 3-Tier Expert Cache Sizing strictly clamped <= 90% heap & <= 10.0 GB */
    sc_vk_mem_status_t ms;
    sc_vk_query_mem_status(&eng->vk, &ms);

    int32_t mt0 = eng->vk.mem_type_idx[SC_VK_MEM_DEVICE_LOCAL];
    int32_t mt1 = eng->vk.mem_type_idx[SC_VK_MEM_HOST_CACHED];
    uint32_t h0 = (mt0 >= 0) ? eng->vk.mem_props.memoryTypes[mt0].heapIndex : 0U;
    uint32_t h1 = (mt1 >= 0) ? eng->vk.mem_props.memoryTypes[mt1].heapIndex : 1U;

    const double MiB = 1048576.0;
    const double safety_mib = 32.0;
    double h0_free_mib = (ms.heap_limit[h0] > ms.heap_allocated[h0])
                       ? (double)(ms.heap_limit[h0] - ms.heap_allocated[h0]) / MiB - safety_mib : 0.0;
    double h1_used = (double)ms.heap_allocated[h1] + (double)eng->vk.ext_host_allocated;
    double h1_free_mib = ((double)ms.heap_limit[h1] > h1_used)
                       ? ((double)ms.heap_limit[h1] - h1_used) / MiB - safety_mib : 0.0;
    if (h0_free_mib < 0.0) h0_free_mib = 0.0;
    if (h1_free_mib < 0.0) h1_free_mib = 0.0;

    double host_rt_mib = 128.5;
    if (eng->df2_loaded) {
        host_rt_mib += (double)sc_df2_vk_host_bytes(&eng->df2) / MiB;
    } else if (eng->ds2_loaded) {
        host_rt_mib += 24.0; /* emb_core Q8_0 mirror + LRU cache + host tap scratch */
    }
    double vk_fixed_mib = (double)eng->vk.total_allocated_bytes / MiB;
    double non_cache_mib = vk_fixed_mib + host_rt_mib;

    double t1a_mib = h0_free_mib;
    double t1b_mib = h1_free_mib;
    double t2_mib  = 1382.75;
    if (t1a_mib > 4100.0) t1a_mib = 4100.0;
    if (t1b_mib > 2350.0) t1b_mib = 2350.0;

    /* On Windows WDDM unified-memory iGPUs (Radeon 680M), heap[0]+heap[1] share one combined
     * GPU residency commit pool (~78% of heap0_budget + heap1_budget, <= 6,550 MiB). Clamp
     * combined GPU cache to stay cleanly below the WDDM submit-residency cliff and shift freed
     * budget into Tier-2 Host RAM (0.03 ms DDR5 memcpy) within the <= 10.0 GB hard ceiling. */
    const double global_ceil_mb = (eng->cfg.cache_ceil_mb > 0U)
        ? (double)eng->cfg.cache_ceil_mb
        : ((eng->total_phys_mb >= 20480.0)
            ? ((eng->total_phys_mb - 6000.0 > 22000.0) ? 22000.0
               : ((eng->total_phys_mb - 6000.0 < SC_CACHE_HARD_CEILING_MB) ? SC_CACHE_HARD_CEILING_MB : (eng->total_phys_mb - 6000.0)))
            : SC_CACHE_HARD_CEILING_MB);
    double combined_vk_cap_mib = (double)(ms.heap_budget[h0] + ms.heap_budget[h1]) / MiB * 0.78;
    double vk_cap_lim = 6550.0;
    if (eng->total_phys_mb >= 20480.0 || eng->cfg.cache_ceil_mb > (uint32_t)SC_CACHE_HARD_CEILING_MB) {
        double prop = (global_ceil_mb * 1e6 / MiB) - host_rt_mib - 2048.0;
        if (prop > vk_cap_lim) vk_cap_lim = prop;
    }
    if (combined_vk_cap_mib > vk_cap_lim) combined_vk_cap_mib = vk_cap_lim;
    double gpu_cache_room_mib = combined_vk_cap_mib - vk_fixed_mib;
    if (gpu_cache_room_mib < 0.0) gpu_cache_room_mib = 0.0;
    double hard_ceil_mb = global_ceil_mb;
    if (eng->cfg.max_cache_mib <= 0.0 && eng->init_avail_phys_mb > 0.0) {
        /* Live physical RAM + dedicated VRAM carveout (~2 GB) minus 1.0 GB OS headroom */
        double live_mb = eng->init_avail_phys_mb + 1000.0;
        if (live_mb < 4500.0) live_mb = 4500.0;
        if (live_mb < hard_ceil_mb) hard_ceil_mb = live_mb;
    }
    if (t1a_mib + t1b_mib > gpu_cache_room_mib) {
        double excess = (t1a_mib + t1b_mib) - gpu_cache_room_mib;
        /* Keep 320 MiB floor in T1B so Pool C (64 x Q8_0 = 204 MiB) + Pool A/B buffer fit while maximizing unsnooped T1A. */
        double t1b_floor = (gpu_cache_room_mib > 640.0) ? 320.0 : (gpu_cache_room_mib * 0.45);
        double t1b_cuttable = (t1b_mib > t1b_floor) ? (t1b_mib - t1b_floor) : 0.0;
        double cut1b = (excess <= t1b_cuttable) ? excess : t1b_cuttable;
        t1b_mib -= cut1b;
        excess  -= cut1b;
        if (excess > 0.0) {
            double cut1a = (excess <= t1a_mib) ? excess : t1a_mib;
            t1a_mib -= cut1a;
            excess  -= cut1a;
        }
        if (excess > 0.0) {
            double cut1b2 = (excess <= t1b_mib) ? excess : t1b_mib;
            t1b_mib -= cut1b2;
        }
    }
    if (eng->cfg.max_cache_mib <= 0.0) {
        double ceil_mib = hard_ceil_mb * 1e6 / MiB;
        double room_t2  = ceil_mib - non_cache_mib - t1a_mib - t1b_mib - 200.0;
        if (room_t2 < 256.0) room_t2 = 256.0;
        t2_mib = room_t2;
    }

    bool tiny_test_cap = (eng->cfg.max_cache_mib >= 48.0 && eng->cfg.max_cache_mib <= 128.0);
    if (eng->cfg.max_cache_mib > 0.0) {
        double cap = eng->cfg.max_cache_mib;
        double c1a = cap * 0.40;
        double c1b = cap * 0.35;
        if (c1a < t1a_mib) t1a_mib = c1a;
        if (c1b < t1b_mib) t1b_mib = c1b;
        if (tiny_test_cap) {
            t2_mib = cap * 0.25;
        } else {
            double cap_left_for_t2 = cap - t1a_mib - t1b_mib;
            if (cap_left_for_t2 < 0.0) cap_left_for_t2 = 0.0;
            double ceil_mib    = global_ceil_mb * 1e6 / MiB;
            double max_safe_t2 = ceil_mib - non_cache_mib - t1a_mib - t1b_mib - 200.0;
            if (max_safe_t2 < 0.0) max_safe_t2 = 0.0;
            if (cap_left_for_t2 > max_safe_t2) cap_left_for_t2 = max_safe_t2;
            t2_mib = cap_left_for_t2;
        }
    }

    double cache_ceil_mb = global_ceil_mb;
    if (eng->cfg.max_cache_mib <= 0.0 && eng->init_avail_phys_mb > 0.0) {
        double live_mb = eng->init_avail_phys_mb + 1000.0;
        if (live_mb < 4500.0) live_mb = 4500.0;
        if (live_mb < cache_ceil_mb) cache_ceil_mb = live_mb;
    }
    /* When live FreeRAM shrinks total cache below t1a+t1b, keep >=260 MiB in T1B so MTP Pool C is never starved! */
    if (!tiny_test_cap && eng->has_mtp) {
        double avail_cache_mib = cache_ceil_mb * 1e6 / MiB - non_cache_mib - 64.0;
        if (avail_cache_mib > 600.0 && (t1a_mib + t1b_mib) > avail_cache_mib) {
            double want_t1b = (t1b_mib < 260.0) ? t1b_mib : 260.0;
            if (t1a_mib > avail_cache_mib - want_t1b) {
                t1a_mib = avail_cache_mib - want_t1b;
                t1b_mib = want_t1b;
                t2_mib  = 0.0;
            }
        }
    }

    /* LL3: GPU Q8_0->Q4_K requant for blk.40 Pool C ONLY (2x MTP cache coverage, 0% trunk loss).
     * Keep native Q8_0 for tiny synthetic self-tests so MTP matches exact Q8_0 CPU reference. */
    if (eng->has_exl3) {
        const uint64_t pf_cur_bytes = (uint64_t)SC_PREFILL_MAX_P * D * 4ULL;
        const uint64_t work_bytes   = 28ULL * 1024ULL * 1024ULL;
        if (!sc_vk_slab_alloc(&eng->vk, pf_cur_bytes + work_bytes, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->exl3_act_slab)) {
            set_err(err_buf, err_cap, "exl3_act_slab DEVICE_LOCAL alloc failed");
            return -7;
        }
        eng->off_exl3_pf_cur = 0ULL;
        eng->bda_exl3_pf_cur = eng->exl3_act_slab.bda;
        eng->bda_exl3_work   = eng->exl3_act_slab.bda + pf_cur_bytes;
        eng->exl3_work_size  = work_bytes;
        if (!sc_vk_slab_alloc(&eng->vk, 4ULL * 1024ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &eng->exl3_desc_slab)) {
            set_err(err_buf, err_cap, "exl3_desc_slab HOST_CACHED alloc failed");
            return -7;
        }
        eng->exl3_desc_cur = 0ULL;
    }
    eng->mtp_pool_c_q4k = (!eng->has_exl3 && eng->has_mtp && !tiny_test_cap);
    eng->pool_b_q3s     = (!eng->has_exl3 && eng->cfg.pool_b_q3s && eng->has_q3s && !tiny_test_cap);

    /* Adaptive WDDM backoff loop: Radeon 680M heap[0]+heap[1] share a combined ~7.0 GiB WDDM
     * commit pool; on slab OOM, back off 256 MiB from the failing GPU tier into Tier-2 Host RAM
     * (still clamped <= 10.0 GB global ceiling by sc_cache_config_budgets). */
    bool cache_ok = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        sc_cache_config_t ccfg = sc_cache_config_budgets(
            t1a_mib, t1b_mib, t2_mib, non_cache_mib, cache_ceil_mb);
        if (eng->has_exl3) {
            ccfg.pool_slot_bytes_override[SC_POOL_A] = SC_EXP_EXL3_S_BYTES;
            ccfg.pool_slot_bytes_override[SC_POOL_B] = SC_EXP_EXL3_M_BYTES;
            ccfg.pool_slot_bytes_override[SC_POOL_C] = SC_EXP_EXL3_MTP_BYTES;
            ccfg.pool_slot_bytes_override[SC_POOL_D] = SC_EXP_EXL3_L_BYTES;
            ccfg.has_expert_pool = true;
            memcpy(ccfg.expert_pool, eng->exl3_pool_map, sizeof(eng->exl3_pool_map));
        } else {
            if (eng->mtp_pool_c_q4k) {
                ccfg.pool_slot_bytes_override[SC_POOL_C] = 3U * 589824U;
            }
            if (eng->pool_b_q3s) {
                ccfg.pool_slot_bytes_override[SC_POOL_B] = 3U * 458752U;
            }
        }
        if (tiny_test_cap && attempt == 0) {
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = 6U;
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_B] = 6U;
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_C] = 0U;
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = 6U;
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_B] = 6U;
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_C] = 4U;
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_A]  = 6U;
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_B]  = 6U;
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_C]  = 4U;
        } else if (eng->has_exl3 && !tiny_test_cap) {
            const uint32_t c_nexp = (eng->hp.n_layers > 0U) ? layer_n_experts(eng, eng->hp.n_layers - 1U) : eng->hp.n_experts;
            const double sb_a = (double)SC_EXP_EXL3_S_BYTES / MiB;
            const double sb_b = (double)SC_EXP_EXL3_M_BYTES / MiB;
            const double sb_c = (double)SC_EXP_EXL3_MTP_BYTES / MiB;
            const double sb_d = (double)SC_EXP_EXL3_L_BYTES / MiB;
            uint32_t c1b = 0U;
            if (eng->has_mtp && t1b_mib >= 220.0) {
                const char *pc_env = getenv("SC_MTP_POOL_C_CAP");
                const bool both_dr = (eng->cfg.dflash2_path && eng->cfg.dflash2_path[0] != '\0') ||
                                     (eng->cfg.dspine2_path && eng->cfg.dspine2_path[0] != '\0');
                uint32_t c_cap = (pc_env && pc_env[0] != '\0')
                               ? (uint32_t)strtoul(pc_env, NULL, 10)
                               : (both_dr ? 96U : 256U);
                if (c_cap > 256U) c_cap = 256U;
                c1b = (c_nexp < c_cap) ? c_nexp : c_cap;
                if ((double)c1b * sb_c > t1b_mib * 0.72) c1b = (uint32_t)((t1b_mib * 0.72) / sb_c);
            }
            double r1b = t1b_mib - (double)c1b * sb_c;
            if (r1b < 0.0) r1b = 0.0;
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = (uint32_t)((t1a_mib * 0.28) / sb_a);
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_B] = (uint32_t)((t1a_mib * 0.41) / sb_b);
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_C] = 0U;
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_D] = (uint32_t)((t1a_mib * 0.31) / sb_d);
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = (uint32_t)((r1b * 0.28) / sb_a);
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_B] = (uint32_t)((r1b * 0.41) / sb_b);
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_C] = c1b;
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_D] = (uint32_t)((r1b * 0.31) / sb_d);
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_A]  = (uint32_t)((t2_mib * 0.28) / sb_a);
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_B]  = (uint32_t)((t2_mib * 0.41) / sb_b);
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_C]  = 0U;
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_D]  = (uint32_t)((t2_mib * 0.31) / sb_d);
        } else if (!tiny_test_cap && ((eng->has_mtp && t1b_mib >= 260.0) || eng->cfg.no_mtp_load)) {
            /* Give Pool C (1-layer MTP blk.40) high Zipfian coverage, or 0 slots under --no-mtp-load */
            const uint32_t c_nexp = (eng->hp.n_layers > 0U) ? layer_n_experts(eng, eng->hp.n_layers - 1U) : eng->hp.n_experts;
            const double sb_a = (double)sc_cache_pool_slot_bytes(SC_POOL_A) / MiB;
            const double sb_b = (double)(eng->pool_b_q3s ? (3U * 458752U) : sc_cache_pool_slot_bytes(SC_POOL_B)) / MiB;
            const double sb_c = (double)(eng->mtp_pool_c_q4k ? (3U * 589824U) : sc_cache_pool_slot_bytes(SC_POOL_C)) / MiB;
            uint32_t c1b = 0U, c2 = 0U;
            if (eng->has_mtp && t1b_mib >= 260.0) {
                c1b = eng->mtp_pool_c_q4k ? 128U : 64U;
                if (c1b > c_nexp) c1b = c_nexp;
                if ((double)c1b * sb_c > t1b_mib * 0.68) c1b = (uint32_t)((t1b_mib * 0.68) / sb_c);
            }
            double r1b = t1b_mib - (double)c1b * sb_c;
            if (r1b < 0.0) r1b = 0.0;
            if (eng->has_mtp && t1b_mib >= 260.0) {
                c2 = (eng->mtp_pool_c_q4k && eng->cfg.max_ckpt_slots != 0 && t2_mib >= 350.0)
                   ? ((c_nexp > c1b) ? (c_nexp - c1b) : 0U)
                   : ((t2_mib >= 200.0) ? (eng->mtp_pool_c_q4k ? 64U : 32U) : (uint32_t)((t2_mib * 0.20) / sb_c));
                if (c1b + c2 > c_nexp) c2 = (c_nexp > c1b) ? (c_nexp - c1b) : 0U;
            }
            double r2 = t2_mib - (double)c2 * sb_c;
            if (r2 < 0.0) r2 = 0.0;

            const double r_a1 = eng->pool_b_q3s ? 0.78 : 0.72;
            const double r_b1 = eng->pool_b_q3s ? 0.22 : 0.28;
            const double r_ab = eng->pool_b_q3s ? 0.80 : 0.75;
            const double r_bb = eng->pool_b_q3s ? 0.20 : 0.25;
            const double r_a2 = eng->pool_b_q3s ? 0.84 : 0.80;
            const double r_b2 = eng->pool_b_q3s ? 0.16 : 0.20;
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = (uint32_t)((t1a_mib * r_a1) / sb_a);
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_B] = (uint32_t)((t1a_mib * r_b1) / sb_b);
            ccfg.explicit_slots[SC_TIER_1A][SC_POOL_C] = 0U;
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = (uint32_t)((r1b * r_ab) / sb_a);
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_B] = (uint32_t)((r1b * r_bb) / sb_b);
            ccfg.explicit_slots[SC_TIER_1B][SC_POOL_C] = c1b;
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_A]  = (uint32_t)((r2 * r_a2) / sb_a);
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_B]  = (uint32_t)((r2 * r_b2) / sb_b);
            ccfg.explicit_slots[SC_TIER_2][SC_POOL_C]  = c2;
        }
        ccfg.prefer_free_slot_on_evict = true;
        ccfg.alloc_tier2_host_ram      = true;
        ccfg.enable_embd_cache    = true;
        ccfg.embd_cache_cap       = SC_EMBD_CACHE_DEFAULT_CAP;
        ccfg.eviction_policy      = eng->cfg.cache_policy;
        ccfg.session_affinity     = eng->cfg.session_affinity;

        uint32_t want_borrow = (eng->n_kv_chunks > eng->kv_init_chunks) ? (eng->n_kv_chunks - eng->kv_init_chunks) : 0U;
        uint32_t slot_a = eng->has_exl3 ? SC_EXP_EXL3_S_BYTES : sc_cache_pool_slot_bytes(SC_POOL_A);
        uint32_t borrow_sps = slot_a ? (uint32_t)((eng->kv_chunk_bytes + slot_a - 1ULL) / slot_a) : 0U;
        if (want_borrow > 0U && borrow_sps > 0U && !tiny_test_cap) {
            ccfg.borrow_slabs[SC_TIER_1A][SC_POOL_A]      = want_borrow;
            ccfg.borrow_slab_slots[SC_TIER_1A][SC_POOL_A] = borrow_sps;
        }
        eng->kv_borrow_sps = borrow_sps;

        if (sc_cache_create(&eng->cache, &ccfg) != 0) {
            set_err(err_buf, err_cap, "sc_cache_create failed (attempt %d)", attempt);
            return -7;
        }
        eng->embd_cache = sc_cache_embd(eng->cache);

        int failed_tier = -1; /* 0 = T1A, 1 = T1B */
        uint32_t fail_p = 0, fail_s = 0;
        uint64_t fail_bytes = 0;

        for (uint32_t p = 0; p < SC_POOL_COUNT && failed_tier < 0; ++p) {
            sc_slab_layout_t lay;
            sc_cache_get_slab_layout(eng->cache, SC_TIER_1A, (sc_pool_id_t)p, &lay);
            eng->t1a_n_slabs[p] = 0;
            for (uint32_t s = 0; s < lay.slab_count; ++s) {
                if (!sc_vk_slab_alloc(&eng->vk, lay.slab_bytes[s], SC_VK_MEM_DEVICE_LOCAL, 0, &eng->t1a_slabs[p][s])) {
                    failed_tier = 0; fail_p = p; fail_s = s; fail_bytes = lay.slab_bytes[s];
                    break;
                }
                eng->t1a_n_slabs[p] = s + 1U;
                sc_cache_attach_slab(eng->cache, SC_TIER_1A, (sc_pool_id_t)p, (uint16_t)s,
                                     eng->t1a_slabs[p][s].bda, NULL);
            }
            if (failed_tier >= 0) break;

            sc_cache_get_slab_layout(eng->cache, SC_TIER_1B, (sc_pool_id_t)p, &lay);
            eng->t1b_n_slabs[p] = 0;
            for (uint32_t s = 0; s < lay.slab_count; ++s) {
                if (!sc_vk_slab_alloc(&eng->vk, lay.slab_bytes[s], SC_VK_MEM_HOST_CACHED, 0, &eng->t1b_slabs[p][s])) {
                    failed_tier = 1; fail_p = p; fail_s = s; fail_bytes = lay.slab_bytes[s];
                    break;
                }
                eng->t1b_n_slabs[p] = s + 1U;
                sc_cache_attach_slab(eng->cache, SC_TIER_1B, (sc_pool_id_t)p, (uint16_t)s,
                                     eng->t1b_slabs[p][s].bda, eng->t1b_slabs[p][s].mapped);
            }
        }

        if (failed_tier < 0) {
            /* Live WDDM residency probe: vkAllocateMemory can succeed near the combined
             * heap[0]+heap[1] commit limit while vkQueueSubmit2 fails with OUT_OF_DEVICE_MEMORY.
             * Probe a 1-us dummy compute submit so we guarantee every slab can be made resident! */
            VkCommandBuffer pcmd = comp_begin(eng);
            vkCmdFillBuffer(pcmd, eng->scratch_slab.buffer, 0, 16ULL, 0U);
            vkEndCommandBuffer(pcmd);
            uint64_t psig = ++eng->comp_val;
            uint32_t pidx = (eng->comp_cur + SC_COMP_CMDS - 1U) % SC_COMP_CMDS;
            eng->comp_cmd_val[pidx] = psig;
            if (sc_vk_submit_timeline(&eng->vk, false, pcmd, VK_NULL_HANDLE, 0, eng->comp_sem, psig) &&
                sc_vk_timeline_wait(&eng->vk, eng->comp_sem, psig, UINT64_MAX)) {
                cache_ok = true;
                break;
            }
            /* Probe failed -> roll back cmd_val so next attempt won't wait on failed submit */
            eng->comp_cmd_val[pidx] = 0;
            failed_tier = (t1b_mib >= 576.0) ? 1 : 0;
            fail_bytes  = eng->vk.total_allocated_bytes;
        }

        /* Cleanly tear down partial Tier-1A/1B slabs & cache, shift 256 MiB to Tier-2, and retry */
        for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) {
            for (uint32_t s = 0; s < eng->t1a_n_slabs[p]; ++s) sc_vk_slab_free(&eng->vk, &eng->t1a_slabs[p][s]);
            for (uint32_t s = 0; s < eng->t1b_n_slabs[p]; ++s) sc_vk_slab_free(&eng->vk, &eng->t1b_slabs[p][s]);
            eng->t1a_n_slabs[p] = 0;
            eng->t1b_n_slabs[p] = 0;
        }
        sc_cache_destroy(eng->cache);
        eng->cache      = NULL;
        eng->embd_cache = NULL;

        if (attempt == 7) {
            set_err(err_buf, err_cap, "Tier-%s pool %u slab %u (%llu B) alloc failed after 8 backoff attempts",
                    failed_tier == 0 ? "1A" : "1B", fail_p, fail_s, (unsigned long long)fail_bytes);
            return failed_tier == 0 ? -8 : -9;
        }
        if (failed_tier == 0 || (failed_tier == 1 && t1b_mib < 64.0)) {
            double cut = (t1a_mib >= 256.0) ? 256.0 : t1a_mib;
            t1a_mib -= cut;
            t2_mib  += cut;
        } else {
            double cut = (t1b_mib >= 256.0) ? 256.0 : t1b_mib;
            t1b_mib -= cut;
            t2_mib  += cut;
        }
        fprintf(stderr, "[scoria] WDDM slab backoff #%d (tier %s): retry T1A=%.0f MiB T1B=%.0f MiB T2=%.0f MiB\n",
                attempt + 1, failed_tier == 0 ? "1A" : "1B", t1a_mib, t1b_mib, t2_mib);
    }
    if (!cache_ok) return -9;

    {
        sc_cache_sizing_t sz;
        sc_cache_get_sizing(eng->cache, &sz);
        memcpy(eng->pool_slot_bytes, sz.pool_slot_bytes, sizeof(eng->pool_slot_bytes));
    }

    return 0;
}

/* ---- Lifecycle ---- */

sc_engine_config_t sc_engine_default_config(void) {
    sc_engine_config_t c;
    memset(&c, 0, sizeof(c));
    c.max_ctx           = 0U; /* auto: 16384 (Q8_0) or 8192 (F16) */
    c.kv_f16            = false;
    c.backbone_hybrid_q4 = false;
    c.ssm_q5k_fallback  = false;
    c.lm_q4k            = false;
    c.enable_validation = false;
    c.enable_profile    = false;
    c.force_io_fallback = false;
    c.prune_miss_thresh = 0.0f;
    c.prefetch_markov   = false;
    c.lookahead_router  = false;
    c.q4la_path         = NULL;
    c.q4la_tau          = 0.0f;
    c.max_cache_mib     = 0.0;
    c.n_threads          = 0U;
    c.max_ckpt_slots     = -1;
    c.hobbit_full_thresh = 0.0f;
    c.ace_thresh         = 0.0f;
    c.ace_min_k          = 5U;
    c.ace_proxy_path     = NULL;
    c.mtp_ace_thresh     = 0.0f;
    c.mtp_min_k          = 5U;
    c.cache_policy       = SC_CACHE_POLICY_S3FIFO;
    c.prefill_shadow_max_cnt = 0U;
    c.prefill_shadow_thresh  = 0.12f;
    c.pool_b_q3s             = false;
    c.session_affinity       = false;
    c.dflash2_path           = NULL;
    c.dflash2_max_k          = 7U;
    c.dflash2_conf_thresh    = 0.75f;
    c.dflash2_governor       = false;
    c.dflash2_turbo          = false;
    c.dflash2_adapt_k        = true;
    c.slim_ckpt              = false;
    c.moe_spec_budget        = 0U;
    c.cache_ceil_mb          = 0U;
    c.no_mtp_load            = false;
    c.toll_margin            = 0.0f;
    c.toll_max_subs          = 2U;
    c.toll_min_rank          = 3U;
    c.split_proj_io          = true;
    return c;
}

static void record_mem_peaks(sc_engine_t *eng) {
    double vk_mb = (double)eng->vk.total_allocated_bytes / 1e6;
    if (vk_mb > eng->peak_vk_mb) eng->peak_vk_mb = vk_mb;

    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        double host_mb = (double)pmc.WorkingSetSize / 1e6;
        if (host_mb > eng->peak_host_mb) eng->peak_host_mb = host_mb;
    }
}

static VkBuffer state_slot_buf(
    const sc_engine_t *eng,
    uint32_t           slot,
    uint64_t          *out_off,
    VkDeviceAddress   *out_bda
) {
    if (slot < eng->ckpt_cap && eng->ckpt_slab.buffer != VK_NULL_HANDLE) {
        uint64_t off = (uint64_t)slot * eng->state_slab.size;
        if (out_off) *out_off = off;
        if (out_bda) *out_bda = eng->ckpt_slab.bda + off;
        return eng->ckpt_slab.buffer;
    }
    if (out_off) *out_off = 0ULL;
    if (out_bda) *out_bda = eng->state_slab.bda;
    return eng->state_slab.buffer;
}

static void set_live_state_slot(sc_engine_t *eng, uint32_t slot) {
    VkDeviceAddress base_bda = 0ULL;
    (void)state_slot_buf(eng, slot, NULL, &base_bda);
    eng->live_state_slot = slot;
    for (uint32_t r = 0U; r < eng->n_recr; ++r) {
        eng->recr[r].ssm_bda  = base_bda + eng->recr[r].ssm_off;
        eng->recr[r].conv_bda = base_bda + eng->recr[r].conv_off;
    }
    eng->ple_hist_bda = base_bda + eng->ple_hist_off;
}

static bool is_iq4xs_class_a(const sc_engine_t *eng, uint32_t il, uint32_t eid, bool is_q2k) {
    if (is_q2k || !eng || eng->has_exl3 || !eng->gguf || il >= eng->hp.n_layers || eid >= SC_N_EXPERTS) return false;
    if (eng->p_iq4xs_repack.pipeline == VK_NULL_HANDLE) return false;
    const sc_slice_loc_t *lg = &eng->gguf->expert_loc[il][eid][SC_EXP_GATE];
    const sc_slice_loc_t *lu = &eng->gguf->expert_loc[il][eid][SC_EXP_UP];
    const sc_slice_loc_t *ld = &eng->gguf->expert_loc[il][eid][SC_EXP_DOWN];
    return lg->ggml_type == SC_TYPE_IQ4_XS && lu->ggml_type == SC_TYPE_IQ4_XS &&
           ld->ggml_type == SC_TYPE_Q4_K &&
           lg->logical_len > 0U && lu->logical_len > 0U &&
           (lg->logical_len % 136U) == 0U && (lu->logical_len % 136U) == 0U;
}

static bool eng_expert_is_soa_stripe(const sc_engine_t *eng, uint32_t il, uint32_t eid, bool is_q2k) {
    if (is_q2k || !eng || eng->has_exl3 || !eng->stripe_is_soa || !eng->has_expert_stripe) return false;
    if (il >= SC_N_LAYERS || eid >= SC_N_EXPERTS) return false;
    if (eng->stripe_off[eid & 1U][il][eid] == UINT64_MAX) return false;
    return is_iq4xs_class_a(eng, il, eid, false);
}

static void cmd_qsa_qkv_proj(
    const sc_engine_t    *eng,
    VkCommandBuffer       cmd,
    uint32_t              il,
    const sc_gpu_layer_t *L,
    VkDeviceAddress       x_f32,
    VkDeviceAddress       x_q8,
    VkDeviceAddress       q_out,
    VkDeviceAddress       k_out,
    VkDeviceAddress       v_out,
    uint32_t              M
) {
    if (M >= 1U && M <= SC_MAX_BATCH_GPU &&
        L->attn_q.type == SC_TYPE_Q4_K && L->attn_q.is_q4k_soa &&
        L->attn_k.type == SC_TYPE_Q4_K && L->attn_k.is_q4k_soa &&
        L->attn_v.type == SC_TYPE_Q4_K && L->attn_v.is_q4k_soa &&
        L->attn_q.ne0 == L->attn_k.ne0 && L->attn_q.ne0 == L->attn_v.ne0 &&
        eng->p_mv_q4_k_multi3[m_spec_idx(M)].pipeline != VK_NULL_HANDLE) {
        const uint32_t ms = m_spec_idx(M);
        const bool w64 = (L->attn_q.ne0 >= 2048U) && (eng->vk.max_subgroup_size >= 64U) &&
                         (eng->p_mv_q4_k_multi3_w64[ms].pipeline != VK_NULL_HANDLE);
        const sc_vk_pipeline_t *p = w64 ? &eng->p_mv_q4_k_multi3_w64[ms] : &eng->p_mv_q4_k_multi3[ms];
        uint32_t sg = p->subgroup_size ? p->subgroup_size : 32U;
        uint32_t rpw = 128U / sg;
        uint32_t n_tot = L->attn_q.ne1 + L->attn_k.ne1 + L->attn_v.ne1;
        pc_mv_q4k_multi3_t pm = {
            .w0_bda = L->attn_q.bda, .w1_bda = L->attn_k.bda, .w2_bda = L->attn_v.bda,
            .x_bda = x_q8,
            .y0_bda = q_out, .y1_bda = k_out, .y2_bda = v_out,
            .N0 = L->attn_q.ne1, .N1 = L->attn_k.ne1, .N2 = L->attn_v.ne1,
            .K = L->attn_q.ne0, .M = M, .pad = 0U
        };
        sc_vk_cmd_dispatch(cmd, p, &pm, (n_tot + rpw - 1U) / rpw, 1U, 1U);
        cmd_attn_lora_qkv(eng, cmd, il, x_f32, q_out, k_out, v_out, M);
        return;
    }
    cmd_matvec(eng, cmd, &L->attn_q, x_f32, x_q8, q_out, M, 0U, 1.0f);
    cmd_matvec(eng, cmd, &L->attn_k, x_f32, x_q8, k_out, M, 0U, 1.0f);
    cmd_matvec(eng, cmd, &L->attn_v, x_f32, x_q8, v_out, M, 0U, 1.0f);
    cmd_attn_lora_qkv(eng, cmd, il, x_f32, q_out, k_out, v_out, M);
}

static bool flush_conv_alt_to_state(sc_engine_t *eng) {
    bool any = false;
    for (uint32_t il = 0U; il < eng->hp.n_layers && il < SC_N_LAYERS; ++il) {
        if (eng->hp.recurrent_layers[il] && eng->conv_parity[il]) { any = true; break; }
    }
    if (!any || eng->conv_alt_slab.buffer == VK_NULL_HANDLE) return true;
    uint64_t live_off = 0ULL;
    VkBuffer live_buf = state_slot_buf(eng, eng->live_state_slot, &live_off, NULL);
    const uint32_t k_rows = eng->hp.ssm_conv_kernel - 1U;
    const uint64_t qk_row = (uint64_t)(eng->hp.ssm_state_size * eng->hp.ssm_group_count * 2U) * 4ULL;
    const uint64_t full_row = qk_row + (uint64_t)(eng->hp.ssm_state_size * eng->hp.ssm_time_step_rank) * 4ULL;
    VkCommandBuffer cmd = comp_begin(eng);
    for (uint32_t il = 0U; il < eng->hp.n_layers && il < SC_N_LAYERS; ++il) {
        if (!eng->hp.recurrent_layers[il] || !eng->conv_parity[il]) continue;
        const sc_gpu_recr_t *rs = &eng->recr[eng->recr_slot[il]];
        VkBufferCopy regs[4];
        for (uint32_t r = 0U; r < k_rows && r < 4U; ++r) {
            regs[r].srcOffset = rs->conv_alt_off + (uint64_t)r * qk_row;
            regs[r].dstOffset = live_off + rs->conv_off + (uint64_t)r * full_row;
            regs[r].size      = qk_row;
        }
        vkCmdCopyBuffer(cmd, eng->conv_alt_slab.buffer, live_buf, (k_rows < 4U ? k_rows : 4U), regs);
        eng->conv_parity[il] = 0U;
    }
    sc_vk_cmd_barrier_transfer_to_compute(cmd);
    uint64_t v = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
    comp_wait(eng, v);
    return true;
}

static bool ensure_live_in_state_slab(sc_engine_t *eng) {
    flush_conv_alt_to_state(eng);
    if (eng->live_state_slot == eng->ckpt_cap) return true;
    uint64_t src_off = 0ULL;
    VkBuffer src_buf = state_slot_buf(eng, eng->live_state_slot, &src_off, NULL);
    if (!copy_buf_on_compute(eng, src_buf, src_off, eng->state_slab.buffer, 0ULL, eng->state_slab.size)) {
        return false;
    }
    set_live_state_slot(eng, eng->ckpt_cap);
    return true;
}

static bool grow_kv_one_chunk(sc_engine_t *eng) {
    if (!eng || eng->kv_alloc_chunks >= eng->n_kv_chunks) return false;
    flush_open_cmd(eng);
    promo_pool_wait_all(&eng->promo_pool);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);
    markov_drain_unused(eng);

    const uint32_t c = eng->kv_alloc_chunks;
    uint64_t slab_bda = 0ULL;
    bool borrowed = false;
    uint16_t sid = 0U;
    uint32_t n_xf = 0U, n_ev = 0U;

    if (eng->cache && eng->kv_borrow_sps > 0U &&
        sc_cache_borrow_slabs_avail(eng->cache, SC_TIER_1A, SC_POOL_A) > 0U) {
        const uint32_t max_k = eng->kv_borrow_sps;
        sc_cache_xfer_t *xfers = (sc_cache_xfer_t *)malloc((size_t)max_k * sizeof(*xfers));
        uint16_t *ev_keys = (uint16_t *)malloc((size_t)max_k * sizeof(*ev_keys));
        uint32_t reclaimed = 0U;
        if (!xfers || !ev_keys) { free(xfers); free(ev_keys); return false; }

        int rc = sc_cache_reclaim_last_slab(eng->cache, SC_TIER_1A, SC_POOL_A,
                                            xfers, max_k, &n_xf,
                                            ev_keys, max_k, &n_ev,
                                            &sid, &reclaimed);
        if (rc != 0) {
            free(xfers);
            free(ev_keys);
            fprintf(stderr, "[scoria] WARN: reclaim_last_slab failed rc=%d at chunk %u\n", rc, c);
            return false;
        }
        for (uint32_t i = 0U; i < n_ev; ++i) {
            uint32_t el = (uint32_t)(ev_keys[i] >> 8);
            uint32_t ee = (uint32_t)(ev_keys[i] & 0xFFU);
            if (el < SC_N_LAYERS) {
                eng->in_cache_q2k[el][ee] = 0U;
                eng->in_cache_soa[el][ee] = 0U;
                if (eng->gpu_exp_bda_ptr) eng->gpu_exp_bda_ptr[el * SC_N_EXPERTS + ee] = 0ULL;
            }
        }
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint32_t gpu_copies = 0U;
        const sc_vk_slab_t *src_slab = &eng->t1a_slabs[SC_POOL_A][sid];
        for (uint32_t i = 0U; i < n_xf; ++i) {
            const sc_cache_xfer_t *xf = &xfers[i];
            if (xf->dst.tier == SC_TIER_2) {
                if (gpu_copies > 0U && cmd) {
                    sc_vk_cmd_barrier_transfer_to_compute(cmd);
                    uint64_t sv = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                    comp_wait(eng, sv);
                    cmd = VK_NULL_HANDLE;
                    gpu_copies = 0U;
                }
                copy_buf_on_compute(eng, src_slab->buffer, xf->src.slot_offset,
                                    eng->staging_slab.buffer,
                                    (uint64_t)SC_STAGING_MISC_SLOT * SC_STAGING_SLOT_BYTES,
                                    xf->nbytes);
                if (xf->dst.host_ptr) {
                    memcpy(xf->dst.host_ptr, staging_slot_ptr(eng, SC_STAGING_MISC_SLOT), xf->nbytes);
                }
            } else {
                const sc_vk_slab_t *dst_slab = cache_slab_for(eng, xf->dst.tier, xf->dst.pool, xf->dst.slab_id);
                if (dst_slab) {
                    if (!cmd) cmd = comp_begin(eng);
                    if (gpu_copies > 0U) cmd_barrier_transfer(cmd);
                    VkBufferCopy reg = { xf->src.slot_offset, xf->dst.slot_offset, xf->nbytes };
                    vkCmdCopyBuffer(cmd, src_slab->buffer, dst_slab->buffer, 1U, &reg);
                    gpu_copies++;
                }
            }
            if (eng->gpu_exp_bda_ptr && xf->layer < SC_N_LAYERS) {
                uint64_t qf = eng->in_cache_q2k[xf->layer][xf->expert_id] ? 1ULL : 0ULL;
                uint64_t sf = eng->in_cache_soa[xf->layer][xf->expert_id] ? 2ULL : 0ULL;
                uint64_t val = (xf->dst.tier == SC_TIER_1A || xf->dst.tier == SC_TIER_1B)
                             ? (xf->dst.gpu_bda | qf | sf) : 0ULL;
                eng->gpu_exp_bda_ptr[(uint32_t)xf->layer * SC_N_EXPERTS + xf->expert_id] = val;
            }
        }
        if (gpu_copies > 0U && cmd) {
            sc_vk_cmd_barrier_transfer_to_compute(cmd);
            uint64_t sv = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, sv);
        }
        slab_bda = src_slab->bda;
        borrowed = true;
        free(xfers);
        free(ev_keys);
    } else {
        if (!sc_vk_slab_alloc(&eng->vk, eng->kv_chunk_bytes, SC_VK_MEM_DEVICE_LOCAL, 0, &eng->kv_extra_slabs[c])) {
            return false;
        }
        slab_bda = eng->kv_extra_slabs[c].bda;
    }

    for (uint32_t j = 0U; j < eng->n_qsa; ++j) {
        sc_gpu_qsa_t *q = &eng->qsa[j];
        q->k_tbl_ptr[c] = slab_bda + (uint64_t)j * 2ULL * eng->kv_chunk_layer_bytes;
        q->v_tbl_ptr[c] = slab_bda + ((uint64_t)j * 2ULL + 1ULL) * eng->kv_chunk_layer_bytes;
    }
    eng->kv_chunk_borrowed[c] = borrowed ? 1U : 0U;
    eng->kv_chunk_slab_id[c]  = sid;
    uint32_t old_ctx = eng->kv_alloc_ctx;
    eng->kv_alloc_chunks++;
    uint32_t new_ctx = eng->kv_alloc_chunks * SC_KV_CHUNK_TOK;
    if (new_ctx > eng->max_ctx) new_ctx = eng->max_ctx;
    eng->kv_alloc_ctx = new_ctx;
    fprintf(stderr, "[scoria] KV chunk %u grown (%u -> %u tok, %s=%u, relocated=%u, evicted=%u)\n",
            c, old_ctx, new_ctx, borrowed ? "borrowed_t1a_slab" : "alloc", (uint32_t)sid, n_xf, n_ev);
    return true;
}

static bool ensure_kv_capacity(sc_engine_t *eng, uint32_t need_pos) {
    if (!eng || need_pos > eng->max_ctx) return false;
    while (need_pos > eng->kv_alloc_ctx) {
        if (!grow_kv_one_chunk(eng)) return false;
    }
    return true;
}

static void return_borrowed_kv_chunks(sc_engine_t *eng) {
    while (eng->kv_alloc_chunks > eng->kv_init_chunks) {
        uint32_t c = --eng->kv_alloc_chunks;
        for (uint32_t j = 0U; j < eng->n_qsa; ++j) {
            if (eng->qsa[j].k_tbl_ptr) eng->qsa[j].k_tbl_ptr[c] = 0ULL;
            if (eng->qsa[j].v_tbl_ptr) eng->qsa[j].v_tbl_ptr[c] = 0ULL;
        }
        if (eng->kv_chunk_borrowed[c]) {
            uint16_t sid = eng->kv_chunk_slab_id[c];
            int rc = sc_cache_return_last_slab(eng->cache, SC_TIER_1A, SC_POOL_A, sid,
                                               eng->t1a_slabs[SC_POOL_A][sid].bda, NULL);
            if (rc != 0) {
                fprintf(stderr, "[scoria] WARN: return_last_slab failed rc=%d slab=%u\n", rc, (uint32_t)sid);
            }
            eng->kv_chunk_borrowed[c] = 0U;
            eng->kv_chunk_slab_id[c]  = 0U;
        } else if (eng->kv_extra_slabs[c].buffer != VK_NULL_HANDLE) {
            sc_vk_slab_free(&eng->vk, &eng->kv_extra_slabs[c]);
        }
    }
    eng->kv_alloc_ctx = (eng->n_kv_chunks == 1U) ? eng->max_ctx : (eng->kv_init_chunks * SC_KV_CHUNK_TOK);
}

void sc_engine_reset_state(sc_engine_t *eng) {
    if (!eng) return;
    flush_open_cmd(eng);
    promo_pool_wait_all(&eng->promo_pool);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);
    markov_drain_unused(eng);

    return_borrowed_kv_chunks(eng);
    ple_bg_invalidate(&eng->ple_bg);

    set_live_state_slot(eng, eng->ckpt_cap);
    VkCommandBuffer cmd = comp_begin(eng);
    vkCmdFillBuffer(cmd, eng->state_slab.buffer, 0, eng->state_slab.size, 0U);
    sc_vk_cmd_barrier_transfer_to_compute(cmd);
    uint64_t v = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
    comp_wait(eng, v);

    eng->pos                 = 0U;
    eng->mtp_pos             = 0U;
    eng->kv_len              = 0U;
    eng->df2_synced_pos      = 0U;
    eng->df2_taps_ready      = false;
    eng->df2_prep_valid      = false;
    if (eng->df2_loaded) sc_df2_vk_reset_kv(&eng->df2);
    eng->ds2_synced_pos      = 0U;
    eng->ds2_h_prev_ready    = false;
    eng->ds2_last_h_m        = 0U;
    eng->ds2_pf_n            = 0U;
    memset(eng->ds2_bnd_valid, 0, sizeof(eng->ds2_bnd_valid));
    eng->ple_prev_tok[0]     = -1;
    eng->ple_prev_tok[1]     = -1;
    eng->ckpt_count          = 0U;
    eng->in_mtp_draft        = false;
    eng->pending_ffn_combine = false;
    memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
    memset(eng->exp_swap_epoch, 0, sizeof(eng->exp_swap_epoch));
    eng->decode_step_epoch = 0U;
    eng->step_t1a1b_swaps  = 0U;
    eng->step_t2b_promos   = 0U;
    eng->mk_gate_paused     = false;
    eng->mk_gate_probing    = false;
    eng->mk_gate_pause_left = 0U;
    eng->mk_gate_pause_cur  = SC_MK_GATE_PAUSE_CALLS;
    eng->mk_gate_win_done   = 0U;
    eng->mk_gate_win_hit    = 0U;
    eng->mk_gate_probe_sub  = 0U;
    if (eng->q4la_loaded) sc_q4la_cb_init(&eng->q4la_cb, eng->cfg.q4la_tau);
    if (eng->cache) sc_cache_prot_clear(eng->cache);
    if (eng->reap) eng->reap->pend_valid = false;
}

/* ---- Persistent Hot-Expert Frequency File & Double-Buffered Sequential Pre-Warm ---- */

#define SC_HOT_CACHE_MAGIC      0x544F4853U /* "SHOT" */
#define SC_HOT_CACHE_VERSION_V1 1U
#define SC_HOT_CACHE_VERSION    2U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint64_t total_tokens;
    uint32_t freq[SC_N_LAYERS][SC_N_EXPERTS];
} sc_hot_cache_file_t;

typedef struct {
    uint16_t exp[SC_N_LAYERS][SC_N_EXPERTS][2];
    uint16_t cnt[SC_N_LAYERS][SC_N_EXPERTS][2];
    uint32_t obs[SC_N_LAYERS][SC_N_EXPERTS];
} sc_hot_markov_tail_t;

typedef struct {
    uint32_t        il;
    uint32_t        cl;
    uint32_t        eid;
    uint32_t        freq;
    uint64_t        file_off;
    sc_cache_slot_t dst;
    sc_slice_loc_t  loc[SC_EXP_N_PROJS];
    uint32_t        data_off[SC_EXP_N_PROJS];
} sc_pw_item_t;

static int cmp_pw_freq_desc(const void *pa, const void *pb) {
    const sc_pw_item_t *a = (const sc_pw_item_t *)pa;
    const sc_pw_item_t *b = (const sc_pw_item_t *)pb;
    if (a->freq != b->freq) return (a->freq > b->freq) ? -1 : 1;
    if (a->file_off != b->file_off) return (a->file_off < b->file_off) ? -1 : 1;
    return 0;
}

static int cmp_pw_off_asc(const void *pa, const void *pb) {
    const sc_pw_item_t *a = (const sc_pw_item_t *)pa;
    const sc_pw_item_t *b = (const sc_pw_item_t *)pb;
    if (a->file_off != b->file_off) return (a->file_off < b->file_off) ? -1 : 1;
    return 0;
}

static void sync_gpu_exp_bda_plan(
    sc_engine_t           *eng,
    const sc_cache_plan_t *pl,
    uint32_t               cl,
    uint32_t               eid,
    bool                   is_q2k
) {
    if (!eng->gpu_exp_bda_ptr || !pl) return;
    if (pl->evicted_any && pl->evicted_layer < SC_N_LAYERS) {
        eng->gpu_exp_bda_ptr[(uint32_t)pl->evicted_layer * SC_N_EXPERTS + pl->evicted_expert] = 0ULL;
    }
    for (uint32_t j = 0U; j < pl->n_xfers; ++j) {
        const sc_cache_xfer_t *xf = &pl->xfers[j];
        if (xf->layer >= SC_N_LAYERS) continue;
        uint64_t qf = 0ULL, sf = 0ULL;
        if (xf->kind == SC_XFER_LOAD_NVME && xf->layer == (uint8_t)cl && xf->expert_id == (uint8_t)eid) {
            qf = is_q2k ? 1ULL : 0ULL;
            sf = 0ULL; /* set explicitly only after actual repack */
        } else {
            qf = eng->in_cache_q2k[xf->layer][xf->expert_id] ? 1ULL : 0ULL;
            sf = eng->in_cache_soa[xf->layer][xf->expert_id] ? 2ULL : 0ULL;
        }
        uint64_t val = (xf->dst.tier == SC_TIER_1A || xf->dst.tier == SC_TIER_1B)
                     ? (xf->dst.gpu_bda | qf | sf) : 0ULL;
        eng->gpu_exp_bda_ptr[(uint32_t)xf->layer * SC_N_EXPERTS + xf->expert_id] = val;
    }
}

static void prewarm_hot_experts(sc_engine_t *eng, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[scoria] hot-cache '%s' not found (cold start; will create if --save-hot-cache set)\n", path);
        return;
    }
    sc_hot_cache_file_t *hf = (sc_hot_cache_file_t *)calloc(1, sizeof(sc_hot_cache_file_t));
    if (!hf) { fclose(fp); return; }
    bool ok = (fread(hf, 1U, sizeof(*hf), fp) == sizeof(*hf)) &&
              (hf->magic == SC_HOT_CACHE_MAGIC) &&
              (hf->version == SC_HOT_CACHE_VERSION_V1 || hf->version == SC_HOT_CACHE_VERSION) &&
              (hf->n_layers == eng->hp.n_layers) &&
              (hf->n_experts == eng->hp.n_experts);
    uint32_t mk_loaded = 0U;
    if (ok && hf->version == SC_HOT_CACHE_VERSION && eng->markov) {
        sc_hot_markov_tail_t *mt = (sc_hot_markov_tail_t *)calloc(1, sizeof(sc_hot_markov_tail_t));
        if (mt && fread(mt, 1U, sizeof(*mt), fp) == sizeof(*mt)) {
            for (uint32_t l = 0U; l < eng->hp.n_layers && l < SC_N_LAYERS; ++l) {
                for (uint32_t e = 0U; e < eng->hp.n_experts && e < SC_N_EXPERTS; ++e) {
                    if (mt->obs[l][e] == 0U) continue;
                    sc_markov_entry_t *me = &eng->markov[l * SC_N_EXPERTS + e];
                    me->obs = mt->obs[l][e];
                    for (uint32_t k = 0U; k < 2U; ++k) {
                        if (mt->cnt[l][e][k] > 0U && mt->exp[l][e][k] < eng->hp.n_experts) {
                            me->exp[k] = mt->exp[l][e][k];
                            me->cnt[k] = mt->cnt[l][e][k];
                            mk_loaded++;
                        }
                    }
                }
            }
            if (mk_loaded > 0U) {
                if (eng->cfg.prefetch_markov || eng->cfg.lookahead_router) {
                    eng->markov_active = true;
                    fprintf(stderr, "[scoria] loaded %u persisted Markov L->L+1 rules (M1 zero-miss prefetch ON)\n",
                            mk_loaded);
                } else {
                    fprintf(stderr, "[scoria] loaded %u persisted Markov L->L+1 rules (standby; --prefetch-markov OFF)\n",
                            mk_loaded);
                }
            }
        }
        free(mt);
    }
    fclose(fp);
    if (!ok) {
        fprintf(stderr, "[scoria] hot-cache '%s' incompatible/corrupt (ignoring)\n", path);
        free(hf);
        return;
    }

    sc_cache_sizing_t sz;
    sc_cache_get_sizing(eng->cache, &sz);
    if (sz.total_slots == 0U) { free(hf); return; }

    /* Pre-warm already-resident Vulkan GPU tiers only: 100% T1A (62 GB/s) + 50% T1B
     * (leaving 50% T1B free for T1A->T1B slides & 100% T2 untouched so Windows never pages). */
    sc_pw_item_t *plan = (sc_pw_item_t *)calloc(sz.total_slots, sizeof(sc_pw_item_t));
    sc_pw_item_t *cand = (sc_pw_item_t *)calloc((size_t)eng->hp.n_layers * eng->hp.n_experts, sizeof(sc_pw_item_t));
    if (!plan || !cand) { free(plan); free(cand); free(hf); return; }

    uint32_t pw_t1a[SC_POOL_COUNT], pw_t1b[SC_POOL_COUNT], pw_t2[SC_POOL_COUNT];
    for (uint32_t p = 0U; p < SC_POOL_COUNT; ++p) {
        pw_t1a[p] = sz.slots[SC_TIER_1A][p];
        pw_t1b[p] = sz.slots[SC_TIER_1B][p];
        pw_t2[p]  = (p == SC_POOL_C && eng->has_mtp && eng->cfg.max_ckpt_slots != 0)
                  ? sz.slots[SC_TIER_2][p]
                  : ((sz.slots[SC_TIER_2][p] * 4U) / 5U); /* 80% of physical-RAM-safe T2 */
    }

    uint32_t n_plan = 0U;
    for (uint32_t p = 0U; p < SC_POOL_COUNT; ++p) {
        uint32_t s1a = pw_t1a[p];
        uint32_t s1b = pw_t1b[p];
        uint32_t s2  = pw_t2[p];
        uint32_t cap = s1a + s1b + s2;
        if (cap == 0U) continue;
        uint32_t nc = 0U;
        for (uint32_t il = 0U; il < eng->hp.n_layers; ++il) {
            uint32_t cl = cache_layer_id(eng, il);
            uint32_t l_nexp = layer_n_experts(eng, il);
            for (uint32_t eid = 0U; eid < l_nexp; ++eid) {
                if ((uint32_t)eng_pool_for(eng, cl, eid) != p) continue;
                uint32_t fr = hf->freq[cl][eid];
                if (fr == 0U && !(p == SC_POOL_C && eng->has_mtp && eng->cfg.max_ckpt_slots != 0 &&
                                  cap >= l_nexp)) continue;
                const sc_slice_loc_t *loc0 = &eng->gguf->expert_loc[il][eid][0];
                if (loc0->logical_len == 0U) continue;
                bool force_b = (p == SC_POOL_B && eng->pool_b_q3s && eng->has_hobbit &&
                                eng->hobbit_off[eid & 1U][il][eid] != UINT64_MAX);
                cand[nc].il       = il;
                cand[nc].cl       = cl;
                cand[nc].eid      = eid;
                cand[nc].freq     = fr;
                cand[nc].file_off = force_b
                                  ? eng->hobbit_off[eid & 1U][il][eid]
                                  : ((eng->has_expert_stripe &&
                                      eng->stripe_off[eid & 1U][il][eid] != UINT64_MAX)
                                     ? eng->stripe_off[eid & 1U][il][eid]
                                     : loc0->file_off);
                nc++;
            }
        }
        if (nc == 0U) continue;
        qsort(cand, nc, sizeof(sc_pw_item_t), cmp_pw_freq_desc);
        uint32_t take = (nc < cap) ? nc : cap;
        /* Insert coldest->hottest so S3-FIFO Main head holds coldest & tail protects hottest */
        for (int32_t k = (int32_t)take - 1; k >= 0; --k) {
            uint32_t idx = (uint32_t)k;
            sc_tier_t tier = (idx < s1a) ? SC_TIER_1A : ((idx < s1a + s1b) ? SC_TIER_1B : SC_TIER_2);
            sc_cache_slot_t dslot;
            if (sc_cache_prewarm_slot(eng->cache, cand[idx].cl, cand[idx].eid, tier, &dslot) == 0) {
                sc_pw_item_t *it = &plan[n_plan++];
                *it     = cand[idx];
                it->dst = dslot;
                for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                    it->loc[pr] = eng->gguf->expert_loc[it->il][it->eid][pr];
                }
                bool use_q3s_b = (p == SC_POOL_B && eng->pool_b_q3s && eng->has_hobbit &&
                                  eng->hobbit_off[it->eid & 1U][it->il][it->eid] != UINT64_MAX);
                eng->in_cache[it->cl][it->eid]     = 1U;
                eng->in_cache_q2k[it->cl][it->eid] = use_q3s_b ? 1U : 0U;
                if (eng->gpu_exp_bda_ptr) {
                    eng->gpu_exp_bda_ptr[it->cl * SC_N_EXPERTS + it->eid] =
                        (dslot.tier == SC_TIER_1A || dslot.tier == SC_TIER_1B)
                        ? (dslot.gpu_bda | (use_q3s_b ? 1ULL : 0ULL)) : 0ULL;
                }
            }
        }
    }
    free(cand);
    free(hf);

    if (n_plan == 0U) { free(plan); return; }

    /* Sort all selected experts by ascending Shard-1 file offset for sequential NVMe saturation */
    qsort(plan, n_plan, sizeof(sc_pw_item_t), cmp_pw_off_asc);

    double t0 = now_ms(eng);
    uint64_t total_bytes = 0ULL;
    enum { PW_BANK = 12 };
    uint64_t slot_tag[2 * PW_BANK];
    bool     slot_done[2 * PW_BANK];
    uint64_t bank_gpu_val[2] = { 0ULL, 0ULL };
    uint32_t bank_start[2]   = { 0U, 0U };
    uint32_t bank_cnt[2]     = { 0U, 0U };
    memset(slot_tag, 0, sizeof(slot_tag));
    memset(slot_done, 0, sizeof(slot_done));

    /* Helper macro to submit one sequential IoRing bank (12 experts = 36 SQEs) */
    uint32_t next_pos = 0U;
    bool io_err = false;

#define PW_SUBMIT_BANK(B) do { \
    if (bank_gpu_val[(B)] != 0ULL) { comp_wait(eng, bank_gpu_val[(B)]); bank_gpu_val[(B)] = 0ULL; } \
    uint32_t _cnt = n_plan - next_pos; \
    if (_cnt > (uint32_t)PW_BANK) _cnt = (uint32_t)PW_BANK; \
    bank_start[(B)] = next_pos; \
    bank_cnt[(B)]   = _cnt; \
    uint32_t _base  = (uint32_t)(B) * (uint32_t)PW_BANK; \
    for (uint32_t _k = 0U; _k < _cnt; ++_k) { \
        sc_pw_item_t *_it = &plan[next_pos + _k]; \
        uint32_t _s = _base + _k; \
        uint64_t _tag = ++eng->io_tag_seq; \
        slot_tag[_s]  = _tag; \
        slot_done[_s] = false; \
        if (eng_submit_expert_io(eng, _it->il, _it->eid, _it->loc, _it->data_off, _s, _tag, eng->in_cache_q2k[_it->cl][_it->eid] != 0U) != SC_IO_OK) { \
            io_err = true; break; \
        } \
    } \
    if (!io_err && _cnt > 0U && sc_io_flush(eng->io) != SC_IO_OK) io_err = true; \
    next_pos += _cnt; \
} while (0)

    int cur_b = 0;
    PW_SUBMIT_BANK(0);
    while (!io_err && bank_cnt[cur_b] > 0U) {
        int nxt_b = 1 - cur_b;
        if (next_pos < n_plan) {
            PW_SUBMIT_BANK(nxt_b);
        } else {
            bank_cnt[nxt_b] = 0U;
        }

        uint32_t base = (uint32_t)cur_b * (uint32_t)PW_BANK;
        uint32_t cnt  = bank_cnt[cur_b];
        while (!io_err) {
            uint32_t need = 0U;
            for (uint32_t k = 0U; k < cnt; ++k) if (!slot_done[base + k]) need++;
            if (need == 0U) break;
            uint64_t tags[32];
            int got = sc_io_poll_completions(eng->io, tags, 32U, need);
            if (got <= 0) { io_err = true; break; }
            for (int g = 0; g < got; ++g) {
                for (uint32_t s = 0U; s < 2U * (uint32_t)PW_BANK; ++s) {
                    if (slot_tag[s] == tags[g]) { slot_done[s] = true; break; }
                }
            }
        }
        if (io_err) break;

        /* Dispatch T1A GPU copies + blk.40 Pool C GPU Q8_0->Q4_K requants in ONE command buffer */
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        bool did_h2g = false;
        bool has_t2_q4k = false;
        for (uint32_t k = 0U; k < cnt; ++k) {
            const sc_pw_item_t *it = &plan[bank_start[cur_b] + k];
            uint32_t s = base + k;
            if (it->dst.pool == SC_POOL_C && eng->mtp_pool_c_q4k) {
                if (cmd == VK_NULL_HANDLE) cmd = comp_begin(eng);
                if (!did_h2g) { cmd_barrier_host_to_gpu(cmd); did_h2g = true; }
                VkDeviceAddress src_base = staging_slot_bda(eng, s);
                VkDeviceAddress dst_base = (it->dst.tier == SC_TIER_1B && it->dst.gpu_bda != 0ULL)
                                         ? it->dst.gpu_bda
                                         : staging_slot_bda(eng, 24U + k);
                if (it->dst.tier == SC_TIER_2) has_t2_q4k = true;
                pc_requant_q4k_t rq = { 0 };
                uint32_t max_blk = 0U;
                uint64_t dst_cur = dst_base;
                for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                    uint32_t nb = (uint32_t)(it->loc[pr].logical_len / 272U);
                    rq.src_bda[pr] = src_base + it->data_off[pr];
                    rq.dst_bda[pr] = dst_cur;
                    rq.n_blk[pr]   = nb;
                    if (nb > max_blk) max_blk = nb;
                    dst_cur     += (uint64_t)nb * 144ULL;
                    total_bytes += (uint64_t)nb * 144ULL;
                }
                sc_vk_cmd_dispatch(cmd, &eng->p_requant_q4k, &rq, max_blk, SC_EXP_N_PROJS, 1U);
            } else if (it->dst.tier == SC_TIER_1A) {
                const sc_vk_slab_t *ds = cache_slab_for(eng, SC_TIER_1A, it->dst.pool, it->dst.slab_id);
                if (ds) {
                    if (cmd == VK_NULL_HANDLE) cmd = comp_begin(eng);
                    bool is_soa_src = eng_expert_is_soa_stripe(eng, it->il, it->eid, eng->in_cache_q2k[it->cl][it->eid] != 0U);
                    bool do_rp = !is_soa_src && is_iq4xs_class_a(eng, it->il, it->eid, eng->in_cache_q2k[it->cl][it->eid] != 0U);
                    if (do_rp) {
                        if (!did_h2g) { cmd_barrier_host_to_gpu(cmd); did_h2g = true; }
                        uint32_t l0 = it->loc[SC_EXP_GATE].logical_len;
                        uint32_t l1 = it->loc[SC_EXP_UP].logical_len;
                        uint32_t l2 = it->loc[SC_EXP_DOWN].logical_len;
                        uint32_t nb0 = l0 / 136U, nb1 = l1 / 136U;
                        uint32_t nbm = (nb0 > nb1) ? nb0 : nb1;
                        VkDeviceAddress sb = staging_slot_bda(eng, s);
                        VkDeviceAddress db = ds->bda + it->dst.slot_offset;
                        pc_iq4xs_repack_t rp = {
                            .src0_bda = sb + it->data_off[SC_EXP_GATE], .dst0_bda = db,
                            .src1_bda = sb + it->data_off[SC_EXP_UP],   .dst1_bda = db + l0,
                            .n_blks0  = nb0, .n_blks1 = nb1
                        };
                        sc_vk_cmd_dispatch(cmd, &eng->p_iq4xs_repack, &rp, (nbm + 7U) / 8U, 2U, 1U);
                        VkBufferCopy rdown = { (uint64_t)s * SC_STAGING_SLOT_BYTES + it->data_off[SC_EXP_DOWN],
                                               it->dst.slot_offset + l0 + l1, l2 };
                        vkCmdCopyBuffer(cmd, eng->staging_slab.buffer, ds->buffer, 1U, &rdown);
                        total_bytes += (uint64_t)l0 + l1 + l2;
                        eng->in_cache_soa[it->cl][it->eid] = 1U;
                        if (eng->gpu_exp_bda_ptr) eng->gpu_exp_bda_ptr[it->cl * SC_N_EXPERTS + it->eid] |= 2ULL;
                    } else {
                        uint64_t st_base = (uint64_t)s * SC_STAGING_SLOT_BYTES;
                        VkBufferCopy regs[SC_EXP_N_PROJS];
                        uint64_t dst_cur = it->dst.slot_offset;
                        for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                            regs[pr].srcOffset = st_base + it->data_off[pr];
                            regs[pr].dstOffset = dst_cur;
                            regs[pr].size      = it->loc[pr].logical_len;
                            dst_cur           += it->loc[pr].logical_len;
                            total_bytes       += it->loc[pr].logical_len;
                        }
                        vkCmdCopyBuffer(cmd, eng->staging_slab.buffer, ds->buffer, SC_EXP_N_PROJS, regs);
                        if (is_soa_src) {
                            eng->in_cache_soa[it->cl][it->eid] = 1U;
                            if (eng->gpu_exp_bda_ptr) eng->gpu_exp_bda_ptr[it->cl * SC_N_EXPERTS + it->eid] |= 2ULL;
                        }
                    }
                }
            }
        }
        if (cmd != VK_NULL_HANDLE) {
            if (did_h2g) cmd_barrier_compute_to_all(cmd);
            sc_vk_cmd_barrier_transfer_to_compute(cmd);
            bank_gpu_val[cur_b] = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        }
        if (has_t2_q4k) {
            comp_wait(eng, bank_gpu_val[cur_b]);
            bank_gpu_val[cur_b] = 0ULL;
        }

        for (uint32_t k = 0U; k < cnt; ++k) {
            const sc_pw_item_t *it = &plan[bank_start[cur_b] + k];
            uint32_t s = base + k;
            if (it->dst.pool == SC_POOL_C && eng->mtp_pool_c_q4k) {
                if (it->dst.tier == SC_TIER_2 && it->dst.host_ptr != NULL) {
                    memcpy(it->dst.host_ptr, staging_slot_ptr(eng, 24U + k), 3U * 589824U);
                }
            } else if (it->dst.tier != SC_TIER_1A && it->dst.host_ptr != NULL) {
                uint8_t       *dst_p = (uint8_t *)it->dst.host_ptr;
                const uint8_t *src_p = staging_slot_ptr(eng, s);
                bool is_soa_src = eng_expert_is_soa_stripe(eng, it->il, it->eid, eng->in_cache_q2k[it->cl][it->eid] != 0U);
                bool do_rp = !is_soa_src && is_iq4xs_class_a(eng, it->il, it->eid, eng->in_cache_q2k[it->cl][it->eid] != 0U);
                for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                    if (do_rp && pr < 2U) {
                        iq4xs_repack_soa_cpu(dst_p, src_p + it->data_off[pr], it->loc[pr].logical_len);
                    } else {
                        memcpy(dst_p, src_p + it->data_off[pr], it->loc[pr].logical_len);
                    }
                    dst_p       += it->loc[pr].logical_len;
                    total_bytes += it->loc[pr].logical_len;
                }
                if (do_rp || is_soa_src) {
                    eng->in_cache_soa[it->cl][it->eid] = 1U;
                    if (it->dst.tier == SC_TIER_1B && eng->gpu_exp_bda_ptr) {
                        eng->gpu_exp_bda_ptr[it->cl * SC_N_EXPERTS + it->eid] |= 2ULL;
                    }
                }
            }
        }
        cur_b = nxt_b;
    }
#undef PW_SUBMIT_BANK

    for (int b = 0; b < 2; ++b) {
        if (bank_gpu_val[b] != 0ULL) comp_wait(eng, bank_gpu_val[b]);
    }
    double ms = now_ms(eng) - t0;
    double gb = (double)total_bytes / 1e9;
    fprintf(stderr, "[scoria] pre-warmed %u/%u hot experts (%.1f MiB) in %.2f s (%.2f GB/s sequential IoRing)\n",
            n_plan, sz.total_slots, (double)total_bytes / (1024.0 * 1024.0),
            ms / 1000.0, (ms > 0.0) ? (gb / (ms / 1000.0)) : 0.0);
    free(plan);
}

static bool load_scpack_stripes(
    sc_engine_t *eng,
    const char  *even_path,
    const char  *odd_path,
    uint32_t     want_version,
    bool         is_shadow,
    uint64_t     out_off[2][SC_N_LAYERS][SC_N_EXPERTS],
    char        *err_buf,
    size_t       err_cap
) {
    const char *stripe_paths[2] = { even_path, odd_path };
    sc_scpack_hdr_t *shdr = (sc_scpack_hdr_t *)malloc(sizeof(sc_scpack_hdr_t));
    if (!shdr) { set_err(err_buf, err_cap, "OOM reading scpack header"); return false; }
    uint32_t detected_ver = want_version;
    for (uint32_t p = 0U; p < 2U; ++p) {
        FILE *sf = fopen(stripe_paths[p], "rb");
        if (!sf || fread(shdr, sizeof(*shdr), 1U, sf) != 1U) {
            if (sf) fclose(sf);
            free(shdr);
            set_err(err_buf, err_cap, "failed to read .scpack header");
            return false;
        }
        bool ver_ok = (shdr->magic == SC_SCPACK_MAGIC && shdr->stripe_parity == p &&
                       shdr->n_layers >= eng->n_trunk && shdr->n_experts == eng->hp.n_experts);
        if (ver_ok) {
            if (!is_shadow) {
                if (want_version == SC_SCPACK_VERSION &&
                    (shdr->version == SC_SCPACK_VERSION || shdr->version == SC_SCPACK_VERSION_SOA ||
                     shdr->version == SC_SCPACK_VERSION_EXL3)) {
                    if (shdr->version == SC_SCPACK_VERSION_SOA &&
                        shdr->reserved[0] != 0ULL && shdr->reserved[0] != (uint64_t)SC_TYPE_IQ4_XS) {
                        ver_ok = false;
                    } else if (shdr->version == SC_SCPACK_VERSION_EXL3 &&
                               shdr->reserved[1] != SC_SCPACK_EXL3_META_OFF) {
                        ver_ok = false;
                    } else if (p == 0U) {
                        detected_ver = shdr->version;
                        if (shdr->version == SC_SCPACK_VERSION_SOA)  eng->stripe_is_soa = true;
                        if (shdr->version == SC_SCPACK_VERSION_EXL3) eng->has_exl3      = true;
                    } else {
                        ver_ok = (detected_ver == shdr->version);
                    }
                } else {
                    ver_ok = (shdr->version == want_version);
                }
            } else if (shdr->version == SC_SCPACK_VERSION_Q2K &&
                       shdr->reserved[0] == (uint64_t)SC_TYPE_Q2_K) {
                if (p == 0U) detected_ver = SC_SCPACK_VERSION_Q2K;
                else ver_ok = (detected_ver == SC_SCPACK_VERSION_Q2K);
            } else if (shdr->version == SC_SCPACK_VERSION_KBVQ &&
                       shdr->reserved[0] == (uint64_t)SC_TYPE_KBVQ &&
                       shdr->reserved[1] == SC_SCPACK_KBVQ_CB_OFF) {
                if (p == 0U) {
                    detected_ver  = SC_SCPACK_VERSION_KBVQ;
                    eng->has_kbvq = true;
                } else {
                    ver_ok = (detected_ver == SC_SCPACK_VERSION_KBVQ);
                }
            } else if (shdr->version == SC_SCPACK_VERSION_Q3S &&
                       shdr->reserved[0] == (uint64_t)SC_TYPE_Q3_S) {
                if (p == 0U) {
                    detected_ver = SC_SCPACK_VERSION_Q3S;
                    eng->has_q3s = true;
                } else {
                    ver_ok = (detected_ver == SC_SCPACK_VERSION_Q3S);
                }
            } else {
                ver_ok = false;
            }
        }
        if (ver_ok && !is_shadow && detected_ver == SC_SCPACK_VERSION_EXL3) {
            uint8_t b2_tmp[SC_N_LAYERS][SC_N_EXPERTS];
            if (_fseeki64(sf, (int64_t)SC_SCPACK_EXL3_META_OFF, SEEK_SET) != 0 ||
                fread(b2_tmp, 1U, sizeof(b2_tmp), sf) != sizeof(b2_tmp)) {
                ver_ok = false;
            } else if (p == 0U) {
                memcpy(eng->exl3_bits2, b2_tmp, sizeof(b2_tmp));
            } else if (memcmp(eng->exl3_bits2, b2_tmp, sizeof(b2_tmp)) != 0) {
                ver_ok = false;
            }
        }
        if (ver_ok && is_shadow && detected_ver == SC_SCPACK_VERSION_KBVQ) {
            uint32_t cb_tmp[SC_KBVQ_CB_ENTRIES];
            if (_fseeki64(sf, (int64_t)SC_SCPACK_KBVQ_CB_OFF, SEEK_SET) != 0 ||
                fread(cb_tmp, sizeof(uint32_t), SC_KBVQ_CB_ENTRIES, sf) != SC_KBVQ_CB_ENTRIES) {
                ver_ok = false;
            } else if (p == 0U) {
                memcpy(eng->kbvq_cb, cb_tmp, sizeof(cb_tmp));
            } else if (memcmp(eng->kbvq_cb, cb_tmp, sizeof(cb_tmp)) != 0) {
                ver_ok = false;
            }
        }
        fclose(sf);
        if (!ver_ok) {
            free(shdr);
            set_err(err_buf, err_cap, "invalid or mismatched .scpack header");
            return false;
        }
        for (uint32_t il = 0U; il < eng->hp.n_layers && il < SC_N_LAYERS; ++il) {
            uint32_t l_nexp = layer_n_experts(eng, il);
            for (uint32_t eid = 0U; eid < l_nexp && eid < SC_N_EXPERTS; ++eid) {
                if (il >= shdr->n_layers) { out_off[p][il][eid] = UINT64_MAX; continue; }
                uint64_t off = shdr->offset_table[il][eid];
                out_off[p][il][eid] = off;
                if (off != UINT64_MAX) {
                    if (!is_shadow && detected_ver == SC_SCPACK_VERSION_EXL3) {
                        uint8_t b = eng->exl3_bits2[il][eid];
                        uint32_t b2_gu = (uint32_t)(b >> 4);
                        uint32_t b2_dn = (uint32_t)(b & 0x0FU);
                        if (exl3_b2_idx(b2_gu) < 0 || exl3_b2_idx(b2_dn) < 0) {
                            free(shdr);
                            set_err(err_buf, err_cap, "EXL3 invalid bits2 L%u E%u (gu=%u dn=%u)", il, eid, b2_gu, b2_dn);
                            return false;
                        }
                        uint32_t sz_gu = b2_gu * 65536U;
                        uint32_t sz_dn = b2_dn * 65536U;
                        uint32_t tot   = SC_EXL3_EXP_HDR_BYTES + 2U * sz_gu + sz_dn;
                        uint8_t pool_id = (il == 40U) ? (uint8_t)SC_POOL_C
                                        : ((tot <= SC_EXP_EXL3_S_BYTES) ? (uint8_t)SC_POOL_A
                                        : ((tot <= SC_EXP_EXL3_M_BYTES) ? (uint8_t)SC_POOL_B
                                        : (uint8_t)SC_POOL_D));
                        uint32_t cap = (pool_id == SC_POOL_C) ? SC_EXP_EXL3_MTP_BYTES
                                     : ((pool_id == SC_POOL_A) ? SC_EXP_EXL3_S_BYTES
                                     : ((pool_id == SC_POOL_B) ? SC_EXP_EXL3_M_BYTES : SC_EXP_EXL3_L_BYTES));
                        if ((off & (SC_SECTOR_SIZE - 1ULL)) != 0ULL || shdr->total_len[il][eid] != tot || tot > cap) {
                            free(shdr);
                            set_err(err_buf, err_cap, "EXL3 .scpack entry mismatch L%u E%u (len=%u want=%u cap=%u)",
                                    il, eid, shdr->total_len[il][eid], tot, cap);
                            return false;
                        }
                        uint32_t cl = cache_layer_id(eng, il);
                        eng->exl3_pool_map[cl][eid] = pool_id;
                        eng->gguf->expert_loc[il][eid][SC_EXP_GATE] = (sc_slice_loc_t){
                            .shard_id = (uint8_t)(2U + p), .file_off = off, .aligned_off = off,
                            .logical_len = SC_EXL3_EXP_HDR_BYTES + sz_gu, .aligned_len = tot,
                            .head_pad = 0U, .ggml_type = SC_TYPE_EXL3
                        };
                        eng->gguf->expert_loc[il][eid][SC_EXP_UP] = (sc_slice_loc_t){
                            .shard_id = (uint8_t)(2U + p), .file_off = off + SC_EXL3_EXP_HDR_BYTES + sz_gu,
                            .aligned_off = off, .logical_len = sz_gu, .aligned_len = tot,
                            .head_pad = 0U, .ggml_type = SC_TYPE_EXL3
                        };
                        eng->gguf->expert_loc[il][eid][SC_EXP_DOWN] = (sc_slice_loc_t){
                            .shard_id = (uint8_t)(2U + p), .file_off = off + SC_EXL3_EXP_HDR_BYTES + 2ULL * sz_gu,
                            .aligned_off = off, .logical_len = sz_dn, .aligned_len = tot,
                            .head_pad = 0U, .ggml_type = SC_TYPE_EXL3
                        };
                    } else {
                        uint32_t want = 0U;
                        for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                            const sc_slice_loc_t *loc = &eng->gguf->expert_loc[il][eid][pr];
                            want += is_shadow ? shadow_proj_len(eng, loc) : loc->logical_len;
                        }
                        if ((off & (SC_SECTOR_SIZE - 1ULL)) != 0ULL || shdr->total_len[il][eid] != want) {
                            free(shdr);
                            set_err(err_buf, err_cap, ".scpack entry length/alignment mismatch vs GGUF");
                            return false;
                        }
                    }
                }
            }
        }
    }
    free(shdr);
    return true;
}

static void init_gpu_sched_and_phase_a_cbs(sc_engine_t *eng) {
    if (!eng || eng->has_exl3 || eng->has_writer_overlay || !eng->moe_sched_cfg_ptr || !eng->gpu_exp_bda_ptr || !eng->p_moe_sched.pipeline) return;
    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D   = hp->hidden_size;
    const uint32_t F   = hp->moe_ff_dim;
    const uint32_t Fsh = hp->shared_ff_dim;
    const uint32_t hc  = hp->hc_count;
    const uint64_t inter_slot_stride = (uint64_t)SC_MAX_BATCH_GPU * (F > 512U ? F : 512U) * 4ULL;
    const uint64_t inter_q8_stride   = (uint64_t)SC_MAX_BATCH_GPU * ((F > 512U ? F : 512U) / 32ULL) * 36ULL;
    const VkDeviceAddress shexp_inter_bda    = eng->bda_moe_inter    + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_slot_stride;
    const VkDeviceAddress shexp_inter_q8_bda = eng->bda_moe_inter_q8 + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_q8_stride;

    for (uint32_t il = 0U; il < hp->n_layers && il < SC_N_LAYERS; ++il) {
        if (eng->cfg.no_mtp_load && il >= eng->n_trunk) continue;
        const sc_gpu_layer_t *L = &eng->layers[il];
        const uint32_t cl = cache_layer_id(eng, il);
        const bool is_mtp_q4k = (eng->mtp_pool_c_q4k && il == hp->n_layers - 1U);
        const uint32_t exp_class = is_mtp_q4k ? 3U : exp_class_for_types(
            eng->gguf->expert_loc[il][0][SC_EXP_GATE].ggml_type,
            eng->gguf->expert_loc[il][0][SC_EXP_DOWN].ggml_type);
        const uint32_t shadow_ec = shadow_exp_class(eng);
        const sc_vk_pipeline_t *p0  = &eng->p_moe_swiglu[exp_class][0][0];
        const sc_vk_pipeline_t *p1  = &eng->p_moe_swiglu[exp_class][1][0];
        const sc_vk_pipeline_t *pq0 = &eng->p_moe_swiglu[shadow_ec][0][0];
        const sc_vk_pipeline_t *pq1 = &eng->p_moe_swiglu[shadow_ec][1][0];
        uint32_t sg0   = p0->subgroup_size  ? p0->subgroup_size  : 32U;
        uint32_t sg1   = p1->subgroup_size  ? p1->subgroup_size  : 32U;
        uint32_t qsg0  = pq0->subgroup_size ? pq0->subgroup_size : 32U;
        uint32_t qsg1  = pq1->subgroup_size ? pq1->subgroup_size : 32U;
        uint32_t rpw0  = 64U / sg0;
        uint32_t rpw1  = moe_s1_rpw(exp_class, F, sg1);
        uint32_t qrpw0 = 64U / qsg0;
        uint32_t qrpw1 = moe_s1_rpw(shadow_ec, F, qsg1);

        const sc_slice_loc_t *gloc = &eng->gguf->expert_loc[il][0][SC_EXP_GATE];
        const sc_slice_loc_t *uloc = &eng->gguf->expert_loc[il][0][SC_EXP_UP];
        const int sh_ec = shexp_fused_ec(L);

        sc_moe_sched_cfg_t *c = &eng->moe_sched_cfg_ptr[il];
        memset(c, 0, sizeof(*c));
        c->router_ids_bda     = eng->rb_router_ids_bda;
        c->router_w_bda       = eng->rb_router_w_bda;
        c->shexp_gate_bda     = eng->rb_shexp_gate_bda;
        c->bda_table_bda      = eng->bar_gpu_exp_bda + (uint64_t)cl * SC_N_EXPERTS * sizeof(uint64_t);
        c->ace_proxy_bda      = (eng->bar_ace_proxy_bda && il < eng->n_trunk)
                              ? (eng->bar_ace_proxy_bda + (uint64_t)il * SC_N_EXPERTS * sizeof(float)) : 0ULL;
        c->desc_norm_bda      = eng->bda_moe_ind_desc_norm;
        c->desc_q2k_bda       = eng->bda_moe_ind_desc_q2k;
        c->desc_shexp_bda     = eng->bda_moe_ind_desc_shexp;
        c->ind_cmd_bda        = eng->bda_moe_ind_cmd;
        c->x_q8_bda           = eng->bda_cur_q8;
        c->moe_inter_bda      = eng->bda_moe_inter;
        c->moe_inter_q8_bda   = eng->bda_moe_inter_q8;
        c->moe_exp_bda        = eng->bda_moe_exp;
        c->shexp_down_bda     = (L->ffn_gate_shexp.bda != 0ULL && sh_ec >= 0) ? L->ffn_down_shexp.bda : 0ULL;
        c->shexp_inter_q8_bda = shexp_inter_q8_bda;
        c->shexp_out_bda      = eng->bda_moe_shexp;
        c->hidden             = D;
        c->ff_dim             = F;
        c->n_experts          = layer_n_experts(eng, il);
        c->top_k              = hp->n_experts_used;
        c->gate_len           = is_mtp_q4k ? 589824U : gloc->logical_len;
        c->up_len             = is_mtp_q4k ? 589824U : uloc->logical_len;
        c->q2k_gate_len       = is_mtp_q4k ? 0U : shadow_proj_len(eng, gloc);
        c->q2k_up_len         = is_mtp_q4k ? 0U : shadow_proj_len(eng, uloc);
        c->gx0_norm           = (F + rpw0 - 1U) / rpw0;
        c->gx1_norm           = (D + rpw1 - 1U) / rpw1;
        c->gx0_q2k            = (F + qrpw0 - 1U) / qrpw0;
        c->gx1_q2k            = (D + qrpw1 - 1U) / qrpw1;
        c->gx_q8              = ((F >> 5U) + 3U) / 4U;
        const bool is_mtp_layer = (il >= eng->n_trunk && il == hp->n_layers - 1U);
        c->ace_min_k          = (il < eng->n_trunk) ? eng->cfg.ace_min_k
                              : (is_mtp_layer ? (eng->cfg.mtp_min_k ? eng->cfg.mtp_min_k : 1U) : 1U);
        c->ace_thresh         = (il < eng->n_trunk) ? eng->cfg.ace_thresh
                              : (is_mtp_layer ? eng->cfg.mtp_ace_thresh : 0.0f);
    }

    /* Pre-record immutable secondary command buffers for Phase A + Wave A Indirect (M = 1..4) */
    VkCommandPoolCreateInfo pci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = 0U,
        .queueFamilyIndex = eng->vk.queue_family
    };
    if (vkCreateCommandPool(eng->vk.device, &pci, NULL, &eng->phase_a_pool) != VK_SUCCESS) {
        eng->phase_a_pool = VK_NULL_HANDLE;
        return;
    }

    const uint32_t n_lay = (hp->n_layers < SC_N_LAYERS) ? hp->n_layers : SC_N_LAYERS;
    bool all_ok = true;
    for (uint32_t il = 0U; il < n_lay && all_ok; ++il) {
        if (eng->cfg.no_mtp_load && il >= eng->n_trunk) continue;
        const sc_gpu_layer_t *L = &eng->layers[il];
        const bool is_recr      = (hp->recurrent_layers[il] != 0U);
        const bool is_mtp_q4k   = (eng->mtp_pool_c_q4k && il == hp->n_layers - 1U);
        const uint32_t exp_class = is_mtp_q4k ? 3U : exp_class_for_types(
            eng->gguf->expert_loc[il][0][SC_EXP_GATE].ggml_type,
            eng->gguf->expert_loc[il][0][SC_EXP_DOWN].ggml_type);
        const int  sh_ec    = shexp_fused_ec(L);
        const bool do_shexp = (L->ffn_gate_shexp.bda != 0ULL);

        for (uint32_t M = 1U; M <= SC_MAX_BATCH_GPU && all_ok; ++M) {
            const uint32_t ms = m_spec_idx(M);
            VkCommandBuffer cbs[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
            VkCommandBufferAllocateInfo ai = {
                .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool        = eng->phase_a_pool,
                .level              = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                .commandBufferCount = 3U
            };
            if (vkAllocateCommandBuffers(eng->vk.device, &ai, cbs) != VK_SUCCESS) {
                all_ok = false;
                break;
            }

            /* 1. cb_pre_attn: HC Attn Mix + (DeltaNet qkv_gate/ba OR QSA q/k/v) */
            VkCommandBuffer c0 = cbs[0];
            if (!sc_vk_cmd_begin_secondary_reuse(c0)) { all_ok = false; break; }
            cmd_hc_mix(eng, c0, eng->bda_res_hc, L->hc_attn_norm, &L->hc_attn_down_inj, NULL, &L->hc_attn_up,
                       eng->bda_cur, eng->bda_cur_q8, eng->bda_inject, M);
            sc_vk_cmd_barrier_compute(c0);
            cmd_ts_mark(eng, c0, 4U);
            if (is_recr) {
                cmd_matvec(eng, c0, &L->attn_qkv_gate,  eng->bda_cur, eng->bda_cur_q8, eng->bda_b0, M, 0U, 1.0f);
                cmd_matvec(eng, c0, &L->ssm_beta_alpha, eng->bda_cur, eng->bda_cur_q8, eng->bda_b2, M, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(c0);
            } else {
                cmd_qsa_qkv_proj(eng, c0, il, L, eng->bda_cur, eng->bda_cur_q8,
                                 eng->bda_b0, eng->rb_k_cur_bda, eng->rb_v_cur_bda, M);
            }
            if (vkEndCommandBuffer(c0) != VK_SUCCESS) { all_ok = false; break; }

            /* 2. cb_post_attn: ssm_out/attn_output + HC Combine/FFN + Router matvec + p_router (no fence) */
            VkCommandBuffer c1 = cbs[1];
            if (!sc_vk_cmd_begin_secondary_reuse(c1)) { all_ok = false; break; }
            if (is_recr) {
                const bool ssm_q8 = mat_needs_q8_1(L->ssm_out.type);
                cmd_matvec(eng, c1, &L->ssm_out, eng->bda_b4, ssm_q8 ? eng->bda_tmp_q8 : 0ULL, eng->bda_out, M, 0U, 1.0f);
            } else {
                cmd_matvec(eng, c1, &L->attn_output, eng->bda_b2, 0ULL, eng->bda_out, M, 0U, 1.0f);
                cmd_attn_lora_o(eng, c1, il, eng->bda_b2, eng->bda_out, M);
            }
            sc_vk_cmd_barrier_compute(c1);
            cmd_ts_mark(eng, c1, 5U);
            cmd_hc_mix_ex(eng, c1, eng->bda_res_hc, eng->bda_out, eng->bda_inject, L->hc_ffn_norm,
                          &L->hc_ffn_down_inj, NULL, &L->hc_ffn_up, eng->bda_cur, eng->bda_cur_q8, eng->bda_inject, M);
            sc_vk_cmd_barrier_compute(c1);
            cmd_ts_mark(eng, c1, 6U);
            cmd_matvec(eng, c1, &L->ffn_gate_inp, eng->bda_cur, eng->bda_cur_q8, eng->bda_b0, M, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(c1);
            pc_router_t prt = {
                .x_bda            = eng->bda_cur,
                .w_router_bda     = eng->bda_b0,
                .w_shexp_gate_bda = L->ffn_gate_inp_shexp,
                .out_ids_bda      = eng->rb_router_ids_bda,
                .out_weights_bda  = eng->rb_router_w_bda,
                .out_shexp_bda    = eng->rb_shexp_gate_bda,
                .K                = D,
                .n_experts        = layer_n_experts(eng, il),
                .top_k            = hp->n_experts_used,
                .M                = M,
                .weight_scale     = 1.0f,
                .pad              = 1U,
                .fence_bda        = 0ULL,
                .fence_cnt_bda    = 0ULL,
                .fence_seq        = 0ULL
            };
            sc_vk_cmd_dispatch(c1, &eng->p_router, &prt, M, 1U, 1U);
            cmd_ts_mark(eng, c1, 7U);
            cmd_barrier_compute_to_all(c1);
            if (vkEndCommandBuffer(c1) != VK_SUCCESS) { all_ok = false; break; }

            /* 3. cb_wave_a_ind: shexp + vkCmdDispatchIndirect for all GPU-cached T1A/T1B hits */
            VkCommandBuffer c2 = cbs[2];
            if (!sc_vk_cmd_begin_secondary_reuse(c2)) { all_ok = false; break; }
            const uint32_t shadow_ec = shadow_exp_class(eng);
            const sc_vk_pipeline_t *p0  = &eng->p_moe_swiglu[exp_class][0][ms];
            const sc_vk_pipeline_t *p1  = &eng->p_moe_swiglu[exp_class][1][ms];
            const sc_vk_pipeline_t *pq0 = &eng->p_moe_swiglu[shadow_ec][0][ms];
            const sc_vk_pipeline_t *pq1 = &eng->p_moe_swiglu[shadow_ec][1][ms];

            /* Pass 1: shexp Stage 0 + indirect Stage 0 (normal + Q2_K) */
            if (do_shexp) {
                if (sh_ec >= 0) {
                    const sc_vk_pipeline_t *ps0 = &eng->p_moe_swiglu[sh_ec][0][ms];
                    uint32_t srpw0 = 64U / (ps0->subgroup_size ? ps0->subgroup_size : 32U);
                    pc_moe_swiglu_t pc = {
                        .gate_bda = L->ffn_gate_shexp.bda, .up_bda = L->ffn_up_shexp.bda, .down_bda = L->ffn_down_shexp.bda,
                        .x_q8_bda = eng->bda_cur_q8, .out_bda = shexp_inter_bda,
                        .hidden = D, .ff_dim = Fsh, .M = M, .accum = 0U,
                        .rw = { 1.0f, 1.0f, 1.0f, 1.0f }
                    };
                    sc_vk_cmd_dispatch(c2, ps0, &pc, (Fsh + srpw0 - 1U) / srpw0, 1U, 1U);
                } else {
                    cmd_matvec(eng, c2, &L->ffn_gate_shexp, eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_g, M, 0U, 1.0f);
                    cmd_matvec(eng, c2, &L->ffn_up_shexp,   eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_u, M, 0U, 1.0f);
                }
            }
            pc_moe_swiglu_t pc_norm = {
                .gate_bda = eng->bda_moe_ind_desc_norm, .up_bda = 0ULL, .down_bda = 0ULL,
                .x_q8_bda = 0ULL, .out_bda = 0ULL,
                .hidden = D, .ff_dim = F, .M = M, .accum = 2U,
                .rw = { 0.0f, 0.0f, 0.0f, 0.0f }
            };
            pc_moe_swiglu_t pc_q2k = pc_norm;
            pc_q2k.gate_bda = eng->bda_moe_ind_desc_q2k;
            pc_q2k.up_bda   = eng->has_kbvq ? eng->kbvq_cb_bda : 0ULL;
            sc_vk_cmd_dispatch_indirect(c2, p0,  &pc_norm, eng->scratch_slab.buffer, eng->off_moe_ind_cmd + 0ULL);
            sc_vk_cmd_dispatch_indirect(c2, pq0, &pc_q2k,  eng->scratch_slab.buffer, eng->off_moe_ind_cmd + 12ULL);
            sc_vk_cmd_barrier_compute(c2);

            /* Pass 2: shexp quant + indirect Quant Q8_1 (normal + Q2_K) */
            if (do_shexp) {
                if (sh_ec >= 0) {
                    cmd_quant_q8_1(eng, c2, shexp_inter_bda, shexp_inter_q8_bda, Fsh, M);
                } else {
                    pc_moe_reduce_t pm1 = {
                        .exp_bda = eng->bda_shexp_g, .shexp_bda = eng->bda_shexp_u,
                        .map_bda = eng->rb_shexp_gate_bda, .res_hc_bda = shexp_inter_q8_bda,
                        .inj_bda = 0ULL, .D = Fsh, .hc = hc, .M = M, .top_k = 0U, .mode = 1U
                    };
                    sc_vk_cmd_dispatch(c2, &eng->p_moe_reduce, &pm1, ((Fsh >> 5U) + 3U) / 4U, M, 1U);
                }
            }
            pc_moe_reduce_t pm2_norm = {
                .exp_bda = eng->bda_moe_ind_desc_norm, .shexp_bda = 0ULL, .map_bda = 0ULL,
                .res_hc_bda = 0ULL, .inj_bda = 0ULL,
                .D = F, .hc = hc, .M = M, .top_k = 0U, .mode = 2U
            };
            pc_moe_reduce_t pm2_q2k = pm2_norm;
            pm2_q2k.exp_bda = eng->bda_moe_ind_desc_q2k;
            sc_vk_cmd_dispatch_indirect(c2, &eng->p_moe_reduce, &pm2_norm, eng->scratch_slab.buffer, eng->off_moe_ind_cmd + 24ULL);
            sc_vk_cmd_dispatch_indirect(c2, &eng->p_moe_reduce, &pm2_q2k,  eng->scratch_slab.buffer, eng->off_moe_ind_cmd + 36ULL);
            sc_vk_cmd_barrier_compute(c2);

            /* Pass 3: shexp Stage 1 + indirect Stage 1 (normal + Q2_K) */
            if (do_shexp) {
                if (sh_ec >= 0) {
                    const sc_vk_pipeline_t *ps1 = &eng->p_moe_swiglu[sh_ec][1][ms];
                    uint32_t ssg1  = ps1->subgroup_size ? ps1->subgroup_size : 32U;
                    uint32_t srpw1 = moe_s1_rpw((uint32_t)sh_ec, Fsh, ssg1);
                    pc_moe_swiglu_t pc_sh1 = {
                        .gate_bda = eng->bda_moe_ind_desc_shexp, .up_bda = 0ULL, .down_bda = 0ULL,
                        .x_q8_bda = 0ULL, .out_bda = 0ULL,
                        .hidden = D, .ff_dim = Fsh, .M = M, .accum = 2U,
                        .rw = { 0.0f, 0.0f, 0.0f, 0.0f }
                    };
                    sc_vk_cmd_dispatch(c2, ps1, &pc_sh1, (D + srpw1 - 1U) / srpw1, 1U, 1U);
                } else {
                    cmd_matvec(eng, c2, &L->ffn_down_shexp, 0ULL, shexp_inter_q8_bda, eng->bda_moe_shexp, M, 0U, 1.0f);
                }
            }
            sc_vk_cmd_dispatch_indirect(c2, p1,  &pc_norm, eng->scratch_slab.buffer, eng->off_moe_ind_cmd + 48ULL);
            sc_vk_cmd_dispatch_indirect(c2, pq1, &pc_q2k,  eng->scratch_slab.buffer, eng->off_moe_ind_cmd + 60ULL);
            if (vkEndCommandBuffer(c2) != VK_SUCCESS) { all_ok = false; break; }

            eng->cb_pre_attn[il][M - 1U]   = c0;
            eng->cb_post_attn[il][M - 1U]  = c1;
            eng->cb_wave_a_ind[il][M - 1U] = c2;
        }
    }
    if (all_ok) {
        eng->has_phase_a_cbs = true;
    } else {
        vkDestroyCommandPool(eng->vk.device, eng->phase_a_pool, NULL);
        eng->phase_a_pool = VK_NULL_HANDLE;
    }
}

int sc_engine_create(
    sc_engine_t              **out_eng,
    const sc_engine_config_t  *cfg,
    char                      *err_buf,
    size_t                     err_cap
) {
    if (!out_eng || !cfg || !cfg->shard1_path || !cfg->shard2_path) {
        set_err(err_buf, err_cap, "invalid arguments to sc_engine_create");
        return -1;
    }
    *out_eng = NULL;

    sc_engine_t *eng = (sc_engine_t *)calloc(1, sizeof(sc_engine_t));
    if (!eng) { set_err(err_buf, err_cap, "OOM sc_engine_t"); return -2; }
    eng->cfg = *cfg;

    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    eng->qpc_to_ms = 1000.0 / (double)freq.QuadPart;

    {
        MEMORYSTATUSEX mst;
        mst.dwLength = sizeof(mst);
        if (GlobalMemoryStatusEx(&mst)) {
            eng->init_avail_phys_mb = (double)mst.ullAvailPhys / 1e6;
            eng->total_phys_mb      = (double)mst.ullTotalPhys / 1e6;
        }
    }

    /* 1. Parse GGUF headers (ZERO mmap) */
    if (sc_gguf_load(&eng->gguf, cfg->shard1_path, cfg->shard2_path, false, err_buf, err_cap) != 0) {
        sc_engine_destroy(eng);
        return -3;
    }
    eng->hp      = eng->gguf->hp;
    eng->n_trunk = eng->hp.n_layers - eng->hp.nextn_predict_layers;
    eng->max_ctx = cfg->max_ctx ? cfg->max_ctx : (cfg->kv_f16 ? 8192U : 16384U);
    if (cfg->reap_calib_path && cfg->reap_calib_path[0] != '\0') {
        eng->reap = (sc_reap_state_t *)calloc(1U, sizeof(sc_reap_state_t));
        if (!eng->reap) { set_err(err_buf, err_cap, "OOM sc_reap_state_t"); sc_engine_destroy(eng); return -2; }
        sc_reap_calib_init(&eng->reap->file, eng->hp.n_layers, eng->hp.n_experts,
                           eng->n_trunk, eng->hp.n_experts_used);
        fprintf(stderr, "[scoria] REAP streaming calibration ON -> %s\n", cfg->reap_calib_path);
    }
    if (cfg->ace_thresh > 0.0f) {
        eng->ace_proxies = (float *)malloc((size_t)eng->n_trunk * SC_N_EXPERTS * sizeof(float));
        if (!eng->ace_proxies) { set_err(err_buf, err_cap, "OOM ace_proxies"); sc_engine_destroy(eng); return -2; }
        if (sc_reap_load_proxies(cfg->ace_proxy_path, eng->n_trunk, eng->hp.n_experts,
                                 SC_N_EXPERTS, eng->ace_proxies) != 0 && cfg->ace_proxy_path) {
            fprintf(stderr, "[scoria] WARN: ACE proxy '%s' invalid; using 1.0f fallback\n", cfg->ace_proxy_path);
        }
        fprintf(stderr, "[scoria] ACE token-adaptive expert skip ON (thresh=%.3f, min_k=%u, proxy=%s)\n",
                cfg->ace_thresh, cfg->ace_min_k ? cfg->ace_min_k : 1U,
                cfg->ace_proxy_path ? cfg->ace_proxy_path : "none(1.0)");
    }
    if (cfg->mtp_ace_thresh > 0.0f) {
        fprintf(stderr, "[scoria] MTP-ACE draft skip ON (thresh=%.3f, min_k=%u, lossless blk.40)\n",
                cfg->mtp_ace_thresh, cfg->mtp_min_k ? cfg->mtp_min_k : 1U);
    }

    const sc_tensor_info_t *te = sc_gguf_find_tensor(eng->gguf, "token_embd.weight");
    if (!te) {
        set_err(err_buf, err_cap, "missing token_embd.weight");
        sc_engine_destroy(eng);
        return -4;
    }
    eng->tok_embd_off       = te->file_off;
    eng->tok_embd_type      = te->ggml_type;
    eng->tok_embd_row_bytes = (uint32_t)sc_quant_row_bytes(te->ggml_type, eng->hp.hidden_size);

    /* 2. Init Vulkan 1.4 RDNA 2 context */
    sc_vk_config_t vcfg = {
        .enable_validation    = cfg->enable_validation,
        .prefer_integrated    = true,
        .global_ceiling_bytes = SC_VK_GLOBAL_CEILING_BYTES,
        .heap_budget_pct      = 95U
    };
    if (!sc_vk_init(&eng->vk, &vcfg)) {
        set_err(err_buf, err_cap, "sc_vk_init failed");
        sc_engine_destroy(eng);
        return -5;
    }

    char spv_dir[512];
    if (!resolve_spv_dir(cfg->spv_dir, spv_dir, sizeof(spv_dir))) {
        set_err(err_buf, err_cap, "cannot locate compiled SPIR-V shaders (spv/matvec_q8_0.spv)");
        sc_engine_destroy(eng);
        return -6;
    }
    if (!load_all_pipelines(eng, spv_dir, err_buf, err_cap)) {
        sc_engine_destroy(eng);
        return -7;
    }
    snprintf(eng->spv_dir, sizeof(eng->spv_dir), "%s", spv_dir);

    /* 3. Persistent command buffers, timeline semaphores, and timestamp pool */
    if (!sc_vk_timeline_create(&eng->vk, 0, &eng->comp_sem) ||
        !sc_vk_timeline_create(&eng->vk, 0, &eng->xfer_sem)) {
        set_err(err_buf, err_cap, "timeline semaphore create failed");
        sc_engine_destroy(eng);
        return -8;
    }
    for (uint32_t i = 0; i < SC_COMP_CMDS; ++i) {
        if (!sc_vk_cmd_alloc_one(&eng->vk, false, &eng->comp_cmd[i])) { sc_engine_destroy(eng); return -9; }
    }
    for (uint32_t i = 0; i < SC_XFER_CMDS; ++i) {
        if (!sc_vk_cmd_alloc_one(&eng->vk, true, &eng->xfer_cmd[i])) { sc_engine_destroy(eng); return -9; }
    }
    if (cfg->enable_profile) {
        sc_vk_ts_pool_create(&eng->vk, SC_TS_CAP, &eng->ts_pool);
    }

    /* 4. Allocate 128 MiB staging ring (2 MB large pages if privileged, else 4 KB) + host import */
    const uint64_t ring_bytes = (uint64_t)SC_STAGING_SLOTS * SC_STAGING_SLOT_BYTES;
    bool st_large = false;
    void *ring_ptr = sc_alloc_large_or_4k((size_t)ring_bytes, &st_large);
    if (!ring_ptr) {
        set_err(err_buf, err_cap, "VirtualAlloc 128 MiB staging ring failed");
        sc_engine_destroy(eng);
        return -10;
    }
    if (eng->vk.has_ext_memory_host &&
        sc_vk_slab_import_host(&eng->vk, ring_ptr, ring_bytes, 0, true, &eng->staging_slab)) {
        eng->staging_zero_copy = true;
    } else {
        sc_io_free_4k(ring_ptr);
        ring_ptr = NULL;
        if (st_large && eng->vk.has_ext_memory_host) {
            ring_ptr = sc_io_alloc_4k((size_t)ring_bytes);
            if (ring_ptr && sc_vk_slab_import_host(&eng->vk, ring_ptr, ring_bytes, 0, true, &eng->staging_slab)) {
                eng->staging_zero_copy = true;
                st_large = false;
            } else if (ring_ptr) {
                sc_io_free_4k(ring_ptr);
                ring_ptr = NULL;
            }
        }
        if (!eng->staging_zero_copy) {
            if (!sc_vk_slab_alloc(&eng->vk, ring_bytes, SC_VK_MEM_HOST_CACHED, 0, &eng->staging_slab)) {
                set_err(err_buf, err_cap, "staging_slab fallback alloc failed");
                sc_engine_destroy(eng);
                return -11;
            }
        }
    }
    if (st_large) {
        fprintf(stderr, "[scoria] 2 MB large pages active for 128 MiB staging ring\n");
    }

    /* 5. Open Win11 IoRing direct I/O (+ optional LL9 / P4-5b dual-NVMe .scpack stripes) and register staging slots */
    sc_io_opts_t iopts = { .sq_entries = 256U, .cq_entries = 512U, .force_fallback = cfg->force_io_fallback };
    const char *all_paths[SC_MAX_SHARDS];
    uint32_t    n_io_shards = 0U;
    all_paths[n_io_shards++] = cfg->shard1_path;
    all_paths[n_io_shards++] = cfg->shard2_path;
    if ((cfg->expert_stripe_even_path != NULL) != (cfg->expert_stripe_odd_path != NULL)) {
        set_err(err_buf, err_cap, "both even and odd --expert-stripe paths are required");
        sc_engine_destroy(eng);
        return -12;
    }
    if (cfg->expert_stripe_even_path && cfg->expert_stripe_odd_path) {
        if (!load_scpack_stripes(eng, cfg->expert_stripe_even_path, cfg->expert_stripe_odd_path,
                                 SC_SCPACK_VERSION, false, eng->stripe_off, err_buf, err_cap)) {
            sc_engine_destroy(eng);
            return -12;
        }
        eng->stripe_shard_base   = n_io_shards;
        all_paths[n_io_shards++] = cfg->expert_stripe_even_path;
        all_paths[n_io_shards++] = cfg->expert_stripe_odd_path;
        eng->has_expert_stripe   = true;
    }
    if (eng->hp.is_exl3 && !eng->has_exl3) {
        set_err(err_buf, err_cap, "EXL3 backbone requires --expert-stripe <even.scpack> <odd.scpack>");
        sc_engine_destroy(eng);
        return -12;
    }
    if ((cfg->hobbit_even_path != NULL) != (cfg->hobbit_odd_path != NULL)) {
        set_err(err_buf, err_cap, "both even and odd --hobbit-q2k / --kbvq paths are required");
        sc_engine_destroy(eng);
        return -12;
    }
    if (cfg->hobbit_even_path && cfg->hobbit_odd_path) {
        if (!load_scpack_stripes(eng, cfg->hobbit_even_path, cfg->hobbit_odd_path,
                                 SC_SCPACK_VERSION_Q2K, true, eng->hobbit_off, err_buf, err_cap)) {
            sc_engine_destroy(eng);
            return -12;
        }
        eng->hobbit_shard_base   = n_io_shards;
        all_paths[n_io_shards++] = cfg->hobbit_even_path;
        all_paths[n_io_shards++] = cfg->hobbit_odd_path;
        eng->has_hobbit          = true;
    }
    if (sc_io_open_shards(&eng->io, all_paths, n_io_shards, &iopts, err_buf, err_cap) != SC_IO_OK) {
        sc_engine_destroy(eng);
        return -12;
    }
    if (eng->has_expert_stripe) {
        fprintf(stderr, "[scoria] dual-NVMe expert striping ON (1-SQE contiguous even/odd%s)\n",
                eng->has_exl3 ? ", EXL3-KFC v6" : (eng->stripe_is_soa ? ", 16B-SoA v5" : ""));
    }
    if (eng->has_hobbit) {
        const char *mode_s = eng->has_q3s ? "Q3_S" : (eng->has_kbvq ? "KBVQ-MoE" : "HOBBIT Q2_K");
        const char *bpw_s  = eng->has_q3s ? "3.50-bpw 3b" : (eng->has_kbvq ? "2.50-bpw 9b VQ" : "2-bit Q2_K");
        fprintf(stderr, "[scoria] %s miss offload ON (full_thresh=%.2f, %s shadow stripes%s)\n",
                mode_s, eng->cfg.hobbit_full_thresh, bpw_s,
                (eng->cfg.pool_b_q3s && eng->has_q3s) ? ", pool_b=Q3_S" : "");
        if (eng->cfg.prefill_shadow_max_cnt > 0U) {
            fprintf(stderr, "[scoria] prefill shadow P>16 ON (max_cnt=%u, thresh=%.2f)\n",
                    eng->cfg.prefill_shadow_max_cnt, eng->cfg.prefill_shadow_thresh);
        }
    }
    void    *reg_addrs[SC_STAGING_SLOTS];
    uint32_t reg_lens[SC_STAGING_SLOTS];
    for (uint32_t s = 0; s < SC_STAGING_SLOTS; ++s) {
        reg_addrs[s] = staging_slot_ptr(eng, s);
        reg_lens[s]  = (uint32_t)SC_STAGING_SLOT_BYTES;
    }
    if (sc_io_register_buffers(eng->io, reg_addrs, reg_lens, SC_STAGING_SLOTS) != SC_IO_OK) {
        set_err(err_buf, err_cap, "sc_io_register_buffers failed");
        sc_engine_destroy(eng);
        return -13;
    }

    /* 6. Load resident backbone weights into heap[0] */
    if (load_resident_weights(eng, err_buf, err_cap) != 0) {
        sc_engine_destroy(eng);
        return -14;
    }

    /* 7. Allocate KV/state/scratch/BAR/readback + dynamic S3-FIFO expert cache slabs */
    if (alloc_runtime_and_cache(eng, err_buf, err_cap) != 0) {
        sc_engine_destroy(eng);
        return -15;
    }
    init_gpu_sched_and_phase_a_cbs(eng);

    eng->markov = (sc_markov_entry_t *)calloc((size_t)SC_N_LAYERS * SC_N_EXPERTS, sizeof(sc_markov_entry_t));
    eng->markov_active = cfg->prefetch_markov || cfg->lookahead_router;
    promo_pool_init(&eng->promo_pool);
    ple_bg_init(&eng->ple_bg, eng, cfg->shard1_path, cfg->shard2_path, cfg->force_io_fallback);

    sc_engine_reset_state(eng);
    if (cfg->warm_cache_path && cfg->warm_cache_path[0] != '\0') {
        prewarm_hot_experts(eng, cfg->warm_cache_path);
    }
    record_mem_peaks(eng);
    *out_eng = eng;
    return 0;
}

void sc_engine_destroy(sc_engine_t *eng) {
    if (!eng) return;
    promo_pool_destroy(&eng->promo_pool);
    ple_bg_destroy(&eng->ple_bg, &eng->vk);
    if (eng->vk.device) {
        vkDeviceWaitIdle(eng->vk.device);
    }
    if (eng->io) {
        markov_drain_unused(eng);
        sc_io_close(eng->io);
        eng->io = NULL;
    }

    for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) {
        for (uint32_t s = 0; s < eng->t1a_n_slabs[p]; ++s) sc_vk_slab_free(&eng->vk, &eng->t1a_slabs[p][s]);
        for (uint32_t s = 0; s < eng->t1b_n_slabs[p]; ++s) sc_vk_slab_free(&eng->vk, &eng->t1b_slabs[p][s]);
    }
    sc_cache_destroy(eng->cache);

    sc_vk_slab_free(&eng->vk, &eng->staging_slab);
    sc_vk_slab_free(&eng->vk, &eng->rb_slab);
    sc_vk_slab_free(&eng->vk, &eng->bar_slab);
    sc_vk_slab_free(&eng->vk, &eng->scratch_slab);
    sc_vk_slab_free(&eng->vk, &eng->ckpt_slab);
    sc_vk_slab_free(&eng->vk, &eng->dn_replay_slab);
    sc_vk_slab_free(&eng->vk, &eng->conv_alt_slab);
    sc_vk_slab_free(&eng->vk, &eng->state_slab);
    if (eng->df2_pf_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->df2_pf_slab);
    if (eng->df2_vtrim_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->df2_vtrim_slab);
    if (eng->lm_lora_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->lm_lora_slab);
    eng->lm_lora_loaded = false;
    if (eng->attn_lora_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->attn_lora_slab);
    eng->attn_lora_loaded = false;
    if (eng->q4la_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->q4la_slab);
    eng->q4la_loaded = false;
    if (eng->exl3_act_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->exl3_act_slab);
    if (eng->exl3_desc_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->exl3_desc_slab);
    if (eng->writer_ovl_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &eng->writer_ovl_slab);
    free(eng->writer_ovl_host);
    eng->writer_ovl_host    = NULL;
    eng->has_writer_overlay = false;
    free(eng->df2_vtrim_ids);
    eng->df2_vtrim_ids = NULL;
    eng->df2_vtrim_n   = 0U;
    if (eng->df2_loaded) {
        sc_df2_vk_destroy(&eng->df2);
        eng->df2_loaded = false;
    }
    if (eng->ds2_loaded) {
        sc_ds2_vk_free(&eng->ds2);
        eng->ds2_loaded = false;
    }
    free(eng->ds2_h_prev_host);
    free(eng->ds2_bnd34_host);
    free(eng->ds2_bnd38_host);
    free(eng->df2_taps_host);
    free(eng->df2_blk_emb_host);
    free(eng->df2_draft_hid_host);
    free(eng->df2_mask_emb);
    for (uint32_t s = 0; s < eng->n_kv_slabs; ++s)  sc_vk_slab_free(&eng->vk, &eng->kv_slabs[s]);
    for (uint32_t c = 0; c < SC_KV_MAX_CHUNKS; ++c) {
        if (eng->kv_extra_slabs[c].buffer != VK_NULL_HANDLE) {
            sc_vk_slab_free(&eng->vk, &eng->kv_extra_slabs[c]);
        }
    }
    for (uint32_t s = 0; s < eng->n_res_slabs; ++s) sc_vk_slab_free(&eng->vk, &eng->res_slabs[s]);

    sc_vk_ts_pool_destroy(&eng->vk, eng->ts_pool);
    if (eng->phase_a_pool && eng->vk.device) {
        vkDestroyCommandPool(eng->vk.device, eng->phase_a_pool, NULL);
        eng->phase_a_pool = VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < SC_COMP_CMDS; ++i) {
        if (eng->comp_cmd[i]) sc_vk_cmd_free_one(&eng->vk, false, eng->comp_cmd[i]);
    }
    for (uint32_t i = 0; i < SC_XFER_CMDS; ++i) {
        if (eng->xfer_cmd[i]) sc_vk_cmd_free_one(&eng->vk, true, eng->xfer_cmd[i]);
    }
    sc_vk_timeline_destroy(&eng->vk, eng->comp_sem);
    sc_vk_timeline_destroy(&eng->vk, eng->xfer_sem);

    sc_vk_pipeline_destroy(&eng->vk, &eng->p_quant_q8_1);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_f32);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_f16);
    for (uint32_t ms = 0; ms < 3U; ++ms) {
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q8_0[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q4_k[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q4_k_soa[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q5_k[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q8_0_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q4_k_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q4_k_soa_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q5_k_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k_soa[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k_soa_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q5k[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q5k_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k_soa[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k_soa_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q5k[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q5k_w64[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k_soa_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k_w64_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q4k_soa_w64_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q5k_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_argmax_q5k_w64_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k_soa_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k_w64_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q4k_soa_w64_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q5k_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_topk_q5k_w64_lora[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_hc_up_mix[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_hc_up_mix_q4k[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q4_k_multi3[ms]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_q4_k_multi3_w64[ms]);
    }
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_f16_dual);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_lm_lora_add);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_lora_add_f16);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_iq4xs_repack);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_hc_up_mix_pf);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_mv_iq4_xs);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_soa);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q8_0);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_soa_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q8_0_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_m64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_soa_m64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q8_0_m64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_m64_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_soa_m64_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q8_0_m64_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_lds);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_soa_lds);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_lds_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q4_k_soa_lds_w64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_q8_0_lds_w64);
    for (uint32_t op = 0U; op < 4U; ++op) sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_dp4a[op]);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_f32_m64);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_gemm_f32_m8);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_rmsnorm_rope);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_hc);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_hc_combine_norm);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_ple);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_deltanet);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_deltanet_ckpt);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_deltanet_ckpt_m8);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_deltanet_prefill);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_dn_burst_rp);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_qsa_idx);
    for (uint32_t i = 0; i < 2U; ++i) {
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_qsa_attn[i]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_qsa_attn_split[i]);
    }
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_qsa_combine);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_router);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_q4la);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_sched);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_reduce);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_kv_store);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_argmax);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_topk_reduce);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_requant_q4k);
    sc_vk_pipeline_destroy(&eng->vk, &eng->p_writer_overlay);
    for (uint32_t i = 0; i < 2U; ++i) {
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_exl3_xf[i]);
        sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_pf_exl3_q[i]);
    }
    for (uint32_t bi = 0; bi < 6U; ++bi) {
        for (uint32_t ms = 0; ms < 3U; ++ms) {
            sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_exl3_g[bi][ms]);
            sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_exl3_d[bi][ms]);
        }
        for (uint32_t stg = 0; stg < 2U; ++stg) {
            sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_pf_exl3_g[bi][stg]);
            sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_pf_exl3_g64[bi][stg]);
        }
    }
    for (uint32_t c = 0; c < 7U; ++c)
        for (uint32_t s = 0; s < 2U; ++s) {
            sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_gemm_pf[c][s]);
            for (uint32_t ms = 0; ms < 3U; ++ms)
                sc_vk_pipeline_destroy(&eng->vk, &eng->p_moe_swiglu[c][s][ms]);
        }

    sc_vk_destroy(&eng->vk);
    sc_gguf_free(eng->gguf);
    free(eng->mtp_enorm_host);
    free(eng->mtp_hnorm_host);
    free(eng->mtp_rq_tmp);
    free(eng->markov);
    free(eng->reap);
    free(eng->ace_proxies);
    free(eng->kv_tokens);
    free(eng);
}

/* ---- Core Layer Execution (DeltaNet / QSA + PLE + MoE IoRing/S3-FIFO Overlap) ---- */

typedef struct {
    uint32_t        eid;
    float           rw[SC_MAX_BATCH_GPU];
    uint32_t        n_toks;
    uint32_t        only_m;
    bool            is_hit_gpu;   /* Tier-1A or Tier-1B */
    bool            is_hit_t2;    /* Tier-2 memcpy'd to staging */
    bool            is_miss_io;   /* IoRing in-flight */
    bool            io_done;
    bool            split_io;     /* gate+up (io_tag) & down (io_tag_d) split async reads */
    bool            io_gu_done;
    bool            io_d_done;
    bool            stg0_done;
    bool            stg1_done;
    bool            is_q2k;       /* P4-5b HOBBIT 2-bit Q2_K */
    bool            from_soa;     /* P9-5: staging payload is already IQ4_XS 16B-SoA */
    uint32_t        st_slot;
    uint64_t        io_tag;
    uint64_t        io_tag_d;
    sc_cache_slot_t cslot;
    sc_slice_loc_t  loc[SC_EXP_N_PROJS];
    uint32_t        data_off[SC_EXP_N_PROJS];
} sc_active_exp_t;

/* GPU inline Q8_0 -> Q4_K requant for freshly IoRing-loaded blk.40 MTP draft experts */
static bool cmd_requant_mtp_batch_gpu(
    sc_engine_t     *eng,
    VkCommandBuffer  cmd,
    sc_active_exp_t *act,
    const uint32_t  *u_list,
    uint32_t         n_list,
    bool            *st_used
) {
    bool did_any = false;
    for (uint32_t i = 0U; i < n_list; ++i) {
        sc_active_exp_t *a = &act[u_list[i]];
        if (!a->is_miss_io) continue;
        uint32_t dst_slot = alloc_staging_slot(eng, st_used);
        if (dst_slot == UINT32_MAX) return false;
        st_used[dst_slot] = true;
        VkDeviceAddress src_base = staging_slot_bda(eng, a->st_slot);
        VkDeviceAddress dst_base = staging_slot_bda(eng, dst_slot);
        pc_requant_q4k_t rq = { 0 };
        uint32_t max_blk = 0U;
        uint32_t dst_off = 0U;
        for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) {
            uint32_t nb = (uint32_t)(a->loc[p].logical_len / 272U);
            uint32_t qb = nb * 144U;
            rq.src_bda[p]         = src_base + a->data_off[p];
            rq.dst_bda[p]         = dst_base + dst_off;
            rq.n_blk[p]           = nb;
            if (nb > max_blk) max_blk = nb;
            a->data_off[p]        = dst_off;
            a->loc[p].logical_len = qb;
            dst_off              += qb;
        }
        sc_vk_cmd_dispatch(cmd, &eng->p_requant_q4k, &rq, max_blk, SC_EXP_N_PROJS, 1U);
        a->st_slot = dst_slot;
        did_any = true;
    }
    if (did_any) cmd_barrier_compute_to_all(cmd);
    return true;
}

/* ---- Batched Zero-Inter-Expert-Barrier MoE Dispatch + Fused GPU Promotion Helper ---- */

/* stage_mask: 0 = full (Stage 0 + quant + Stage 1), 1 = Stage 0 + quant, 2 = Stage 1 only */
static void cmd_dispatch_expert_batch_exl3(
    sc_engine_t           *eng,
    VkCommandBuffer        cmd,
    uint32_t               cl,
    const sc_active_exp_t *act,
    const uint32_t        *u_list,
    uint32_t               n_list,
    uint32_t               M,
    bool                   include_shexp,
    bool                   skip_shexp_stage0,
    const sc_gpu_layer_t  *L,
    const float            shexp_g[SC_MAX_BATCH_GPU],
    uint32_t               stage_mask
) {
    const bool do_s0 = (stage_mask != 2U);
    const bool do_s1 = (stage_mask != 1U);
    const uint32_t H = eng->hp.hidden_size;
    const uint32_t F = eng->hp.moe_ff_dim;
    const uint32_t Fsh = eng->hp.shared_ff_dim;
    const uint64_t out_tok_stride    = (uint64_t)H * 4ULL;
    const uint64_t inter_slot_stride = (uint64_t)SC_MAX_BATCH_GPU * (F > 512U ? F : 512U) * 4ULL;
    const uint64_t inter_q8_stride   = (uint64_t)SC_MAX_BATCH_GPU * ((F > 512U ? F : 512U) / 32ULL) * 36ULL;
    const uint64_t exp_slot_stride   = (uint64_t)M * out_tok_stride;
    const VkDeviceAddress shexp_inter_bda    = eng->bda_moe_inter    + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_slot_stride;
    const VkDeviceAddress shexp_inter_q8_bda = eng->bda_moe_inter_q8 + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_q8_stride;
    const bool do_shexp = include_shexp && (L->ffn_gate_shexp.bda != 0ULL);
    const int  sh_ec    = shexp_fused_ec(L);
    const uint32_t sh_ms = m_spec_idx(M);
    if (!do_shexp && n_list == 0U) return;

    const uint64_t work_stride = ((uint64_t)(2U * H + 3U * F) * SC_MAX_BATCH_GPU * 4ULL + 255ULL) & ~255ULL;
    uint32_t gu_cnt[6] = { 0 }, gu_off[6] = { 0 }, gu_max_m[6] = { 0 };
    uint32_t dn_cnt[6] = { 0 }, dn_off[6] = { 0 }, dn_max_m[6] = { 0 };
    uint32_t max_m_all = 1U;
    sc_exl3_moe_desc_t *d_gu = NULL, *d_dn = NULL;
    VkDeviceAddress d_gu_bda = 0ULL, d_dn_bda = 0ULL;

    if (n_list > 0U) {
        for (uint32_t i = 0U; i < n_list; ++i) {
            const sc_active_exp_t *a = &act[u_list[i]];
            uint8_t b = eng->exl3_bits2[cl][a->eid];
            int ig = exl3_b2_idx((uint32_t)(b >> 4));
            int id = exl3_b2_idx((uint32_t)(b & 0x0FU));
            uint32_t em = (a->n_toks == 1U) ? 1U : M;
            if (em > max_m_all) max_m_all = em;
            if (ig >= 0) { gu_cnt[ig]++; if (em > gu_max_m[ig]) gu_max_m[ig] = em; }
            if (id >= 0) { dn_cnt[id]++; if (em > dn_max_m[id]) dn_max_m[id] = em; }
        }
        uint32_t gacc = 0U, dacc = 0U;
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            gu_off[bi] = gacc; gacc += gu_cnt[bi];
            dn_off[bi] = dacc; dacc += dn_cnt[bi];
        }
        d_gu = (sc_exl3_moe_desc_t *)exl3_alloc_desc(eng, (uint64_t)n_list * sizeof(sc_exl3_moe_desc_t), &d_gu_bda);
        d_dn = (sc_exl3_moe_desc_t *)exl3_alloc_desc(eng, (uint64_t)n_list * sizeof(sc_exl3_moe_desc_t), &d_dn_bda);
        if (!d_gu || !d_dn) return;
        uint32_t gu_cur[6], dn_cur[6];
        memcpy(gu_cur, gu_off, sizeof(gu_cur));
        memcpy(dn_cur, dn_off, sizeof(dn_cur));
        for (uint32_t i = 0U; i < n_list; ++i) {
            uint32_t u = u_list[i];
            const sc_active_exp_t *a = &act[u];
            uint8_t b = eng->exl3_bits2[cl][a->eid];
            uint32_t b2_gu = (uint32_t)(b >> 4);
            uint32_t b2_dn = (uint32_t)(b & 0x0FU);
            int ig = exl3_b2_idx(b2_gu);
            int id = exl3_b2_idx(b2_dn);
            if (ig < 0 || id < 0) continue;
            VkDeviceAddress exp_b = a->is_hit_gpu ? a->cslot.gpu_bda
                                  : (a->is_hit_t2 ? staging_slot_bda(eng, a->st_slot)
                                                  : (staging_slot_bda(eng, a->st_slot) + a->data_off[SC_EXP_GATE]));
            VkDeviceAddress wb = eng->bda_exl3_work + (uint64_t)u * work_stride;
            VkDeviceAddress xh_g = wb;
            VkDeviceAddress xh_u = xh_g + (uint64_t)SC_MAX_BATCH_GPU * H * 4ULL;
            VkDeviceAddress xh_d = xh_u + (uint64_t)SC_MAX_BATCH_GPU * H * 4ULL;
            VkDeviceAddress gate = xh_d + (uint64_t)SC_MAX_BATCH_GPU * F * 4ULL;
            VkDeviceAddress up   = gate + (uint64_t)SC_MAX_BATCH_GPU * F * 4ULL;
            VkDeviceAddress eb   = eng->bda_moe_exp + (uint64_t)u * exp_slot_stride;
            sc_exl3_moe_desc_t ed;
            memset(&ed, 0, sizeof(ed));
            ed.exp_bda  = exp_b;
            ed.x_bda    = (a->n_toks == 1U) ? (eng->bda_cur + (uint64_t)a->only_m * H * 4ULL) : eng->bda_cur;
            ed.xh_g_bda = xh_g;
            ed.xh_u_bda = xh_u;
            ed.xh_d_bda = xh_d;
            ed.gate_bda = gate;
            ed.up_bda   = up;
            ed.out_bda  = (a->n_toks == 1U) ? (eb + (uint64_t)a->only_m * out_tok_stride) : eb;
            ed.M        = (a->n_toks == 1U) ? 1U : M;
            ed.b2_gu    = b2_gu;
            ed.b2_dn    = b2_dn;
            ed.pad0     = 0U;
            if (a->n_toks == 1U) {
                ed.rw[0] = a->rw[a->only_m];
            } else {
                for (uint32_t m = 0U; m < M; ++m) ed.rw[m] = a->rw[m];
            }
            d_gu[gu_cur[ig]++] = ed;
            d_dn[dn_cur[id]++] = ed;
        }
    }

    if (do_s0) {
        if (do_shexp && !skip_shexp_stage0) {
            if (sh_ec >= 0) {
                const sc_vk_pipeline_t *ps0 = &eng->p_moe_swiglu[sh_ec][0][sh_ms];
                uint32_t srpw0 = 64U / (ps0->subgroup_size ? ps0->subgroup_size : 32U);
                pc_moe_swiglu_t pc = {
                    .gate_bda = L->ffn_gate_shexp.bda, .up_bda = L->ffn_up_shexp.bda, .down_bda = L->ffn_down_shexp.bda,
                    .x_q8_bda = eng->bda_cur_q8, .out_bda = shexp_inter_bda,
                    .hidden = H, .ff_dim = Fsh, .M = M, .accum = 0U,
                    .rw = { shexp_g[0], shexp_g[1], shexp_g[2], shexp_g[3] }
                };
                sc_vk_cmd_dispatch(cmd, ps0, &pc, (Fsh + srpw0 - 1U) / srpw0, 1U, 1U);
            } else {
                cmd_matvec(eng, cmd, &L->ffn_gate_shexp, eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_g, M, 0U, 1.0f);
                cmd_matvec(eng, cmd, &L->ffn_up_shexp,   eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_u, M, 0U, 1.0f);
            }
        }
        if (n_list > 0U) {
            pc_moe_exl3_t pxf = { .desc_bda = d_gu_bda, .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_xf[0], &pxf, max_m_all, n_list, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            for (uint32_t bi = 0U; bi < 6U; ++bi) {
                if (gu_cnt[bi] == 0U) continue;
                uint32_t ms = m_spec_idx(gu_max_m[bi]);
                pc_moe_exl3_t pg = {
                    .desc_bda = d_gu_bda + (uint64_t)gu_off[bi] * sizeof(sc_exl3_moe_desc_t),
                    .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_g[bi][ms], &pg, F / 128U, gu_cnt[bi], 2U);
            }
        }
        sc_vk_cmd_barrier_compute(cmd);

        if (do_shexp) {
            if (sh_ec >= 0) {
                cmd_quant_q8_1(eng, cmd, shexp_inter_bda, shexp_inter_q8_bda, Fsh, M);
            } else {
                pc_moe_reduce_t pm1 = {
                    .exp_bda = eng->bda_shexp_g, .shexp_bda = eng->bda_shexp_u,
                    .map_bda = eng->rb_shexp_gate_bda, .res_hc_bda = shexp_inter_q8_bda,
                    .inj_bda = 0ULL, .D = Fsh, .hc = eng->hp.hc_count, .M = M, .top_k = 0U, .mode = 1U
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm1, ((Fsh >> 5U) + 3U) / 4U, M, 1U);
            }
        }
        if (n_list > 0U) {
            pc_moe_exl3_t pxf1 = { .desc_bda = d_dn_bda, .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_xf[1], &pxf1, max_m_all, n_list, 1U);
        }
        if (do_s1) sc_vk_cmd_barrier_compute(cmd);
    }

    if (do_s1) {
        if (do_shexp) {
            if (sh_ec >= 0) {
                const sc_vk_pipeline_t *ps1 = &eng->p_moe_swiglu[sh_ec][1][sh_ms];
                uint32_t ssg1  = ps1->subgroup_size ? ps1->subgroup_size : 32U;
                uint32_t srpw1 = moe_s1_rpw((uint32_t)sh_ec, Fsh, ssg1);
                pc_moe_swiglu_t pc = {
                    .gate_bda = L->ffn_gate_shexp.bda, .up_bda = L->ffn_up_shexp.bda, .down_bda = L->ffn_down_shexp.bda,
                    .x_q8_bda = shexp_inter_q8_bda, .out_bda = eng->bda_moe_shexp,
                    .hidden = H, .ff_dim = Fsh, .M = M, .accum = 0U,
                    .rw = { shexp_g[0], shexp_g[1], shexp_g[2], shexp_g[3] }
                };
                sc_vk_cmd_dispatch(cmd, ps1, &pc, (H + srpw1 - 1U) / srpw1, 1U, 1U);
            } else {
                cmd_matvec(eng, cmd, &L->ffn_down_shexp, 0ULL, shexp_inter_q8_bda, eng->bda_moe_shexp, M, 0U, 1.0f);
            }
        }
        if (n_list > 0U) {
            for (uint32_t bi = 0U; bi < 6U; ++bi) {
                if (dn_cnt[bi] == 0U) continue;
                uint32_t ms = m_spec_idx(dn_max_m[bi]);
                pc_moe_exl3_t pd = {
                    .desc_bda = d_dn_bda + (uint64_t)dn_off[bi] * sizeof(sc_exl3_moe_desc_t),
                    .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_d[bi][ms], &pd, H / 128U, dn_cnt[bi], 1U);
            }
        }
    }
}

static void cmd_dispatch_expert_batch_ex(
    sc_engine_t           *eng,
    VkCommandBuffer        cmd,
    uint32_t               cl,
    uint32_t               exp_class,
    const sc_active_exp_t *act,
    const uint32_t        *u_list,
    uint32_t               n_list,
    uint32_t               M,
    bool                   include_shexp,
    bool                   skip_shexp_stage0,
    const sc_gpu_layer_t  *L,
    bool                   shexp_is_q8,
    const float            shexp_g[SC_MAX_BATCH_GPU],
    uint32_t               desc_base,
    uint32_t               stage_mask
) {
    if (eng->has_exl3) {
        cmd_dispatch_expert_batch_exl3(eng, cmd, cl, act, u_list, n_list, M,
                                       include_shexp, skip_shexp_stage0, L, shexp_g, stage_mask);
        return;
    }
    const bool do_s0 = (stage_mask != 2U);
    const bool do_s1 = (stage_mask != 1U);
    const uint32_t H = eng->hp.hidden_size;
    const uint32_t F = eng->hp.moe_ff_dim;
    const uint32_t Fsh = eng->hp.shared_ff_dim;
    const uint64_t x_q8_tok_stride   = (uint64_t)(H >> 5U) * 36ULL;
    const uint64_t out_tok_stride    = (uint64_t)H * 4ULL;
    const uint64_t inter_slot_stride = (uint64_t)SC_MAX_BATCH_GPU * (F > 512U ? F : 512U) * 4ULL;
    const uint64_t inter_q8_stride   = (uint64_t)SC_MAX_BATCH_GPU * ((F > 512U ? F : 512U) / 32ULL) * 36ULL;
    const uint64_t exp_slot_stride   = (uint64_t)M * out_tok_stride;

    const uint32_t ms = m_spec_idx(M);
    const sc_vk_pipeline_t *p0 = &eng->p_moe_swiglu[exp_class][0][ms];
    const sc_vk_pipeline_t *p1 = &eng->p_moe_swiglu[exp_class][1][ms];
    uint32_t sg0  = p0->subgroup_size ? p0->subgroup_size : 32U;
    uint32_t sg1  = p1->subgroup_size ? p1->subgroup_size : 32U;
    uint32_t rpw0 = 64U / sg0;
    uint32_t rpw1 = moe_s1_rpw(exp_class, F, sg1);
    uint32_t gx0  = (F + rpw0 - 1U) / rpw0;
    uint32_t gx1  = (H + rpw1 - 1U) / rpw1;

    /* Populate batched ExpDesc table in a rotating 8-slot ring inside bar_ctrl (zero same-offset reuse!).
     * Order normal experts first [0..n_norm), then HOBBIT Q2_K [n_norm..n_list) so Pass 2 quant runs once. */
    uint32_t norm_list[SC_MAX_ACTIVE_EXPS], n_norm = 0U;
    uint32_t q2k_list[SC_MAX_ACTIVE_EXPS],  n_q2k  = 0U;
    for (uint32_t i = 0U; i < n_list; ++i) {
        uint32_t u = u_list[i];
        if (act[u].is_q2k) q2k_list[n_q2k++]   = u;
        else               norm_list[n_norm++] = u;
    }

    const uint64_t desc_off = 4608ULL + (uint64_t)(eng->comp_cur & 7U) * 4096ULL +
                              (uint64_t)desc_base * sizeof(sc_moe_desc_t);
    sc_moe_desc_t *descs = (sc_moe_desc_t *)(eng->bar_ctrl_ptr + desc_off);
    const VkDeviceAddress desc_bda = eng->bar_ctrl_bda + desc_off;
    for (uint32_t i = 0; i < n_list; ++i) {
        uint32_t u = (i < n_norm) ? norm_list[i] : q2k_list[i - n_norm];
        const sc_active_exp_t *a = &act[u];
        VkDeviceAddress g_b, u_b, d_b;
        if (a->is_hit_gpu) {
            g_b = a->cslot.gpu_bda;
            u_b = g_b + a->loc[SC_EXP_GATE].logical_len;
            d_b = u_b + a->loc[SC_EXP_UP].logical_len;
            if (exp_class == 0U && !a->is_q2k && eng->in_cache_soa[cl][a->eid] != 0U) g_b |= 1ULL;
        } else if (a->is_hit_t2) {
            g_b = staging_slot_bda(eng, a->st_slot);
            u_b = g_b + a->loc[SC_EXP_GATE].logical_len;
            d_b = u_b + a->loc[SC_EXP_UP].logical_len;
            if (exp_class == 0U && !a->is_q2k && eng->in_cache_soa[cl][a->eid] != 0U) g_b |= 1ULL;
        } else {
            VkDeviceAddress sb = staging_slot_bda(eng, a->st_slot);
            g_b = sb + a->data_off[SC_EXP_GATE];
            u_b = sb + a->data_off[SC_EXP_UP];
            d_b = sb + a->data_off[SC_EXP_DOWN];
            if (exp_class == 0U && !a->is_q2k && a->from_soa) g_b |= 1ULL;
        }
        VkDeviceAddress eb = eng->bda_moe_exp + (uint64_t)u * exp_slot_stride;
        sc_moe_desc_t *ed = &descs[i];
        ed->gate_bda     = g_b;
        ed->up_bda       = u_b;
        ed->down_bda     = d_b;
        ed->x_q8_bda     = (a->n_toks == 1U) ? (eng->bda_cur_q8 + (uint64_t)a->only_m * x_q8_tok_stride) : eng->bda_cur_q8;
        ed->inter_bda    = eng->bda_moe_inter    + (uint64_t)u * inter_slot_stride;
        ed->inter_q8_bda = eng->bda_moe_inter_q8 + (uint64_t)u * inter_q8_stride;
        ed->out_bda      = (a->n_toks == 1U) ? (eb + (uint64_t)a->only_m * out_tok_stride) : eb;
        ed->M            = (a->n_toks == 1U) ? 1U : M;
        ed->pad          = 0U;
        ed->rw[0] = ed->rw[1] = ed->rw[2] = ed->rw[3] = 0.0f;
        if (a->n_toks == 1U) {
            ed->rw[0] = a->rw[a->only_m];
        } else {
            for (uint32_t m = 0; m < M; ++m) ed->rw[m] = a->rw[m];
        }
    }

    const VkDeviceAddress shexp_inter_bda    = eng->bda_moe_inter    + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_slot_stride;
    const VkDeviceAddress shexp_inter_q8_bda = eng->bda_moe_inter_q8 + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_q8_stride;
    const bool do_shexp = include_shexp && (L->ffn_gate_shexp.bda != 0);
    const int  sh_ec    = shexp_fused_ec(L);
    (void)shexp_is_q8;

    if (!do_shexp && n_list == 0U) return;

    if (do_s0) {
        /* Pass 1: Shared expert + batched Stage 0 dispatches for normal + Q2_K routed experts */
        if (do_shexp && !skip_shexp_stage0) {
            if (sh_ec >= 0) {
                const sc_vk_pipeline_t *ps0 = &eng->p_moe_swiglu[sh_ec][0][ms];
                uint32_t srpw0 = 64U / (ps0->subgroup_size ? ps0->subgroup_size : 32U);
                pc_moe_swiglu_t pc = {
                    .gate_bda = L->ffn_gate_shexp.bda, .up_bda = L->ffn_up_shexp.bda, .down_bda = L->ffn_down_shexp.bda,
                    .x_q8_bda = eng->bda_cur_q8, .out_bda = shexp_inter_bda,
                    .hidden = H, .ff_dim = Fsh, .M = M, .accum = 0U,
                    .rw = { shexp_g[0], shexp_g[1], shexp_g[2], shexp_g[3] }
                };
                sc_vk_cmd_dispatch(cmd, ps0, &pc, (Fsh + srpw0 - 1U) / srpw0, 1U, 1U);
            } else {
                cmd_matvec(eng, cmd, &L->ffn_gate_shexp, eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_g, M, 0U, 1.0f);
                cmd_matvec(eng, cmd, &L->ffn_up_shexp,   eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_u, M, 0U, 1.0f);
            }
        }
        if (n_norm > 0U) {
            pc_moe_swiglu_t pc0 = {
                .gate_bda = desc_bda, .up_bda = 0ULL, .down_bda = 0ULL,
                .x_q8_bda = 0ULL, .out_bda = 0ULL,
                .hidden = H, .ff_dim = F, .M = M, .accum = 2U,
                .rw = { 0.0f, 0.0f, 0.0f, 0.0f }
            };
            sc_vk_cmd_dispatch(cmd, p0, &pc0, gx0, n_norm, 1U);
        }
        if (n_q2k > 0U) {
            const uint32_t shadow_ec = shadow_exp_class(eng);
            const sc_vk_pipeline_t *pq0 = &eng->p_moe_swiglu[shadow_ec][0][ms];
            uint32_t qsg0  = pq0->subgroup_size ? pq0->subgroup_size : 32U;
            uint32_t qrpw0 = 64U / qsg0;
            pc_moe_swiglu_t pc0 = {
                .gate_bda = desc_bda + (uint64_t)n_norm * sizeof(sc_moe_desc_t),
                .up_bda = eng->has_kbvq ? eng->kbvq_cb_bda : 0ULL, .down_bda = 0ULL,
                .x_q8_bda = 0ULL, .out_bda = 0ULL,
                .hidden = H, .ff_dim = F, .M = M, .accum = 2U,
                .rw = { 0.0f, 0.0f, 0.0f, 0.0f }
            };
            sc_vk_cmd_dispatch(cmd, pq0, &pc0, (F + qrpw0 - 1U) / qrpw0, n_q2k, 1U);
        }
        sc_vk_cmd_barrier_compute(cmd);

        /* Pass 2: Shared expert quant + ONE batched quant_q8_1 dispatch (mode 2) for ALL routed experts! */
        if (do_shexp) {
            if (sh_ec >= 0) {
                cmd_quant_q8_1(eng, cmd, shexp_inter_bda, shexp_inter_q8_bda, Fsh, M);
            } else {
                pc_moe_reduce_t pm1 = {
                    .exp_bda = eng->bda_shexp_g, .shexp_bda = eng->bda_shexp_u,
                    .map_bda = eng->rb_shexp_gate_bda, .res_hc_bda = shexp_inter_q8_bda,
                    .inj_bda = 0ULL, .D = Fsh, .hc = eng->hp.hc_count, .M = M, .top_k = 0U, .mode = 1U
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm1, ((Fsh >> 5U) + 3U) / 4U, M, 1U);
            }
        }
        if (n_list > 0U) {
            pc_moe_reduce_t pm2 = {
                .exp_bda = desc_bda, .shexp_bda = 0ULL, .map_bda = 0ULL, .res_hc_bda = 0ULL, .inj_bda = 0ULL,
                .D = F, .hc = eng->hp.hc_count, .M = M, .top_k = 0U, .mode = 2U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm2, ((F >> 5U) + 3U) / 4U, M, n_list);
        }
        if (do_s1) sc_vk_cmd_barrier_compute(cmd);
    }

    if (do_s1) {
        /* Pass 3: Shared expert down + batched Stage 1 dispatches for normal + Q2_K routed experts */
        if (do_shexp) {
            if (sh_ec >= 0) {
                const sc_vk_pipeline_t *ps1 = &eng->p_moe_swiglu[sh_ec][1][ms];
                uint32_t ssg1  = ps1->subgroup_size ? ps1->subgroup_size : 32U;
                uint32_t srpw1 = moe_s1_rpw((uint32_t)sh_ec, Fsh, ssg1);
                pc_moe_swiglu_t pc = {
                    .gate_bda = L->ffn_gate_shexp.bda, .up_bda = L->ffn_up_shexp.bda, .down_bda = L->ffn_down_shexp.bda,
                    .x_q8_bda = shexp_inter_q8_bda, .out_bda = eng->bda_moe_shexp,
                    .hidden = H, .ff_dim = Fsh, .M = M, .accum = 0U,
                    .rw = { shexp_g[0], shexp_g[1], shexp_g[2], shexp_g[3] }
                };
                sc_vk_cmd_dispatch(cmd, ps1, &pc, (H + srpw1 - 1U) / srpw1, 1U, 1U);
            } else {
                cmd_matvec(eng, cmd, &L->ffn_down_shexp, 0ULL, shexp_inter_q8_bda, eng->bda_moe_shexp, M, 0U, 1.0f);
            }
        }
        if (n_norm > 0U) {
            pc_moe_swiglu_t pc1 = {
                .gate_bda = desc_bda, .up_bda = 0ULL, .down_bda = 0ULL,
                .x_q8_bda = 0ULL, .out_bda = 0ULL,
                .hidden = H, .ff_dim = F, .M = M, .accum = 2U,
                .rw = { 0.0f, 0.0f, 0.0f, 0.0f }
            };
            sc_vk_cmd_dispatch(cmd, p1, &pc1, gx1, n_norm, 1U);
        }
        if (n_q2k > 0U) {
            const uint32_t shadow_ec = shadow_exp_class(eng);
            const sc_vk_pipeline_t *pq1 = &eng->p_moe_swiglu[shadow_ec][1][ms];
            uint32_t qsg1  = pq1->subgroup_size ? pq1->subgroup_size : 32U;
            uint32_t qrpw1 = moe_s1_rpw(shadow_ec, F, qsg1);
            pc_moe_swiglu_t pc1 = {
                .gate_bda = desc_bda + (uint64_t)n_norm * sizeof(sc_moe_desc_t),
                .up_bda = eng->has_kbvq ? eng->kbvq_cb_bda : 0ULL, .down_bda = 0ULL,
                .x_q8_bda = 0ULL, .out_bda = 0ULL,
                .hidden = H, .ff_dim = F, .M = M, .accum = 2U,
                .rw = { 0.0f, 0.0f, 0.0f, 0.0f }
            };
            sc_vk_cmd_dispatch(cmd, pq1, &pc1, (H + qrpw1 - 1U) / qrpw1, n_q2k, 1U);
        }
    }
}

static void cmd_dispatch_expert_batch(
    sc_engine_t           *eng,
    VkCommandBuffer        cmd,
    uint32_t               cl,
    uint32_t               exp_class,
    const sc_active_exp_t *act,
    const uint32_t        *u_list,
    uint32_t               n_list,
    uint32_t               M,
    bool                   include_shexp,
    bool                   skip_shexp_stage0,
    const sc_gpu_layer_t  *L,
    bool                   shexp_is_q8,
    const float            shexp_g[SC_MAX_BATCH_GPU]
) {
    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, u_list, n_list, M,
                                 include_shexp, skip_shexp_stage0, L, shexp_is_q8, shexp_g, 0U, 0U);
}

static void match_layer_io_tag(sc_engine_t *eng, sc_active_exp_t *act, uint32_t n_act,
                               uint64_t tag, uint32_t *remain_io) {
    for (uint32_t u = 0U; u < n_act; ++u) {
        sc_active_exp_t *a = &act[u];
        if (!a->is_miss_io || a->io_done) continue;
        if (!a->split_io) {
            if (a->io_tag == tag) {
                a->io_done = true;
                (*remain_io)--;
                return;
            }
        } else {
            if (!a->io_gu_done && a->io_tag == tag) {
                a->io_gu_done = true;
                if (a->io_d_done) { a->io_done = true; (*remain_io)--; }
                return;
            }
            if (!a->io_d_done && a->io_tag_d == tag) {
                a->io_d_done = true;
                if (a->io_gu_done) { a->io_done = true; (*remain_io)--; }
                return;
            }
        }
    }
    handle_bg_io_tag(eng, tag);
}

static void collect_io_ready_lists(sc_active_exp_t *act, uint32_t n_act,
                                   uint32_t *full_list, uint32_t *n_full,
                                   uint32_t *s0_list,   uint32_t *n_s0,
                                   uint32_t *s1_list,   uint32_t *n_s1) {
    for (uint32_t u = 0U; u < n_act; ++u) {
        sc_active_exp_t *a = &act[u];
        if (!a->is_miss_io) continue;
        if (a->io_done && !a->stg0_done && !a->stg1_done) {
            full_list[(*n_full)++] = u;
            a->stg0_done = true;
            a->stg1_done = true;
        } else if (a->split_io && a->io_gu_done && !a->io_d_done && !a->stg0_done) {
            s0_list[(*n_s0)++] = u;
            a->stg0_done = true;
        } else if (a->split_io && a->io_d_done && a->stg0_done && !a->stg1_done) {
            s1_list[(*n_s1)++] = u;
            a->stg1_done = true;
        }
    }
}

/* Record promotions directly onto an OPEN command buffer (zero extra submit+wait!).
 * Returns true if recorded inline into cmd (caller keeps cmd open), false if synced fallback ran. */
/* Execute T1B->T2 CPU copies during Wave B I/O wait only when no earlier promo aliases dst or T1B src. */
static void run_promo_t1bt2_cpu_safe(
    sc_engine_t        *eng,
    sc_pending_promo_t *promos,
    uint32_t            n_promos
) {
    for (uint32_t i = 0; i < n_promos; ++i) {
        sc_pending_promo_t    *pr = &promos[i];
        const sc_cache_plan_t *pl = &pr->plan;
        bool has_t1bt2 = false, safe = true;
        for (uint32_t j = 0; j < pl->n_xfers && safe; ++j) {
            const sc_cache_xfer_t *xf = &pl->xfers[j];
            if (xf->kind != SC_XFER_DEMOTE || xf->src.tier != SC_TIER_1B || xf->dst.tier != SC_TIER_2) continue;
            has_t1bt2 = true;
            for (uint32_t pi = 0; pi < i && safe; ++pi) {
                const sc_cache_plan_t *ppl = &promos[pi].plan;
                for (uint32_t pj = 0; pj < ppl->n_xfers; ++pj) {
                    const sc_cache_xfer_t *pxf = &ppl->xfers[pj];
                    /* Guard WAW on T2: any earlier promo (LOAD_NVME or DEMOTE) writing the same T2 slot
                     * must not run after this early T1B->T2 copy (e.g. if fallback or Step A runs it later). */
                    if (pxf->dst.tier == SC_TIER_2 &&
                        pxf->dst.host_ptr == xf->dst.host_ptr) {
                        safe = false;
                        break;
                    }
                    if (pxf->dst.tier == SC_TIER_1B &&
                        pxf->dst.pool == xf->src.pool &&
                        pxf->dst.slab_id == xf->src.slab_id &&
                        pxf->dst.slot_offset == xf->src.slot_offset) {
                        safe = false;
                        break;
                    }
                }
            }
        }
        if (!has_t1bt2 || !safe) continue;
        if (eng->xfer_val > eng->xfer_cpu_done) {
            xfer_wait(eng, eng->xfer_val);
            eng->pending_xfer_wait = 0ULL;
        }
        for (uint32_t j = 0; j < pl->n_xfers; ++j) {
            const sc_cache_xfer_t *xf = &pl->xfers[j];
            if (xf->kind == SC_XFER_DEMOTE && xf->src.tier == SC_TIER_1B && xf->dst.tier == SC_TIER_2) {
                eng->prof_promo_t1bt2++;
                if (xf->src.host_ptr && xf->dst.host_ptr) {
                    double t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
                    promo_pool_submit_copy(&eng->promo_pool, xf->dst.host_ptr, xf->src.host_ptr, xf->nbytes);
                    if (eng->cfg.enable_profile) eng->prof_promo_t1bt2_ms += now_ms(eng) - t0;
                }
            }
        }
        pr->t1bt2_done = true;
    }
}

static bool record_promotions_inline(
    sc_engine_t        *eng,
    VkCommandBuffer     cmd,
    sc_pending_promo_t *promos,
    uint32_t            n_promos,
    bool               *st_used,
    bool                need_compute_barrier
) {
    if (n_promos == 0U) {
        if (need_compute_barrier) sc_vk_cmd_barrier_compute(cmd);
        return true;
    }

    /* Check if any transfer has intra-batch aliasing or cannot be deferred */
    const bool do_prof = eng->cfg.enable_profile;
    double tp_scan0 = do_prof ? now_ms(eng) : 0.0;
    bool need_sync_fallback = false;
    bool any_gpu_demote = false;
    uint32_t sync_reason = 0U; /* 1=gpu_st, 2=t1a_cap, 3=t1b_alias, 4=dem_alias, 5=no_st */
    uint32_t n_t1a_t2_want = 0U;
    typedef struct { uint32_t pi, xj, st_slot; bool after_b2; } sc_t1a_t2_req_t;
    sc_t1a_t2_req_t t1a_t2_reqs[SC_DEFER_T1A_T2_MAX];
    uint32_t n_t1a_t2 = 0U;
    for (uint32_t i = 0; i < n_promos && !need_sync_fallback; ++i) {
        const sc_cache_plan_t *pl = &promos[i].plan;
        for (uint32_t j = 0; j < pl->n_xfers; ++j) {
            const sc_cache_xfer_t *xf = &pl->xfers[j];
            if (xf->kind == SC_XFER_DEMOTE && xf->dst.tier != SC_TIER_2) any_gpu_demote = true;
            if (xf->kind == SC_XFER_LOAD_NVME && xf->dst.tier == SC_TIER_2 && promos[i].gpu_written_staging) {
                need_sync_fallback = true;
                sync_reason = 1U;
                break;
            }
            if (xf->kind == SC_XFER_DEMOTE && xf->src.tier == SC_TIER_1A && xf->dst.tier == SC_TIER_2) {
                if (!st_used || eng->n_deferred_t1a_t2 + n_t1a_t2_want >= SC_DEFER_T1A_T2_MAX) {
                    need_sync_fallback = true;
                    sync_reason = 2U;
                    break;
                }
                t1a_t2_reqs[n_t1a_t2_want].pi = i;
                t1a_t2_reqs[n_t1a_t2_want].xj = j;
                t1a_t2_reqs[n_t1a_t2_want].st_slot = UINT32_MAX;
                t1a_t2_reqs[n_t1a_t2_want].after_b2 = false;
                n_t1a_t2_want++;
            }
            if (xf->dst.tier == SC_TIER_2 && !(xf->kind == SC_XFER_DEMOTE && xf->src.tier == SC_TIER_1A)) {
                /* Guard WAW: if an earlier promo has a deferred T1A/T1B->T2 targeting this same T2 host_ptr,
                 * finish_open_promo_gpu() would overwrite Step A's newer T2 write after GPU completion. */
                for (uint32_t r = 0U; r < n_t1a_t2_want; ++r) {
                    const sc_cache_xfer_t *dxf = &promos[t1a_t2_reqs[r].pi].plan.xfers[t1a_t2_reqs[r].xj];
                    if (dxf->dst.host_ptr == xf->dst.host_ptr) {
                        need_sync_fallback = true;
                        sync_reason = 4U;
                        break;
                    }
                }
                if (need_sync_fallback) break;
            }
            if (xf->kind == SC_XFER_DEMOTE && xf->src.tier == SC_TIER_1B && xf->dst.tier == SC_TIER_2) {
                /* Check if an EARLIER promo (pi < i) GPU-writes this exact T1B slot (RAW hazard vs Step A CPU read).
                 * If so, defer T1B->T2 via staging after Step B2 instead of syncing the entire GPU pipeline. */
                bool raw_alias = false;
                int32_t last_b1 = -1, last_b2 = -1;
                for (uint32_t pi = 0; pi < i; ++pi) {
                    const sc_cache_plan_t *ppl = &promos[pi].plan;
                    for (uint32_t pj = 0; pj < ppl->n_xfers; ++pj) {
                        const sc_cache_xfer_t *pxf = &ppl->xfers[pj];
                        if (pxf->dst.tier == SC_TIER_1B &&
                            pxf->dst.pool == xf->src.pool &&
                            pxf->dst.slab_id == xf->src.slab_id &&
                            pxf->dst.slot_offset == xf->src.slot_offset) {
                            raw_alias = true;
                            if (pxf->kind == SC_XFER_DEMOTE) last_b1 = (int32_t)pi;
                            else                             last_b2 = (int32_t)pi;
                        }
                    }
                }
                if (raw_alias) {
                    /* Must fall back if Step B2 (pi2 < last_b1) would run AFTER Step B1 and overwrite last_b1,
                     * or if THIS promo (li == i, lj != j) or ANY later promo (li > i) overwrites this T1B slot
                     * before after-B2 read. */
                    bool order_conflict = (last_b1 >= 0 && last_b2 >= 0 && last_b2 < last_b1);
                    for (uint32_t li = i; li < n_promos && !order_conflict; ++li) {
                        const sc_cache_plan_t *lpl = &promos[li].plan;
                        for (uint32_t lj = 0; lj < lpl->n_xfers; ++lj) {
                            if (li == i && lj == j) continue;
                            const sc_cache_xfer_t *lxf = &lpl->xfers[lj];
                            if (lxf->dst.tier == SC_TIER_1B &&
                                lxf->dst.pool == xf->src.pool &&
                                lxf->dst.slab_id == xf->src.slab_id &&
                                lxf->dst.slot_offset == xf->src.slot_offset) {
                                order_conflict = true;
                                break;
                            }
                        }
                    }
                    if (order_conflict || !st_used ||
                        eng->n_deferred_t1a_t2 + n_t1a_t2_want >= SC_DEFER_T1A_T2_MAX) {
                        need_sync_fallback = true;
                        sync_reason = 3U;
                        break;
                    }
                    t1a_t2_reqs[n_t1a_t2_want].pi = i;
                    t1a_t2_reqs[n_t1a_t2_want].xj = j;
                    t1a_t2_reqs[n_t1a_t2_want].st_slot = UINT32_MAX;
                    t1a_t2_reqs[n_t1a_t2_want].after_b2 = true;
                    n_t1a_t2_want++;
                }
            }
            if (xf->kind == SC_XFER_DEMOTE && xf->dst.tier != SC_TIER_2) {
                /* Guard against an earlier promo in the SAME batch writing this demoted src slot */
                for (uint32_t pi = 0; pi < i; ++pi) {
                    const sc_cache_plan_t *ppl = &promos[pi].plan;
                    for (uint32_t pj = 0; pj < ppl->n_xfers; ++pj) {
                        const sc_cache_xfer_t *pxf = &ppl->xfers[pj];
                        if (pxf->dst.tier == xf->src.tier &&
                            pxf->dst.pool == xf->src.pool &&
                            pxf->dst.slab_id == xf->src.slab_id &&
                            pxf->dst.slot_offset == xf->src.slot_offset) {
                            need_sync_fallback = true;
                            sync_reason = 4U;
                            break;
                        }
                    }
                    if (need_sync_fallback) break;
                }
            }
        }
    }
    (void)any_gpu_demote;

    /* Pre-allocate staging slots for deferred T1A->T2 and aliased T1B->T2 demotions */
    if (!need_sync_fallback && n_t1a_t2_want > 0U && st_used) {
        for (uint32_t r = 0U; r < n_t1a_t2_want; ++r) {
            uint32_t s = alloc_staging_slot(eng, st_used);
            if (s == UINT32_MAX) {
                need_sync_fallback = true;
                sync_reason = 5U;
                break;
            }
            st_used[s] = true;
            t1a_t2_reqs[r].st_slot = s;
        }
        if (!need_sync_fallback) n_t1a_t2 = n_t1a_t2_want;
    }
    if (do_prof) eng->prof_promo_scan_ms += now_ms(eng) - tp_scan0;

    if (need_sync_fallback) {
        double tp_sy0 = do_prof ? now_ms(eng) : 0.0;
        eng->prof_promo_syncs++;
        if (sync_reason == 1U)      eng->prof_promo_sync_gpu_st++;
        else if (sync_reason == 2U) eng->prof_promo_sync_t1a_cap++;
        else if (sync_reason == 3U) eng->prof_promo_sync_t1b_alias++;
        else if (sync_reason == 4U) eng->prof_promo_sync_dem_alias++;
        else if (sync_reason == 5U) eng->prof_promo_sync_no_st++;
        eng->open_cmd = cmd;
        flush_open_cmd(eng);
        execute_promotions(eng, promos, n_promos, eng->comp_val);
        if (do_prof) eng->prof_promo_sync_ms += now_ms(eng) - tp_sy0;
        return false;
    }

    /* Step A (CPU, 4-core AVX2 parallel T1B->T2 + async worker staging->T2):
     * Never write T1B on CPU here — GPU Step B2 handles T1A/T1B at 62 GB/s after compute_to_transfer barrier! */
    double tp_a0 = do_prof ? now_ms(eng) : 0.0;
    for (uint32_t i = 0; i < n_promos; ++i) {
        const sc_pending_promo_t *pr = &promos[i];
        const sc_cache_plan_t    *pl = &pr->plan;
        if (!pr->t1bt2_done) {
            for (uint32_t j = 0; j < pl->n_xfers; ++j) {
                const sc_cache_xfer_t *xf = &pl->xfers[j];
                if (xf->kind == SC_XFER_DEMOTE && xf->src.tier == SC_TIER_1B && xf->dst.tier == SC_TIER_2) {
                    bool deferred_b2 = false;
                    for (uint32_t r = 0U; r < n_t1a_t2; ++r) {
                        if (t1a_t2_reqs[r].after_b2 && t1a_t2_reqs[r].pi == i && t1a_t2_reqs[r].xj == j) {
                            deferred_b2 = true;
                            break;
                        }
                    }
                    if (deferred_b2) continue;
                    eng->prof_promo_t1bt2++;
                    if (xf->src.host_ptr && xf->dst.host_ptr) {
                        if (eng->xfer_val > eng->xfer_cpu_done) {
                            double tq0 = do_prof ? now_ms(eng) : 0.0;
                            xfer_wait(eng, eng->xfer_val);
                            eng->pending_xfer_wait = 0ULL;
                            if (do_prof) eng->prof_promo_q1_ms += now_ms(eng) - tq0;
                        }
                        double t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
                        promo_pool_submit_copy(&eng->promo_pool, xf->dst.host_ptr, xf->src.host_ptr, xf->nbytes);
                        if (eng->cfg.enable_profile) eng->prof_promo_t1bt2_ms += now_ms(eng) - t0;
                    }
                }
            }
        }
        for (uint32_t j = 0; j < pl->n_xfers; ++j) {
            const sc_cache_xfer_t *xf = &pl->xfers[j];
            if (xf->kind == SC_XFER_LOAD_NVME && xf->dst.tier == SC_TIER_2) {
                if (xf->dst.host_ptr) {
                    double t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
                    uint32_t seg_lens[SC_EXP_N_PROJS];
                    for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) seg_lens[p] = pr->loc[p].logical_len;
                    bool is_soa_src = pr->from_soa;
                    bool do_rp = !is_soa_src && is_iq4xs_class_a(eng, pr->cache_layer, pr->eid,
                                                                 eng->in_cache_q2k[pr->cache_layer][pr->eid] != 0U);
                    promo_pool_wait_dst(&eng->promo_pool, xf->dst.host_ptr);
                    promo_pool_enqueue_async(&eng->promo_pool, xf->dst.host_ptr,
                                             staging_slot_ptr(eng, pr->st_slot),
                                             SC_EXP_N_PROJS, pr->data_off, seg_lens, pr->st_slot, do_rp);
                    if (do_rp || is_soa_src) eng->in_cache_soa[pr->cache_layer][pr->eid] = 1U;
                    if (eng->cfg.enable_profile) eng->prof_promo_st_ms += now_ms(eng) - t0;
                }
            }
        }
    }

    if (do_prof) eng->prof_promo_step_a_ms += now_ms(eng) - tp_a0;
    double tp_g0 = do_prof ? now_ms(eng) : 0.0;
    /* Step B (GPU): offload non-aliasing promotions onto async Transfer Queue 1 (overlapping next layer Phase A!)
     * when Queue 1 is distinct and no deferred T1A->T2 host readback is queued; otherwise record inline on Queue 0. */
    bool has_gpu_work = (n_t1a_t2 > 0U);
    for (uint32_t i = 0U; i < n_promos && !has_gpu_work; ++i) {
        if (promos[i].stage_src_from_t1b && promos[i].plan.n_xfers > 0U) { has_gpu_work = true; break; }
        for (uint32_t j = 0U; j < promos[i].plan.n_xfers; ++j) {
            const sc_cache_xfer_t *xf = &promos[i].plan.xfers[j];
            if ((xf->kind == SC_XFER_DEMOTE && xf->dst.tier != SC_TIER_2) ||
                (xf->kind == SC_XFER_LOAD_NVME && xf->dst.tier != SC_TIER_2) ||
                xf->kind == SC_XFER_PROMOTE) {
                has_gpu_work = true;
                break;
            }
        }
    }
    const bool use_async_q1 = has_gpu_work &&
                              (eng->vk.transfer_queue_idx != eng->vk.compute_queue_idx) &&
                              (n_t1a_t2 == 0U) &&
                              (eng->n_deferred_t1a_t2 == 0U) &&
                              need_compute_barrier;
    uint64_t comp_done_for_q1 = 0ULL;
    VkCommandBuffer bcmd = cmd;
    bool q1_st_used[SC_STAGING_EXP_SLOTS];
    if (use_async_q1) {
        double tq0 = do_prof ? now_ms(eng) : 0.0;
        memset(q1_st_used, 0, sizeof(q1_st_used));
        comp_done_for_q1 = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        bcmd = xfer_begin(eng);
        if (do_prof) { eng->prof_promo_q1_ms += now_ms(eng) - tq0; eng->prof_promo_q1_cnt++; }
    }

    uint32_t gpu_copies = 0;
    const void *q1_t1b_wait_ptrs[SC_OPEN_T1B_WAIT_MAX];
    uint32_t    q1_t1b_wait_n = 0U;
    bool has_b0 = false;
    bool has_t1a_to_host = false;
    for (uint32_t r = 0U; r < n_t1a_t2; ++r) {
        if (t1a_t2_reqs[r].after_b2) continue;
        const sc_cache_xfer_t *xf = &promos[t1a_t2_reqs[r].pi].plan.xfers[t1a_t2_reqs[r].xj];
        const sc_vk_slab_t *ss = cache_slab_for(eng, SC_TIER_1A, xf->src.pool, xf->src.slab_id);
        if (ss && xf->dst.host_ptr) {
            if (gpu_copies == 0U && !use_async_q1) sc_vk_cmd_barrier_compute_to_transfer(bcmd);
            uint32_t s = t1a_t2_reqs[r].st_slot;
            VkBufferCopy reg = { xf->src.slot_offset, (uint64_t)s * SC_STAGING_SLOT_BYTES, xf->nbytes };
            vkCmdCopyBuffer(bcmd, ss->buffer, eng->staging_slab.buffer, 1U, &reg);
            eng->open_promo_slots[s] = true;
            sc_deferred_t1a_t2_t *df = &eng->deferred_t1a_t2[eng->n_deferred_t1a_t2++];
            df->st_slot = s;
            df->dst     = xf->dst.host_ptr;
            df->nbytes  = (uint32_t)xf->nbytes;
            gpu_copies++;
            has_b0 = true;
            has_t1a_to_host = true;
        }
    }
    if (has_t1a_to_host) cmd_barrier_transfer_to_host(bcmd);
    for (uint32_t i = 0; i < n_promos; ++i) {
        const sc_pending_promo_t *pr = &promos[i];
        const sc_cache_plan_t    *pl = &pr->plan;
        if (!pr->stage_src_from_t1b || pl->n_xfers == 0U) continue;
        const sc_cache_xfer_t *xf0 = &pl->xfers[0];
        const sc_vk_slab_t *ss = cache_slab_for(eng, xf0->src.tier, xf0->src.pool, xf0->src.slab_id);
        if (ss) {
            if (gpu_copies == 0U && !use_async_q1) sc_vk_cmd_barrier_compute_to_transfer(bcmd);
            uint64_t st_base = (uint64_t)pr->st_slot * SC_STAGING_SLOT_BYTES;
            VkBufferCopy reg = { xf0->src.slot_offset, st_base, xf0->nbytes };
            vkCmdCopyBuffer(bcmd, ss->buffer, eng->staging_slab.buffer, 1U, &reg);
            if (use_async_q1) q1_st_used[pr->st_slot] = true;
            else              eng->open_promo_slots[pr->st_slot] = true;
            gpu_copies++;
            has_b0 = true;
        }
    }
    bool need_post_b0_barrier = has_b0;
    bool has_demotes = false;
    for (uint32_t i = 0; i < n_promos; ++i) {
        const sc_pending_promo_t *pr = &promos[i];
        const sc_cache_plan_t    *pl = &pr->plan;
        for (uint32_t j = 0U; j < pl->n_xfers; ++j) {
            const sc_cache_xfer_t *xf = &pl->xfers[j];
            if (xf->kind == SC_XFER_DEMOTE && xf->dst.tier != SC_TIER_2) {
                eng->prof_promo_t1at1b++;
                const sc_vk_slab_t *ss = cache_slab_for(eng, xf->src.tier, xf->src.pool, xf->src.slab_id);
                const sc_vk_slab_t *ds = cache_slab_for(eng, xf->dst.tier, xf->dst.pool, xf->dst.slab_id);
                if (ss && ds) {
                    if (gpu_copies == 0U && !use_async_q1) sc_vk_cmd_barrier_compute_to_transfer(bcmd);
                    else if (need_post_b0_barrier || has_demotes) { cmd_barrier_transfer(bcmd); need_post_b0_barrier = false; }
                    VkBufferCopy reg = { xf->src.slot_offset, xf->dst.slot_offset, xf->nbytes };
                    vkCmdCopyBuffer(bcmd, ss->buffer, ds->buffer, 1U, &reg);
                    if (xf->dst.tier == SC_TIER_1B && xf->dst.host_ptr) {
                        if (use_async_q1) {
                            if (q1_t1b_wait_n < SC_OPEN_T1B_WAIT_MAX) q1_t1b_wait_ptrs[q1_t1b_wait_n++] = xf->dst.host_ptr;
                            else promo_pool_wait_slot(&eng->promo_pool, xf->dst.host_ptr);
                        } else {
                            eng_record_t1b_wait(eng, xf->dst.host_ptr);
                        }
                    }
                    gpu_copies++;
                    has_demotes = true;
                }
            }
        }
    }
    bool need_post_demote_barrier = has_demotes || need_post_b0_barrier;
    bool did_repack_gpu = false;
    typedef struct { uint8_t tier, pool; uint16_t slab; uint64_t off; } sc_dst_key_t;
    sc_dst_key_t written_dsts[SC_MAX_BATCH_GPU * 16U];
    uint32_t n_written = 0U;

    for (uint32_t i = 0; i < n_promos; ++i) {
        const sc_pending_promo_t *pr = &promos[i];
        const sc_cache_plan_t    *pl = &pr->plan;
        uint32_t st = pr->st_slot;
        uint64_t st_base = (uint64_t)st * SC_STAGING_SLOT_BYTES;

        for (uint32_t j = 0U; j < pl->n_xfers; ++j) {
            const sc_cache_xfer_t *xf = &pl->xfers[j];
            if (xf->kind == SC_XFER_LOAD_NVME && xf->dst.tier != SC_TIER_2) {
                const sc_vk_slab_t *ds = cache_slab_for(eng, xf->dst.tier, xf->dst.pool, xf->dst.slab_id);
                if (ds) {
                    bool alias = false;
                    for (uint32_t w = 0; w < n_written; ++w) {
                        if (written_dsts[w].tier == (uint8_t)xf->dst.tier &&
                            written_dsts[w].pool == (uint8_t)xf->dst.pool &&
                            written_dsts[w].slab == xf->dst.slab_id &&
                            written_dsts[w].off  == xf->dst.slot_offset) {
                            alias = true; break;
                        }
                    }
                    bool is_soa_src = pr->from_soa;
                    bool do_rp = !use_async_q1 && !is_soa_src &&
                                 is_iq4xs_class_a(eng, pr->cache_layer, pr->eid,
                                                  eng->in_cache_q2k[pr->cache_layer][pr->eid] != 0U);
                    if (gpu_copies == 0U && !use_async_q1) {
                        if (do_rp) sc_vk_cmd_barrier_compute(bcmd);
                        else       sc_vk_cmd_barrier_compute_to_transfer(bcmd);
                    } else if (need_post_demote_barrier || alias) {
                        if (do_rp || did_repack_gpu) cmd_barrier_compute_to_all(bcmd);
                        else                         cmd_barrier_transfer(bcmd);
                        need_post_demote_barrier = false;
                    }
                    if (do_rp) {
                        uint32_t l0 = pr->loc[SC_EXP_GATE].logical_len;
                        uint32_t l1 = pr->loc[SC_EXP_UP].logical_len;
                        uint32_t nb0 = l0 / 136U, nb1 = l1 / 136U;
                        uint32_t nbm = (nb0 > nb1) ? nb0 : nb1;
                        VkDeviceAddress sb = staging_slot_bda(eng, st);
                        VkDeviceAddress db = ds->bda + xf->dst.slot_offset;
                        pc_iq4xs_repack_t rp = {
                            .src0_bda = sb + pr->data_off[SC_EXP_GATE], .dst0_bda = db,
                            .src1_bda = sb + pr->data_off[SC_EXP_UP],   .dst1_bda = db + l0,
                            .n_blks0  = nb0, .n_blks1 = nb1
                        };
                        sc_vk_cmd_dispatch(bcmd, &eng->p_iq4xs_repack, &rp, (nbm + 7U) / 8U, 2U, 1U);
                        VkBufferCopy rdown = {
                            st_base + pr->data_off[SC_EXP_DOWN],
                            xf->dst.slot_offset + l0 + l1,
                            pr->loc[SC_EXP_DOWN].logical_len
                        };
                        vkCmdCopyBuffer(bcmd, eng->staging_slab.buffer, ds->buffer, 1U, &rdown);
                        eng->in_cache_soa[pr->cache_layer][pr->eid] = 1U;
                        if (eng->gpu_exp_bda_ptr) {
                            eng->gpu_exp_bda_ptr[pr->cache_layer * SC_N_EXPERTS + pr->eid] |= 2ULL;
                        }
                        did_repack_gpu = true;
                    } else {
                        VkBufferCopy regs[SC_EXP_N_PROJS];
                        uint64_t dst_cur = xf->dst.slot_offset;
                        for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) {
                            regs[p].srcOffset = st_base + pr->data_off[p];
                            regs[p].dstOffset = dst_cur;
                            regs[p].size      = pr->loc[p].logical_len;
                            dst_cur += pr->loc[p].logical_len;
                        }
                        vkCmdCopyBuffer(bcmd, eng->staging_slab.buffer, ds->buffer, SC_EXP_N_PROJS, regs);
                        if (is_soa_src) {
                            eng->in_cache_soa[pr->cache_layer][pr->eid] = 1U;
                            if (eng->gpu_exp_bda_ptr) {
                                eng->gpu_exp_bda_ptr[pr->cache_layer * SC_N_EXPERTS + pr->eid] |= 2ULL;
                            }
                        }
                    }
                    if (xf->dst.tier == SC_TIER_1B && xf->dst.host_ptr) {
                        if (use_async_q1) {
                            if (q1_t1b_wait_n < SC_OPEN_T1B_WAIT_MAX) q1_t1b_wait_ptrs[q1_t1b_wait_n++] = xf->dst.host_ptr;
                            else promo_pool_wait_slot(&eng->promo_pool, xf->dst.host_ptr);
                        } else {
                            eng_record_t1b_wait(eng, xf->dst.host_ptr);
                        }
                    }
                    if (use_async_q1) q1_st_used[st] = true;
                    else              eng->open_promo_slots[st] = true;
                    if (n_written < SC_MAX_BATCH_GPU * 16U) {
                        written_dsts[n_written++] = (sc_dst_key_t){
                            (uint8_t)xf->dst.tier, (uint8_t)xf->dst.pool, xf->dst.slab_id, xf->dst.slot_offset
                        };
                    }
                    gpu_copies++;
                }
            } else if (xf->kind == SC_XFER_PROMOTE) {
                const sc_vk_slab_t *ds = cache_slab_for(eng, xf->dst.tier, xf->dst.pool, xf->dst.slab_id);
                if (ds) {
                    bool alias = false;
                    for (uint32_t w = 0; w < n_written; ++w) {
                        if (written_dsts[w].tier == (uint8_t)xf->dst.tier &&
                            written_dsts[w].pool == (uint8_t)xf->dst.pool &&
                            written_dsts[w].slab == xf->dst.slab_id &&
                            written_dsts[w].off  == xf->dst.slot_offset) {
                            alias = true; break;
                        }
                    }
                    if (gpu_copies == 0U && !use_async_q1) {
                        sc_vk_cmd_barrier_compute_to_transfer(bcmd);
                    } else if (need_post_demote_barrier || alias) {
                        cmd_barrier_transfer(bcmd);
                        need_post_demote_barrier = false;
                    }
                    VkBufferCopy reg = { st_base, xf->dst.slot_offset, xf->nbytes };
                    vkCmdCopyBuffer(bcmd, eng->staging_slab.buffer, ds->buffer, 1U, &reg);
                    if (xf->dst.tier == SC_TIER_1B && xf->dst.host_ptr) {
                        if (use_async_q1) {
                            if (q1_t1b_wait_n < SC_OPEN_T1B_WAIT_MAX) q1_t1b_wait_ptrs[q1_t1b_wait_n++] = xf->dst.host_ptr;
                            else promo_pool_wait_slot(&eng->promo_pool, xf->dst.host_ptr);
                        } else {
                            eng_record_t1b_wait(eng, xf->dst.host_ptr);
                        }
                    }
                    if (use_async_q1) q1_st_used[st] = true;
                    else              eng->open_promo_slots[st] = true;
                    if (n_written < SC_MAX_BATCH_GPU * 16U) {
                        written_dsts[n_written++] = (sc_dst_key_t){
                            (uint8_t)xf->dst.tier, (uint8_t)xf->dst.pool, xf->dst.slab_id, xf->dst.slot_offset
                        };
                    }
                    gpu_copies++;
                }
            }
        }
    }
    /* Deferred T1B->T2 copies that depended on Step B1/B2 GPU writes to T1B */
    bool has_b2_t1b_to_host = false;
    for (uint32_t r = 0U; r < n_t1a_t2; ++r) {
        if (!t1a_t2_reqs[r].after_b2) continue;
        const sc_cache_xfer_t *xf = &promos[t1a_t2_reqs[r].pi].plan.xfers[t1a_t2_reqs[r].xj];
        const sc_vk_slab_t *ss = cache_slab_for(eng, SC_TIER_1B, xf->src.pool, xf->src.slab_id);
        if (ss && xf->dst.host_ptr) {
            if (!has_b2_t1b_to_host) {
                if (did_repack_gpu) cmd_barrier_compute_to_all(bcmd);
                if (gpu_copies > 0U) cmd_barrier_transfer(bcmd);
                else if (!did_repack_gpu && !use_async_q1) sc_vk_cmd_barrier_compute_to_transfer(bcmd);
            }
            eng->prof_promo_t1bt2++;
            uint32_t s = t1a_t2_reqs[r].st_slot;
            VkBufferCopy reg = { xf->src.slot_offset, (uint64_t)s * SC_STAGING_SLOT_BYTES, xf->nbytes };
            vkCmdCopyBuffer(bcmd, ss->buffer, eng->staging_slab.buffer, 1U, &reg);
            eng->open_promo_slots[s] = true;
            sc_deferred_t1a_t2_t *df = &eng->deferred_t1a_t2[eng->n_deferred_t1a_t2++];
            df->st_slot = s;
            df->dst     = xf->dst.host_ptr;
            df->nbytes  = (uint32_t)xf->nbytes;
            gpu_copies++;
            has_b2_t1b_to_host = true;
        }
    }
    if (use_async_q1) {
        for (uint32_t i = 0U; i < q1_t1b_wait_n; ++i) {
            promo_pool_wait_slot(&eng->promo_pool, q1_t1b_wait_ptrs[i]);
        }
        uint64_t xsig = xfer_submit(eng, bcmd, eng->comp_sem, comp_done_for_q1);
        for (uint32_t s = 0U; s < SC_STAGING_EXP_SLOTS; ++s) {
            if (q1_st_used[s]) eng->st_busy_xfer[s] = xsig;
        }
        eng->pending_xfer_wait = xsig;
        if (do_prof) eng->prof_promo_gpu_ms += now_ms(eng) - tp_g0;
        return false;
    }
    if (do_prof) eng->prof_promo_gpu_ms += now_ms(eng) - tp_g0;
    if (did_repack_gpu) {
        cmd_barrier_compute_to_all(cmd);
        if (gpu_copies > 0U) {
            sc_vk_cmd_barrier_transfer_to_compute(cmd);
            cmd_barrier_transfer_to_host(cmd);
        }
    } else if (gpu_copies > 0U) {
        sc_vk_cmd_barrier_transfer_to_compute(cmd);
        cmd_barrier_transfer_to_host(cmd);
    } else if (need_compute_barrier) {
        sc_vk_cmd_barrier_compute(cmd);
    }
    return true;
}

static void append_miss_promo(
    sc_engine_t           *eng,
    uint32_t               cl,
    const sc_active_exp_t *a,
    bool                   is_mtp_q4k,
    sc_pending_promo_t    *promos,
    uint32_t              *io_n_promos
) {
    sc_pending_promo_t *pr = &promos[*io_n_promos];
    memset(pr, 0, sizeof(*pr));
    if (sc_cache_insert(eng->cache, cl, a->eid, &pr->plan) == 0) {
        if (pr->plan.evicted_any) {
            eng->in_cache[pr->plan.evicted_layer][pr->plan.evicted_expert]     = 0U;
            eng->in_cache_q2k[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
            eng->in_cache_soa[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
        }
        eng->in_cache[cl][a->eid]     = 1U;
        eng->in_cache_q2k[cl][a->eid] = a->is_q2k ? 1U : 0U;
        eng->in_cache_soa[cl][a->eid] = 0U;
        sync_gpu_exp_bda_plan(eng, &pr->plan, cl, a->eid, a->is_q2k);
        pr->st_slot             = a->st_slot;
        pr->src_is_padded       = true;
        pr->gpu_written_staging = is_mtp_q4k;
        pr->from_soa            = a->from_soa;
        pr->cache_layer         = cl;
        pr->eid                 = a->eid;
        memcpy(pr->loc, a->loc, sizeof(pr->loc));
        memcpy(pr->data_off, a->data_off, sizeof(pr->data_off));
        (*io_n_promos)++;
    }
}

static uint32_t alloc_staging_slot_or_reclaim(
    sc_engine_t           *eng,
    bool                  *st_used,
    const sc_active_exp_t *act,
    uint32_t               n_act
) {
    uint32_t s = alloc_staging_slot(eng, st_used);
    if (s != UINT32_MAX || eng->pf_count == 0U) return s;
    markov_drain_unused(eng);
    memset(st_used, 0, SC_STAGING_EXP_SLOTS * sizeof(bool));
    for (uint32_t k = 0U; k < n_act; ++k) {
        if (act[k].is_hit_t2 || act[k].is_miss_io) st_used[act[k].st_slot] = true;
    }
    return alloc_staging_slot(eng, st_used);
}

static void apply_ace_skip_token(
    sc_engine_t    *eng,
    uint32_t        il,
    uint32_t        top_k,
    const uint32_t *top_ids,
    float          *top_w
) {
    const bool is_mtp_layer = (il >= eng->n_trunk && il == eng->hp.n_layers - 1U);
    float thresh;
    uint32_t min_k;
    if (il < eng->n_trunk) {
        thresh = eng->cfg.ace_thresh;
        min_k  = eng->cfg.ace_min_k;
    } else if (is_mtp_layer) {
        thresh = eng->cfg.mtp_ace_thresh;
        min_k  = eng->cfg.mtp_min_k;
    } else {
        return;
    }
    if (thresh <= 0.0f || top_k == 0U) return;
    if (min_k < 1U) min_k = 1U;
    if (min_k > top_k) min_k = top_k;

    const uint32_t n_exp = layer_n_experts(eng, il);
    /* Per-layer L2 proxies exist only for trunk layers; MTP falls back to 1.0f. */
    const float *prox = (il < eng->n_trunk && eng->ace_proxies)
                      ? (eng->ace_proxies + (size_t)il * SC_N_EXPERTS) : NULL;
    float p0 = (prox && top_ids[0] < n_exp) ? prox[top_ids[0]] : 1.0f;
    float cutoff = thresh * (top_w[0] * p0);

    bool pruned_any = false;
    uint32_t kept = 0U;
    for (uint32_t k = 0U; k < min_k; ++k) {
        if (top_w[k] > 0.0f) kept++;
    }
    for (uint32_t k = min_k; k < top_k; ++k) {
        if (top_w[k] <= 0.0f) continue;
        uint32_t eid = top_ids[k];
        float pk = (prox && eid < n_exp) ? prox[eid] : 1.0f;
        if ((top_w[k] * pk) < cutoff) {
            top_w[k] = 0.0f;
            pruned_any = true;
            eng->experts_pruned++;
        } else {
            kept++;
        }
    }
    if (pruned_any) {
        float wsum = 0.0f;
        for (uint32_t k = 0U; k < top_k; ++k) wsum += top_w[k];
        if (wsum > 0.0f) {
            float inv = 1.0f / wsum;
            for (uint32_t k = 0U; k < top_k; ++k) top_w[k] *= inv;
        }
    }
    eng->ace_k_sum += (uint64_t)kept;
    eng->ace_k_cnt += 1ULL;
}

static uint32_t apply_toll_route_token(
    sc_engine_t *eng,
    uint32_t     cl,
    uint32_t     n_exp,
    uint32_t     top_k,
    const float *logits,
    uint32_t    *ids,
    float       *w
) {
    const float margin = eng->cfg.toll_margin;
    if (margin <= 0.0f || !logits || !ids || !w || n_exp > SC_N_EXPERTS) return 0U;
    const uint32_t max_subs = eng->cfg.toll_max_subs ? eng->cfg.toll_max_subs : 2U;
    const uint32_t min_rank = eng->cfg.toll_min_rank;
    if (min_rank >= top_k) return 0U;

    uint8_t in_sel[SC_N_EXPERTS];
    memset(in_sel, 0, n_exp);
    for (uint32_t k = 0U; k < top_k; ++k) {
        if (ids[k] < n_exp) in_sel[ids[k]] = 1U;
    }

    uint32_t subs = 0U;
    for (uint32_t k = min_rank; k < top_k && subs < max_subs; ++k) {
        uint32_t eid = ids[k];
        if (w[k] <= 0.0f || eid >= n_exp || eng->in_cache[cl][eid]) continue;
        eng->toll_miss_seen++;
        uint32_t best_r = UINT32_MAX;
        float    best_z = -1e30f;
        for (uint32_t r = 0U; r < n_exp; ++r) {
            if (!eng->in_cache[cl][r] || in_sel[r]) continue;
            if (logits[r] > best_z) { best_z = logits[r]; best_r = r; }
        }
        if (best_r != UINT32_MAX && (logits[eid] - best_z) <= margin) {
            in_sel[eid] = 0U;
            in_sel[best_r] = 1U;
            ids[k] = best_r;
            subs++;
        }
    }
    if (subs > 0U) {
        float max_l = -1e30f;
        for (uint32_t k = 0U; k < top_k; ++k) {
            if (w[k] > 0.0f && logits[ids[k]] > max_l) max_l = logits[ids[k]];
        }
        float sum_e = 0.0f;
        for (uint32_t k = 0U; k < top_k; ++k) {
            if (w[k] > 0.0f) { w[k] = expf(logits[ids[k]] - max_l); sum_e += w[k]; }
        }
        if (sum_e > 0.0f) {
            float inv = 1.0f / sum_e;
            for (uint32_t k = 0U; k < top_k; ++k) w[k] *= inv;
        }
        eng->toll_subs += subs;
    }
    return subs;
}

static int run_gpu_layer(
    sc_engine_t *eng,
    uint32_t     il,
    uint32_t     pos,
    uint32_t     M,
    bool         has_ple_pending,
    uint64_t     ple_io_tag,
    const uint32_t *ple_row_offs,
    uint32_t    *io_prev_top0_exp, /* updated with this layer's rank-0 expert for Markov */
    bool         save_ckpts,
    uint32_t     ckpt_base,
    uint32_t     n_save
) {
    const sc_gpu_layer_t *L  = &eng->layers[il];
    const sc_hparams_t   *hp = &eng->hp;
    const uint32_t D         = hp->hidden_size;
    const uint32_t hc        = hp->hc_count;
    const uint32_t cl        = cache_layer_id(eng, il);
    const bool     is_recr   = (hp->recurrent_layers[il] != 0U);
    const bool     shexp_is_q8 = (L->ffn_gate_shexp.bda != 0 &&
                                  L->ffn_gate_shexp.type == SC_TYPE_Q8_0 &&
                                  L->ffn_up_shexp.type == SC_TYPE_Q8_0 &&
                                  L->ffn_down_shexp.type == SC_TYPE_Q8_0);

    /* Ensure PLE prefetch completed before Layer 1 PLE block (often already done during Layer 0!) */
    if (L->has_ple && has_ple_pending) {
        (void)ple_io_tag;
        if (!eng->ple_completed) {
            double io_t0 = now_ms(eng);
            while (!eng->ple_completed) {
                uint64_t tags[16];
                int got = sc_io_poll_completions(eng->io, tags, 16U, 1U);
                if (got <= 0) return -10;
                for (int g = 0; g < got; ++g) handle_bg_io_tag(eng, tags[g]);
            }
            eng->prof_moe_io_ms += now_ms(eng) - io_t0;
        }
        eng->ple_inflight = false;
        memcpy(eng->bar_ctrl_ptr, ple_row_offs, (size_t)(M * SC_PLE_N_HEADS) * sizeof(uint32_t));
    }

    /* ---- Phase A: [PLE] + HC Attn Mix + (DeltaNet OR QSA w/ GPU KV Store) + HC Combine + HC FFN Mix + MoE Router ---- */
    const bool draft_co = eng->draft_cache_only;
    const bool use_q4la = !draft_co && eng->q4la_loaded && !eng->q4la_cb.bypassed &&
                          (il + 1U < eng->n_trunk) && (il + 1U < SC_Q4LA_N_LAYERS) &&
                          eng->q4la_valid[il + 1U] && (eng->layers[il + 1U].ffn_gate_inp.bda != 0ULL);
    const bool df2_la_boost = !eng->q4la_loaded && (eng->df2_loaded || eng->ds2_loaded) && (M >= 4U) && !(getenv("SC_NO_LA") && getenv("SC_NO_LA")[0] == '1');
    const bool use_la_cfg = !draft_co && !eng->q4la_loaded && eng->markov_active && eng->cfg.lookahead_router && (il + 1U < eng->n_trunk);
    const bool use_cbs = eng->has_phase_a_cbs && (il < SC_N_LAYERS) && (M >= 1U && M <= SC_MAX_BATCH_GPU);
    const bool use_gpu_sched = !draft_co && use_cbs && (eng->cfg.prune_miss_thresh == 0.0f) &&
                               (eng->cfg.toll_margin <= 0.0f) &&
                               (hp->n_experts_used <= 16U) && (layer_n_experts(eng, il) <= SC_N_EXPERTS) &&
                               (eng->pending_xfer_wait == 0ULL);
    const bool use_post_cb   = use_gpu_sched;
    const bool use_async_la  = (use_q4la || use_la_cfg || (df2_la_boost && !draft_co && (il + 1U < eng->n_trunk))) && use_gpu_sched;
    const bool use_sync_la   = (use_q4la || use_la_cfg) && !use_gpu_sched;
    const bool use_la        = use_async_la || use_sync_la;
    (void)use_la;
    bool has_prev_moe_ts = false, has_prev_ind_ts = false;
    uint32_t prev_moe_ts_pairs = 0U, prev_ind_ts_q0 = 0U;
    VkCommandBuffer cmd = take_or_begin_cmd(eng, &has_prev_moe_ts, &prev_moe_ts_pairs, &has_prev_ind_ts, &prev_ind_ts_q0);
    if (use_gpu_sched) latch_pending_xfer(eng, cmd);
    cmd_ts_mark(eng, cmd, 2U);

    if (L->has_ple && has_ple_pending) {
        /* mode 0: zero-copy Q4_1 dequant directly from VK_EXT_external_memory_host slot 30 */
        pc_ple_t p0 = {
            .a_bda = staging_slot_bda(eng, SC_STAGING_PLE_SLOT),
            .b_bda = eng->bda_ple_emb,
            .c_bda = eng->bar_ctrl_bda,
            .M = M, .mode = 0U, .eps = hp->rms_eps, .D = D
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p0, SC_PLE_N_HEADS, M, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        /* ple_key + ple_value */
        VkDeviceAddress ple_q8 = 0;
        if (mat_needs_q8_1(L->ple_key.type) || mat_needs_q8_1(L->ple_value.type)) {
            cmd_quant_q8_1(eng, cmd, eng->bda_ple_emb, eng->bda_tmp_q8, L->ple_key.ne0, M);
            sc_vk_cmd_barrier_compute(cmd);
            ple_q8 = eng->bda_tmp_q8;
        }
        cmd_matvec(eng, cmd, &L->ple_key,   eng->bda_ple_emb, ple_q8, eng->bda_b0, M, 0U, 1.0f);
        cmd_matvec(eng, cmd, &L->ple_value, eng->bda_ple_emb, ple_q8, eng->bda_b1, M, 0U, 1.0f);
        if (eng->has_writer_overlay && L->ple_value.ne1 == eng->writer_ovl_dim) {
            sc_vk_cmd_barrier_compute(cmd);
            cmd_writer_overlay(eng, cmd, eng->bda_b1, M);
        }
        sc_vk_cmd_barrier_compute(cmd);

        /* mode 1: GATE_NORM_VALUE -> gated=b2, norm_conv=b3 */
        pc_ple_t p1 = {
            .a_bda = eng->bda_b0, .b_bda = eng->bda_b1, .c_bda = eng->bda_res_hc,
            .d_bda = L->ple_norm_key, .e_bda = L->ple_norm_query, .f_bda = L->ple_norm_conv,
            .g_bda = eng->bda_b2, .h_bda = eng->bda_b3,
            .M = M, .mode = 1U, .eps = hp->rms_eps, .D = D
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p1, hc, M, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        /* mode 2: DILATED_CONV_SILU_ADD -> res_hc in-place (+ optional per-pos GPU checkpoint) */
        if (save_ckpts && n_save > 0U) {
            for (uint32_t m = 0U; m < M; ++m) {
                uint64_t m_off = (uint64_t)m * hc * D * 4ULL;
                pc_ple_t p2 = {
                    .a_bda = eng->bda_b3 + m_off, .b_bda = eng->ple_hist_bda, .c_bda = L->ple_conv1d,
                    .d_bda = eng->bda_res_hc + m_off, .e_bda = eng->bda_b2 + m_off, .f_bda = eng->bda_res_hc + m_off,
                    .M = 1U, .mode = 2U, .eps = hp->rms_eps, .D = D
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p2, (hc * D + 127U) / 128U, 1U, 1U);
                if (m < n_save) {
                    uint64_t live_off = 0ULL;
                    VkBuffer live_buf = state_slot_buf(eng, eng->live_state_slot, &live_off, NULL);
                    sc_vk_cmd_barrier_compute_to_transfer(cmd);
                    const uint64_t ple_dst_off = (eng->slim_ckpt && m >= 1U)
                        ? (eng->ckpt_ple_extra_off + (uint64_t)(m - 1U) * eng->state_ple_bytes)
                        : ((uint64_t)(ckpt_base + m) * eng->state_slab.size + eng->ple_hist_off);
                    VkBufferCopy cc = {
                        live_off + eng->ple_hist_off,
                        ple_dst_off,
                        eng->state_ple_bytes
                    };
                    vkCmdCopyBuffer(cmd, live_buf, eng->ckpt_slab.buffer, 1U, &cc);
                    cmd_barrier_ckpt_post_copy(cmd);
                } else {
                    sc_vk_cmd_barrier_compute(cmd);
                }
            }
        } else {
            pc_ple_t p2 = {
                .a_bda = eng->bda_b3, .b_bda = eng->ple_hist_bda, .c_bda = L->ple_conv1d,
                .d_bda = eng->bda_res_hc, .e_bda = eng->bda_b2, .f_bda = eng->bda_res_hc,
                .M = M, .mode = 2U, .eps = hp->rms_eps, .D = D
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p2, (hc * D + 127U) / 128U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
        }
    }
    cmd_ts_mark(eng, cmd, 3U);

    /* HC Attn Mix -> cur (+ fused cur_q8!), inject (+ DeltaNet/QSA projections via reused secondary CB) */
    if (use_cbs) {
        vkCmdExecuteCommands(cmd, 1U, &eng->cb_pre_attn[il][M - 1U]);
    } else {
        cmd_hc_mix(eng, cmd, eng->bda_res_hc, L->hc_attn_norm, &L->hc_attn_down_inj, NULL, &L->hc_attn_up,
                   eng->bda_cur, eng->bda_cur_q8, eng->bda_inject, M);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_ts_mark(eng, cmd, 4U);
    }
    if (eng->df2_taps_enabled && M <= SC_SPEC_MAX_VERIFY_M) {
        for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
            if (eng->df2_tap_layers[ti] == il) {
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                VkBufferCopy c_tap = {
                    eng->off_cur,
                    eng->off_df2_taps + (uint64_t)ti * SC_SPEC_MAX_VERIFY_M * D * 4ULL,
                    (uint64_t)M * D * 4ULL
                };
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_tap);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                if (eng->df2_loaded && !eng->draft_cache_only && il == eng->df2_last_tap_il) {
                    eng->df2_taps_ready = true;
                    eng->df2_prep_pos   = pos;
                    eng->df2_prep_m     = M;
                }
                break;
            }
        }
        if (eng->ds2_loaded && (il == 34U || il == 38U)) {
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy c_b = {
                eng->off_cur,
                (il == 34U) ? eng->off_ds2_bnd34 : eng->off_ds2_bnd38,
                (uint64_t)M * D * 4ULL
            };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_b);
            sc_vk_cmd_barrier_transfer_to_compute(cmd);
        }
    }

    if (is_recr) {
        const sc_gpu_recr_t *rs = &eng->recr[eng->recr_slot[il]];
        const uint32_t conv_dim = hp->ssm_state_size * hp->ssm_group_count * 2U +
                                  hp->ssm_state_size * hp->ssm_time_step_rank;
        const uint32_t val_dim  = hp->ssm_state_size * hp->ssm_time_step_rank;
        const VkDeviceAddress cur_q8 = eng->bda_cur_q8;

        /* Merged attn_qkv_gate (12,288 rows -> b0 [M, 12288]: 0..8191 qkv, 8192..12287 z) */
        (void)val_dim;
        if (!use_cbs) {
            cmd_matvec(eng, cmd, &L->attn_qkv_gate, eng->bda_cur, cur_q8, eng->bda_b0, M, 0U, 1.0f);
            cmd_matvec(eng, cmd, &L->ssm_beta_alpha, eng->bda_cur, cur_q8, eng->bda_b2, M, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
        }

        /* Coalesced 256-thread Wave32 DeltaNet mode 2 (fused dn0+dn1 via Q/K ping-pong) + inline ckpt & Q8_1! */
        const uint32_t dn_save = (save_ckpts && n_save > 0U && eng->ckpt_cap > 0U && eng->ckpt_slab.buffer != VK_NULL_HANDLE) ? n_save : 0U;
        const uint64_t ck_base_bda = dn_save ? (eng->ckpt_slab.bda + (uint64_t)ckpt_base * eng->state_slab.size) : 0ULL;
        const bool ssm_q8 = mat_needs_q8_1(L->ssm_out.type);
        const bool use_dn_fused = (eng->conv_alt_slab.buffer != VK_NULL_HANDLE) &&
                                  (hp->ssm_group_count == 16U) && (hp->ssm_time_step_rank == 32U) &&
                                  (hp->ssm_state_size == 128U) && (hp->ssm_conv_kernel == 4U);
        if (use_dn_fused) {
            const bool do_rp = (eng->slim_ckpt && eng->dn_replay_slab.buffer != VK_NULL_HANDLE &&
                                ckpt_base == 0U && dn_save >= 2U && M <= 4U && eng->conv_parity[il] <= 1U);
            uint64_t rp_bda = do_rp
                ? (eng->dn_replay_slab.bda + (uint64_t)eng->recr_slot[il] * eng->dn_replay_layer_stride) : 0ULL;
            pc_deltanet_ckpt_t dn2 = {
                .qkv_in_bda   = eng->bda_b0,
                .qkv_out_bda  = ssm_q8 ? eng->bda_tmp_q8 : eng->bda_b4,
                .state_bda    = rs->ssm_bda,
                .w_conv_or_z  = L->ssm_conv1d,
                .ba_bda       = eng->bda_b2,
                .ssm_dt_bda   = L->ssm_dt,
                .ssm_a_bda    = L->ssm_a,
                .ssm_norm_bda = L->ssm_norm,
                .M = M, .mode = 2U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                .ckpt_bda     = ck_base_bda + rs->ssm_off,
                .ckpt_stride  = eng->state_slab.size,
                .n_save       = dn_save,
                .out_q8       = ssm_q8 ? 1U : 0U,
                .conv_alt_bda = rs->conv_alt_bda,
                .conv_rel_off = (int32_t)((int64_t)rs->conv_off - (int64_t)rs->ssm_off),
                .conv_parity  = eng->conv_parity[il] | (do_rp ? 0x80000000U : 0U),
                .replay_bda   = rp_bda
            };
            if (do_rp) { eng->dn_replay_valid = true; eng->dn_replay_n_save = dn_save; }
            sc_vk_cmd_dispatch(cmd, &eng->p_deltanet_ckpt, &dn2, hp->ssm_time_step_rank, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            eng->conv_parity[il] ^= 1U;
        } else {
            pc_deltanet_ckpt_t dn0 = {
                .qkv_in_bda = eng->bda_b0, .qkv_out_bda = eng->bda_b3,
                .state_bda  = rs->conv_bda, .w_conv_or_z = L->ssm_conv1d,
                .M = M, .mode = 0U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                .ckpt_bda = dn_save ? (ck_base_bda + rs->conv_off) : 0ULL,
                .ckpt_stride = eng->state_slab.size, .n_save = dn_save, .out_q8 = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_deltanet_ckpt, &dn0, conv_dim / 256U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            pc_deltanet_ckpt_t dn1 = {
                .qkv_in_bda   = eng->bda_b3,
                .qkv_out_bda  = ssm_q8 ? eng->bda_tmp_q8 : eng->bda_b4,
                .state_bda    = rs->ssm_bda,
                .w_conv_or_z  = eng->bda_b0,
                .ba_bda       = eng->bda_b2,
                .ssm_dt_bda   = L->ssm_dt,
                .ssm_a_bda    = L->ssm_a,
                .ssm_norm_bda = L->ssm_norm,
                .M = M, .mode = 1U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                .ckpt_bda = dn_save ? (ck_base_bda + rs->ssm_off) : 0ULL,
                .ckpt_stride = eng->state_slab.size, .n_save = dn_save, .out_q8 = ssm_q8 ? 1U : 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_deltanet_ckpt, &dn1, hp->ssm_time_step_rank, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
        }

        /* ssm_out: tmp_q8 (or b4) -> out (deferred into cb_post_attn when use_post_cb) */
        if (!use_post_cb) {
            cmd_matvec(eng, cmd, &L->ssm_out, eng->bda_b4, ssm_q8 ? eng->bda_tmp_q8 : 0ULL, eng->bda_out, M, 0U, 1.0f);
            if (eng->has_writer_overlay) {
                sc_vk_cmd_barrier_compute(cmd);
                cmd_writer_overlay(eng, cmd, eng->bda_out, M);
            }
            sc_vk_cmd_barrier_compute(cmd);
            cmd_ts_mark(eng, cmd, 5U);
        }
    } else {
        /* QSA Layer: Single-submit GPU K/V Quantize & Store + Indexer + Sparse GQA + attn_output */
        const sc_gpu_qsa_t *qc = &eng->qsa[eng->qsa_slot[il]];
        const uint32_t n_hq  = hp->n_heads_q;
        const uint32_t n_hkv = hp->n_heads_kv;
        const uint32_t hdim  = hp->key_length;
        const uint32_t kpool = (uint32_t)hp->compress_ratios[il];
        const VkDeviceAddress cur_q8 = eng->bda_cur_q8;

        if (!use_cbs) {
            cmd_qsa_qkv_proj(eng, cmd, il, L, eng->bda_cur, cur_q8,
                             eng->bda_b0, eng->rb_k_cur_bda, eng->rb_v_cur_bda, M);
        }

        uint32_t n_pool_total = (kpool > 0U) ? ((pos + M) / kpool) : 0U;
        uint32_t top_k_pools  = (kpool > 0U) ? (hp->idx_top_k / kpool) : 0U;
        uint32_t new_pools[4], n_new_pools = 0;
        int32_t  new_ppos[4];
        if (kpool > 0U && L->idx_k_proj.bda && L->idx_q_proj.bda) {
            const uint32_t r_off = pos & SC_IDX_RAW_RING_MASK;
            if (n_pool_total > top_k_pools && r_off + M <= SC_IDX_RAW_RING &&
                L->idx_k_proj.type == SC_TYPE_F16 && L->idx_q_proj.type == SC_TYPE_F16 &&
                L->idx_k_proj.ne0 == L->idx_q_proj.ne0 && (L->idx_k_proj.ne0 & 3U) == 0U &&
                M <= SC_MAX_BATCH_GPU && eng->p_mv_f16_dual.pipeline != VK_NULL_HANDLE) {
                uint32_t sg  = eng->p_mv_f16_dual.subgroup_size ? eng->p_mv_f16_dual.subgroup_size : 32U;
                uint32_t rpw = 128U / sg;
                uint32_t n_tot = L->idx_k_proj.ne1 + L->idx_q_proj.ne1;
                pc_mv_f16_dual_t pd = {
                    .w0_bda = L->idx_k_proj.bda, .w1_bda = L->idx_q_proj.bda,
                    .x_bda  = eng->bda_cur,
                    .y0_bda = qc->idx_raw_bda + (uint64_t)r_off * (uint64_t)hp->idx_key_length * 4ULL,
                    .y1_bda = eng->bda_b1,
                    .N0 = L->idx_k_proj.ne1, .N1 = L->idx_q_proj.ne1,
                    .K  = L->idx_k_proj.ne0, .M  = M
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_mv_f16_dual, &pd, (n_tot + rpw - 1U) / rpw, 1U, 1U);
            } else {
                emit_idx_k_proj_ring(eng, cmd, &L->idx_k_proj, eng->bda_cur, cur_q8,
                                     qc->idx_raw_bda, hp->idx_key_length, pos, M);
                if (n_pool_total > top_k_pools) {
                    cmd_matvec(eng, cmd, &L->idx_q_proj, eng->bda_cur, cur_q8, eng->bda_b1, M, 0U, 1.0f);
                }
            }
            for (uint32_t m = 0; m < M; ++m) {
                uint32_t pt = pos + m;
                if (((pt + 1U) % kpool) == 0U) {
                    new_pools[n_new_pools] = pt / kpool;
                    new_ppos[n_new_pools]  = (int32_t)((pt / kpool) * kpool);
                    n_new_pools++;
                }
            }
        }
        sc_vk_cmd_barrier_compute(cmd);

        const bool has_idx = (kpool > 0U && L->idx_k_proj.bda && L->idx_q_proj.bda &&
                              (M > 1U || n_pool_total > top_k_pools));
        if (has_idx) {
            int32_t *qpos_bar = (int32_t *)(eng->bar_ctrl_ptr + 2560U);
            int32_t *maxp_bar = (int32_t *)(eng->bar_ctrl_ptr + 2624U);
            for (uint32_t m = 0; m < M; ++m) {
                qpos_bar[m] = (int32_t)(pos + m);
                maxp_bar[m] = (int32_t)((pos + m + 1U) / kpool) - 1;
            }
        } else if (M > 1U) {
            int32_t *qpos_bar = (int32_t *)(eng->bar_ctrl_ptr + 2560U);
            for (uint32_t m = 0; m < M; ++m) qpos_bar[m] = (int32_t)(pos + m);
        }

        /* Q Norm+IMRoPE in-place on interleaved [Q_256 | gate_256] (stride=512) */
        pc_rmsnorm_rope_t pr_q = {
            .in_bda = eng->bda_b0, .w_bda = L->attn_q_norm, .out_bda = eng->bda_b0, .pos_bda = 0,
            .n_heads = n_hq, .head_dim = hdim, .in_stride = hdim * 2U, .out_stride = hdim * 2U,
            .M = M, .flags = 3U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
            .rope_dim = hp->rope_dim, .pos0 = (int32_t)pos,
            .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
            .sec2 = (uint32_t)hp->rope_sections[2], .pad = 0U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_rmsnorm_rope, &pr_q, n_hq, M, 1U);

        /* K Norm+IMRoPE in-place in rb_k_cur */
        pc_rmsnorm_rope_t pr_k = pr_q;
        pr_k.in_bda = eng->rb_k_cur_bda; pr_k.w_bda = L->attn_k_norm; pr_k.out_bda = eng->rb_k_cur_bda;
        pr_k.n_heads = n_hkv; pr_k.in_stride = hdim; pr_k.out_stride = hdim;
        sc_vk_cmd_dispatch(cmd, &eng->p_rmsnorm_rope, &pr_k, n_hkv, M, 1U);

        if (n_new_pools > 0U) {
            uint32_t *pids_bar = (uint32_t *)(eng->bar_ctrl_ptr + 2048U);
            int32_t  *ppos_bar = (int32_t  *)(eng->bar_ctrl_ptr + 2304U);
            memcpy(pids_bar, new_pools, n_new_pools * sizeof(uint32_t));
            memcpy(ppos_bar, new_ppos,  n_new_pools * sizeof(int32_t));
            pc_qsa_idx_t pi0 = {
                .a_bda = qc->idx_raw_bda, .b_bda = qc->idx_pool_bda, .c_bda = L->idx_k_norm,
                .d_bda = eng->bar_ctrl_bda + 2048U, .e_bda = eng->bar_ctrl_bda + 2304U,
                .n_pool = n_new_pools, .top_k_pools = hp->idx_top_k / kpool, .max_sel = 2051U,
                .M = M, .mode = 0U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
                .rope_dim = hp->rope_dim,
                .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
                .sec2 = (uint32_t)hp->rope_sections[2]
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi0, n_new_pools, 1U, 1U);
        }
        /* Overlap Indexer Q Norm+IMRoPE (pi1 on bda_b1) with Q/K Norm+RoPE & Pool0 (disjoint buffers!) */
        pc_qsa_idx_t pi1 = {
            .a_bda = eng->bda_b1, .b_bda = L->idx_q_norm, .c_bda = eng->bar_ctrl_bda + 2560U,
            .n_pool = n_pool_total, .top_k_pools = top_k_pools, .max_sel = 2051U,
            .M = M, .mode = 1U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
            .rope_dim = hp->rope_dim,
            .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
            .sec2 = (uint32_t)hp->rope_sections[2]
        };
        if (has_idx && n_pool_total > top_k_pools) {
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi1, hp->idx_head_count, M, 1U);
        }
        sc_vk_cmd_barrier_compute(cmd);

        /* Direct GPU K/V quantize (F16 or Q8_0) & store into heap[0] KV cache + disjoint Indexer pass! */
        pc_kv_store_t pkv = {
            .k_src_bda = eng->rb_k_cur_bda,
            .v_src_bda = eng->rb_v_cur_bda,
            .k_dst_bda = qc->k_tbl_bda,
            .v_dst_bda = qc->v_tbl_bda,
            .hdim      = hdim,
            .n_hkv     = n_hkv,
            .pos       = pos,
            .M         = M,
            .kv_f16    = eng->cfg.kv_f16 ? 1U : 0U,
            .pad       = 0U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_kv_store, &pkv, hdim / 32U, M * n_hkv, 2U);

        /* Indexer scoring + Top-K selection (overlapped with KV store over non-aliasing buffers!) */
        bool use_sel = false;
        if (has_idx && n_pool_total > top_k_pools) {
            pc_qsa_idx_t pi2 = pi1;
            pi2.a_bda = eng->bda_b1; pi2.b_bda = qc->idx_pool_bda;
            pi2.c_bda = eng->bda_qsa_scores; pi2.d_bda = eng->bar_ctrl_bda + 2624U;
            pi2.mode  = 2U;
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi2, n_pool_total, M, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            pc_qsa_idx_t pi3 = pi1;
            pi3.a_bda = eng->bda_qsa_scores; pi3.b_bda = eng->bda_qsa_sel_cells;
            pi3.c_bda = eng->bda_qsa_sel_cnts; pi3.d_bda = eng->bar_ctrl_bda + 2560U;
            pi3.mode  = 3U;
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi3, 1U, M, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            use_sel = true;
        } else if (has_idx || M > 1U) {
            pc_qsa_idx_t pi3 = {
                .a_bda = eng->bda_qsa_scores, .b_bda = eng->bda_qsa_sel_cells,
                .c_bda = eng->bda_qsa_sel_cnts, .d_bda = eng->bar_ctrl_bda + 2560U,
                .n_pool = has_idx ? n_pool_total : 0U,
                .top_k_pools = has_idx ? top_k_pools : eng->max_ctx,
                .max_sel = 2051U, .M = M, .mode = 3U, .eps = hp->rms_eps,
                .theta_base = hp->rope_freq_base, .rope_dim = hp->rope_dim,
                .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
                .sec2 = (uint32_t)hp->rope_sections[2]
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi3, 1U, M, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            use_sel = true;
        } else {
            sc_vk_cmd_barrier_compute(cmd);
        }

        /* P1/P4-0b: GQA-Grouped Flash-Decoding + 12-CU aligned Split-K (2*24=48 WGs/M = 4*12 CUs, fits 1.5 MiB at M<=4) -> b2 */
        const bool use_split = ((pos + M) >= 128U) && (n_hq <= 16U) && (M <= SC_MAX_BATCH_GPU);
        const uint32_t n_splits = use_split ? 24U : 1U;
        pc_qsa_attn_t pa = {
            .q_bda            = eng->bda_b0,
            .gate_bda         = eng->bda_b0 + (uint64_t)hdim * 4ULL,
            .k_cache_bda      = qc->k_tbl_bda,
            .v_cache_bda      = qc->v_tbl_bda,
            .sel_cells_bda    = use_sel ? eng->bda_qsa_sel_cells : 0ULL,
            .sel_counts_bda   = use_sel ? eng->bda_qsa_sel_cnts  : 0ULL,
            .out_bda          = use_split ? eng->bda_qsa_split : eng->bda_b2,
            .n_heads_q        = n_hq,
            .n_heads_kv       = n_hkv,
            .max_sel          = 2051U,
            .dense_len        = pos + 1U,
            .q_head_stride    = hdim * 2U,
            .gate_head_stride = hdim * 2U,
            .scale            = 1.0f / sqrtf((float)hdim)
        };
        if (use_split) {
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_attn_split[eng->cfg.kv_f16 ? 0U : 1U], &pa, n_hkv, M, n_splits);
            sc_vk_cmd_barrier_compute(cmd);
            pa.k_cache_bda = eng->bda_qsa_split;
            pa.out_bda     = eng->bda_b2;
            pa.dense_len   = n_splits;
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_combine, &pa, n_hq, M, 1U);
        } else {
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_attn[eng->cfg.kv_f16 ? 0U : 1U], &pa, n_hq, M, 1U);
        }
        sc_vk_cmd_barrier_compute(cmd);

        /* attn_output: b2 -> out (deferred into cb_post_attn when use_post_cb) */
        if (!use_post_cb) {
            cmd_matvec(eng, cmd, &L->attn_output, eng->bda_b2, 0, eng->bda_out, M, 0U, 1.0f);
            cmd_attn_lora_o(eng, cmd, il, eng->bda_b2, eng->bda_out, M);
            if (eng->has_writer_overlay) {
                sc_vk_cmd_barrier_compute(cmd);
                cmd_writer_overlay(eng, cmd, eng->bda_out, M);
            }
            sc_vk_cmd_barrier_compute(cmd);
            cmd_ts_mark(eng, cmd, 5U);
        }
    }

    const uint64_t fseq = ++eng->tutti_seq;
    bool shexp_s0_done = false;
    bool gpu_wave_a_done = false;
    uint32_t q_ind = 8U + 2U * (il & 1U);

    if (use_post_cb) {
        vkCmdExecuteCommands(cmd, 1U, &eng->cb_post_attn[il][M - 1U]);
    } else {
        /* Fused HC Attn Combine + HC FFN Mix -> res_hc, cur (+ cur_q8), new FFN inject (3 dispatches, 2 barriers!) */
        cmd_hc_mix_ex(eng, cmd, eng->bda_res_hc, eng->bda_out, eng->bda_inject, L->hc_ffn_norm,
                      &L->hc_ffn_down_inj, NULL, &L->hc_ffn_up, eng->bda_cur, eng->bda_cur_q8, eng->bda_inject, M);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_ts_mark(eng, cmd, 6U);

        /* Fast coalesced Wave32 router matvec (65 GB/s!) -> Softmax + Top-K + shexp_gate (optional L+1 Lookahead) */
        const sc_gpu_layer_t *LN = use_sync_la ? &eng->layers[il + 1U] : NULL;
        const bool fast_la_hc = use_sync_la && !use_q4la &&
                                ((LN->hc_ffn_up.type == SC_TYPE_Q8_0 && LN->hc_ffn_up.is_q8_soa) ||
                                 (LN->hc_ffn_up.type == SC_TYPE_Q4_K && LN->hc_ffn_up.is_q4k_soa && M <= SC_MAX_BATCH_GPU)) &&
                                (hp->hc_low_rank == 256U) && ((D & 31U) == 0U) && (hc <= 4U) && (M <= SC_PF_SUB);
        cmd_matvec(eng, cmd, &L->ffn_gate_inp, eng->bda_cur, eng->bda_cur_q8,
                   use_sync_la ? eng->bda_b5 : eng->bda_b0, M, 0U, 1.0f);
        if (!draft_co && eng->cfg.toll_margin > 0.0f && il < eng->n_trunk) {
            const uint32_t ne_tl = layer_n_experts(eng, il);
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy cr = {
                use_sync_la ? eng->off_b5 : eng->off_b0,
                eng->rb_router_logits_off,
                (uint64_t)M * ne_tl * 4ULL
            };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->rb_slab.buffer, 1U, &cr);
            sc_vk_cmd_barrier_transfer_to_compute(cmd);
        }
        if (fast_la_hc) {
            const bool wd_q8 = mat_needs_q8_1(LN->hc_ffn_down_inj.type);
            pc_hc_t pc0 = { eng->bda_res_hc, LN->hc_ffn_norm, wd_q8 ? eng->bda_tmp_q8 : 0ULL,
                            eng->bda_b0, D, hc, M, wd_q8 ? 5U : 0U, hp->rms_eps, 0U };
            sc_vk_cmd_dispatch(cmd, &eng->p_hc, &pc0, hc * M, 1U, 1U);
        }
        sc_vk_cmd_barrier_compute(cmd);
        const bool router_signals = (!use_sync_la && !use_gpu_sched);
        pc_router_t prt = {
            .x_bda            = eng->bda_cur,
            .w_router_bda     = use_sync_la ? eng->bda_b5 : eng->bda_b0,
            .w_shexp_gate_bda = L->ffn_gate_inp_shexp,
            .out_ids_bda      = eng->rb_router_ids_bda,
            .out_weights_bda  = eng->rb_router_w_bda,
            .out_shexp_bda    = eng->rb_shexp_gate_bda,
            .K                = D,
            .n_experts        = layer_n_experts(eng, il),
            .top_k            = hp->n_experts_used,
            .M                = M,
            .weight_scale     = 1.0f,
            .pad              = 1U,
            .fence_bda        = router_signals ? eng->rb_fence_bda : 0ULL,
            .fence_cnt_bda    = router_signals ? eng->rb_fence_cnt_bda : 0ULL,
            .fence_seq        = router_signals ? fseq : 0ULL
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_router, &prt, M, 1U, 1U);
        if (use_sync_la) {
            if (use_q4la) {
                cmd_matvec(eng, cmd, &LN->ffn_gate_inp, eng->bda_cur, eng->bda_cur_q8, eng->bda_b4, M, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                cmd_q4la_predict(eng, cmd, il + 1U, eng->bda_res_hc, eng->bda_b5, eng->bda_b4,
                                 eng->rb_q4la_logits_bda, M, 0ULL, 0ULL, 0ULL);
            } else {
                const uint32_t la_bytes = SC_MAX_BATCH_GPU * 16U * 4U;
                if (fast_la_hc) {
                    const bool wd_q8 = mat_needs_q8_1(LN->hc_ffn_down_inj.type);
                    cmd_matvec_rows(eng, cmd, &LN->hc_ffn_down_inj, 0U, hp->hc_low_rank, eng->bda_b0,
                                    wd_q8 ? eng->bda_tmp_q8 : 0ULL, eng->bda_b1, M, 0U, 1.0f / (float)hc);
                    sc_vk_cmd_barrier_compute(cmd);
                    pc_hc_up_mix_t pum = {
                        .lo_bda = eng->bda_b1, .w_up_bda = LN->hc_ffn_up.bda, .xn_bda = eng->bda_b0,
                        .out_bda = eng->bda_b4, .out_q8_bda = 0ULL, .inject_bda = 0ULL,
                        .D = D, .hc = hc, .M = M, .lo_stride = hp->hc_low_rank
                    };
                    const sc_vk_pipeline_t *pup = (LN->hc_ffn_up.type == SC_TYPE_Q4_K)
                        ? &eng->p_hc_up_mix_q4k[m_spec_idx(M)]
                        : ((M <= SC_MAX_BATCH_GPU) ? &eng->p_hc_up_mix[m_spec_idx(M)] : &eng->p_hc_up_mix_pf);
                    sc_vk_cmd_dispatch(cmd, pup, &pum, D >> 5U, 1U, 1U);
                } else {
                    cmd_hc_mix(eng, cmd, eng->bda_res_hc, LN->hc_ffn_norm, &LN->hc_ffn_down_inj, NULL, &LN->hc_ffn_up,
                               eng->bda_b4, 0ULL, 0ULL, M);
                }
                sc_vk_cmd_barrier_compute(cmd);
                cmd_matvec(eng, cmd, &LN->ffn_gate_inp, eng->bda_b4, 0ULL, eng->bda_b5, M, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                pc_router_t prt_la = {
                    .x_bda            = eng->bda_b4,
                    .w_router_bda     = eng->bda_b5,
                    .w_shexp_gate_bda = 0ULL,
                    .out_ids_bda      = eng->rb_router_ids_bda + la_bytes,
                    .out_weights_bda  = eng->rb_router_w_bda   + la_bytes,
                    .out_shexp_bda    = 0ULL,
                    .K                = D,
                    .n_experts        = layer_n_experts(eng, il + 1U),
                    .top_k            = hp->n_experts_used,
                    .M                = M,
                    .weight_scale     = 1.0f,
                    .pad              = 1U,
                    .fence_bda        = use_gpu_sched ? 0ULL : eng->rb_fence_bda,
                    .fence_cnt_bda    = use_gpu_sched ? 0ULL : eng->rb_fence_cnt_bda,
                    .fence_seq        = use_gpu_sched ? 0ULL : fseq
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_router, &prt_la, M, 1U, 1U);
            }
        }
        cmd_ts_mark(eng, cmd, 7U);
        if (use_gpu_sched) cmd_barrier_compute_to_all(cmd);
    }

    if (use_gpu_sched) {
        /* P6-3: GPU-Driven Cached MoE Scheduler + Indirect Wave A (zero CPU round-trip for hits + shexp!) */
        cmd_ts_reset_range(eng, cmd, q_ind, 2U);
        cmd_ts_mark(eng, cmd, q_ind);
        cmd_barrier_host_to_gpu(cmd);
        pc_moe_sched_t pms = {
            .cfg_bda   = eng->bar_moe_sched_cfg_bda + (uint64_t)il * sizeof(sc_moe_sched_cfg_t),
            .fence_bda = eng->rb_fence_bda,
            .fence_seq = fseq,
            .M         = M,
            .pad       = 0U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_sched, &pms, 1U, 1U, 1U);
        if (use_async_la) {
            const sc_gpu_layer_t *LN = &eng->layers[il + 1U];
            cmd_matvec(eng, cmd, &LN->ffn_gate_inp, eng->bda_cur, eng->bda_cur_q8, eng->bda_b5, M, 0U, 1.0f);
        }
        sc_vk_cmd_barrier_compute_to_indirect(cmd);
        if (use_async_la) {
            if (use_q4la) {
                cmd_q4la_predict(eng, cmd, il + 1U, eng->bda_res_hc, eng->bda_b0, eng->bda_b5,
                                 eng->rb_q4la_logits_bda, M, eng->rb_la_fence_bda, eng->rb_la_fence_cnt_bda, fseq);
            } else {
                const uint32_t la_bytes = SC_MAX_BATCH_GPU * 16U * 4U;
                pc_router_t prt_la = {
                    .x_bda            = eng->bda_cur,
                    .w_router_bda     = eng->bda_b5,
                    .w_shexp_gate_bda = 0ULL,
                    .out_ids_bda      = eng->rb_router_ids_bda + la_bytes,
                    .out_weights_bda  = eng->rb_router_w_bda   + la_bytes,
                    .out_shexp_bda    = 0ULL,
                    .K                = D,
                    .n_experts        = layer_n_experts(eng, il + 1U),
                    .top_k            = hp->n_experts_used,
                    .M                = M,
                    .weight_scale     = 1.0f,
                    .pad              = 1U,
                    .fence_bda        = eng->rb_la_fence_bda,
                    .fence_cnt_bda    = eng->rb_la_fence_cnt_bda,
                    .fence_seq        = fseq
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_router, &prt_la, M, 1U, 1U);
            }
        }
        vkCmdExecuteCommands(cmd, 1U, &eng->cb_wave_a_ind[il][M - 1U]);
        cmd_ts_mark(eng, cmd, q_ind + 1U);
        gpu_wave_a_done = true;
    } else if (L->ffn_gate_shexp.bda != 0ULL) {
        /* P6-0 fallback: Overlap Phase-A shared-expert Stage 0 */
        const uint32_t Fsh = hp->shared_ff_dim;
        const uint32_t F   = hp->moe_ff_dim;
        const uint64_t inter_slot_stride = (uint64_t)SC_MAX_BATCH_GPU * (F > 512U ? F : 512U) * 4ULL;
        const VkDeviceAddress shexp_inter_bda = eng->bda_moe_inter + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_slot_stride;
        const int sh_ec = shexp_fused_ec(L);
        if (sh_ec >= 0) {
            const sc_vk_pipeline_t *ps0 = &eng->p_moe_swiglu[sh_ec][0][m_spec_idx(M)];
            uint32_t srpw0 = 64U / (ps0->subgroup_size ? ps0->subgroup_size : 32U);
            pc_moe_swiglu_t pc = {
                .gate_bda = L->ffn_gate_shexp.bda, .up_bda = L->ffn_up_shexp.bda, .down_bda = L->ffn_down_shexp.bda,
                .x_q8_bda = eng->bda_cur_q8, .out_bda = shexp_inter_bda,
                .hidden = D, .ff_dim = Fsh, .M = M, .accum = 0U,
                .rw = { 1.0f, 1.0f, 1.0f, 1.0f }
            };
            sc_vk_cmd_dispatch(cmd, ps0, &pc, (Fsh + srpw0 - 1U) / srpw0, 1U, 1U);
        } else {
            cmd_matvec(eng, cmd, &L->ffn_gate_shexp, eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_g, M, 0U, 1.0f);
            cmd_matvec(eng, cmd, &L->ffn_up_shexp,   eng->bda_cur, eng->bda_cur_q8, eng->bda_shexp_u, M, 0U, 1.0f);
        }
        shexp_s0_done = true;
    }

    uint64_t vr = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
    if (gpu_wave_a_done) comp_wait_tutti(eng, fseq, vr);
    else                 comp_wait(eng, vr);
    finish_open_promo_gpu(eng);
    reap_flush_pending(eng);
    if (eng->cfg.enable_profile && !gpu_wave_a_done) {
        collect_prev_moe_ts(eng, has_prev_moe_ts, prev_moe_ts_pairs, has_prev_ind_ts, prev_ind_ts_q0);
        if (L->has_ple && has_ple_pending) eng->prof_ple_ms += ts_delta_ms(eng, 2U, 3U);
        eng->prof_hc_ms += ts_delta_ms(eng, 3U, 4U);
        if (is_recr) eng->prof_deltanet_ms += ts_delta_ms(eng, 4U, 5U);
        else         eng->prof_qsa_ms      += ts_delta_ms(eng, 4U, 5U);
        eng->prof_hc_ms     += ts_delta_ms(eng, 5U, 6U);
        eng->prof_router_ms += ts_delta_ms(eng, 6U, 7U);
    }

    /* ---- Phase B: Router Readback + Tail Pruning + S3-FIFO Lookup + IoRing Overlap ---- */
    const uint32_t top_k = hp->n_experts_used;
    uint32_t top_ids[SC_MAX_BATCH_GPU][16];
    float    top_w[SC_MAX_BATCH_GPU][16];
    float    shexp_g[SC_MAX_BATCH_GPU];
    uint32_t pf_ids[SC_MAX_BATCH_GPU][16];
    float    pf_w[SC_MAX_BATCH_GPU][16];
    if (use_sync_la && !use_q4la) {
        const uint32_t la_off = SC_MAX_BATCH_GPU * 16U;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                pf_ids[m][k] = eng->rb_router_ids[la_off + m * top_k + k];
                pf_w[m][k]   = eng->rb_router_w[la_off + m * top_k + k];
            }
        }
    }
    for (uint32_t m = 0; m < M; ++m) {
        shexp_g[m] = eng->rb_shexp_gate[m];
        for (uint32_t k = 0; k < top_k; ++k) {
            top_ids[m][k] = eng->rb_router_ids[m * top_k + k];
            top_w[m][k]   = eng->rb_router_w[m * top_k + k];
        }
    }

    /* Update multi-rank Markov transition table from previous layer -> ALL top_k experts of this layer */
    if (!draft_co && eng->markov && io_prev_top0_exp && *io_prev_top0_exp < SC_N_EXPERTS && il > 0U && il < eng->n_trunk) {
        markov_observe(eng, il - 1U, *io_prev_top0_exp);
        for (uint32_t k = 0; k < top_k; ++k) {
            markov_update(eng, il - 1U, *io_prev_top0_exp, top_ids[0][k]);
        }
    }
    if (io_prev_top0_exp) *io_prev_top0_exp = top_ids[0][0];

    /* P5-2 / P6-4 Opt-in ACE Token-Adaptive Expert Skipping + Phase 6 Cache-Aware Tail Pruning */
    if (!draft_co &&
        ((eng->cfg.ace_thresh > 0.0f && il < eng->n_trunk) ||
         (eng->cfg.mtp_ace_thresh > 0.0f && il >= eng->n_trunk && il == hp->n_layers - 1U))) {
        for (uint32_t m = 0; m < M; ++m) {
            apply_ace_skip_token(eng, il, top_k, top_ids[m], top_w[m]);
        }
    }
    if (!draft_co && eng->cfg.toll_margin > 0.0f && il < eng->n_trunk) {
        const uint32_t ne_tl = layer_n_experts(eng, il);
        for (uint32_t m = 0U; m < M; ++m) {
            apply_toll_route_token(eng, cl, ne_tl, top_k,
                                   eng->rb_router_logits + (size_t)m * ne_tl,
                                   top_ids[m], top_w[m]);
        }
    }
    if (!draft_co && eng->cfg.prune_miss_thresh > 0.0f && top_k >= 8U) {
        for (uint32_t m = 0; m < M; ++m) {
            bool pruned_any = false;
            for (uint32_t k = top_k - 2U; k < top_k; ++k) {
                uint32_t eid = top_ids[m][k];
                if (top_w[m][k] > 0.0f && !eng->in_cache[cl][eid] && top_w[m][k] < eng->cfg.prune_miss_thresh) {
                    top_w[m][k] = 0.0f;
                    pruned_any = true;
                    eng->experts_pruned++;
                }
            }
            if (pruned_any) {
                float wsum = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) wsum += top_w[m][k];
                if (wsum > 0.0f) {
                    float inv = 1.0f / wsum;
                    for (uint32_t k = 0; k < top_k; ++k) top_w[m][k] *= inv;
                }
            }
        }
    }
    if (draft_co) {
        for (uint32_t m = 0U; m < M; ++m) {
            float wsum = 0.0f;
            for (uint32_t k = 0U; k < top_k; ++k) {
                uint32_t eid = top_ids[m][k];
                if (top_w[m][k] > 0.0f && sc_cache_is_gpu_hit(eng->cache, cl, eid, NULL)) {
                    wsum += top_w[m][k];
                } else {
                    top_w[m][k] = 0.0f;
                }
            }
            if (wsum > 0.0f) {
                float inv = 1.0f / wsum;
                for (uint32_t k = 0U; k < top_k; ++k) top_w[m][k] *= inv;
            }
        }
    }

    /* Deduplicate active routed experts across M = 1..4 tokens & record canonical rank -> u map */
    sc_active_exp_t act[SC_MAX_BATCH_GPU * 16U];
    uint32_t tok_exp_u[SC_MAX_BATCH_GPU][16];
    uint32_t n_act = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < top_k; ++k) {
            tok_exp_u[m][k] = UINT32_MAX;
            if (top_w[m][k] <= 0.0f) continue;
            uint32_t eid = top_ids[m][k];
            uint32_t found = UINT32_MAX;
            for (uint32_t u = 0; u < n_act; ++u) {
                if (act[u].eid == eid) { found = u; break; }
            }
            if (found == UINT32_MAX) {
                found = n_act++;
                sc_active_exp_t *a = &act[found];
                memset(a, 0, sizeof(*a));
                a->eid    = eid;
                a->only_m = m;
                a->n_toks = 1U;
                a->rw[m]  = top_w[m][k];
            } else {
                act[found].rw[m] += top_w[m][k];
                act[found].n_toks++;
            }
            tok_exp_u[m][k] = found;
        }
    }

    bool st_used[SC_STAGING_EXP_SLOTS];
    memset(st_used, 0, sizeof(st_used));
    for (uint32_t p = 0; p < eng->pf_count; ++p) {
        if (eng->pf_inflight[p].active) st_used[eng->pf_inflight[p].st_slot] = true;
    }

    /* Non-blocking reap so already-completed prefetches jump directly into Wave A (0 MoE_IO wait!) */
    if (eng->pf_count > 0U) {
        uint64_t bg_tags[40];
        int bg_got = sc_io_poll_completions(eng->io, bg_tags, 40U, 0U);
        for (int g = 0; g < bg_got; ++g) handle_bg_io_tag(eng, bg_tags[g]);
    }

    const bool is_mtp_q4k = (eng->mtp_pool_c_q4k && il == hp->n_layers - 1U);
    uint32_t n_miss_io = 0;
    uint32_t n_io_submitted = 0;
    uint32_t miss_submit_u[SC_MAX_ACTIVE_EXPS], n_miss_submit = 0U;
    for (uint32_t u = 0; u < n_act; ++u) {
        sc_active_exp_t *a = &act[u];
        for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) {
            a->loc[p] = eng->gguf->expert_loc[il][a->eid][p];
        }
        if (draft_co) {
            if (!sc_cache_is_gpu_hit(eng->cache, cl, a->eid, &a->cslot)) continue;
            if (is_mtp_q4k) {
                for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) a->loc[p].logical_len = 589824U;
            } else if (eng->in_cache_q2k[cl][a->eid] != 0U) {
                a->is_q2k = true;
                for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) a->loc[p].logical_len = shadow_proj_len(eng, &a->loc[p]);
            }
            sc_cache_pin(eng->cache, cl, a->eid);
            a->is_hit_gpu = true;
            continue;
        }
        eng->total_expert_lookups++;
        eng->exp_freq[cl][a->eid] += a->n_toks;

        /* Check if Markov prefetch already issued/completed this expert for this layer */
        bool matched_pf = false;
        for (uint32_t p = 0; p < eng->pf_count; ++p) {
            sc_markov_pf_t *pf = &eng->pf_inflight[p];
            if (pf->active && pf->layer == il && pf->eid == a->eid) {
                bool force_b = (eng->pool_b_q3s && sc_cache_pool_for_layer(cl) == SC_POOL_B);
                if (pf->is_q2k && !force_b && eng->cfg.hobbit_full_thresh > 0.0f) {
                    float max_rw = 0.0f;
                    for (uint32_t m = 0U; m < M; ++m) if (a->rw[m] > max_rw) max_rw = a->rw[m];
                    if (max_rw >= eng->cfg.hobbit_full_thresh) continue;
                }
                a->is_miss_io = true;
                a->io_done    = pf->completed;
                a->st_slot    = pf->st_slot;
                a->io_tag     = pf->io_tag;
                a->is_q2k     = pf->is_q2k;
                a->from_soa   = pf->from_soa;
                memcpy(a->loc, pf->loc, sizeof(a->loc));
                memcpy(a->data_off, pf->data_off, sizeof(a->data_off));
                pf->active    = false; /* ownership transferred */
                if (pf->is_lookahead) eng->la_pf_hits++;
                if (pf->is_q4la) {
                    eng->q4la_pf_hits++;
                    sc_q4la_cb_record(&eng->q4la_cb, 1U, 0U);
                }
                if (!pf->is_lookahead) {
                    eng->markov_pf_hits++;
                    if (pf->is_l2) eng->markov_l2_hits++;
                    markov_gate_record(eng, true);
                }
                if (!a->io_done) n_miss_io++;
                matched_pf = true;
                break;
            }
        }
        if (matched_pf) continue;

        /* S3-FIFO lookup */
        if (sc_cache_lookup(eng->cache, cl, a->eid, &a->cslot)) {
            if (is_mtp_q4k) {
                for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) a->loc[p].logical_len = 589824U;
            } else if (eng->in_cache_q2k[cl][a->eid] != 0U) {
                a->is_q2k = true;
                for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) a->loc[p].logical_len = shadow_proj_len(eng, &a->loc[p]);
            }
            if (a->cslot.tier == SC_TIER_1A || a->cslot.tier == SC_TIER_1B) {
                sc_cache_pin(eng->cache, cl, a->eid);
                a->is_hit_gpu = true;
            } else {
                /* Tier-2 Host RAM hit: defer AVX2 sc_stream_copy into staging to overlap with Wave A GPU compute */
                uint32_t s = alloc_staging_slot_or_reclaim(eng, st_used, act, n_act);
                if (s == UINT32_MAX) return -14;
                st_used[s] = true;
                a->st_slot = s;
                a->is_hit_t2 = true;
            }
        } else {
            miss_submit_u[n_miss_submit++] = u;
        }
    }

    /* M4: Sort NVMe misses by ascending eid (= strictly ascending Shard-1 file offset) before IoRing submit */
    for (uint32_t i = 1U; i < n_miss_submit; ++i) {
        uint32_t key_u   = miss_submit_u[i];
        uint32_t key_eid = act[key_u].eid;
        uint32_t j = i;
        while (j > 0U && act[miss_submit_u[j - 1U]].eid > key_eid) {
            miss_submit_u[j] = miss_submit_u[j - 1U];
            --j;
        }
        miss_submit_u[j] = key_u;
    }
    for (uint32_t i = 0U; i < n_miss_submit; ++i) {
        sc_active_exp_t *a = &act[miss_submit_u[i]];
        uint32_t s = alloc_staging_slot_or_reclaim(eng, st_used, act, n_act);
        if (s == UINT32_MAX) return -14;
        st_used[s] = true;
        a->st_slot = s;
        a->io_tag  = ++eng->io_tag_seq;
        bool use_q2k = eng->has_hobbit && (il < eng->n_trunk) &&
                       (eng->hobbit_off[a->eid & 1U][il][a->eid] != UINT64_MAX);
        bool force_b = use_q2k && eng->pool_b_q3s && (sc_cache_pool_for_layer(cl) == SC_POOL_B);
        if (use_q2k && !force_b && eng->cfg.hobbit_full_thresh > 0.0f) {
            float max_rw = 0.0f;
            for (uint32_t m = 0U; m < M; ++m) {
                if (a->rw[m] > max_rw) max_rw = a->rw[m];
            }
            if (max_rw >= eng->cfg.hobbit_full_thresh) use_q2k = false;
        }
        a->is_q2k   = use_q2k;
        a->from_soa = eng_expert_is_soa_stripe(eng, il, a->eid, use_q2k);
        uint32_t orig_len = a->loc[0].logical_len + a->loc[1].logical_len + a->loc[2].logical_len;
        bool did_split = false;
        uint64_t tag_gu = a->io_tag;
        uint64_t tag_d  = eng->cfg.split_proj_io ? (eng->io_tag_seq + 1ULL) : 0ULL;
        if (eng_submit_expert_io_split(eng, il, a->eid, a->loc, a->data_off, s,
                                       tag_gu, tag_d, use_q2k, &did_split) != SC_IO_OK) {
            return -11;
        }
        if (did_split) {
            eng->io_tag_seq = tag_d;
            a->split_io   = true;
            a->io_tag_d   = tag_d;
            a->io_gu_done = false;
            a->io_d_done  = false;
        }
        if (use_q2k) {
            uint32_t q2_len = a->loc[0].logical_len + a->loc[1].logical_len + a->loc[2].logical_len;
            eng->hobbit_q2k_loads++;
            if (orig_len > q2_len) eng->hobbit_saved_bytes += (uint64_t)(orig_len - q2_len);
        }
        a->is_miss_io = true;
        a->io_done    = false;
        n_miss_io++;
        n_io_submitted++;
    }
    if (!draft_co) {
        if (il < eng->n_trunk) {
            eng->step_act_exps  += n_act;
            eng->step_miss_exps += n_miss_io;
            if (eng->markov && il + 1U < eng->n_trunk && n_act > 0U && top_ids[0][0] < SC_N_EXPERTS) {
                const sc_markov_entry_t *me = &eng->markov[il * SC_N_EXPERTS + top_ids[0][0]];
                if (me->obs >= 2U && me->exp[0] < SC_N_EXPERTS && (uint32_t)me->cnt[0] * 2U >= me->obs) {
                    eng->step_mk_checked++;
                    if (!eng->in_cache[cache_layer_id(eng, il + 1U)][me->exp[0]]) {
                        eng->step_mk_uncached++;
                    }
                }
            }
        } else {
            eng->last_mtp_miss_rate = (n_act > 0U) ? ((float)n_miss_io / (float)n_act) : 0.0f;
        }
    }

    /* Submit high-confidence L+1 Residual-Lookahead (+ Markov fallback) prefetches early when current layer QD is low */
    const bool do_markov_pf = !draft_co && (eng->markov_active || use_async_la || use_q4la) && (il + 1U < eng->n_trunk);
    bool pf_early_done = false;
    const uint32_t early_qd_cap = use_async_la ? 1U : 2U;
    if (do_markov_pf && n_miss_io <= early_qd_cap) {
        if (use_q4la) {
            bool la_ready = use_sync_la || (use_async_la && eng->rb_la_fence_ptr && *eng->rb_la_fence_ptr >= fseq);
            if (la_ready) {
                if (use_async_la) _ReadBarrier();
                n_io_submitted += q4la_select_and_submit_prefetches(eng, il, M, eng->rb_q4la_logits, n_miss_io, st_used, false);
                pf_early_done = true;
            }
        } else {
            bool la_ready = use_sync_la || (use_async_la && try_read_async_la(eng, M, top_k, fseq, pf_ids, pf_w));
            if (!use_async_la || la_ready) {
                uint32_t pf_s = submit_next_layer_prefetches(
                    eng, il, M, top_k, top_ids, pf_ids, pf_w, la_ready, n_miss_io, st_used, SC_PF_PER_LAYER);
                n_io_submitted += pf_s;
                pf_early_done = true;
            }
        }
    }

    /* Flush all NVMe miss (+ early L+1 prefetch) SQEs BEFORE GPU starts Shared + Hit Experts! */
    if (n_io_submitted > 0U) {
        if (sc_io_flush(eng->io) != SC_IO_OK) return -12;
    }
    if (eng->cfg.enable_profile && gpu_wave_a_done) {
        collect_prev_moe_ts(eng, has_prev_moe_ts, prev_moe_ts_pairs, has_prev_ind_ts, prev_ind_ts_q0);
        if (L->has_ple && has_ple_pending) eng->prof_ple_ms += ts_delta_ms(eng, 2U, 3U);
        eng->prof_hc_ms += ts_delta_ms(eng, 3U, 4U);
        if (is_recr) eng->prof_deltanet_ms += ts_delta_ms(eng, 4U, 5U);
        else         eng->prof_qsa_ms      += ts_delta_ms(eng, 4U, 5U);
        eng->prof_hc_ms     += ts_delta_ms(eng, 5U, 6U);
        eng->prof_router_ms += ts_delta_ms(eng, 6U, 7U);
    }

    const uint32_t exp_class = is_mtp_q4k ? 3U : exp_class_for_types(
        eng->gguf->expert_loc[il][0][SC_EXP_GATE].ggml_type,
        eng->gguf->expert_loc[il][0][SC_EXP_DOWN].ggml_type);

    /* ---- Wave A: Batched Zero-Inter-Expert-Barrier Shared + All GPU-Ready Experts IN PARALLEL with T2 Copy & NVMe ---- */
    uint32_t wave_a_list[SC_MAX_ACTIVE_EXPS], n_wave_a = 0U;
    uint32_t t2_list[SC_MAX_ACTIVE_EXPS],     n_t2     = 0U;
    for (uint32_t u = 0; u < n_act; ++u) {
        const sc_active_exp_t *a = &act[u];
        if ((!gpu_wave_a_done && a->is_hit_gpu) || (a->is_miss_io && a->io_done)) {
            wave_a_list[n_wave_a++] = u;
            if (act[u].is_miss_io) { act[u].stg0_done = true; act[u].stg1_done = true; }
        } else if (a->is_hit_t2) {
            t2_list[n_t2++] = u;
        }
    }
    const bool do_shexp_host = !gpu_wave_a_done && (L->ffn_gate_shexp.bda != 0ULL);
    if (!gpu_wave_a_done && n_wave_a == 0U && !do_shexp_host && n_t2 > 0U) {
        for (uint32_t ti = 0U; ti < n_t2; ++ti) {
            const sc_active_exp_t *a = &act[t2_list[ti]];
            if (a->cslot.host_ptr) {
                uint32_t cb = a->is_q2k ? (a->loc[0].logical_len + a->loc[1].logical_len + a->loc[2].logical_len)
                                        : eng->pool_slot_bytes[a->cslot.pool];
                promo_pool_wait_dst(&eng->promo_pool, a->cslot.host_ptr);
                promo_pool_sync_copy(&eng->promo_pool, staging_slot_ptr(eng, a->st_slot),
                                     a->cslot.host_ptr, cb);
            }
            wave_a_list[n_wave_a++] = t2_list[ti];
        }
        n_t2 = 0U;
    }

    const bool has_wave_a   = (n_wave_a > 0U) || do_shexp_host;
    const bool has_followup = (n_t2 > 0U) || (n_miss_io > 0U);
    uint32_t   moe_ts_pairs = 0U;
    cmd = VK_NULL_HANDLE;

    sc_pending_promo_t promos[SC_MAX_BATCH_GPU * 16U];
    uint32_t n_promos = 0U;
    bool     early_misses_done = false;

    if (!has_followup) {
        cmd = comp_begin(eng);
        latch_pending_xfer(eng, cmd);
        cmd_ts_reset_begin(eng, cmd, 8U);
        cmd_ts_mark(eng, cmd, 0U);
        cmd_barrier_host_to_gpu(cmd);
        if (has_wave_a) {
            cmd_dispatch_expert_batch(eng, cmd, cl, exp_class, act, wave_a_list, n_wave_a, M,
                                      do_shexp_host, shexp_s0_done, L, shexp_is_q8, shexp_g);
        }
    } else {
        if (has_wave_a) {
            /* Submit Wave A now (ZERO CPU wait!) so GPU computes hits+shexp WHILE CPU streams T2->staging & NVMe streams misses! */
            cmd = comp_begin(eng);
            latch_pending_xfer(eng, cmd);
            uint32_t q0 = 16U + 2U * moe_ts_pairs;
            cmd_ts_reset_range(eng, cmd, q0, 2U);
            cmd_ts_mark(eng, cmd, q0);
            cmd_barrier_host_to_gpu(cmd);
            cmd_dispatch_expert_batch(eng, cmd, cl, exp_class, act, wave_a_list, n_wave_a, M,
                                      do_shexp_host, shexp_s0_done, L, shexp_is_q8, shexp_g);
            cmd_ts_mark(eng, cmd, q0 + 1U);
            (void)comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            moe_ts_pairs++;
            cmd = VK_NULL_HANDLE;
        }
        /* DF-4 Mod #1: Hide DFlash2 context fusion (fc + hidden_norm + 5L K/V) inside L36-39 MoE_IO wait! */
        if (eng->df2_loaded && eng->df2_taps_ready && !eng->draft_cache_only &&
            n_miss_io > 0U && eng->df2.kv_pos == eng->df2_prep_pos) {
            VkCommandBuffer pcmd = comp_begin(eng);
            cmd_barrier_compute_to_all(pcmd);
            if (sc_df2_vk_cmd_prepare_context_planar(&eng->df2, pcmd, eng->bda_df2_taps,
                                                     SC_SPEC_MAX_VERIFY_M, eng->df2_prep_m,
                                                     eng->df2_prep_pos) == 0) {
                cmd_barrier_compute_to_all(pcmd);
                (void)comp_submit(eng, pcmd, VK_NULL_HANDLE, 0);
                eng->df2_taps_ready = false;
                eng->df2_prep_valid = true;
                eng->df2_prep_overlaps++;
            } else {
                sc_vk_cmd_free_one(&eng->vk, false, pcmd);
            }
        }

        uint32_t remain_io = n_miss_io;
        if (n_t2 > 0U) {
            for (uint32_t ti = 0U; ti < n_t2; ++ti) {
                const sc_active_exp_t *a = &act[t2_list[ti]];
                if (a->cslot.host_ptr) {
                    uint32_t cb = a->is_q2k ? (a->loc[0].logical_len + a->loc[1].logical_len + a->loc[2].logical_len)
                                            : eng->pool_slot_bytes[a->cslot.pool];
                    promo_pool_wait_dst(&eng->promo_pool, a->cslot.host_ptr);
                    promo_pool_sync_copy(&eng->promo_pool, staging_slot_ptr(eng, a->st_slot),
                                         a->cslot.host_ptr, cb);
                }
            }

            uint32_t full_list[SC_MAX_ACTIVE_EXPS], n_full = 0U;
            uint32_t s0_list[SC_MAX_ACTIVE_EXPS],   n_s0   = 0U;
            uint32_t s1_list[SC_MAX_ACTIVE_EXPS],   n_s1   = 0U;
            for (uint32_t ti = 0U; ti < n_t2; ++ti) full_list[n_full++] = t2_list[ti];
            if (remain_io > 0U) {
                uint64_t done_tags[40];
                int32_t  done_st[40];
                int got2 = sc_io_poll_completions_ex(eng->io, done_tags, done_st, 40U, 0U, 0U);
                for (int g = 0; g < got2; ++g) {
                    if (done_st[g] != SC_IO_OK) return -13;
                    match_layer_io_tag(eng, act, n_act, done_tags[g], &remain_io);
                }
                collect_io_ready_lists(act, n_act, full_list, &n_full, s0_list, &n_s0, s1_list, &n_s1);
            }
            cmd = comp_begin(eng);
            latch_pending_xfer(eng, cmd);
            uint32_t desc_cur = 0U;
            if (remain_io > 0U) {
                bool use_ts = (moe_ts_pairs < SC_MOE_TS_MAX_PAIRS);
                uint32_t q0 = 16U + 2U * moe_ts_pairs;
                if (use_ts) { cmd_ts_reset_range(eng, cmd, q0, 2U); cmd_ts_mark(eng, cmd, q0); }
                cmd_barrier_host_to_gpu(cmd);
                if (is_mtp_q4k && n_full > 0U && !cmd_requant_mtp_batch_gpu(eng, cmd, act, full_list, n_full, st_used)) return -14;
                if (n_s1 > 0U) {
                    sc_vk_cmd_barrier_compute(cmd);
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, s1_list, n_s1, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 2U);
                    desc_cur += n_s1;
                }
                if (n_full > 0U) {
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, full_list, n_full, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 0U);
                    desc_cur += n_full;
                }
                if (n_s0 > 0U) {
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, s0_list, n_s0, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 1U);
                }
                if (use_ts) { cmd_ts_mark(eng, cmd, q0 + 1U); moe_ts_pairs++; }
                (void)comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                cmd = VK_NULL_HANDLE;
            } else {
                cmd_ts_reset_begin(eng, cmd, 8U);
                cmd_ts_mark(eng, cmd, 0U);
                cmd_barrier_host_to_gpu(cmd);
                if (is_mtp_q4k && n_full > 0U && !cmd_requant_mtp_batch_gpu(eng, cmd, act, full_list, n_full, st_used)) return -14;
                if (n_s1 > 0U) {
                    sc_vk_cmd_barrier_compute(cmd);
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, s1_list, n_s1, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 2U);
                    desc_cur += n_s1;
                }
                if (n_full > 0U) {
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, full_list, n_full, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 0U);
                }
            }
        }

        /* Overlap S3-FIFO miss planning + T1B->T2 CPU copies with in-flight NVMe/Wave A instead of idling GPU! */
        if (remain_io > 0U && !is_mtp_q4k) {
            double pt_early = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            for (uint32_t u = 0; u < n_act; ++u) {
                const sc_active_exp_t *a = &act[u];
                if (!a->is_miss_io) continue;
                if (save_ckpts && a->rw[0] == 0.0f && a->rw[1] == 0.0f) continue;
                append_miss_promo(eng, cl, a, false, promos, &n_promos);
            }
            run_promo_t1bt2_cpu_safe(eng, promos, n_promos);
            early_misses_done = true;
            if (eng->cfg.enable_profile) eng->prof_promo_ms += now_ms(eng) - pt_early;
        }

        /* ---- Wave B: Poll IoRing CQ & Queue Remaining Misses in Zero-Wait Overlapped Passes ---- */
        while (remain_io > 0U) {
            double io_t0 = now_ms(eng);
            uint64_t done_tags[40];
            int32_t  done_st[40];
            uint32_t wait_min = 1U;
            if (eng->has_expert_stripe || eng->has_hobbit) {
                uint32_t n_even = 0U, n_odd = 0U;
                bool any_split = false;
                for (uint32_t u = 0U; u < n_act; ++u) {
                    if (act[u].is_miss_io && !act[u].io_done) {
                        if (act[u].split_io) any_split = true;
                        if (act[u].eid & 1U) n_odd++;
                        else                 n_even++;
                    }
                }
                if (!any_split && n_even > 0U && n_odd > 0U) wait_min = 2U;
            }
            int got = sc_io_poll_completions_ex(eng->io, done_tags, done_st, 40U, wait_min, INFINITE);
            eng->prof_moe_io_ms += now_ms(eng) - io_t0;
            if (got <= 0) return -13;

            uint32_t full_list[SC_MAX_ACTIVE_EXPS], n_full = 0U;
            uint32_t s0_list[SC_MAX_ACTIVE_EXPS],   n_s0   = 0U;
            uint32_t s1_list[SC_MAX_ACTIVE_EXPS],   n_s1   = 0U;
            for (int g = 0; g < got; ++g) {
                if (done_st[g] != SC_IO_OK) return -13;
                match_layer_io_tag(eng, act, n_act, done_tags[g], &remain_io);
            }
            collect_io_ready_lists(act, n_act, full_list, &n_full, s0_list, &n_s0, s1_list, &n_s1);
            if (n_full == 0U && n_s0 == 0U && n_s1 == 0U) continue;

            cmd = comp_begin(eng);
            latch_pending_xfer(eng, cmd);
            uint32_t desc_cur = 0U;
            if (remain_io > 0U) {
                bool use_ts = (moe_ts_pairs < SC_MOE_TS_MAX_PAIRS);
                uint32_t q0 = 16U + 2U * moe_ts_pairs;
                if (use_ts) { cmd_ts_reset_range(eng, cmd, q0, 2U); cmd_ts_mark(eng, cmd, q0); }
                cmd_barrier_host_to_gpu(cmd);
                if (is_mtp_q4k && n_full > 0U && !cmd_requant_mtp_batch_gpu(eng, cmd, act, full_list, n_full, st_used)) return -14;
                if (n_s1 > 0U) {
                    sc_vk_cmd_barrier_compute(cmd);
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, s1_list, n_s1, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 2U);
                    desc_cur += n_s1;
                }
                if (n_full > 0U) {
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, full_list, n_full, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 0U);
                    desc_cur += n_full;
                }
                if (n_s0 > 0U) {
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, s0_list, n_s0, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 1U);
                }
                if (use_ts) { cmd_ts_mark(eng, cmd, q0 + 1U); moe_ts_pairs++; }
                (void)comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                cmd = VK_NULL_HANDLE;
            } else {
                cmd_ts_reset_begin(eng, cmd, 8U);
                cmd_ts_mark(eng, cmd, 0U);
                cmd_barrier_host_to_gpu(cmd);
                if (is_mtp_q4k && n_full > 0U && !cmd_requant_mtp_batch_gpu(eng, cmd, act, full_list, n_full, st_used)) return -14;
                if (n_s1 > 0U) {
                    sc_vk_cmd_barrier_compute(cmd);
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, s1_list, n_s1, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 2U);
                    desc_cur += n_s1;
                }
                if (n_full > 0U) {
                    cmd_dispatch_expert_batch_ex(eng, cmd, cl, exp_class, act, full_list, n_full, M,
                                                 false, false, L, shexp_is_q8, shexp_g, desc_cur, 0U);
                }
            }
        }
    }

    /* ---- GPU Canonical Rank-Order MoE Reduction + Fused HC Post-Combine (ZERO CPU wait!) ---- */
    uint32_t *map_bar = (uint32_t *)(eng->bar_ctrl_ptr + 4096U);
    for (uint32_t m = 0U; m < M; ++m) {
        for (uint32_t k = 0U; k < top_k; ++k) {
            map_bar[m * top_k + k] = tok_exp_u[m][k];
        }
    }
    sc_vk_cmd_barrier_compute(cmd);
    if (eng->has_writer_overlay && il < eng->n_trunk) {
        if (n_act > 0U) cmd_writer_overlay(eng, cmd, eng->bda_moe_exp, n_act * M);
        if (L->ffn_gate_shexp.bda != 0) cmd_writer_overlay(eng, cmd, eng->bda_moe_shexp, M);
        sc_vk_cmd_barrier_compute(cmd);
    }
    pc_moe_reduce_t pmr = {
        .exp_bda    = eng->bda_moe_exp,
        .shexp_bda  = (L->ffn_gate_shexp.bda != 0) ? eng->bda_moe_shexp : 0ULL,
        .map_bda    = eng->bar_ctrl_bda + 4096U,
        .res_hc_bda = eng->bda_res_hc,
        .inj_bda    = eng->bda_inject,
        .D          = D,
        .hc         = hc,
        .M          = M,
        .top_k      = top_k,
        .mode       = 0U,
        .pad0       = 0U
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pmr, (D + 127U) / 128U, M, 1U);
    cmd_ts_mark(eng, cmd, 1U);
    const bool did_reap_barrier = (!draft_co && eng->reap && il < eng->n_trunk);
    if (did_reap_barrier) {
        pc_moe_reduce_t pm_reap = {
            .exp_bda   = eng->bda_moe_exp,
            .shexp_bda = eng->rb_reap_norms_bda,
            .map_bda   = eng->bar_ctrl_bda + 4096ULL,
            .D = D, .hc = hc, .M = M, .top_k = top_k, .mode = 4U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm_reap, top_k, M, 1U);
        reap_stage_pending(eng, il, save_ckpts ? 1U : M, top_k, &top_ids[0][0], &top_w[0][0], 16U);
        cmd_barrier_compute_to_all(cmd);
    }
    eng->open_cmd_has_moe_ts = true;
    eng->open_moe_ts_pairs   = moe_ts_pairs;
    eng->open_has_ind_ts     = gpu_wave_a_done;
    eng->open_ind_ts_q0      = q_ind;
    if (!draft_co) markov_drain_layer(eng, il, (il + 1U == eng->n_trunk));

    /* ---- Phase C: Plan S3-FIFO Promotions WHILE Hits Still Pinned (Zero Eviction of Active Slots!), Then Unpin ---- */
    uint32_t n_t1b_promos = 0U, n_t2_promos = 0U;
    if (!draft_co) {
        const sc_pool_id_t cl_pool = eng->has_exl3 ? SC_POOL_A : sc_cache_pool_for_layer(cl);
        const bool can_t1b_base = (eng->has_exl3 ? (cl != 40U) : (cl_pool != SC_POOL_C)) && (eng->step_t1a1b_swaps < SC_T1A1B_MAX_PER_STEP);
        const bool can_t2_base  = (eng->step_t2b_promos < SC_T2B_MAX_PER_STEP);
        const uint32_t cur_ep   = eng->decode_step_epoch;
        for (uint32_t u = 0; u < n_act; ++u) {
            const sc_active_exp_t *a = &act[u];
            if (a->is_miss_io) {
                if (early_misses_done) continue;
                if (save_ckpts && a->rw[0] == 0.0f && a->rw[1] == 0.0f) continue;
                append_miss_promo(eng, cl, a, is_mtp_q4k, promos, &n_promos);
                continue;
            }
            if (!can_t1b_base && !can_t2_base) continue;
            if (n_t1b_promos >= 1U && n_t2_promos >= 1U) continue;
            if (a->cslot.freq < 3U || eng->exp_freq[cl][a->eid] < 6U) continue;
            uint32_t last_ep = eng->exp_swap_epoch[cl][a->eid];
            if (last_ep != 0U && (cur_ep - last_ep) < SC_T1A1B_COOLDOWN) continue;

            if (a->is_hit_gpu && can_t1b_base && n_t1b_promos < 1U && a->cslot.tier == SC_TIER_1B) {
                /* GPU-only T1B <-> T1A swap with hysteresis + cooldown: only evict colder T1A victim (freq <= 1) */
                uint32_t s = alloc_staging_slot(eng, st_used);
                if (s != UINT32_MAX) {
                    sc_pending_promo_t *pr = &promos[n_promos];
                    memset(pr, 0, sizeof(*pr));
                    if (sc_cache_repromote_if_hotter(eng->cache, cl, a->eid, SC_TIER_1A, 1U, &pr->plan) == 0 &&
                        pr->plan.n_xfers > 0U) {
                        sync_gpu_exp_bda_plan(eng, &pr->plan, cl, a->eid, a->is_q2k);
                        eng->exp_swap_epoch[cl][a->eid] = cur_ep;
                        for (uint32_t xj = 0U; xj < pr->plan.n_xfers; ++xj) {
                            const sc_cache_xfer_t *xf = &pr->plan.xfers[xj];
                            if (xf->kind == SC_XFER_DEMOTE) {
                                eng->exp_swap_epoch[xf->layer][xf->expert_id] = cur_ep;
                            }
                        }
                        st_used[s]             = true;
                        pr->st_slot            = s;
                        pr->is_repromote       = true;
                        pr->stage_src_from_t1b = true;
                        pr->cache_layer        = cl;
                        pr->eid                = a->eid;
                        n_promos++;
                        n_t1b_promos++;
                        eng->step_t1a1b_swaps++;
                        eng->prof_promo_repromo_1b1a++;
                    }
                }
            } else if (a->is_hit_t2 && can_t2_base && n_t2_promos < 1U) {
                /* Promote repeat-hot T2 experts into T1B first with hysteresis + cooldown (avoids T1A<->T1B<->T2 cascade) */
                uint8_t mv = (eng->exp_freq[cl][a->eid] >= 8U) ? 1U : 0U;
                sc_pending_promo_t *pr = &promos[n_promos];
                memset(pr, 0, sizeof(*pr));
                if (sc_cache_repromote_if_hotter(eng->cache, cl, a->eid, SC_TIER_1B, mv, &pr->plan) == 0 &&
                    pr->plan.n_xfers > 0U) {
                    sync_gpu_exp_bda_plan(eng, &pr->plan, cl, a->eid, a->is_q2k);
                    eng->exp_swap_epoch[cl][a->eid] = cur_ep;
                    for (uint32_t xj = 0U; xj < pr->plan.n_xfers; ++xj) {
                        const sc_cache_xfer_t *xf = &pr->plan.xfers[xj];
                        if (xf->kind == SC_XFER_DEMOTE) {
                            eng->exp_swap_epoch[xf->layer][xf->expert_id] = cur_ep;
                        }
                    }
                    pr->st_slot      = a->st_slot;
                    pr->is_repromote = true;
                    pr->cache_layer  = cl;
                    pr->eid          = a->eid;
                    n_promos++;
                    n_t2_promos++;
                    eng->step_t2b_promos++;
                    eng->prof_promo_repromo_2b++;
                }
            }
        }
    }
    for (uint32_t u = 0; u < n_act; ++u) {
        if (!draft_co && eng->cfg.cache_policy != SC_CACHE_POLICY_S3FIFO && il < eng->n_trunk) {
            float max_rw = 0.0f;
            for (uint32_t m = 0U; m < M; ++m) {
                if (act[u].rw[m] > max_rw) max_rw = act[u].rw[m];
            }
            sc_cache_record_weight(eng->cache, cl, act[u].eid, max_rw);
        }
        if (act[u].is_hit_gpu) sc_cache_unpin(eng->cache, cl, act[u].eid);
    }

    double pt0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
    if (record_promotions_inline(eng, cmd, promos, n_promos, st_used, !did_reap_barrier)) {
        eng->open_cmd = cmd;
    }
    if (eng->cfg.enable_profile) eng->prof_promo_ms += now_ms(eng) - pt0;

    /* ---- Phase 6 Late Cross-Layer Lookahead Prefetch (overlaps Layer il+1 Phase A when deferred) ---- */
    if (do_markov_pf && !pf_early_done) {
        if (use_q4la) {
            bool la_ready = use_sync_la || (use_async_la && eng->rb_la_fence_ptr && *eng->rb_la_fence_ptr >= fseq);
            if (la_ready) {
                if (use_async_la) _ReadBarrier();
                uint32_t pf_sub = q4la_select_and_submit_prefetches(eng, il, M, eng->rb_q4la_logits, n_miss_io, st_used, false);
                if (pf_sub > 0U) sc_io_flush(eng->io);
            }
        } else {
            bool la_ready = use_sync_la || (use_async_la && try_read_async_la(eng, M, top_k, fseq, pf_ids, pf_w));
            uint32_t pf_sub = submit_next_layer_prefetches(
                eng, il, M, top_k, top_ids, pf_ids, pf_w, la_ready, n_miss_io, st_used, SC_PF_PER_LAYER);
            if (pf_sub > 0U) sc_io_flush(eng->io);
        }
    }
    if (!draft_co && eng->cache) sc_cache_prot_tick(eng->cache);

    return eng->vk_fatal ? -20 : 0;
}

/* ---- Forward Chunk (M = 1..4) ---- */

static int forward_chunk_gpu(
    sc_engine_t         *eng,
    const int32_t       *tokens,
    uint32_t             M,
    bool                 compute_all_logits,
    bool                 compute_last_logits_only,
    float               *out_logits,
    int32_t             *out_argmax_ids,
    bool                 argmax_top3,
    float               *out_regrets,
    const sc_topk_req_t *topk,
    float               *out_h_nextn,
    bool                 last_h_only,
    uint32_t             gpu_h_slot_base,
    bool                 save_ckpts,
    uint32_t             ckpt_base,
    uint32_t             ckpt_phys_base,
    uint32_t             n_save
) {
    if (M == 0U || M > SC_MAX_BATCH_GPU) return -1;
    if (eng->pos + M > eng->max_ctx) return -2;
    if (!ensure_kv_capacity(eng, eng->pos + M)) return -2;
    eng->pending_ffn_combine = false;

    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D       = hp->hidden_size;
    const uint32_t hc      = hp->hc_count;
    const uint32_t hc_dim  = hc * D;
    const uint32_t pos0    = eng->pos;
    eng->exp_freq_tokens  += eng->draft_cache_only ? 0ULL : M;
    if (!eng->draft_cache_only) {
        eng->decode_step_epoch++;
        if (eng->decode_step_epoch == 0U) eng->decode_step_epoch = 1U;
        eng->step_t1a1b_swaps = 0U;
        eng->step_t2b_promos  = 0U;
        eng->step_act_exps    = 0U;
        eng->step_miss_exps   = 0U;
        eng->step_mk_checked  = 0U;
        eng->step_mk_uncached = 0U;
        if (eng->df2_loaded && M >= 2U && M <= 8U) eng->df2_step_t0_ms = now_ms(eng);
        else eng->df2_step_t0_ms = 0.0;
    }
    if (!eng->draft_cache_only && eng->cache && eng->cfg.cache_policy != SC_CACHE_POLICY_S3FIFO) {
        sc_cache_tick(eng->cache);
    }
    if (!eng->draft_cache_only && eng->q4la_loaded) {
        sc_q4la_cb_on_step(&eng->q4la_cb);
    }

    /* 1. Fetch token_embd rows (hot cache / IoRing) & repeat_4 into res_hc via BAR */
    float emb_tmp[SC_MAX_BATCH_GPU * SC_HIDDEN_SIZE];
    if (!fetch_token_embeddings(eng, tokens, M, emb_tmp)) return -4;

    /* 2. Compute PLE rows & submit Shard 2 IoRing prefetch BEFORE Layer 0 starts! */
    bool     has_ple_pending = false;
    uint64_t ple_io_tag      = 0ULL;
    uint32_t ple_row_offs[SC_MAX_BATCH_GPU * SC_PLE_N_HEADS];
    if (hp->n_ple_layers > 0U && eng->gguf->ple_table.present) {
        uint32_t ple_rows[SC_MAX_BATCH_GPU * SC_PLE_N_HEADS];
        const uint32_t n_h = (hp->ple_ngram_size - 1U) * hp->ple_heads_per_ngram;
        for (uint32_t m = 0; m < M; ++m) {
            sc_ple_compute_rows(hp, tokens[m], eng->ple_prev_tok[0], eng->ple_prev_tok[1], &ple_rows[m * n_h]);
            eng->ple_prev_tok[1] = eng->ple_prev_tok[0];
            eng->ple_prev_tok[0] = tokens[m];
            if (save_ckpts && m < n_save) {
                eng->ckpt_pos[ckpt_base + m]         = pos0 + m + 1U;
                eng->ckpt_ring_slot[ckpt_base + m]   = eng->slim_ckpt ? 0U : (ckpt_phys_base + m);
                eng->ckpt_ple_prev[ckpt_base + m][0] = eng->ple_prev_tok[0];
                eng->ckpt_ple_prev[ckpt_base + m][1] = eng->ple_prev_tok[1];
            }
            for (uint32_t h = 0; h < n_h; ++h) {
                sc_slice_loc_t loc = sc_gguf_ple_row_loc(eng->gguf, ple_rows[m * n_h + h]);
                ple_row_offs[m * n_h + h] = (m * n_h + h) * SC_IO_PLE_SLOT_BYTES + loc.head_pad;
            }
        }
        ple_io_tag         = ++eng->io_tag_seq;
        eng->ple_inflight  = true;
        eng->ple_completed = false;
        eng->ple_io_tag    = ple_io_tag;
        if (sc_io_submit_ple_rows(eng->io, eng->gguf, ple_rows, M * n_h,
                                  staging_slot_ptr(eng, SC_STAGING_PLE_SLOT),
                                  SC_STAGING_PLE_SLOT, ple_io_tag) != SC_IO_OK ||
            sc_io_flush(eng->io) != SC_IO_OK) {
            eng->ple_inflight = false;
            return -3;
        }
        has_ple_pending = true;
    } else if (save_ckpts && n_save > 0U) {
        for (uint32_t m = 0; m < n_save; ++m) {
            eng->ckpt_pos[ckpt_base + m]         = pos0 + m + 1U;
            eng->ckpt_ring_slot[ckpt_base + m]   = eng->slim_ckpt ? 0U : (ckpt_phys_base + m);
            eng->ckpt_ple_prev[ckpt_base + m][0] = eng->ple_prev_tok[0];
            eng->ckpt_ple_prev[ckpt_base + m][1] = eng->ple_prev_tok[1];
        }
    }
    if (save_ckpts && n_save > 0U) {
        eng->ckpt_count = ckpt_base + n_save;
    }

    float *bar_hc = (float *)eng->bar_res_ptr;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < hc; ++s) {
            memcpy(bar_hc + ((size_t)m * hc + s) * D, emb_tmp + (size_t)m * D, (size_t)D * sizeof(float));
        }
    }
    /* Keep initial res_hc copy open so Layer 0 Phase A appends with zero extra submit+wait! */
    VkCommandBuffer cmd = comp_begin(eng);
    cmd_ts_reset_begin(eng, cmd, 16U);
    VkBufferCopy c_in = { eng->bar_res_off, eng->off_res_hc, (uint64_t)M * hc_dim * 4ULL };
    vkCmdCopyBuffer(cmd, eng->bar_slab.buffer, eng->scratch_slab.buffer, 1U, &c_in);
    sc_vk_cmd_barrier_transfer_to_compute(cmd);
    eng->open_cmd            = cmd;
    eng->open_cmd_has_moe_ts = false;
    eng->open_moe_ts_pairs   = 0U;

    /* 3. Execute all trunk layers (blk.0 .. n_trunk - 1) */
    uint32_t prev_top0 = SC_N_EXPERTS;
    for (uint32_t il = 0; il < eng->n_trunk; ++il) {
        int rc = run_gpu_layer(eng, il, pos0, M, has_ple_pending, ple_io_tag, ple_row_offs, &prev_top0,
                               save_ckpts, ckpt_phys_base, n_save);
        if (rc != 0) { flush_open_cmd(eng); return rc; }
        if (eng->layers[il].has_ple) has_ple_pending = false;
    }
    /* DF-4 Mod #1 fallback: if L36-39 had zero NVMe misses, record context prep on open_cmd before LM head */
    if (eng->df2_loaded && eng->df2_taps_ready && !eng->draft_cache_only &&
        eng->df2.kv_pos == eng->df2_prep_pos) {
        VkCommandBuffer pcmd = (eng->open_cmd != VK_NULL_HANDLE) ? eng->open_cmd : comp_begin(eng);
        cmd_barrier_compute_to_all(pcmd);
        if (sc_df2_vk_cmd_prepare_context_planar(&eng->df2, pcmd, eng->bda_df2_taps,
                                                 SC_SPEC_MAX_VERIFY_M, eng->df2_prep_m,
                                                 eng->df2_prep_pos) == 0) {
            cmd_barrier_compute_to_all(pcmd);
            eng->open_cmd       = pcmd;
            eng->df2_taps_ready = false;
            eng->df2_prep_valid = true;
        } else if (pcmd != eng->open_cmd) {
            sc_vk_cmd_free_one(&eng->vk, false, pcmd);
        }
    }

    /* 4. Optional h_nextn readback / GPU-save + LM Head + GPU argmax/top-K (appended onto Layer 39's open_cmd!) */
    bool need_logits = (out_logits != NULL || out_argmax_ids != NULL || topk != NULL) && (compute_all_logits || compute_last_logits_only);
    bool need_h      = (out_h_nextn != NULL);
    bool save_gpu_h  = eng->has_mtp && (gpu_h_slot_base != UINT32_MAX);
    if (need_h || save_gpu_h || need_logits) {
        bool has_prev_moe_ts = false, has_prev_ind_ts = false;
        uint32_t prev_moe_ts_pairs = 0U, prev_ind_ts_q0 = 0U;
        cmd = take_or_begin_cmd(eng, &has_prev_moe_ts, &prev_moe_ts_pairs, &has_prev_ind_ts, &prev_ind_ts_q0);
        cmd_ts_mark(eng, cmd, 2U);

        if (need_h || save_gpu_h) {
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            if (need_h) {
                VkBufferCopy ch = { eng->off_res_hc, eng->rb_h_nextn_off, (uint64_t)M * hc_dim * 4ULL };
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->rb_slab.buffer, 1U, &ch);
            }
            if (save_gpu_h) {
                uint64_t src_off = last_h_only ? (eng->off_res_hc + (uint64_t)(M - 1U) * hc_dim * 4ULL) : eng->off_res_hc;
                uint64_t csz     = (uint64_t)(last_h_only ? 1U : M) * hc_dim * 4ULL;
                VkBufferCopy cg  = { src_off, eng->off_mtp_h_trunk + (uint64_t)gpu_h_slot_base * hc_dim * 4ULL, csz };
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &cg);
            }
        }
        if (need_logits) {
            VkDeviceAddress h_src = eng->bda_res_hc;
            uint32_t lm_M = M;
            if (compute_last_logits_only && M > 1U) {
                h_src = eng->bda_res_hc + (uint64_t)(M - 1U) * hc_dim * 4ULL;
                lm_M  = 1U;
            }
            const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);
            cmd_hc_mix(eng, cmd, h_src, eng->output_hc_norm, NULL, &eng->output_hc_down, &eng->output_hc_up,
                       eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, lm_M);
            sc_vk_cmd_barrier_compute(cmd);
            if (eng->ds2_loaded && lm_M <= SC_SPEC_MAX_VERIFY_M) {
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                VkBufferCopy c_hp = { eng->off_cur, eng->off_ds2_h_prev, (uint64_t)lm_M * D * 4ULL };
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_hp);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                eng->ds2_last_h_m = lm_M;
            }
            if (eng->lm_lora_loaded) {
                cmd_lm_lora_compute_z(eng, cmd, eng->bda_cur, lm_M);
                sc_vk_cmd_barrier_compute(cmd);
            }
            if (topk != NULL && out_logits == NULL && out_argmax_ids == NULL) {
                int32_t pe[3], d_ids[4];
                bool has_pen = false, has_draft = false;
                uint64_t pen_bda = prep_topk_inputs(eng, tokens, lm_M, topk, 0U, pe, d_ids, &has_pen, &has_draft);
                if (pen_bda != 0ULL || has_draft) cmd_barrier_host_to_gpu(cmd);
                if (lm_head_supports_fused_argmax(eng->output_weight.type) && lm_M <= SC_MAX_BATCH_GPU) {
                    cmd_lm_head_topk_q4k(eng, cmd, &eng->output_weight, eng->bda_cur_q8,
                                         lm_M, hp->vocab_size, 0U, 0U,
                                         topk->sp, pen_bda, pe, d_ids, has_draft, eng->lm_lora_loaded);
                } else {
                    cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur,
                               lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->bda_pf_moe_exp, lm_M, 0U, 1.0f);
                    if (eng->lm_lora_loaded) {
                        sc_vk_cmd_barrier_compute(cmd);
                        cmd_lm_lora_add_y(eng, cmd, eng->bda_pf_moe_exp, lm_M);
                        sc_vk_cmd_barrier_compute(cmd);
                    }
                    cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, lm_M, hp->vocab_size,
                                        hp->vocab_size, 0U, 0U,
                                        topk->sp, pen_bda, has_pen && lm_M > 1U, has_draft);
                }
            } else {
                int32_t d_ids[4] = { -1, -1, -1, -1 };
                const bool want_reg = (out_regrets != NULL) && (out_argmax_ids != NULL) &&
                                      prep_asd_regret_inputs(eng, tokens, lm_M, d_ids);
                const bool want_margin = eng->draft_cache_only && (out_argmax_ids != NULL) && (out_logits == NULL) && !want_reg;
                if (want_margin) {
                    eng->rb_argmax_vals[0]                    = 0.0f;
                    eng->rb_argmax_vals[SC_SPEC_MAX_VERIFY_M] = 0.0f;
                }
                if (out_argmax_ids != NULL && out_logits == NULL &&
                    lm_head_supports_fused_argmax(eng->output_weight.type) && lm_M <= SC_MAX_BATCH_GPU) {
                    if (want_margin) {
                        cmd_lm_head_argmax_q4k_margin(eng, cmd, &eng->output_weight, eng->bda_cur_q8,
                                                      lm_M, hp->vocab_size, 0U, 0U, eng->lm_lora_loaded);
                    } else {
                        cmd_lm_head_argmax_q4k_ex(eng, cmd, &eng->output_weight, eng->bda_cur_q8,
                                                  lm_M, hp->vocab_size, 0U, 0U, d_ids, want_reg, eng->lm_lora_loaded);
                    }
                } else {
                    cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->rb_logits_bda, lm_M, 0U, 1.0f);
                    if (eng->lm_lora_loaded) {
                        sc_vk_cmd_barrier_compute(cmd);
                        cmd_lm_lora_add_y(eng, cmd, eng->rb_logits_bda, lm_M);
                    }
                    if (out_argmax_ids != NULL) {
                        if (eng->lm_lora_loaded) sc_vk_cmd_barrier_compute(cmd);
                        if (want_margin) {
                            cmd_argmax_logits_margin(eng, cmd, lm_M, hp->vocab_size, hp->vocab_size, 0U, 0U);
                        } else {
                            cmd_argmax_logits_bda_ex(eng, cmd, eng->rb_logits_bda, lm_M, hp->vocab_size,
                                                     hp->vocab_size, 0U, 0U, want_reg);
                        }
                    }
                }
            }
        }
        cmd_ts_mark(eng, cmd, 3U);
        uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, vh);
        finish_open_promo_gpu(eng);
        reap_flush_pending(eng);
        if (eng->cfg.enable_profile) {
            collect_prev_moe_ts(eng, has_prev_moe_ts, prev_moe_ts_pairs, has_prev_ind_ts, prev_ind_ts_q0);
            eng->prof_lm_head_ms += ts_delta_ms(eng, 2U, 3U);
        }

        if (need_h) {
            if (last_h_only) {
                memcpy(out_h_nextn, eng->rb_h_nextn + (size_t)(M - 1U) * hc_dim, (size_t)hc_dim * sizeof(float));
            } else {
                memcpy(out_h_nextn, eng->rb_h_nextn, (size_t)M * hc_dim * sizeof(float));
            }
        }
        if (need_logits) {
            uint32_t lm_M = (compute_last_logits_only && M > 1U) ? 1U : M;
            if (topk != NULL && out_logits == NULL && out_argmax_ids == NULL) {
                memcpy(topk->out_rows, eng->rb_topk, (size_t)lm_M * sizeof(sc_gpu_topk_row_t));
            } else if (out_argmax_ids != NULL) {
                readback_argmax_results(eng, lm_M, argmax_top3, out_argmax_ids, out_regrets);
            } else {
                memcpy(out_logits, eng->rb_logits, (size_t)lm_M * hp->vocab_size * sizeof(float));
            }
        }
    } else {
        flush_open_cmd(eng);
    }

    if (!eng->draft_cache_only && eng->step_act_exps > 0U) {
        float sr = (float)eng->step_miss_exps / (float)eng->step_act_exps;
        eng->step_miss_rate_ema = (eng->step_miss_rate_ema <= 0.0f) ? sr : (0.7f * eng->step_miss_rate_ema + 0.3f * sr);
        if (eng->df2_loaded && eng->df2_step_t0_ms > 0.0 && M >= 2U && M <= 8U) {
            double v_ms = now_ms(eng) - eng->df2_step_t0_ms;
            if (v_ms > 5.0 && v_ms < 2000.0) {
                eng->df2_m_verify_ms_ema[M] = 0.85f * eng->df2_m_verify_ms_ema[M] + 0.15f * (float)v_ms;
            }
            eng->df2_step_t0_ms = 0.0;
        }
        if (eng->step_mk_checked > 0U) {
            float mr = (float)eng->step_mk_uncached / (float)eng->step_mk_checked;
            eng->last_markov_miss_risk = 0.7f * eng->last_markov_miss_risk + 0.3f * mr;
        }
    }
    if (eng->kv_tokens && pos0 + M <= eng->max_ctx) {
        memcpy(eng->kv_tokens + pos0, tokens, (size_t)M * sizeof(int32_t));
        eng->kv_len = pos0 + M;
    }
    eng->pos += M;
    record_mem_peaks(eng);
    return 0;
}

/* ---- Public Forward, Prefill, and MTP API ---- */

static int forward_prefill_chunk_gpu(
    sc_engine_t         *eng,
    const int32_t       *tokens,
    uint32_t             P,
    bool                 compute_all_logits,
    bool                 compute_last_logits_only,
    float               *out_logits,
    int32_t             *out_argmax_ids,
    bool                 argmax_top3,
    float               *out_regrets,
    const sc_topk_req_t *topk,
    float               *out_h_nextn,
    bool                 last_h_only,
    uint32_t             gpu_h_slot_base,
    bool                 save_ckpts,
    bool                 save_pre_ckpt0,
    uint32_t             ckpt_base,
    uint32_t             n_save
);

static int forward_tokens_impl(
    sc_engine_t         *eng,
    const int32_t       *tokens,
    uint32_t             n_tokens,
    float               *out_logits,
    int32_t             *out_ids,
    bool                 top3,
    float               *out_regrets,
    const sc_topk_req_t *topk,
    float               *out_h_nextn
) {
    if (!eng || !tokens || (!out_logits && !out_ids && !topk && n_tokens == 0U)) return -1;
    if ((out_regrets != NULL || topk != NULL) && n_tokens > SC_SPEC_MAX_VERIFY_M) return -1;
    if (n_tokens == 0U) return 0;

    double t0 = now_ms(eng);
    const uint32_t vocab  = eng->hp.vocab_size;
    const uint32_t hc_dim = eng->hp.hc_count * eng->hp.hidden_size;
    const bool want_greedy = (out_ids != NULL);
    const bool want_logits = want_greedy || (out_logits != NULL) || (topk != NULL);

    eng->ckpt_count         = 0U;
    eng->ckpt_pre_pos       = eng->pos;
    eng->ckpt_had_mtp_draft = eng->in_mtp_draft;
    eng->ckpt_mtp_base      = eng->mtp_draft_base;
    eng->in_mtp_draft       = false;
    eng->df2_taps_ready     = false;
    eng->df2_prep_valid     = false;
    eng->step_act_exps      = 0U;
    eng->step_miss_exps     = 0U;
    eng->df2_step_io_ms0    = eng->prof_moe_io_ms;
    eng->df2_step_gpu_ms0   = eng->prof_moe_gpu_ms;
    eng->df2_step_t0_ms     = t0;
    eng->dn_replay_valid    = false;
    eng->dn_replay_n_save   = 0U;

    const bool save_ckpts = (n_tokens > 1U) && (eng->ckpt_cap > 0U) && (eng->ckpt_slab.buffer != VK_NULL_HANDLE);
    const uint32_t stride = top3 ? 3U : 1U;

    if (n_tokens > SC_MAX_BATCH_GPU && n_tokens <= SC_SPEC_MAX_VERIFY_M) {
        uint32_t ck_base = 0U, n_save = 0U;
        bool save_pre0 = false;
        if (save_ckpts) {
            if (eng->slim_ckpt) {
                if (n_tokens <= SC_MTP_MAX_CKPTS) {
                    if (!ensure_live_in_state_slab(eng)) return -2;
                    n_save = n_tokens - 1U;
                } else {
                    if (!ensure_live_in_state_slab(eng)) return -2;
                    save_pre0 = true;
                    ck_base   = 1U;
                    n_save    = 0U;
                }
            } else if (n_tokens <= eng->ckpt_cap + 1U) {
                n_save = n_tokens - 1U;
            } else if (eng->ckpt_cap >= 1U) {
                save_pre0 = true;
                ck_base   = 1U;
                n_save    = eng->ckpt_cap - 1U;
            }
        }
        uint32_t gh_base = eng->has_mtp ? 0U : UINT32_MAX;
        int rc = forward_prefill_chunk_gpu(eng, tokens, n_tokens, want_logits, false, out_logits,
                                           out_ids, top3, out_regrets, topk, out_h_nextn, false, gh_base,
                                           save_ckpts && (n_save > 0U || save_pre0),
                                           save_pre0, ck_base, n_save);
        if (rc != 0) return rc;
    } else {
        uint32_t done = 0;
        while (done < n_tokens) {
            uint32_t chunk = n_tokens - done;
            if (chunk > SC_MAX_BATCH_GPU) chunk = SC_MAX_BATCH_GPU;
            uint32_t n_save = 0U;
            uint32_t ck_phys_base = 0U;
            if (save_ckpts && eng->slim_ckpt) {
                if (done == 0U && n_tokens <= SC_MTP_MAX_CKPTS) {
                    if (!ensure_live_in_state_slab(eng)) return -2;
                    ck_phys_base = 0U;
                    n_save = n_tokens - 1U;
                }
            } else if (save_ckpts && done < eng->ckpt_cap) {
                uint32_t want  = (done + chunk < n_tokens) ? chunk : (chunk - 1U);
                uint32_t avail = eng->ckpt_cap - done;
                n_save = (want < avail) ? want : avail;
                if (n_save > 0U) {
                    if (n_tokens > SC_MAX_BATCH_GPU) {
                        if (!ensure_live_in_state_slab(eng)) return -2;
                        ck_phys_base = done;
                    } else if (eng->live_state_slot >= n_save) {
                        ck_phys_base = 0U;
                    } else if (eng->live_state_slot + 1U + n_save <= eng->ckpt_cap) {
                        ck_phys_base = eng->live_state_slot + 1U;
                    } else {
                        if (!ensure_live_in_state_slab(eng)) return -2;
                        ck_phys_base = 0U;
                    }
                }
            }
            float   *lg = out_logits  ? (out_logits  + (size_t)done * vocab)  : NULL;
            float   *hn = out_h_nextn ? (out_h_nextn + (size_t)done * hc_dim) : NULL;
            int32_t *gi = out_ids     ? (out_ids     + (size_t)done * stride) : NULL;
            uint32_t gh_base = (eng->has_mtp && done + chunk <= SC_SPEC_MAX_VERIFY_M) ? done : UINT32_MAX;
            int rc = forward_chunk_gpu(eng, tokens + done, chunk, want_logits, false, lg, gi, top3, out_regrets, topk, hn, false, gh_base,
                                       save_ckpts && n_save > 0U, done, ck_phys_base, n_save);
            if (rc != 0) return rc;
            done += chunk;
        }
    }

    double elapsed = now_ms(eng) - t0;
    eng->decode_tokens           += n_tokens;
    eng->decode_forwarded_tokens += n_tokens;
    eng->decode_ms               += elapsed;
    return 0;
}

int sc_engine_forward(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    float         *out_logits,
    float         *out_h_nextn
) {
    if (!eng || !tokens) return -1;
    return forward_tokens_impl(eng, tokens, n_tokens, out_logits, NULL, false, NULL, NULL, out_h_nextn);
}

static int forward_greedy_impl(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_ids,
    bool           top3,
    float         *out_regrets
) {
    if (!eng || !tokens || !out_ids) return -1;
    return forward_tokens_impl(eng, tokens, n_tokens, NULL, out_ids, top3, out_regrets, NULL, NULL);
}

int sc_engine_forward_greedy(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_argmax_ids
) {
    return forward_greedy_impl(eng, tokens, n_tokens, out_argmax_ids, false, NULL);
}

int sc_engine_forward_greedy_top3(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_top3_ids
) {
    return forward_greedy_impl(eng, tokens, n_tokens, out_top3_ids, true, NULL);
}

int sc_engine_forward_greedy_regret(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_argmax_ids,
    float         *out_regrets
) {
    return forward_greedy_impl(eng, tokens, n_tokens, out_argmax_ids, false, out_regrets);
}

int sc_engine_forward_greedy_top3_regret(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    int32_t       *out_top3_ids,
    float         *out_regrets
) {
    return forward_greedy_impl(eng, tokens, n_tokens, out_top3_ids, true, out_regrets);
}

int sc_engine_forward_topk(
    sc_engine_t                   *eng,
    const int32_t                 *tokens,
    uint32_t                       n_tokens,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    sc_gpu_topk_row_t             *out_rows
) {
    if (!eng || !tokens || !sp || !out_rows) return -1;
    if (n_tokens == 0U) return 0;
    if (n_tokens > SC_SPEC_MAX_VERIFY_M) return -1;
    if (sp->top_k <= 0 || (uint32_t)sp->top_k > SC_GPU_TOPK_MAX) return -1;
    sc_topk_req_t req = {
        .sp        = sp,
        .pen_bits  = pen_bits,
        .pen_extra = pen_extra,
        .out_rows  = out_rows
    };
    return forward_tokens_impl(eng, tokens, n_tokens, NULL, NULL, false, NULL, &req, NULL);
}

/* ---- Fast Expert-Grouped Batched Prefill (P = 5..64, Sorted High-QD IoRing + 4-Tok Load-Once MoE) ---- */

typedef struct {
    uint32_t        eid;
    uint32_t        cnt;
    uint32_t        out_slot_base;
    uint16_t        tok_m[SC_PREFILL_MAX_P];
    float           tok_w[SC_PREFILL_MAX_P];
    sc_cache_slot_t cslot;
    sc_slice_loc_t  loc[SC_EXP_N_PROJS];
    uint32_t        data_off[SC_EXP_N_PROJS];
    bool            is_hit_gpu;
    bool            is_hit_t2;
    bool            is_miss;
    bool            is_pf_match;
    bool            pf_done;
    uint32_t        pf_st_slot;
    uint64_t        pf_io_tag;
    bool            is_q2k;
    bool            from_soa;
} sc_pf_exp_t;

static uint32_t submit_pf_la_m8(
    sc_engine_t   *eng,
    uint32_t       il,
    uint32_t       P,
    uint32_t       top_k,
    const uint32_t pf_ids[SC_SPEC_MAX_VERIFY_M][16],
    const float    pf_w[SC_SPEC_MAX_VERIFY_M][16]
) {
    if (il + 1U >= eng->n_trunk || P == 0U || eng->pf_count >= SC_PF_MAX_SLOTS) return 0U;
    const uint32_t next_il = il + 1U;
    const uint32_t next_cl = cache_layer_id(eng, next_il);
    const uint32_t n_exp   = layer_n_experts(eng, next_il);
    static int s_pf_la_init = 0; static float s_pf_la_min_w = 0.25f; static uint32_t s_pf_la_topk = 2U;
    if (!s_pf_la_init) {
        const char *ev = getenv("SC_LA_MIN_W"); if (ev && ev[0]) s_pf_la_min_w = (float)atof(ev);
        const char *ek = getenv("SC_LA_TOPK");  if (ek && ek[0]) s_pf_la_topk  = (uint32_t)atoi(ek);
        s_pf_la_init = 1;
    }
    const uint32_t la_topk = (top_k < s_pf_la_topk) ? top_k : s_pf_la_topk;

    bool slot_busy[SC_STAGING_EXP_SLOTS];
    memset(slot_busy, 0, sizeof(slot_busy));
    for (uint32_t i = 0U; i < eng->pf_count; ++i) {
        if (eng->pf_inflight[i].active && eng->pf_inflight[i].st_slot < SC_STAGING_EXP_SLOTS) {
            slot_busy[eng->pf_inflight[i].st_slot] = true;
        }
    }

    uint32_t cands[16];
    float    cand_w[16];
    uint32_t n_cand = 0U;
    const uint32_t max_cands = SC_PF_PER_LAYER;
    for (uint32_t k = 0U; k < la_topk && n_cand < max_cands; ++k) {
        for (uint32_t m = 0U; m < P && n_cand < max_cands; ++m) {
            uint32_t pe = pf_ids[m][k];
            float    pw = pf_w[m][k];
            if (pe >= n_exp || pw < s_pf_la_min_w) continue;
            sc_cache_protect(eng->cache, next_cl, pe, 2U);
            if (eng->in_cache[next_cl][pe] || pf_is_inflight(eng, next_il, pe)) continue;
            bool dup = false;
            for (uint32_t j = 0U; j < n_cand; ++j) {
                if (cands[j] == pe) {
                    if (pw > cand_w[j]) cand_w[j] = pw;
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                cand_w[n_cand] = pw;
                cands[n_cand++] = pe;
            }
        }
    }

    uint32_t pf_sub = 0U;
    for (uint32_t i = 0U; i < n_cand && eng->pf_count < SC_PF_MAX_SLOTS; ++i) {
        uint32_t free_s = UINT32_MAX;
        for (uint32_t s = 36U; s < SC_STAGING_EXP_SLOTS; ++s) {
            if (!slot_busy[s]) { free_s = s; break; }
        }
        if (free_s == UINT32_MAX) break;
        promo_pool_wait_range(&eng->promo_pool, free_s, 1U);

        uint32_t pe = cands[i];
        sc_markov_pf_t *pf = &eng->pf_inflight[eng->pf_count];
        memset(pf, 0, sizeof(*pf));
        pf->active        = true;
        pf->layer         = next_il;
        pf->cache_layer   = next_cl;
        pf->eid           = pe;
        pf->st_slot       = free_s;
        pf->io_tag        = ++eng->io_tag_seq;
        pf->is_lookahead  = true;
        pf->is_l2         = false;
        pf->skip_gate_pen = true;
        for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) {
            pf->loc[p] = eng->gguf->expert_loc[next_il][pe][p];
        }
        bool use_q2k = eng->has_hobbit && (next_il < eng->n_trunk) &&
                       (eng->hobbit_off[pe & 1U][next_il][pe] != UINT64_MAX);
        bool force_b = use_q2k && eng->pool_b_q3s && (sc_cache_pool_for_layer(next_cl) == SC_POOL_B);
        if (use_q2k && !force_b && eng->cfg.hobbit_full_thresh > 0.0f &&
            cand_w[i] >= eng->cfg.hobbit_full_thresh * 0.70f) {
            use_q2k = false;
        }
        pf->is_q2k   = use_q2k;
        pf->from_soa = eng_expert_is_soa_stripe(eng, next_il, pe, use_q2k);
        uint32_t orig_len = pf->loc[0].logical_len + pf->loc[1].logical_len + pf->loc[2].logical_len;
        if (eng_submit_expert_io(eng, next_il, pe, pf->loc, pf->data_off, free_s, pf->io_tag, use_q2k) == SC_IO_OK) {
            if (use_q2k) {
                uint32_t q2_len = pf->loc[0].logical_len + pf->loc[1].logical_len + pf->loc[2].logical_len;
                eng->hobbit_q2k_loads++;
                if (orig_len > q2_len) eng->hobbit_saved_bytes += (uint64_t)(orig_len - q2_len);
            }
            slot_busy[free_s] = true;
            eng->pf_count++;
            eng->la_pf_submitted++;
            pf_sub++;
        } else {
            pf->active = false;
        }
    }
    if (pf_sub > 0U) sc_io_flush(eng->io);
    return pf_sub;
}

static int cmp_pf_exp_eid_asc(const void *pa, const void *pb) {
    const uint32_t a = *(const uint32_t *)pa;
    const uint32_t b = *(const uint32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

typedef struct {
    uint32_t row_id;
    uint32_t orig_idx;
} sc_ple_sort_t;

static int cmp_ple_sort_asc(const void *pa, const void *pb) {
    const sc_ple_sort_t *a = (const sc_ple_sort_t *)pa;
    const sc_ple_sort_t *b = (const sc_ple_sort_t *)pb;
    return (a->row_id < b->row_id) ? -1 : ((a->row_id > b->row_id) ? 1 : 0);
}

static void build_pf_exp_descs_split(
    sc_engine_t       *eng,
    const sc_pf_exp_t *e,
    VkDeviceAddress    g_b,
    VkDeviceAddress    u_b,
    VkDeviceAddress    d_b,
    sc_moe_desc_t     *dst_m4,
    uint32_t          *io_n_m4,
    sc_pf_gemm_desc_t *dst_m16,
    uint32_t          *io_n_m16
) {
    const uint32_t D = eng->hp.hidden_size;
    const uint64_t out_tok_stride = (uint64_t)D * 4ULL;
    const uint64_t q8_tok_stride  = (uint64_t)(D >> 5U) * 36ULL;
    uint32_t off = 0U;
    while (off < e->cnt) {
        const uint32_t base_m = (uint32_t)e->tok_m[off];
        uint32_t rem = e->cnt - off;
        if (eng->has_exl3 && !eng->exl3_pf_exact_only && rem > 16U && eng->exl3_m64_cnt < 2048U) {
            uint32_t win64 = (rem > 64U) ? 64U : rem;
            sc_exl3_m64_job_t *jb = &eng->exl3_m64_jobs[eng->exl3_m64_cnt++];
            jb->exp_bda       = g_b;
            jb->eid           = e->eid;
            jb->off           = off;
            jb->cnt           = win64;
            jb->out_slot_base = e->out_slot_base;
            jb->tok_m         = e->tok_m;
            jb->tok_w         = e->tok_w;
            off += win64;
            continue;
        }
        /* Count how many ascending tokens fit within [base_m .. base_m + 255] for 8-bit relative tok_pack */
        uint32_t win16 = 1U;
        uint32_t lim16 = (rem > 16U) ? 16U : rem;
        while (win16 < lim16 && (uint32_t)e->tok_m[off + win16] - base_m <= 255U) win16++;
        if (win16 > 4U && !(eng->has_exl3 && eng->exl3_pf_exact_only)) {
            uint32_t gi = (*io_n_m16)++;
            if (eng->has_exl3 && gi < 4096U) eng->exl3_m16_eid[gi] = (uint16_t)e->eid;
            sc_pf_gemm_desc_t *gd = &dst_m16[gi];
            memset(gd, 0, sizeof(*gd));
            gd->gate_bda = g_b;
            gd->up_bda   = u_b;
            gd->down_bda = d_b;
            gd->x_q8_bda = eng->has_exl3 ? (eng->bda_exl3_pf_cur + (uint64_t)base_m * out_tok_stride)
                                         : (eng->bda_pf_cur_q8 + (uint64_t)base_m * q8_tok_stride);
            gd->out_bda  = eng->bda_pf_moe_exp + (uint64_t)(e->out_slot_base + off) * out_tok_stride;
            gd->M        = win16;
            for (uint32_t k = 0U; k < win16; ++k) {
                uint32_t rel = (uint32_t)e->tok_m[off + k] - base_m;
                gd->tok_pack[k >> 2U] |= (rel & 0xFFU) << ((k & 3U) << 3U);
                gd->rw[k]              = e->tok_w[off + k];
            }
            off += win16;
        } else {
            /* M <= 4 uses 1-based 8-bit indices (1..255) -> max relative offset 254 */
            uint32_t win4 = 1U;
            uint32_t lim4 = (rem > 4U) ? 4U : rem;
            while (win4 < lim4 && (uint32_t)e->tok_m[off + win4] - base_m <= 254U) win4++;
            uint32_t ei = (*io_n_m4)++;
            if (eng->has_exl3 && ei < 4096U) eng->exl3_m4_eid[ei] = (uint16_t)e->eid;
            sc_moe_desc_t *ed = &dst_m4[ei];
            ed->gate_bda     = g_b;
            ed->up_bda       = u_b;
            ed->down_bda     = d_b;
            ed->x_q8_bda     = eng->has_exl3 ? (eng->bda_exl3_pf_cur + (uint64_t)base_m * out_tok_stride)
                                             : (eng->bda_pf_cur_q8 + (uint64_t)base_m * q8_tok_stride);
            ed->inter_bda    = 0ULL;
            ed->inter_q8_bda = 0ULL;
            ed->out_bda      = eng->bda_pf_moe_exp + (uint64_t)(e->out_slot_base + off) * out_tok_stride;
            ed->M            = win4;
            uint32_t t0 = 1U;
            uint32_t t1 = (win4 > 1U) ? (((uint32_t)e->tok_m[off + 1U] - base_m) + 1U) : 1U;
            uint32_t t2 = (win4 > 2U) ? (((uint32_t)e->tok_m[off + 2U] - base_m) + 1U) : 1U;
            uint32_t t3 = (win4 > 3U) ? (((uint32_t)e->tok_m[off + 3U] - base_m) + 1U) : 1U;
            ed->pad   = (t0 & 0xFFU) | ((t1 & 0xFFU) << 8) | ((t2 & 0xFFU) << 16) | ((t3 & 0xFFU) << 24);
            ed->rw[0] = e->tok_w[off + 0U];
            ed->rw[1] = (win4 > 1U) ? e->tok_w[off + 1U] : 0.0f;
            ed->rw[2] = (win4 > 2U) ? e->tok_w[off + 2U] : 0.0f;
            ed->rw[3] = (win4 > 3U) ? e->tok_w[off + 3U] : 0.0f;
            off += win4;
        }
    }
}

static void cmd_dispatch_pf_gemm_descs(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           exp_class,
    sc_pf_gemm_desc_t *descs,
    VkDeviceAddress    descs_bda,
    uint32_t           n_descs
) {
    if (n_descs == 0U) return;
    const uint32_t H = eng->hp.hidden_size;
    const uint32_t F = eng->hp.moe_ff_dim;
    const uint64_t inter_stride    = 16ULL * (F > 512U ? F : 512U) * 4ULL;
    const uint64_t inter_q8_stride = 16ULL * ((F > 512U ? F : 512U) / 32ULL) * 36ULL;
    const uint32_t max_conc        = SC_PF_MAX_CONC;

    const sc_vk_pipeline_t *p0 = &eng->p_moe_gemm_pf[exp_class][0];
    const sc_vk_pipeline_t *p1 = &eng->p_moe_gemm_pf[exp_class][1];
    uint32_t sg0  = p0->subgroup_size ? p0->subgroup_size : 32U;
    uint32_t sg1  = p1->subgroup_size ? p1->subgroup_size : 32U;
    uint32_t rpw0 = 256U / sg0;
    uint32_t rpw1 = ((F >> 5U) <= 16U && sg1 == 32U) ? (512U / sg1) : (256U / sg1);
    uint32_t gx0  = (F + rpw0 - 1U) / rpw0;
    uint32_t gx1  = (H + rpw1 - 1U) / rpw1;

    for (uint32_t off = 0U; off < n_descs; off += max_conc) {
        uint32_t cnt = n_descs - off;
        if (cnt > max_conc) cnt = max_conc;
        if (off > 0U) sc_vk_cmd_barrier_compute(cmd);
        uint32_t max_m = 1U;
        for (uint32_t k = 0U; k < cnt; ++k) {
            if (descs[off + k].M > max_m) max_m = descs[off + k].M;
            descs[off + k].inter_bda    = eng->bda_pf_moe_inter    + (uint64_t)k * inter_stride;
            descs[off + k].inter_q8_bda = eng->bda_pf_moe_inter_q8 + (uint64_t)k * inter_q8_stride;
        }
        VkDeviceAddress chunk_bda = descs_bda + (uint64_t)off * sizeof(sc_pf_gemm_desc_t);
        pc_moe_gemm_pf_t pc = {
            .desc_bda = chunk_bda,
            .cb_bda   = (exp_class == 5U) ? eng->kbvq_cb_bda : 0ULL,
            .hidden   = H,
            .ff_dim   = F
        };
        sc_vk_cmd_dispatch(cmd, p0, &pc, gx0, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        pc_moe_reduce_t pm5 = {
            .exp_bda = chunk_bda, .shexp_bda = 0ULL, .map_bda = 0ULL, .res_hc_bda = 0ULL, .inj_bda = 0ULL,
            .D = F, .hc = eng->hp.hc_count, .M = max_m, .top_k = 0U, .mode = 6U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm5, ((F >> 5U) + 3U) / 4U, max_m, cnt);
        sc_vk_cmd_barrier_compute(cmd);

        sc_vk_cmd_dispatch(cmd, p1, &pc, gx1, cnt, 1U);
    }
}

static void cmd_dispatch_pf_descs(
    const sc_engine_t *eng,
    VkCommandBuffer    cmd,
    uint32_t           exp_class,
    sc_moe_desc_t     *descs,
    VkDeviceAddress    descs_bda,
    uint32_t           n_descs
) {
    if (n_descs == 0U) return;
    const uint32_t H = eng->hp.hidden_size;
    const uint32_t F = eng->hp.moe_ff_dim;
    const uint64_t inter_slot_stride = (uint64_t)SC_MAX_BATCH_GPU * (F > 512U ? F : 512U) * 4ULL;
    const uint64_t inter_q8_stride   = (uint64_t)SC_MAX_BATCH_GPU * ((F > 512U ? F : 512U) / 32ULL) * 36ULL;

    for (uint32_t off = 0U; off < n_descs; off += SC_PF_MAX_CONC) {
        uint32_t cnt = n_descs - off;
        if (cnt > SC_PF_MAX_CONC) cnt = SC_PF_MAX_CONC;
        if (off > 0U) sc_vk_cmd_barrier_compute(cmd);
        uint32_t max_m = 1U;
        for (uint32_t k = 0U; k < cnt; ++k) {
            if (descs[off + k].M > max_m) max_m = descs[off + k].M;
            descs[off + k].inter_bda    = eng->bda_pf_moe_inter    + (uint64_t)k * inter_slot_stride;
            descs[off + k].inter_q8_bda = eng->bda_pf_moe_inter_q8 + (uint64_t)k * inter_q8_stride;
        }
        if (max_m > SC_MAX_BATCH_GPU) max_m = SC_MAX_BATCH_GPU;
        const uint32_t ms = m_spec_idx(max_m);
        const sc_vk_pipeline_t *p0 = &eng->p_moe_swiglu[exp_class][0][ms];
        const sc_vk_pipeline_t *p1 = &eng->p_moe_swiglu[exp_class][1][ms];
        uint32_t sg0  = p0->subgroup_size ? p0->subgroup_size : 32U;
        uint32_t sg1  = p1->subgroup_size ? p1->subgroup_size : 32U;
        uint32_t rpw0 = 64U / sg0;
        uint32_t rpw1 = moe_s1_rpw(exp_class, F, sg1);
        uint32_t gx0  = (F + rpw0 - 1U) / rpw0;
        uint32_t gx1  = (H + rpw1 - 1U) / rpw1;

        VkDeviceAddress chunk_bda = descs_bda + (uint64_t)off * sizeof(sc_moe_desc_t);
        pc_moe_swiglu_t pc0 = {
            .gate_bda = chunk_bda, .up_bda = (exp_class == 5U) ? eng->kbvq_cb_bda : 0ULL, .down_bda = 0ULL,
            .x_q8_bda = 0ULL, .out_bda = 0ULL,
            .hidden = H, .ff_dim = F, .M = max_m, .accum = 2U,
            .rw = { 0.0f, 0.0f, 0.0f, 0.0f }
        };
        sc_vk_cmd_dispatch(cmd, p0, &pc0, gx0, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        pc_moe_reduce_t pm2 = {
            .exp_bda = chunk_bda, .shexp_bda = 0ULL, .map_bda = 0ULL, .res_hc_bda = 0ULL, .inj_bda = 0ULL,
            .D = F, .hc = eng->hp.hc_count, .M = max_m, .top_k = 0U, .mode = 2U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm2, ((F >> 5U) + 3U) / 4U, max_m, cnt);
        sc_vk_cmd_barrier_compute(cmd);

        pc_moe_swiglu_t pc1 = pc0;
        sc_vk_cmd_dispatch(cmd, p1, &pc1, gx1, cnt, 1U);
    }
}

static void cmd_dispatch_pf_exl3_m4(
    sc_engine_t         *eng,
    VkCommandBuffer      cmd,
    const sc_moe_desc_t *descs,
    uint32_t             m4_base,
    uint32_t             n_descs
) {
    if (n_descs == 0U) return;
    const uint32_t H = eng->hp.hidden_size;
    const uint32_t F = eng->hp.moe_ff_dim;
    const uint32_t il = eng->exl3_pf_cur_layer;
    const uint64_t work_stride = ((uint64_t)(2U * H + 3U * F) * 4ULL * 4ULL + 255ULL) & ~255ULL;
    const uint32_t chunk_cap = 64U;
    for (uint32_t off = 0U; off < n_descs; off += chunk_cap) {
        uint32_t cnt = n_descs - off;
        if (cnt > chunk_cap) cnt = chunk_cap;
        if (off > 0U) sc_vk_cmd_barrier_compute(cmd);
        uint32_t gu_cnt[6] = { 0 }, gu_off[6] = { 0 }, gu_max_m[6] = { 0 };
        uint32_t dn_cnt[6] = { 0 }, dn_off[6] = { 0 }, dn_max_m[6] = { 0 };
        uint32_t max_m_all = 1U;
        for (uint32_t k = 0U; k < cnt; ++k) {
            uint32_t eid = eng->exl3_m4_eid[m4_base + off + k];
            uint8_t b = eng->exl3_bits2[il][eid];
            int ig = exl3_b2_idx((uint32_t)(b >> 4));
            int id = exl3_b2_idx((uint32_t)(b & 0x0FU));
            uint32_t em = descs[off + k].M;
            if (em > max_m_all) max_m_all = em;
            if (ig >= 0) { gu_cnt[ig]++; if (em > gu_max_m[ig]) gu_max_m[ig] = em; }
            if (id >= 0) { dn_cnt[id]++; if (em > dn_max_m[id]) dn_max_m[id] = em; }
        }
        uint32_t gacc = 0U, dacc = 0U;
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            gu_off[bi] = gacc; gacc += gu_cnt[bi];
            dn_off[bi] = dacc; dacc += dn_cnt[bi];
        }
        VkDeviceAddress d_gu_bda = 0ULL, d_dn_bda = 0ULL;
        sc_exl3_moe_desc_t *d_gu = (sc_exl3_moe_desc_t *)exl3_alloc_desc(eng, (uint64_t)cnt * sizeof(sc_exl3_moe_desc_t), &d_gu_bda);
        sc_exl3_moe_desc_t *d_dn = (sc_exl3_moe_desc_t *)exl3_alloc_desc(eng, (uint64_t)cnt * sizeof(sc_exl3_moe_desc_t), &d_dn_bda);
        if (!d_gu || !d_dn) return;
        uint32_t gu_cur[6], dn_cur[6];
        memcpy(gu_cur, gu_off, sizeof(gu_cur));
        memcpy(dn_cur, dn_off, sizeof(dn_cur));
        for (uint32_t k = 0U; k < cnt; ++k) {
            const sc_moe_desc_t *src = &descs[off + k];
            uint32_t eid = eng->exl3_m4_eid[m4_base + off + k];
            uint8_t b = eng->exl3_bits2[il][eid];
            uint32_t b2_gu = (uint32_t)(b >> 4);
            uint32_t b2_dn = (uint32_t)(b & 0x0FU);
            int ig = exl3_b2_idx(b2_gu);
            int id = exl3_b2_idx(b2_dn);
            if (ig < 0 || id < 0) continue;
            VkDeviceAddress wb = eng->bda_exl3_work + (uint64_t)k * work_stride;
            VkDeviceAddress xh_g = wb;
            VkDeviceAddress xh_u = xh_g + 4ULL * H * 4ULL;
            VkDeviceAddress xh_d = xh_u + 4ULL * H * 4ULL;
            VkDeviceAddress gate = xh_d + 4ULL * F * 4ULL;
            VkDeviceAddress up   = gate + 4ULL * F * 4ULL;
            sc_exl3_moe_desc_t ed;
            ed.exp_bda  = src->gate_bda;
            ed.x_bda    = src->x_q8_bda;
            ed.xh_g_bda = xh_g;
            ed.xh_u_bda = xh_u;
            ed.xh_d_bda = xh_d;
            ed.gate_bda = gate;
            ed.up_bda   = up;
            ed.out_bda  = src->out_bda;
            ed.M        = src->M;
            ed.b2_gu    = b2_gu;
            ed.b2_dn    = b2_dn;
            ed.pad0     = src->pad;
            for (uint32_t m = 0U; m < 4U; ++m) ed.rw[m] = src->rw[m];
            d_gu[gu_cur[ig]++] = ed;
            d_dn[dn_cur[id]++] = ed;
        }
        cmd_barrier_host_to_gpu(cmd);
        pc_moe_exl3_t pxf0 = { .desc_bda = d_gu_bda, .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_xf[0], &pxf0, max_m_all, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            if (gu_cnt[bi] == 0U) continue;
            uint32_t ms = m_spec_idx(gu_max_m[bi]);
            pc_moe_exl3_t pg = {
                .desc_bda = d_gu_bda + (uint64_t)gu_off[bi] * sizeof(sc_exl3_moe_desc_t),
                .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_g[bi][ms], &pg, F / 128U, gu_cnt[bi], 2U);
        }
        sc_vk_cmd_barrier_compute(cmd);
        pc_moe_exl3_t pxf1 = { .desc_bda = d_dn_bda, .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_xf[1], &pxf1, max_m_all, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            if (dn_cnt[bi] == 0U) continue;
            uint32_t ms = m_spec_idx(dn_max_m[bi]);
            pc_moe_exl3_t pd = {
                .desc_bda = d_dn_bda + (uint64_t)dn_off[bi] * sizeof(sc_exl3_moe_desc_t),
                .hidden = H, .ff_dim = F, .flags = 0U, .pad0 = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_exl3_d[bi][ms], &pd, H / 128U, dn_cnt[bi], 1U);
        }
    }
}

static void cmd_dispatch_pf_exl3_m16(
    sc_engine_t             *eng,
    VkCommandBuffer          cmd,
    const sc_pf_gemm_desc_t *gdescs,
    uint32_t                 m16_base,
    uint32_t                 n_descs
) {
    if (n_descs == 0U) return;
    const uint32_t H = eng->hp.hidden_size;
    const uint32_t F = eng->hp.moe_ff_dim;
    const uint32_t il = eng->exl3_pf_cur_layer;
    const uint32_t a_stride_gu = (16U + H + 15U) & ~15U;
    const uint32_t a_stride_dn = (16U + F + 15U) & ~15U;
    const uint64_t work_stride = ((uint64_t)(2U * a_stride_gu + a_stride_dn + 2U * F * 4U) * 16ULL + 255ULL) & ~255ULL;
    const uint32_t chunk_cap = 32U;
    for (uint32_t off = 0U; off < n_descs; off += chunk_cap) {
        uint32_t cnt = n_descs - off;
        if (cnt > chunk_cap) cnt = chunk_cap;
        if (off > 0U) sc_vk_cmd_barrier_compute(cmd);
        uint32_t gu_cnt[6] = { 0 }, gu_off[6] = { 0 };
        uint32_t dn_cnt[6] = { 0 }, dn_off[6] = { 0 };
        uint32_t max_m_all = 1U;
        for (uint32_t k = 0U; k < cnt; ++k) {
            uint32_t eid = eng->exl3_m16_eid[m16_base + off + k];
            uint8_t b = eng->exl3_bits2[il][eid];
            int ig = exl3_b2_idx((uint32_t)(b >> 4));
            int id = exl3_b2_idx((uint32_t)(b & 0x0FU));
            if (gdescs[off + k].M > max_m_all) max_m_all = gdescs[off + k].M;
            if (ig >= 0) gu_cnt[ig]++;
            if (id >= 0) dn_cnt[id]++;
        }
        uint32_t gacc = 0U, dacc = 0U;
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            gu_off[bi] = gacc; gacc += gu_cnt[bi];
            dn_off[bi] = dacc; dacc += dn_cnt[bi];
        }
        VkDeviceAddress d_gu_bda = 0ULL, d_dn_bda = 0ULL, rw_bda0 = 0ULL;
        sc_exl3_pf_desc_t *d_gu = (sc_exl3_pf_desc_t *)exl3_alloc_desc(eng, (uint64_t)cnt * sizeof(sc_exl3_pf_desc_t), &d_gu_bda);
        sc_exl3_pf_desc_t *d_dn = (sc_exl3_pf_desc_t *)exl3_alloc_desc(eng, (uint64_t)cnt * sizeof(sc_exl3_pf_desc_t), &d_dn_bda);
        float *rw_ptr = (float *)exl3_alloc_desc(eng, (uint64_t)cnt * 16ULL * sizeof(float), &rw_bda0);
        if (!d_gu || !d_dn || !rw_ptr) return;
        uint32_t gu_cur[6], dn_cur[6];
        memcpy(gu_cur, gu_off, sizeof(gu_cur));
        memcpy(dn_cur, dn_off, sizeof(dn_cur));
        for (uint32_t k = 0U; k < cnt; ++k) {
            const sc_pf_gemm_desc_t *src = &gdescs[off + k];
            uint32_t eid = eng->exl3_m16_eid[m16_base + off + k];
            uint8_t b = eng->exl3_bits2[il][eid];
            uint32_t b2_gu = (uint32_t)(b >> 4);
            uint32_t b2_dn = (uint32_t)(b & 0x0FU);
            int ig = exl3_b2_idx(b2_gu);
            int id = exl3_b2_idx(b2_dn);
            if (ig < 0 || id < 0) continue;
            memcpy(rw_ptr + (size_t)k * 16U, src->rw, 16U * sizeof(float));
            VkDeviceAddress wb = eng->bda_exl3_work + (uint64_t)k * work_stride;
            VkDeviceAddress a_g = wb;
            VkDeviceAddress a_u = a_g + 16ULL * a_stride_gu;
            VkDeviceAddress a_d = a_u + 16ULL * a_stride_gu;
            VkDeviceAddress g_o = a_d + 16ULL * a_stride_dn;
            VkDeviceAddress u_o = g_o + 16ULL * F * 4ULL;
            sc_exl3_pf_desc_t pd;
            memset(&pd, 0, sizeof(pd));
            pd.exp_bda     = src->gate_bda;
            pd.x_bda       = src->x_q8_bda;
            pd.a_rec_g_bda = a_g;
            pd.a_rec_u_bda = a_u;
            pd.gate_bda    = g_o;
            pd.up_bda      = u_o;
            pd.out_bda     = src->out_bda;
            pd.rw_bda      = rw_bda0 + (uint64_t)k * 16ULL * sizeof(float);
            pd.M           = src->M;
            pd.b2_gu       = b2_gu;
            pd.b2_dn       = b2_dn;
            pd.a_stride    = a_stride_gu;
            pd.tok_off     = 1U;
            memcpy(pd.tok_pack, src->tok_pack, sizeof(pd.tok_pack));
            d_gu[gu_cur[ig]++] = pd;
            pd.a_rec_g_bda = a_d;
            pd.a_rec_u_bda = 0ULL;
            pd.a_stride    = a_stride_dn;
            pd.tok_off     = 0U;
            d_dn[dn_cur[id]++] = pd;
        }
        cmd_barrier_host_to_gpu(cmd);
        pc_moe_pf_exl3_t pq0 = { .desc_bda = d_gu_bda, .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_q[0], &pq0, max_m_all, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            if (gu_cnt[bi] == 0U) continue;
            pc_moe_pf_exl3_t pg = {
                .desc_bda = d_gu_bda + (uint64_t)gu_off[bi] * sizeof(sc_exl3_pf_desc_t),
                .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_g[bi][0], &pg, F / 128U, gu_cnt[bi], 2U);
        }
        sc_vk_cmd_barrier_compute(cmd);
        pc_moe_pf_exl3_t pq1 = { .desc_bda = d_dn_bda, .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_q[1], &pq1, max_m_all, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            if (dn_cnt[bi] == 0U) continue;
            pc_moe_pf_exl3_t pd = {
                .desc_bda = d_dn_bda + (uint64_t)dn_off[bi] * sizeof(sc_exl3_pf_desc_t),
                .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_g[bi][1], &pd, H / 128U, dn_cnt[bi], 1U);
        }
    }
}

static void cmd_dispatch_pf_exl3_m64(
    sc_engine_t             *eng,
    VkCommandBuffer          cmd,
    const sc_exl3_m64_job_t *jobs,
    uint32_t                 n_jobs
) {
    if (n_jobs == 0U) return;
    const uint32_t H = eng->hp.hidden_size;
    const uint32_t F = eng->hp.moe_ff_dim;
    const uint32_t il = eng->exl3_pf_cur_layer;
    const uint64_t out_tok_stride = (uint64_t)H * 4ULL;
    const uint32_t a_stride_gu = (16U + H + 15U) & ~15U;
    const uint32_t a_stride_dn = (16U + F + 15U) & ~15U;
    const uint64_t work_stride = ((uint64_t)(2U * a_stride_gu + a_stride_dn + 2U * F * 4U) * 64ULL + 255ULL) & ~255ULL;
    const uint32_t chunk_cap = (eng->exl3_work_size / work_stride < 48ULL)
                             ? (uint32_t)(eng->exl3_work_size / work_stride) : 48U;
    if (chunk_cap == 0U) return;
    for (uint32_t off = 0U; off < n_jobs; off += chunk_cap) {
        uint32_t cnt = n_jobs - off;
        if (cnt > chunk_cap) cnt = chunk_cap;
        if (off > 0U) sc_vk_cmd_barrier_compute(cmd);
        uint32_t gu_cnt[6] = { 0 }, gu_off[6] = { 0 };
        uint32_t dn_cnt[6] = { 0 }, dn_off[6] = { 0 };
        uint32_t max_m_all = 1U;
        for (uint32_t k = 0U; k < cnt; ++k) {
            uint8_t b = eng->exl3_bits2[il][jobs[off + k].eid];
            int ig = exl3_b2_idx((uint32_t)(b >> 4));
            int id = exl3_b2_idx((uint32_t)(b & 0x0FU));
            if (jobs[off + k].cnt > max_m_all) max_m_all = jobs[off + k].cnt;
            if (ig >= 0) gu_cnt[ig]++;
            if (id >= 0) dn_cnt[id]++;
        }
        uint32_t gacc = 0U, dacc = 0U;
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            gu_off[bi] = gacc; gacc += gu_cnt[bi];
            dn_off[bi] = dacc; dacc += dn_cnt[bi];
        }
        VkDeviceAddress d_gu_bda = 0ULL, d_dn_bda = 0ULL, rw_bda0 = 0ULL, ti_bda0 = 0ULL;
        sc_exl3_pf_desc_t *d_gu = (sc_exl3_pf_desc_t *)exl3_alloc_desc(eng, (uint64_t)cnt * sizeof(sc_exl3_pf_desc_t), &d_gu_bda);
        sc_exl3_pf_desc_t *d_dn = (sc_exl3_pf_desc_t *)exl3_alloc_desc(eng, (uint64_t)cnt * sizeof(sc_exl3_pf_desc_t), &d_dn_bda);
        float *rw_ptr    = (float *)exl3_alloc_desc(eng, (uint64_t)cnt * 64ULL * sizeof(float), &rw_bda0);
        uint32_t *ti_ptr = (uint32_t *)exl3_alloc_desc(eng, (uint64_t)cnt * 64ULL * sizeof(uint32_t), &ti_bda0);
        if (!d_gu || !d_dn || !rw_ptr || !ti_ptr) return;
        uint32_t gu_cur[6], dn_cur[6];
        memcpy(gu_cur, gu_off, sizeof(gu_cur));
        memcpy(dn_cur, dn_off, sizeof(dn_cur));
        for (uint32_t k = 0U; k < cnt; ++k) {
            const sc_exl3_m64_job_t *jb = &jobs[off + k];
            uint8_t b = eng->exl3_bits2[il][jb->eid];
            uint32_t b2_gu = (uint32_t)(b >> 4);
            uint32_t b2_dn = (uint32_t)(b & 0x0FU);
            int ig = exl3_b2_idx(b2_gu);
            int id = exl3_b2_idx(b2_dn);
            if (ig < 0 || id < 0) continue;
            float *rw_k    = rw_ptr + (size_t)k * 64U;
            uint32_t *ti_k = ti_ptr + (size_t)k * 64U;
            for (uint32_t m = 0U; m < jb->cnt; ++m) {
                ti_k[m] = (uint32_t)jb->tok_m[jb->off + m];
                rw_k[m] = jb->tok_w[jb->off + m];
            }
            VkDeviceAddress tidx_bda = ti_bda0 + (uint64_t)k * 64ULL * sizeof(uint32_t);
            VkDeviceAddress wb = eng->bda_exl3_work + (uint64_t)k * work_stride;
            VkDeviceAddress a_g = wb;
            VkDeviceAddress a_u = a_g + 64ULL * a_stride_gu;
            VkDeviceAddress a_d = a_u + 64ULL * a_stride_gu;
            VkDeviceAddress g_o = a_d + 64ULL * a_stride_dn;
            VkDeviceAddress u_o = g_o + 64ULL * F * 4ULL;
            sc_exl3_pf_desc_t pd;
            memset(&pd, 0, sizeof(pd));
            pd.exp_bda     = jb->exp_bda;
            pd.x_bda       = eng->bda_exl3_pf_cur;
            pd.a_rec_g_bda = a_g;
            pd.a_rec_u_bda = a_u;
            pd.gate_bda    = g_o;
            pd.up_bda      = u_o;
            pd.out_bda     = eng->bda_pf_moe_exp + (uint64_t)(jb->out_slot_base + jb->off) * out_tok_stride;
            pd.rw_bda      = rw_bda0 + (uint64_t)k * 64ULL * sizeof(float);
            pd.M           = jb->cnt;
            pd.b2_gu       = b2_gu;
            pd.b2_dn       = b2_dn;
            pd.a_stride    = a_stride_gu;
            pd.tok_off     = 2U;
            pd.pad0        = (uint32_t)(tidx_bda & 0xFFFFFFFFULL);
            pd.pad1        = (uint32_t)(tidx_bda >> 32);
            d_gu[gu_cur[ig]++] = pd;
            pd.a_rec_g_bda = a_d;
            pd.a_rec_u_bda = 0ULL;
            pd.a_stride    = a_stride_dn;
            pd.tok_off     = 0U;
            d_dn[dn_cur[id]++] = pd;
        }
        cmd_barrier_host_to_gpu(cmd);
        pc_moe_pf_exl3_t pq0 = { .desc_bda = d_gu_bda, .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_q[0], &pq0, max_m_all, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            if (gu_cnt[bi] == 0U) continue;
            pc_moe_pf_exl3_t pg = {
                .desc_bda = d_gu_bda + (uint64_t)gu_off[bi] * sizeof(sc_exl3_pf_desc_t),
                .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_g64[bi][0], &pg, F / 128U, gu_cnt[bi], 2U);
        }
        sc_vk_cmd_barrier_compute(cmd);
        pc_moe_pf_exl3_t pq1 = { .desc_bda = d_dn_bda, .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_q[1], &pq1, max_m_all, cnt, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            if (dn_cnt[bi] == 0U) continue;
            pc_moe_pf_exl3_t pd = {
                .desc_bda = d_dn_bda + (uint64_t)dn_off[bi] * sizeof(sc_exl3_pf_desc_t),
                .hidden = H, .ff_dim = F, .t0 = 0U, .pad0 = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_pf_exl3_g64[bi][1], &pd, H / 128U, dn_cnt[bi], 1U);
        }
    }
}

static void dispatch_pf_descs_classes(
    sc_engine_t       *eng,
    VkCommandBuffer    cmd,
    uint32_t           exp_class,
    sc_moe_desc_t     *descs_base,
    VkDeviceAddress    descs_bda0,
    const uint32_t     m4_off[2],
    const uint32_t     m4_cnt[2],
    sc_pf_gemm_desc_t *gdescs_base,
    VkDeviceAddress    gdescs_bda0,
    const uint32_t     m16_off[2],
    const uint32_t     m16_cnt[2]
) {
    if (eng->has_exl3) {
        bool prev = false;
        if (m4_cnt[0] > 0U) {
            cmd_dispatch_pf_exl3_m4(eng, cmd, descs_base + m4_off[0], m4_off[0], m4_cnt[0]);
            prev = true;
        }
        if (m16_cnt[0] > 0U) {
            if (prev) sc_vk_cmd_barrier_compute(cmd);
            cmd_dispatch_pf_exl3_m16(eng, cmd, gdescs_base + m16_off[0], m16_off[0], m16_cnt[0]);
            prev = true;
        }
        if (eng->exl3_m64_cnt > 0U) {
            if (prev) sc_vk_cmd_barrier_compute(cmd);
            cmd_dispatch_pf_exl3_m64(eng, cmd, eng->exl3_m64_jobs, eng->exl3_m64_cnt);
            eng->exl3_m64_cnt = 0U;
        }
        return;
    }
    const uint32_t shadow_ec = shadow_exp_class(eng);
    bool prev = false;
    for (int q2p = 0; q2p < 2; ++q2p) {
        uint32_t cls = (q2p == 1) ? shadow_ec : exp_class;
        if (m4_cnt[q2p] > 0U) {
            if (prev) sc_vk_cmd_barrier_compute(cmd);
            cmd_dispatch_pf_descs(eng, cmd, cls, descs_base + m4_off[q2p],
                                  descs_bda0 + (uint64_t)m4_off[q2p] * sizeof(sc_moe_desc_t), m4_cnt[q2p]);
            prev = true;
        }
        if (m16_cnt[q2p] > 0U) {
            if (prev) sc_vk_cmd_barrier_compute(cmd);
            cmd_dispatch_pf_gemm_descs(eng, cmd, cls, gdescs_base + m16_off[q2p],
                                       gdescs_bda0 + (uint64_t)m16_off[q2p] * sizeof(sc_pf_gemm_desc_t), m16_cnt[q2p]);
            prev = true;
        }
    }
}

static void record_pf_attn_sub(
    sc_engine_t           *eng,
    VkCommandBuffer        cmd,
    uint32_t               il,
    uint32_t               sb,
    uint32_t               sub,
    uint32_t               sm,
    uint32_t               pos,
    bool                   save_ckpts,
    uint32_t               ckpt_base,
    uint32_t               n_save,
    bool                   save_pre_ckpt0,
    const sc_df2_tree_t   *tree
) {
    const sc_hparams_t   *hp      = &eng->hp;
    const sc_gpu_layer_t *L       = &eng->layers[il];
    const bool            is_recr = (hp->recurrent_layers[il] != 0U);
        if (is_recr) {
            const sc_gpu_recr_t *rs = &eng->recr[eng->recr_slot[il]];
            const uint32_t conv_dim = hp->ssm_state_size * hp->ssm_group_count * 2U +
                                      hp->ssm_state_size * hp->ssm_time_step_rank;
            const uint32_t val_dim  = hp->ssm_state_size * hp->ssm_time_step_rank;
            (void)val_dim;
            cmd_matvec(eng, cmd, &L->attn_qkv_gate, eng->bda_cur, eng->bda_cur_q8, eng->bda_b0, sm, 0U, 1.0f);
            cmd_matvec(eng, cmd, &L->ssm_beta_alpha, eng->bda_cur, eng->bda_cur_q8, eng->bda_b2, sm, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            if (eng->burst_cap_active && eng->recr_slot[il] >= 0 && (uint32_t)eng->recr_slot[il] < eng->n_recr &&
                sub + sm <= eng->burst_cap_p && sm <= 129U) {
                const uint64_t rp_base = eng->burst_rp_off +
                    (uint64_t)eng->recr_slot[il] * eng->burst_rp_layer_stride;
                VkBufferCopy rp_qkv[129];
                VkBufferCopy rp_ba[129];
                for (uint32_t m = 0U; m < sm; ++m) {
                    uint64_t dst_m = rp_base + (uint64_t)(sub + m) * (8256ULL * 4ULL);
                    rp_qkv[m].srcOffset = eng->off_b0 + (uint64_t)m * (12288ULL * 4ULL);
                    rp_qkv[m].dstOffset = dst_m;
                    rp_qkv[m].size      = 8192ULL * 4ULL;
                    rp_ba[m].srcOffset  = eng->off_b2 + (uint64_t)m * (64ULL * 4ULL);
                    rp_ba[m].dstOffset  = dst_m + (8192ULL * 4ULL);
                    rp_ba[m].size       = 64ULL * 4ULL;
                }
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->ckpt_slab.buffer, sm, rp_qkv);
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->ckpt_slab.buffer, sm, rp_ba);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
            }

            const uint32_t dn_save = (save_ckpts && n_save > 0U && eng->ckpt_cap > 0U &&
                                      eng->ckpt_slab.buffer != VK_NULL_HANDLE && sub < n_save)
                                   ? ((n_save - sub < sm) ? (n_save - sub) : sm) : 0U;
            const uint64_t ck_base_bda = dn_save
                ? (eng->ckpt_slab.bda + (uint64_t)(ckpt_base + sub) * eng->state_slab.size) : 0ULL;
            const bool ssm_q8 = mat_needs_q8_1(L->ssm_out.type);
            const bool use_dn_fused = (sm <= 8U) && (eng->conv_alt_slab.buffer != VK_NULL_HANDLE) &&
                                      (hp->ssm_group_count == 16U) && (hp->ssm_time_step_rank == 32U) &&
                                      (hp->ssm_state_size == 128U) && (hp->ssm_conv_kernel == 4U) &&
                                      (!tree || (dn_save == sm && eng->conv_parity[il] == 0U));
            uint32_t tree_dn_par = 0U;
            if (tree) {
                tree_dn_par = 2U | (eng->conv_parity[il] & 1U);
                for (uint32_t tm = 0U; tm < sm && tm < 8U; ++tm) {
                    uint32_t pu = (tree->parents[tm] < 0) ? 7U : (uint32_t)tree->parents[tm];
                    tree_dn_par |= ((pu & 7U) << (2U + 3U * tm));
                }
            }

            if (use_dn_fused) {
                const bool do_rp = (!tree && eng->dn_replay_slab.buffer != VK_NULL_HANDLE &&
                                    !(getenv("SC_NO_RP") && getenv("SC_NO_RP")[0] == '1') &&
                                    sub == 0U && !save_pre_ckpt0 && ckpt_base == 0U &&
                                    (dn_save >= 3U || (eng->slim_ckpt && dn_save >= 2U)) &&
                                    sm <= 8U && eng->conv_parity[il] <= 1U);
                uint64_t rp_bda = do_rp
                    ? (eng->dn_replay_slab.bda + (uint64_t)eng->recr_slot[il] * eng->dn_replay_layer_stride) : 0ULL;
                pc_deltanet_ckpt_t dn2 = {
                    .qkv_in_bda   = eng->bda_b0,
                    .qkv_out_bda  = ssm_q8 ? eng->bda_tmp_q8 : eng->bda_b4,
                    .state_bda    = rs->ssm_bda,
                    .w_conv_or_z  = L->ssm_conv1d,
                    .ba_bda       = eng->bda_b2,
                    .ssm_dt_bda   = L->ssm_dt,
                    .ssm_a_bda    = L->ssm_a,
                    .ssm_norm_bda = L->ssm_norm,
                    .M = sm, .mode = 2U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                    .ckpt_bda     = dn_save ? (ck_base_bda + rs->ssm_off) : 0ULL,
                    .ckpt_stride  = eng->state_slab.size,
                    .n_save       = dn_save,
                    .out_q8       = ssm_q8 ? 1U : 0U,
                    .conv_alt_bda = rs->conv_alt_bda,
                    .conv_rel_off = (int32_t)((int64_t)rs->conv_off - (int64_t)rs->ssm_off),
                    .conv_parity  = tree ? tree_dn_par : (eng->conv_parity[il] | (do_rp ? 0x80000000U : 0U)),
                    .replay_bda   = rp_bda
                };
                if (do_rp) { eng->dn_replay_valid = true; eng->dn_replay_n_save = dn_save; }
                const sc_vk_pipeline_t *dn_pipe = (!tree && sm <= SC_MAX_BATCH_GPU) ? &eng->p_deltanet_ckpt : &eng->p_deltanet_ckpt_m8;
                sc_vk_cmd_dispatch(cmd, dn_pipe, &dn2, hp->ssm_time_step_rank, 1U, 1U);
                if (!tree) eng->conv_parity[il] ^= 1U;
            } else {
                pc_deltanet_ckpt_t dn0 = {
                    .qkv_in_bda = eng->bda_b0, .qkv_out_bda = eng->bda_b3,
                    .state_bda  = rs->conv_bda, .w_conv_or_z = L->ssm_conv1d,
                    .M = sm, .mode = 0U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                    .ckpt_bda = dn_save ? (ck_base_bda + rs->conv_off) : 0ULL,
                    .ckpt_stride = eng->state_slab.size, .n_save = dn_save,
                    .conv_parity = tree_dn_par
                };
                sc_vk_cmd_dispatch(cmd, tree ? &eng->p_deltanet_ckpt_m8 : &eng->p_deltanet_ckpt, &dn0, conv_dim / 256U, 1U, 1U);
                sc_vk_cmd_barrier_compute(cmd);

                if (tree && sm <= 8U) {
                    pc_deltanet_ckpt_t dn1 = {
                        .qkv_in_bda = eng->bda_b3, .qkv_out_bda = ssm_q8 ? eng->bda_tmp_q8 : eng->bda_b4,
                        .state_bda  = rs->ssm_bda, .w_conv_or_z = eng->bda_b0,
                        .ba_bda     = eng->bda_b2, .ssm_dt_bda  = L->ssm_dt,
                        .ssm_a_bda  = L->ssm_a,    .ssm_norm_bda = L->ssm_norm,
                        .M = sm, .mode = 1U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                        .ckpt_bda = dn_save ? (ck_base_bda + rs->ssm_off) : 0ULL,
                        .ckpt_stride = eng->state_slab.size, .n_save = dn_save,
                        .out_q8 = ssm_q8 ? 1U : 0U,
                        .conv_parity = tree_dn_par
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_deltanet_ckpt_m8, &dn1, hp->ssm_time_step_rank, 1U, 1U);
                } else if (sm > SC_MAX_BATCH_GPU) {
                    pc_deltanet_ckpt_t dn1 = {
                        .qkv_in_bda = eng->bda_b3, .qkv_out_bda = eng->bda_b4,
                        .state_bda  = rs->ssm_bda, .w_conv_or_z = eng->bda_b0,
                        .ba_bda     = eng->bda_b2, .ssm_dt_bda  = L->ssm_dt,
                        .ssm_a_bda  = L->ssm_a,    .ssm_norm_bda = L->ssm_norm,
                        .M = sm, .mode = 1U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                        .ckpt_bda = dn_save ? (ck_base_bda + rs->ssm_off) : 0ULL,
                        .ckpt_stride = eng->state_slab.size, .n_save = dn_save,
                        .out_q8 = ssm_q8 ? 1U : 0U
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_deltanet_prefill, &dn1, hp->ssm_time_step_rank, 8U, 1U);
                    sc_vk_cmd_barrier_compute(cmd);
                    pc_deltanet_ckpt_t dn2 = dn1;
                    dn2.qkv_in_bda  = eng->bda_b4;
                    dn2.qkv_out_bda = ssm_q8 ? eng->bda_tmp_q8 : eng->bda_b4;
                    dn2.mode        = 2U;
                    dn2.ckpt_bda    = 0ULL;
                    dn2.n_save      = 0U;
                    sc_vk_cmd_dispatch(cmd, &eng->p_deltanet_prefill, &dn2, hp->ssm_time_step_rank, (sm + 1U) >> 1U, 1U);
                } else {
                    pc_deltanet_ckpt_t dn1 = {
                        .qkv_in_bda = eng->bda_b3, .qkv_out_bda = ssm_q8 ? eng->bda_tmp_q8 : eng->bda_b4,
                        .state_bda  = rs->ssm_bda, .w_conv_or_z = eng->bda_b0,
                        .ba_bda     = eng->bda_b2, .ssm_dt_bda  = L->ssm_dt,
                        .ssm_a_bda  = L->ssm_a,    .ssm_norm_bda = L->ssm_norm,
                        .M = sm, .mode = 1U, .eps = hp->rms_eps, .n_k_heads = hp->ssm_group_count,
                        .ckpt_bda = dn_save ? (ck_base_bda + rs->ssm_off) : 0ULL,
                        .ckpt_stride = eng->state_slab.size, .n_save = dn_save,
                        .out_q8 = ssm_q8 ? 1U : 0U
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_deltanet_ckpt, &dn1, hp->ssm_time_step_rank, 1U, 1U);
                }
            }
            sc_vk_cmd_barrier_compute(cmd);

            cmd_matvec(eng, cmd, &L->ssm_out, eng->bda_b4, ssm_q8 ? eng->bda_tmp_q8 : 0ULL, eng->bda_out, sm, 0U, 1.0f);
            if (eng->has_writer_overlay) {
                sc_vk_cmd_barrier_compute(cmd);
                cmd_writer_overlay(eng, cmd, eng->bda_out, sm);
            }
            sc_vk_cmd_barrier_compute(cmd);
        } else {
            const sc_gpu_qsa_t *qc = &eng->qsa[eng->qsa_slot[il]];
            const uint32_t n_hq  = hp->n_heads_q;
            const uint32_t n_hkv = hp->n_heads_kv;
            const uint32_t hdim  = hp->key_length;
            const uint32_t kpool = (uint32_t)hp->compress_ratios[il];
            const uint64_t qoff0 = eng->pf_qsa_ctrl_off + (uint64_t)sb * (uint64_t)SC_PF_QSA_CTRL_SUB;
            uint8_t       *qptr0 = eng->bar_pf_ctrl_ptr + qoff0;
            VkDeviceAddress qbda0 = eng->bar_pf_ctrl_bda + qoff0;

            cmd_matvec(eng, cmd, &L->attn_q, eng->bda_cur, eng->bda_cur_q8, eng->bda_b0, sm, 0U, 1.0f);
            cmd_matvec(eng, cmd, &L->attn_k, eng->bda_cur, eng->bda_cur_q8, eng->rb_k_cur_bda, sm, 0U, 1.0f);
            cmd_matvec(eng, cmd, &L->attn_v, eng->bda_cur, eng->bda_cur_q8, eng->rb_v_cur_bda, sm, 0U, 1.0f);
            cmd_attn_lora_qkv(eng, cmd, il, eng->bda_cur, eng->bda_b0, eng->rb_k_cur_bda, eng->rb_v_cur_bda, sm);

            uint32_t n_pool_total = (kpool > 0U) ? ((pos + sm) / kpool) : 0U;
            uint32_t top_k_pools  = (kpool > 0U) ? (hp->idx_top_k / kpool) : 0U;
            uint32_t new_pools[SC_PF_SUB], n_new_pools = 0U;
            int32_t  new_ppos[SC_PF_SUB];
            if (kpool > 0U && L->idx_k_proj.bda && L->idx_q_proj.bda) {
                emit_idx_k_proj_ring(eng, cmd, &L->idx_k_proj, eng->bda_cur, eng->bda_cur_q8,
                                     qc->idx_raw_bda, hp->idx_key_length, pos, sm);
                if (n_pool_total > top_k_pools) {
                    cmd_matvec(eng, cmd, &L->idx_q_proj, eng->bda_cur, eng->bda_cur_q8, eng->bda_b1, sm, 0U, 1.0f);
                }
                for (uint32_t m = 0U; m < sm && !tree; ++m) {
                    uint32_t pt = pos + m;
                    if (((pt + 1U) % kpool) == 0U && n_new_pools < SC_PF_SUB) {
                        new_pools[n_new_pools] = pt / kpool;
                        new_ppos[n_new_pools]  = (int32_t)((pt / kpool) * kpool);
                        n_new_pools++;
                    }
                }
            }
            sc_vk_cmd_barrier_compute(cmd);

            VkDeviceAddress tpos_bda = 0ULL;
            if (tree) {
                int32_t *tpos = (int32_t *)(qptr0 + (SC_PF_QSA_CTRL_SUB - 64U));
                for (uint32_t m = 0U; m < sm && m < 8U; ++m) tpos[m] = (int32_t)(pos + tree->depths[m]);
                tpos_bda = qbda0 + (uint64_t)(SC_PF_QSA_CTRL_SUB - 64U);
            }
            pc_rmsnorm_rope_t pr_q = {
                .in_bda = eng->bda_b0, .w_bda = L->attn_q_norm, .out_bda = eng->bda_b0, .pos_bda = tpos_bda,
                .n_heads = n_hq, .head_dim = hdim, .in_stride = hdim * 2U, .out_stride = hdim * 2U,
                .M = sm, .flags = 3U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
                .rope_dim = hp->rope_dim, .pos0 = (int32_t)pos,
                .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
                .sec2 = (uint32_t)hp->rope_sections[2], .pad = 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_rmsnorm_rope, &pr_q, n_hq, sm, 1U);
            pc_rmsnorm_rope_t pr_k = pr_q;
            pr_k.in_bda = eng->rb_k_cur_bda; pr_k.w_bda = L->attn_k_norm; pr_k.out_bda = eng->rb_k_cur_bda;
            pr_k.n_heads = n_hkv; pr_k.in_stride = hdim; pr_k.out_stride = hdim;
            sc_vk_cmd_dispatch(cmd, &eng->p_rmsnorm_rope, &pr_k, n_hkv, sm, 1U);

            if (n_new_pools > 0U) {
                memcpy(qptr0 + 0U,                  new_pools, n_new_pools * sizeof(uint32_t));
                memcpy(qptr0 + SC_PF_SUB * 4U,      new_ppos,  n_new_pools * sizeof(int32_t));
                pc_qsa_idx_t pi0 = {
                    .a_bda = qc->idx_raw_bda, .b_bda = qc->idx_pool_bda, .c_bda = L->idx_k_norm,
                    .d_bda = qbda0 + 0ULL, .e_bda = qbda0 + (uint64_t)SC_PF_SUB * 4ULL,
                    .n_pool = n_new_pools, .top_k_pools = hp->idx_top_k / kpool, .max_sel = 2051U,
                    .M = sm, .mode = 0U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
                    .rope_dim = hp->rope_dim,
                    .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
                    .sec2 = (uint32_t)hp->rope_sections[2]
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi0, n_new_pools, 1U, 1U);
            }
            sc_vk_cmd_barrier_compute(cmd);

            pc_kv_store_t pkv = {
                .k_src_bda = eng->rb_k_cur_bda, .v_src_bda = eng->rb_v_cur_bda,
                .k_dst_bda = qc->k_tbl_bda, .v_dst_bda = qc->v_tbl_bda,
                .hdim = hdim, .n_hkv = n_hkv, .pos = pos, .M = sm,
                .kv_f16 = eng->cfg.kv_f16 ? 1U : 0U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_kv_store, &pkv, hdim / 32U, sm * n_hkv, 2U);
            sc_vk_cmd_barrier_compute(cmd);

            /* P8-7B: Single-dispatch dense causal QSA Flash-Attn when n_pool_total <= top_k_pools (0 barriers!) */
            if (tree && n_hq <= 16U && (n_hq % n_hkv) == 0U) {
                uint64_t tmasks = 0ULL;
                for (uint32_t m = 0U; m < sm && m < 8U; ++m) tmasks |= ((uint64_t)tree->anc_mask[m] << (m * 8U));
                pc_qsa_attn_t pa = {
                    .q_bda = eng->bda_b0, .gate_bda = eng->bda_b0 + (uint64_t)hdim * 4ULL,
                    .k_cache_bda = qc->k_tbl_bda, .v_cache_bda = qc->v_tbl_bda,
                    .sel_cells_bda = tmasks, .sel_counts_bda = 0ULL,
                    .out_bda = eng->bda_b2,
                    .n_heads_q = n_hq, .n_heads_kv = n_hkv,
                    .max_sel = 0x80000000U, .dense_len = pos,
                    .q_head_stride = hdim * 2U, .gate_head_stride = hdim * 2U,
                    .scale = 1.0f / sqrtf((float)hdim)
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_qsa_attn_split[eng->cfg.kv_f16 ? 0U : 1U], &pa, n_hkv, sm, 1U);
            } else if (n_pool_total <= top_k_pools && n_hq <= 16U && (n_hq % n_hkv) == 0U) {
                pc_qsa_attn_t pa = {
                    .q_bda = eng->bda_b0, .gate_bda = eng->bda_b0 + (uint64_t)hdim * 4ULL,
                    .k_cache_bda = qc->k_tbl_bda, .v_cache_bda = qc->v_tbl_bda,
                    .sel_cells_bda = 0ULL, .sel_counts_bda = 0ULL,
                    .out_bda = eng->bda_b2,
                    .n_heads_q = n_hq, .n_heads_kv = n_hkv,
                    .max_sel = 0U, .dense_len = pos + 1U,
                    .q_head_stride = hdim * 2U, .gate_head_stride = hdim * 2U,
                    .scale = 1.0f / sqrtf((float)hdim)
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_qsa_attn_split[eng->cfg.kv_f16 ? 0U : 1U], &pa, n_hkv, sm, 1U);
            } else {
            /* Batch QSA prefill up to qm=64 using GQA Flash-Decoding (gz=1) to cut barriers 16x */
            uint32_t max_qm = 64U;
            if (n_pool_total > top_k_pools && eng->qsa_scores_u32 > 0U) {
                uint32_t ql = eng->qsa_scores_u32 / n_pool_total;
                if (ql < max_qm) max_qm = ql;
                if (max_qm < SC_MAX_BATCH_GPU) max_qm = SC_MAX_BATCH_GPU;
            }
            if (n_hq > 16U || (n_hq % n_hkv) != 0U) max_qm = SC_MAX_BATCH_GPU;
            for (uint32_t qsub = 0U, qi = 0U, qm = 0U; qsub < sm; qsub += qm, ++qi) {
                qm = sm - qsub;
                if (qm > max_qm) qm = max_qm;
                uint32_t qpos = pos + qsub;
                uint8_t        *qpos_ptr = qptr0 + SC_PF_SUB * 8U + qsub * 4U;
                uint8_t        *maxp_ptr = qptr0 + SC_PF_SUB * 12U + qsub * 4U;
                VkDeviceAddress qpos_bda = qbda0 + (uint64_t)SC_PF_SUB * 8ULL + (uint64_t)qsub * 4ULL;
                VkDeviceAddress maxp_bda = qbda0 + (uint64_t)SC_PF_SUB * 12ULL + (uint64_t)qsub * 4ULL;
                VkDeviceAddress qb_s = eng->bda_b0 + (uint64_t)qsub * n_hq * hdim * 2ULL * 4ULL;
                VkDeviceAddress b1_s = eng->bda_b1 + (uint64_t)qsub * hp->idx_head_count * hp->idx_key_length * 4ULL;
                VkDeviceAddress b2_s = eng->bda_b2 + (uint64_t)qsub * n_hq * hdim * 4ULL;
                uint32_t q_npool = (kpool > 0U) ? ((qpos + qm) / kpool) : 0U;
                if (qi > 0U) sc_vk_cmd_barrier_compute(cmd);

                bool use_sel = false;
                if (kpool > 0U && L->idx_k_proj.bda && L->idx_q_proj.bda && (qm > 1U || q_npool > top_k_pools)) {
                    int32_t *qpos_b = (int32_t *)qpos_ptr;
                    int32_t *maxp_b = (int32_t *)maxp_ptr;
                    for (uint32_t m = 0U; m < qm; ++m) {
                        qpos_b[m] = (int32_t)(qpos + m);
                        maxp_b[m] = (int32_t)((qpos + m + 1U) / kpool) - 1;
                    }
                    if (q_npool > top_k_pools) {
                        pc_qsa_idx_t pi1 = {
                            .a_bda = b1_s, .b_bda = L->idx_q_norm, .c_bda = qpos_bda,
                            .n_pool = q_npool, .top_k_pools = top_k_pools, .max_sel = 2051U,
                            .M = qm, .mode = 1U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
                            .rope_dim = hp->rope_dim,
                            .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
                            .sec2 = (uint32_t)hp->rope_sections[2]
                        };
                        sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi1, hp->idx_head_count, qm, 1U);
                        sc_vk_cmd_barrier_compute(cmd);
                        pc_qsa_idx_t pi2 = pi1;
                        pi2.a_bda = b1_s; pi2.b_bda = qc->idx_pool_bda;
                        pi2.c_bda = eng->bda_qsa_scores; pi2.d_bda = maxp_bda; pi2.mode = 2U;
                        sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi2, q_npool, qm, 1U);
                        sc_vk_cmd_barrier_compute(cmd);
                    }
                    pc_qsa_idx_t pi3 = {
                        .a_bda = eng->bda_qsa_scores, .b_bda = eng->bda_qsa_sel_cells,
                        .c_bda = eng->bda_qsa_sel_cnts, .d_bda = qpos_bda,
                        .n_pool = q_npool, .top_k_pools = top_k_pools, .max_sel = 2051U,
                        .M = qm, .mode = 3U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
                        .rope_dim = hp->rope_dim,
                        .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
                        .sec2 = (uint32_t)hp->rope_sections[2]
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi3, 1U, qm, 1U);
                    sc_vk_cmd_barrier_compute(cmd);
                    use_sel = true;
                } else if (qm > 1U) {
                    int32_t *qpos_b = (int32_t *)qpos_ptr;
                    for (uint32_t m = 0U; m < qm; ++m) qpos_b[m] = (int32_t)(qpos + m);
                    pc_qsa_idx_t pi3 = {
                        .a_bda = eng->bda_qsa_scores, .b_bda = eng->bda_qsa_sel_cells,
                        .c_bda = eng->bda_qsa_sel_cnts, .d_bda = qpos_bda,
                        .n_pool = 0U, .top_k_pools = eng->max_ctx, .max_sel = 2051U,
                        .M = qm, .mode = 3U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
                        .rope_dim = hp->rope_dim
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi3, 1U, qm, 1U);
                    sc_vk_cmd_barrier_compute(cmd);
                    use_sel = true;
                }

                /* P4-0b: 24 splits = 48 WGs/M for small M; direct GQA gz=1 for qm > SC_MAX_BATCH_GPU */
                const bool use_split = ((qpos + qm) >= 128U) && (n_hq <= 16U) && (qm <= SC_MAX_BATCH_GPU);
                const bool use_gqa_direct = (qm > SC_MAX_BATCH_GPU) && (n_hq <= 16U) && ((n_hq % n_hkv) == 0U);
                const uint32_t n_splits = use_split ? 24U : 1U;
                pc_qsa_attn_t pa = {
                    .q_bda = qb_s, .gate_bda = qb_s + (uint64_t)hdim * 4ULL,
                    .k_cache_bda = qc->k_tbl_bda, .v_cache_bda = qc->v_tbl_bda,
                    .sel_cells_bda = use_sel ? eng->bda_qsa_sel_cells : 0ULL,
                    .sel_counts_bda = use_sel ? eng->bda_qsa_sel_cnts : 0ULL,
                    .out_bda = use_split ? eng->bda_qsa_split : b2_s,
                    .n_heads_q = n_hq, .n_heads_kv = n_hkv,
                    .max_sel = 2051U, .dense_len = qpos + 1U,
                    .q_head_stride = hdim * 2U, .gate_head_stride = hdim * 2U,
                    .scale = 1.0f / sqrtf((float)hdim)
                };
                if (use_split) {
                    sc_vk_cmd_dispatch(cmd, &eng->p_qsa_attn_split[eng->cfg.kv_f16 ? 0U : 1U], &pa, n_hkv, qm, n_splits);
                    sc_vk_cmd_barrier_compute(cmd);
                    pa.k_cache_bda = eng->bda_qsa_split;
                    pa.out_bda     = b2_s;
                    pa.dense_len   = n_splits;
                    sc_vk_cmd_dispatch(cmd, &eng->p_qsa_combine, &pa, n_hq, qm, 1U);
                } else if (use_gqa_direct) {
                    sc_vk_cmd_dispatch(cmd, &eng->p_qsa_attn_split[eng->cfg.kv_f16 ? 0U : 1U], &pa, n_hkv, qm, 1U);
                } else {
                    sc_vk_cmd_dispatch(cmd, &eng->p_qsa_attn[eng->cfg.kv_f16 ? 0U : 1U], &pa, n_hq, qm, 1U);
                }
            }
            }
            sc_vk_cmd_barrier_compute(cmd);
            cmd_matvec(eng, cmd, &L->attn_output, eng->bda_b2, 0ULL, eng->bda_out, sm, 0U, 1.0f);
            cmd_attn_lora_o(eng, cmd, il, eng->bda_b2, eng->bda_out, sm);
            if (eng->has_writer_overlay) {
                sc_vk_cmd_barrier_compute(cmd);
                cmd_writer_overlay(eng, cmd, eng->bda_out, sm);
            }
            sc_vk_cmd_barrier_compute(cmd);
        }
}

static int forward_prefill_chunk_gpu(
    sc_engine_t         *eng,
    const int32_t       *tokens,
    uint32_t             P,
    bool                 compute_all_logits,
    bool                 compute_last_logits_only,
    float               *out_logits,
    int32_t             *out_argmax_ids,
    bool                 argmax_top3,
    float               *out_regrets,
    const sc_topk_req_t *topk,
    float               *out_h_nextn,
    bool                 last_h_only,
    uint32_t             gpu_h_slot_base,
    bool                 save_ckpts,
    bool                 save_pre_ckpt0,
    uint32_t             ckpt_base,
    uint32_t             n_save
) {
    if (P == 0U || P > SC_PREFILL_MAX_P) return -1;
    if (eng->pos + P > eng->max_ctx) return -2;
    if (!ensure_kv_capacity(eng, eng->pos + P)) return -2;
    double t_psync0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
    const double df2_pf_t0 = (!eng->draft_cache_only && eng->df2_loaded && P >= 2U && P <= 8U) ? now_ms(eng) : 0.0;
    if (!eng->draft_cache_only && (eng->df2_loaded || eng->ds2_loaded) && P <= SC_SPEC_MAX_VERIFY_M) {
        eng->df2_step_refs_n = 0U;
    }
    const sc_df2_tree_t *tree = eng->active_tree;
    flush_open_cmd(eng);
    if (eng->xfer_val > 0ULL) xfer_wait(eng, eng->xfer_val);
    promo_pool_wait_all(&eng->promo_pool);
    markov_drain_unused(eng);
    if (!eng->draft_cache_only && eng->q4la_loaded && P <= SC_SPEC_MAX_VERIFY_M) {
        sc_q4la_cb_on_step(&eng->q4la_cb);
    }
    eng->pending_ffn_combine = false;
    if (!ensure_live_in_state_slab(eng)) return -2;
    if (eng->cfg.enable_profile) eng->prof_pf_sync_ms += now_ms(eng) - t_psync0;

    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D       = hp->hidden_size;
    const uint32_t hc      = hp->hc_count;
    const uint32_t hc_dim  = hc * D;
    const uint32_t top_k   = hp->n_experts_used;
    const uint32_t pos0    = eng->pos;
    const uint32_t Fsh     = hp->shared_ff_dim;
    eng->exp_freq_tokens  += P;

    /* 1. Precompute exact sequential PLE row IDs (+ optional GPU checkpoint metadata) */
    double t_embd = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
    if (save_ckpts && save_pre_ckpt0 && eng->ckpt_cap >= 1U) {
        eng->ckpt_pos[0]         = pos0;
        eng->ckpt_ring_slot[0]   = 0U;
        eng->ckpt_ple_prev[0][0] = eng->ple_prev_tok[0];
        eng->ckpt_ple_prev[0][1] = eng->ple_prev_tok[1];
    }
    uint32_t *ple_rows = NULL;
    uint32_t  ple_nh   = 0U;
    int32_t   ple_prev0_in = eng->ple_prev_tok[0];
    int32_t   ple_prev1_in = eng->ple_prev_tok[1];
    int       ple_bg_bank  = -1;
    if (hp->n_ple_layers > 0U && eng->gguf->ple_table.present) {
        ple_nh   = (hp->ple_ngram_size - 1U) * hp->ple_heads_per_ngram;
        ple_rows = (uint32_t *)malloc((size_t)P * ple_nh * sizeof(uint32_t));
        if (!ple_rows) return -5;
        if (tree) {
            int32_t nprev0[8], nprev1[8];
            for (uint32_t m = 0U; m < P; ++m) {
                int32_t par = tree->parents[m];
                if (par < 0) { nprev0[m] = eng->ple_prev_tok[0]; nprev1[m] = eng->ple_prev_tok[1]; }
                else         { nprev0[m] = tree->tokens[par];    nprev1[m] = nprev0[par]; }
                sc_ple_compute_rows(hp, tree->tokens[m], nprev0[m], nprev1[m], &ple_rows[m * ple_nh]);
                if (save_ckpts && m < n_save) {
                    eng->ckpt_pos[ckpt_base + m]         = pos0 + tree->depths[m] + 1U;
                    eng->ckpt_ring_slot[ckpt_base + m]   = ckpt_base + m;
                    eng->ckpt_ple_prev[ckpt_base + m][0] = tree->tokens[m];
                    eng->ckpt_ple_prev[ckpt_base + m][1] = nprev0[m];
                }
            }
        } else {
            for (uint32_t m = 0U; m < P; ++m) {
                sc_ple_compute_rows(hp, tokens[m], eng->ple_prev_tok[0], eng->ple_prev_tok[1], &ple_rows[m * ple_nh]);
                eng->ple_prev_tok[1] = eng->ple_prev_tok[0];
                eng->ple_prev_tok[0] = tokens[m];
                if (save_ckpts && m < n_save) {
                    eng->ckpt_pos[ckpt_base + m]         = pos0 + m + 1U;
                    eng->ckpt_ring_slot[ckpt_base + m]   = eng->slim_ckpt ? 0U : (ckpt_base + m);
                    eng->ckpt_ple_prev[ckpt_base + m][0] = eng->ple_prev_tok[0];
                    eng->ckpt_ple_prev[ckpt_base + m][1] = eng->ple_prev_tok[1];
                }
            }
        }
    } else if (save_ckpts && n_save > 0U) {
        for (uint32_t m = 0U; m < n_save; ++m) {
            eng->ckpt_pos[ckpt_base + m]         = pos0 + m + 1U;
            eng->ckpt_ring_slot[ckpt_base + m]   = eng->slim_ckpt ? 0U : (ckpt_base + m);
            eng->ckpt_ple_prev[ckpt_base + m][0] = eng->ple_prev_tok[0];
            eng->ckpt_ple_prev[ckpt_base + m][1] = eng->ple_prev_tok[1];
        }
    }
    if (save_ckpts) {
        eng->ckpt_count = (save_pre_ckpt0 ? 1U : 0U) + n_save;
    }

    /* 2. Fetch P token embeddings & upload into scratch_slab in SC_PF_BAR_RES_CHUNK (4 MiB) slices */
    flush_conv_alt_to_state(eng);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    float *bar_hc = (float *)eng->bar_pf_res_ptr;
    for (uint32_t c0 = 0U; c0 < P; c0 += SC_PF_BAR_RES_CHUNK) {
        uint32_t cn = P - c0;
        if (cn > SC_PF_BAR_RES_CHUNK) cn = SC_PF_BAR_RES_CHUNK;
        for (uint32_t sub = 0U; sub < cn; sub += SC_MAX_BATCH_GPU) {
            uint32_t sm = cn - sub;
            if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
            float emb_tmp[SC_MAX_BATCH_GPU * SC_HIDDEN_SIZE];
            if (!fetch_token_embeddings(eng, tokens + c0 + sub, sm, emb_tmp)) { free(ple_rows); return -4; }
            for (uint32_t m = 0U; m < sm; ++m) {
                for (uint32_t s = 0U; s < hc; ++s) {
                    memcpy(bar_hc + ((size_t)(sub + m) * hc + s) * D,
                           emb_tmp + (size_t)m * D, (size_t)D * sizeof(float));
                }
            }
        }
        cmd = comp_begin(eng);
        if (c0 == 0U && save_ckpts && save_pre_ckpt0 && eng->ckpt_cap >= 1U) {
            VkBufferCopy c_pre = { 0ULL, 0ULL, eng->state_slab.size };
            vkCmdCopyBuffer(cmd, eng->state_slab.buffer, eng->ckpt_slab.buffer, 1U, &c_pre);
        }
        VkBufferCopy c_in = {
            eng->bar_pf_res_off,
            eng->off_pf_res_hc + (uint64_t)c0 * hc_dim * 4ULL,
            (uint64_t)cn * hc_dim * 4ULL
        };
        vkCmdCopyBuffer(cmd, eng->bar_slab.buffer, eng->scratch_slab.buffer, 1U, &c_in);
        if (c0 + cn >= P) sc_vk_cmd_barrier_transfer_to_compute(cmd);
        uint64_t v_init = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, v_init);
    }
    if (eng->cfg.enable_profile) eng->prof_embd_ms += now_ms(eng) - t_embd;

    /* Track 5B: start async global-dedup PLE read + tight 80B pack AFTER token embeddings (no C: contention!) */
    if (ple_rows && !tree && !save_ckpts && !eng->burst_cap_active && P > 16U && eng->ple_bg.initialized && ple_nh == SC_PLE_N_HEADS) {
        ple_bg_bank = ple_bg_find_match(&eng->ple_bg, pos0, P, ple_prev0_in, ple_prev1_in);
        if (ple_bg_bank < 0) {
            ple_bg_bank = 0;
            ple_bg_submit(&eng->ple_bg, 0U, pos0, P, ple_prev0_in, ple_prev1_in, ple_rows, ple_nh);
        }
    }

    sc_pf_exp_t *exps = (sc_pf_exp_t *)calloc(SC_N_EXPERTS, sizeof(sc_pf_exp_t));
    if (!exps) { free(ple_rows); return -5; }
    uint32_t pf_prev_top0[SC_PREFILL_MAX_P];
    memset(pf_prev_top0, 0xFF, sizeof(pf_prev_top0));

    int rc = 0;
    bool pre_ple_active = false;
    uint32_t pre_ple_row_off[256];
    if (ple_rows && hp->n_ple_layers > 0U && ple_nh > 0U && P <= 32U && P * ple_nh <= 256U) {
        sc_io_info_t io_info;
        sc_io_get_info(eng->io, &io_info);
        uint32_t max_sq = (io_info.sq_size > 0U && io_info.sq_size < 256U) ? io_info.sq_size : 256U;
        if (P * ple_nh <= max_sq) {
            uint32_t nr = P * ple_nh;
            sc_ple_sort_t ps[256];
            uint32_t uniq[256];
            uint32_t nu = 0U;
            for (uint32_t i = 0U; i < nr; ++i) {
                ps[i].row_id   = ple_rows[i];
                ps[i].orig_idx = i;
            }
            if (nr > 1U) qsort(ps, nr, sizeof(sc_ple_sort_t), cmp_ple_sort_asc);
            for (uint32_t i = 0U; i < nr; ++i) {
                if (i == 0U || ps[i].row_id != ps[i - 1U].row_id) uniq[nu++] = ps[i].row_id;
                sc_slice_loc_t loc = sc_gguf_ple_row_loc(eng->gguf, ps[i].row_id);
                pre_ple_row_off[ps[i].orig_idx] = (nu - 1U) * SC_IO_PLE_SLOT_BYTES + loc.head_pad;
            }
            uint64_t ptag = ++eng->io_tag_seq;
            eng->ple_inflight  = true;
            eng->ple_completed = false;
            eng->ple_io_tag    = ptag;
            if (sc_io_submit_ple_rows(eng->io, eng->gguf, uniq, nu,
                                      staging_slot_ptr(eng, SC_STAGING_PLE_SLOT),
                                      SC_STAGING_PLE_SLOT, ptag) == SC_IO_OK &&
                sc_io_flush(eng->io) == SC_IO_OK) {
                pre_ple_active = true;
            } else {
                eng->ple_inflight = false;
                rc = -10;
            }
        }
    }
    if (!eng->draft_cache_only && P <= SC_SPEC_MAX_VERIFY_M && eng->cache) {
        sc_cache_prot_tick(eng->cache);
    }

    VkCommandBuffer chained_cmd = VK_NULL_HANDLE;
    for (uint32_t il = 0U; il < eng->n_trunk && rc == 0; ++il) {
        const sc_gpu_layer_t *L = &eng->layers[il];
        const uint32_t cl       = cache_layer_id(eng, il);
        const bool is_recr      = (hp->recurrent_layers[il] != 0U);
        const int  sh_ec        = shexp_fused_ec(L);
        const bool shexp_fused  = (sh_ec >= 0);
        const bool use_q4la_m8  = !eng->draft_cache_only && eng->q4la_loaded && !eng->q4la_cb.bypassed &&
                                  (P <= SC_SPEC_MAX_VERIFY_M) && (il + 1U < eng->n_trunk) &&
                                  (il + 1U < SC_Q4LA_N_LAYERS) && eng->q4la_valid[il + 1U] &&
                                  (eng->layers[il + 1U].ffn_gate_inp.bda != 0ULL);
        const bool use_la_m8    = use_q4la_m8 || (!eng->draft_cache_only && !eng->q4la_loaded &&
                                  !(getenv("SC_NO_LA") && getenv("SC_NO_LA")[0] == '1') &&
                                  (eng->markov_active || ((eng->df2_loaded || eng->ds2_loaded) && P >= 4U)) &&
                                  (P <= SC_SPEC_MAX_VERIFY_M) &&
                                  (il + 1U < eng->n_trunk) &&
                                  (eng->layers[il + 1U].ffn_gate_inp.bda != 0ULL));

        /* Optional PLE pass (Layer 1 only): P2 Double-Buffered Batched IoRing + Multi-Sub GPU CB */
        if (L->has_ple && ple_rows) {
            if (chained_cmd != VK_NULL_HANDLE) {
                double t_red = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
                uint64_t v_ch = comp_submit(eng, chained_cmd, VK_NULL_HANDLE, 0);
                comp_wait(eng, v_ch);
                chained_cmd = VK_NULL_HANDLE;
                reap_flush_pending(eng);
                if (eng->cfg.enable_profile) eng->prof_pf_reduce_ms += now_ms(eng) - t_red;
            }
            double t_ple = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            if (ple_bg_bank >= 0) {
                int bg_rc = ple_bg_wait_and_consume(&eng->ple_bg, (uint32_t)ple_bg_bank);
                if (bg_rc == 0) {
                    /* Track 5B: immediately prefetch Chunk N+1 PLE into the alternate bank while L2..39 run! */
                    if (eng->ple_next_tokens && eng->ple_next_n > 16U && eng->ple_next_n <= SC_PREFILL_MAX_P) {
                        uint32_t *nrows = (uint32_t *)malloc((size_t)eng->ple_next_n * ple_nh * sizeof(uint32_t));
                        if (nrows) {
                            int32_t np0 = eng->ple_next_prev0, np1 = eng->ple_next_prev1;
                            for (uint32_t nm = 0U; nm < eng->ple_next_n; ++nm) {
                                sc_ple_compute_rows(hp, eng->ple_next_tokens[nm], np0, np1, &nrows[nm * ple_nh]);
                                np1 = np0;
                                np0 = eng->ple_next_tokens[nm];
                            }
                            ple_bg_submit(&eng->ple_bg, (uint32_t)(ple_bg_bank ^ 1),
                                          eng->ple_next_pos0, eng->ple_next_n,
                                          eng->ple_next_prev0, eng->ple_next_prev1, nrows, ple_nh);
                            free(nrows);
                        }
                        eng->ple_next_tokens = NULL;
                        eng->ple_next_n      = 0U;
                    }
                    const VkDeviceAddress pk_base = eng->ple_bg.pack_slab.bda +
                                                    (uint64_t)ple_bg_bank * SC_PLE_BG_BANK_BYTES;
                    cmd = comp_begin(eng);
                    cmd_barrier_host_to_gpu(cmd);
                    for (uint32_t k = 0U; k < P; k += 128U) {
                        uint32_t sm = P - k;
                        if (sm > 128U) sm = 128U;
                        if (k > 0U) sc_vk_cmd_barrier_compute(cmd);
                        VkDeviceAddress res_sub = eng->bda_pf_res_hc + (uint64_t)k * hc_dim * 4ULL;
                        pc_ple_t p0 = {
                            .a_bda = pk_base + (uint64_t)(k * ple_nh) * SC_PLE_BG_ROW_BYTES,
                            .b_bda = eng->bda_b4, .c_bda = 0ULL,
                            .M = sm, .mode = 0U, .eps = hp->rms_eps, .D = D
                        };
                        sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p0, SC_PLE_N_HEADS, sm, 1U);
                        sc_vk_cmd_barrier_compute(cmd);
                        VkDeviceAddress ple_q8 = 0ULL;
                        if (mat_needs_q8_1(L->ple_key.type) || mat_needs_q8_1(L->ple_value.type)) {
                            cmd_quant_q8_1(eng, cmd, eng->bda_b4, eng->bda_tmp_q8, L->ple_key.ne0, sm);
                            sc_vk_cmd_barrier_compute(cmd);
                            ple_q8 = eng->bda_tmp_q8;
                        }
                        cmd_matvec(eng, cmd, &L->ple_key,   eng->bda_b4, ple_q8, eng->bda_b0, sm, 0U, 1.0f);
                        cmd_matvec(eng, cmd, &L->ple_value, eng->bda_b4, ple_q8, eng->bda_b1, sm, 0U, 1.0f);
                        if (eng->has_writer_overlay && L->ple_value.ne1 == eng->writer_ovl_dim) {
                            sc_vk_cmd_barrier_compute(cmd);
                            cmd_writer_overlay(eng, cmd, eng->bda_b1, sm);
                        }
                        sc_vk_cmd_barrier_compute(cmd);
                        pc_ple_t p1 = {
                            .a_bda = eng->bda_b0, .b_bda = eng->bda_b1, .c_bda = res_sub,
                            .d_bda = L->ple_norm_key, .e_bda = L->ple_norm_query, .f_bda = L->ple_norm_conv,
                            .g_bda = eng->bda_b2, .h_bda = eng->bda_b3,
                            .M = sm, .mode = 1U, .eps = hp->rms_eps, .D = D
                        };
                        sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p1, hc, sm, 1U);
                        sc_vk_cmd_barrier_compute(cmd);
                        for (uint32_t m0 = 0U; m0 < sm; m0 += SC_MAX_BATCH_GPU) {
                            uint32_t cm = sm - m0;
                            if (cm > SC_MAX_BATCH_GPU) cm = SC_MAX_BATCH_GPU;
                            uint64_t moff = (uint64_t)m0 * hc_dim * 4ULL;
                            pc_ple_t p2 = {
                                .a_bda = eng->bda_b3 + moff, .b_bda = eng->ple_hist_bda, .c_bda = L->ple_conv1d,
                                .d_bda = res_sub + moff, .e_bda = eng->bda_b2 + moff, .f_bda = res_sub + moff,
                                .M = cm, .mode = 2U, .eps = hp->rms_eps, .D = D
                            };
                            sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p2, (hc * D + 127U) / 128U, 1U, 1U);
                            sc_vk_cmd_barrier_compute(cmd);
                        }
                    }
                    uint64_t v_pk = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                    comp_wait(eng, v_pk);
                    if (eng->cfg.enable_profile) eng->prof_ple_ms += now_ms(eng) - t_ple;
                    ple_bg_bank = -1;
                    goto ple_bg_done;
                }
                ple_bg_bank = -1;
            }
            sc_io_info_t io_info;
            sc_io_get_info(eng->io, &io_info);
            uint32_t max_sq  = (io_info.sq_size > 0U && io_info.sq_size < 256U) ? io_info.sq_size : 256U;
            uint32_t ple_blk = (ple_nh > 0U) ? ((max_sq / ple_nh) & ~3U) : SC_MAX_BATCH_GPU;
            if (ple_blk < SC_MAX_BATCH_GPU) ple_blk = SC_MAX_BATCH_GPU;
            if (ple_blk > 32U) ple_blk = 32U;
            if (ple_nh > 0U && ple_blk * ple_nh > 256U) ple_blk = 256U / ple_nh;
            if (ple_blk == 0U) ple_blk = 1U;
            const uint32_t ple_slot[2] = { SC_STAGING_PLE_SLOT, 0U };
            uint32_t pb_sub[2] = { 0U, 0U }, pb_cnt[2] = { 0U, 0U };
            uint32_t pb_row_off[2][256];
            uint64_t pb_gpu[2] = { 0ULL, 0ULL };
            uint32_t next_sub  = 0U;

#define PLE_SUBMIT_BANK(B) do { \
    if (pb_gpu[(B)] != 0ULL) { comp_wait(eng, pb_gpu[(B)]); pb_gpu[(B)] = 0ULL; } \
    uint32_t _cnt = P - next_sub; \
    if (_cnt > ple_blk) _cnt = ple_blk; \
    pb_sub[(B)] = next_sub; \
    pb_cnt[(B)] = _cnt; \
    if (_cnt > 0U) { \
        uint32_t _nr = _cnt * ple_nh; \
        sc_ple_sort_t _ps[256]; \
        uint32_t _uniq[256]; \
        uint32_t _nu = 0U; \
        for (uint32_t _i = 0U; _i < _nr; ++_i) { \
            _ps[_i].row_id   = ple_rows[next_sub * ple_nh + _i]; \
            _ps[_i].orig_idx = _i; \
        } \
        if (_nr > 1U) qsort(_ps, _nr, sizeof(sc_ple_sort_t), cmp_ple_sort_asc); \
        for (uint32_t _i = 0U; _i < _nr; ++_i) { \
            if (_i == 0U || _ps[_i].row_id != _ps[_i - 1U].row_id) { \
                _uniq[_nu++] = _ps[_i].row_id; \
            } \
            uint32_t _u_idx = _nu - 1U; \
            sc_slice_loc_t _loc = sc_gguf_ple_row_loc(eng->gguf, _ps[_i].row_id); \
            pb_row_off[(B)][_ps[_i].orig_idx] = _u_idx * SC_IO_PLE_SLOT_BYTES + _loc.head_pad; \
        } \
        uint64_t _ptag = ++eng->io_tag_seq; \
        eng->ple_inflight  = true; \
        eng->ple_completed = false; \
        eng->ple_io_tag    = _ptag; \
        if (sc_io_submit_ple_rows(eng->io, eng->gguf, _uniq, _nu, \
                                  staging_slot_ptr(eng, ple_slot[(B)]), ple_slot[(B)], _ptag) != SC_IO_OK || \
            sc_io_flush(eng->io) != SC_IO_OK) { eng->ple_inflight = false; rc = -10; } \
        next_sub += _cnt; \
    } \
} while (0)

            bool pre_ple_hit = pre_ple_active;
            if (pre_ple_hit) {
                pb_sub[0] = 0U;
                pb_cnt[0] = P;
                memcpy(pb_row_off[0], pre_ple_row_off, (size_t)P * ple_nh * sizeof(uint32_t));
                next_sub = P;
                pre_ple_active = false;
            } else {
                PLE_SUBMIT_BANK(0);
            }
            int cur_pb = 0;
            bool first_pb = true;
            while (rc == 0 && pb_cnt[cur_pb] > 0U) {
                if (pre_ple_hit) {
                    while (!eng->ple_completed) {
                        uint64_t ptags[48];
                        int32_t  psts[48];
                        int got = sc_io_poll_completions_ex(eng->io, ptags, psts, 48U, 1U, INFINITE);
                        if (got <= 0) { rc = -10; break; }
                        for (int g = 0; g < got; ++g) {
                            if (psts[g] != SC_IO_OK) { rc = -10; break; }
                            handle_bg_io_tag(eng, ptags[g]);
                        }
                        if (rc != 0) break;
                    }
                    eng->ple_inflight = false;
                    pre_ple_hit = false;
                    if (rc != 0) break;
                } else {
                    while (eng->ple_inflight && !eng->ple_completed) {
                        uint64_t ptags[48];
                        int32_t  psts[48];
                        int got = sc_io_poll_completions_ex(eng->io, ptags, psts, 48U, 1U, INFINITE);
                        if (got <= 0) { rc = -10; break; }
                        for (int g = 0; g < got; ++g) {
                            if (psts[g] != SC_IO_OK) { rc = -10; break; }
                            handle_bg_io_tag(eng, ptags[g]);
                        }
                        if (rc != 0) break;
                    }
                    eng->ple_inflight = false;
                    if (rc != 0) break;
                }

                int nxt_pb = 1 - cur_pb;
                if (next_sub < P) {
                    PLE_SUBMIT_BANK(nxt_pb);
                    if (rc != 0) break;
                } else {
                    pb_cnt[nxt_pb] = 0U;
                }

                const uint32_t bsub = pb_sub[cur_pb];
                const uint32_t bcnt = pb_cnt[cur_pb];
                uint32_t *ctrl_dst  = (uint32_t *)(eng->bar_ctrl_ptr + (size_t)cur_pb * 2048U);
                memcpy(ctrl_dst, pb_row_off[cur_pb], (size_t)bcnt * ple_nh * sizeof(uint32_t));

                cmd = comp_begin(eng);
                cmd_barrier_host_to_gpu(cmd);
                if (!first_pb) sc_vk_cmd_barrier_compute(cmd);
                first_pb = false;
                for (uint32_t k = 0U; k < bcnt; k += SC_MAX_BATCH_GPU) {
                    uint32_t sm = bcnt - k;
                    if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
                    if (k > 0U) sc_vk_cmd_barrier_compute(cmd);
                    VkDeviceAddress st_sub   = staging_slot_bda(eng, ple_slot[cur_pb]);
                    VkDeviceAddress ctrl_sub = eng->bar_ctrl_bda + (uint64_t)cur_pb * 2048ULL + (uint64_t)k * ple_nh * 4ULL;
                    VkDeviceAddress res_sub  = eng->bda_pf_res_hc + (uint64_t)(bsub + k) * hc_dim * 4ULL;
                    pc_ple_t p0 = {
                        .a_bda = st_sub, .b_bda = eng->bda_ple_emb, .c_bda = ctrl_sub,
                        .M = sm, .mode = 0U, .eps = hp->rms_eps, .D = D
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p0, SC_PLE_N_HEADS, sm, 1U);
                    sc_vk_cmd_barrier_compute(cmd);
                    VkDeviceAddress ple_q8 = 0ULL;
                    if (mat_needs_q8_1(L->ple_key.type) || mat_needs_q8_1(L->ple_value.type)) {
                        cmd_quant_q8_1(eng, cmd, eng->bda_ple_emb, eng->bda_tmp_q8, L->ple_key.ne0, sm);
                        sc_vk_cmd_barrier_compute(cmd);
                        ple_q8 = eng->bda_tmp_q8;
                    }
                    cmd_matvec(eng, cmd, &L->ple_key,   eng->bda_ple_emb, ple_q8, eng->bda_b0, sm, 0U, 1.0f);
                    cmd_matvec(eng, cmd, &L->ple_value, eng->bda_ple_emb, ple_q8, eng->bda_b1, sm, 0U, 1.0f);
                    if (eng->has_writer_overlay && L->ple_value.ne1 == eng->writer_ovl_dim) {
                        sc_vk_cmd_barrier_compute(cmd);
                        cmd_writer_overlay(eng, cmd, eng->bda_b1, sm);
                    }
                    sc_vk_cmd_barrier_compute(cmd);
                    pc_ple_t p1 = {
                        .a_bda = eng->bda_b0, .b_bda = eng->bda_b1, .c_bda = res_sub,
                        .d_bda = L->ple_norm_key, .e_bda = L->ple_norm_query, .f_bda = L->ple_norm_conv,
                        .g_bda = eng->bda_b2, .h_bda = eng->bda_b3,
                        .M = sm, .mode = 1U, .eps = hp->rms_eps, .D = D
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p1, hc, sm, 1U);
                    sc_vk_cmd_barrier_compute(cmd);
                    if (eng->burst_cap_active || (save_ckpts && n_save > 0U && (bsub + k) < n_save)) {
                        for (uint32_t m = 0U; m < sm; ++m) {
                            uint64_t m_off = (uint64_t)m * hc * D * 4ULL;
                            uint64_t ck_off = eng->burst_cap_active
                                ? (eng->burst_ple_off + (uint64_t)(bsub + k + m) * eng->state_ple_bytes)
                                : ((eng->slim_ckpt && (bsub + k + m) >= 1U)
                                    ? (eng->ckpt_ple_extra_off + (uint64_t)(bsub + k + m - 1U) * eng->state_ple_bytes)
                                    : ((uint64_t)(ckpt_base + bsub + k + m) * eng->state_slab.size + eng->ple_hist_off));
                            VkDeviceAddress hist_bda = eng->ple_hist_bda;
                            if (!eng->burst_cap_active && tree && (bsub + k + m) < n_save) {
                                int32_t par = tree->parents[bsub + k + m];
                                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                                if (par < 0) {
                                    VkBufferCopy cp = { eng->ple_hist_off, ck_off, eng->state_ple_bytes };
                                    vkCmdCopyBuffer(cmd, eng->state_slab.buffer, eng->ckpt_slab.buffer, 1U, &cp);
                                } else {
                                    uint64_t p_off = (uint64_t)(ckpt_base + (uint32_t)par) * eng->state_slab.size + eng->ple_hist_off;
                                    VkBufferCopy cp = { p_off, ck_off, eng->state_ple_bytes };
                                    vkCmdCopyBuffer(cmd, eng->ckpt_slab.buffer, eng->ckpt_slab.buffer, 1U, &cp);
                                }
                                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                                hist_bda = eng->ckpt_slab.bda + ck_off;
                            }
                            pc_ple_t p2 = {
                                .a_bda = eng->bda_b3 + m_off, .b_bda = hist_bda, .c_bda = L->ple_conv1d,
                                .d_bda = res_sub + m_off, .e_bda = eng->bda_b2 + m_off, .f_bda = res_sub + m_off,
                                .M = 1U, .mode = 2U, .eps = hp->rms_eps, .D = D
                            };
                            sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p2, (hc * D + 127U) / 128U, 1U, 1U);
                            if (eng->burst_cap_active || (!tree && bsub + k + m < n_save)) {
                                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                                VkBufferCopy cc = { eng->ple_hist_off, ck_off, eng->state_ple_bytes };
                                vkCmdCopyBuffer(cmd, eng->state_slab.buffer, eng->ckpt_slab.buffer, 1U, &cc);
                                cmd_barrier_ckpt_post_copy(cmd);
                            } else {
                                sc_vk_cmd_barrier_compute(cmd);
                            }
                        }
                    } else {
                        pc_ple_t p2 = {
                            .a_bda = eng->bda_b3, .b_bda = eng->ple_hist_bda, .c_bda = L->ple_conv1d,
                            .d_bda = res_sub, .e_bda = eng->bda_b2, .f_bda = res_sub,
                            .M = sm, .mode = 2U, .eps = hp->rms_eps, .D = D
                        };
                        sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p2, (hc * D + 127U) / 128U, 1U, 1U);
                        sc_vk_cmd_barrier_compute(cmd);
                    }
                }
                pb_gpu[cur_pb] = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                cur_pb = nxt_pb;
            }
#undef PLE_SUBMIT_BANK
            for (int b = 0; b < 2; ++b) {
                if (pb_gpu[b] != 0ULL) comp_wait(eng, pb_gpu[b]);
            }
            if (eng->cfg.enable_profile) eng->prof_ple_ms += now_ms(eng) - t_ple;
        ple_bg_done:
            if (rc != 0) break;
        }

        /* ---- Phase A (P3-5 M=64 + LL7 chained reduce): LDS-Streaming GEMM + Split-J M=64 DeltaNet + QSA + Router ---- */
        double t_pa = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        if (chained_cmd != VK_NULL_HANDLE) {
            cmd = chained_cmd;
            chained_cmd = VK_NULL_HANDLE;
        } else {
            cmd = comp_begin(eng);
        }
        for (uint32_t sub = 0U, sb = 0U; sub < P; sub += SC_PF_SUB, ++sb) {
            uint32_t sm  = P - sub;
            if (sm > SC_PF_SUB) sm = SC_PF_SUB;
            uint32_t pos = pos0 + sub;
            VkDeviceAddress res_sub    = eng->bda_pf_res_hc + (uint64_t)sub * hc_dim * 4ULL;
            VkDeviceAddress cur_q8_sub = eng->bda_pf_cur_q8 + (uint64_t)sub * (D >> 5U) * 36ULL;
            VkDeviceAddress inj_sub    = eng->bda_pf_inject + (uint64_t)sub * hc * 4ULL;
            VkDeviceAddress shexp_sub  = eng->bda_pf_shexp  + (uint64_t)sub * D * 4ULL;

            if (sb > 0U) sc_vk_cmd_barrier_compute(cmd);
            cmd_hc_mix(eng, cmd, res_sub, L->hc_attn_norm, &L->hc_attn_down_inj, NULL, &L->hc_attn_up,
                       eng->bda_cur, eng->bda_cur_q8, eng->bda_inject, sm);
            sc_vk_cmd_barrier_compute(cmd);
            if (eng->burst_cap_active && eng->df2_taps_enabled && sub + sm <= eng->burst_cap_p) {
                for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
                    if (eng->df2_tap_layers[ti] == il) {
                        sc_vk_cmd_barrier_compute_to_transfer(cmd);
                        VkBufferCopy c_tap = {
                            eng->off_cur,
                            eng->burst_taps_off + ((uint64_t)ti * eng->burst_cap_p + sub) * D * 4ULL,
                            (uint64_t)sm * D * 4ULL
                        };
                        vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->ckpt_slab.buffer, 1U, &c_tap);
                        sc_vk_cmd_barrier_transfer_to_compute(cmd);
                        break;
                    }
                }
                if (eng->ds2_loaded && (il == 34U || il == 38U)) {
                    sc_vk_cmd_barrier_compute_to_transfer(cmd);
                    VkBufferCopy c_b = {
                        eng->off_cur,
                        ((il == 34U) ? eng->burst_bnd34_off : eng->burst_bnd38_off) + (uint64_t)sub * D * 4ULL,
                        (uint64_t)sm * D * 4ULL
                    };
                    vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->ckpt_slab.buffer, 1U, &c_b);
                    sc_vk_cmd_barrier_transfer_to_compute(cmd);
                }
            } else if (eng->ds2_loaded && eng->df2_taps_enabled) {
                if (!eng->ds2_pf_active && P <= SC_SPEC_MAX_VERIFY_M) {
                    if (sub < SC_SPEC_MAX_VERIFY_M) {
                        uint32_t cpy_m = sm;
                        if (sub + cpy_m > SC_SPEC_MAX_VERIFY_M) cpy_m = SC_SPEC_MAX_VERIFY_M - sub;
                        for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
                            if (eng->df2_tap_layers[ti] == il) {
                                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                                VkBufferCopy c_tap = {
                                    eng->off_cur,
                                    eng->off_df2_taps + ((uint64_t)ti * SC_SPEC_MAX_VERIFY_M + sub) * D * 4ULL,
                                    (uint64_t)cpy_m * D * 4ULL
                                };
                                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_tap);
                                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                                break;
                            }
                        }
                        if (il == 34U || il == 38U) {
                            sc_vk_cmd_barrier_compute_to_transfer(cmd);
                            VkBufferCopy c_b = {
                                eng->off_cur,
                                ((il == 34U) ? eng->off_ds2_bnd34 : eng->off_ds2_bnd38) + (uint64_t)sub * D * 4ULL,
                                (uint64_t)cpy_m * D * 4ULL
                            };
                            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_b);
                            sc_vk_cmd_barrier_transfer_to_compute(cmd);
                        }
                    }
                } else {
                    if (sub + sm == P) {
                        uint32_t last_r = P - 1U - sub;
                        for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
                            if (eng->df2_tap_layers[ti] == il) {
                                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                                VkBufferCopy c_tap = {
                                    eng->off_cur + (uint64_t)last_r * D * 4ULL,
                                    eng->off_df2_taps + (uint64_t)ti * SC_SPEC_MAX_VERIFY_M * D * 4ULL,
                                    (uint64_t)D * 4ULL
                                };
                                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_tap);
                                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                                break;
                            }
                        }
                    }
                    if (il == 34U || il == 38U) {
                        uint32_t k_tail = (P < 3U) ? P : 3U;
                        uint32_t t0 = P - k_tail;
                        if (sub + sm > t0) {
                            uint32_t g0 = (sub > t0) ? sub : t0;
                            uint32_t cnt = (sub + sm) - g0;
                            sc_vk_cmd_barrier_compute_to_transfer(cmd);
                            VkBufferCopy c_b = {
                                eng->off_cur + (uint64_t)(g0 - sub) * D * 4ULL,
                                ((il == 34U) ? eng->off_ds2_bnd34 : eng->off_ds2_bnd38) + (uint64_t)(g0 - t0) * D * 4ULL,
                                (uint64_t)cnt * D * 4ULL
                            };
                            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_b);
                            sc_vk_cmd_barrier_transfer_to_compute(cmd);
                        }
                    }
                }
            } else if (eng->df2_pf_active && eng->df2_taps_enabled && sub < eng->df2_pf_cap) {
                uint32_t cap_m = eng->df2_pf_cap - sub;
                uint32_t cpy_m = (sm < cap_m) ? sm : cap_m;
                for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
                    if (eng->df2_tap_layers[ti] == il) {
                        sc_vk_cmd_barrier_compute_to_transfer(cmd);
                        VkBufferCopy c_tap = {
                            eng->off_cur,
                            ((uint64_t)ti * eng->df2_pf_cap + sub) * D * 4ULL,
                            (uint64_t)cpy_m * D * 4ULL
                        };
                        vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->df2_pf_slab.buffer, 1U, &c_tap);
                        sc_vk_cmd_barrier_transfer_to_compute(cmd);
                        break;
                    }
                }
            } else if (eng->df2_taps_enabled && sub < SC_SPEC_MAX_VERIFY_M) {
                uint32_t cap_m = SC_SPEC_MAX_VERIFY_M - sub;
                uint32_t cpy_m = (sm < cap_m) ? sm : cap_m;
                for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
                    if (eng->df2_tap_layers[ti] == il) {
                        sc_vk_cmd_barrier_compute_to_transfer(cmd);
                        VkBufferCopy c_tap = {
                            eng->off_cur,
                            eng->off_df2_taps + ((uint64_t)ti * SC_SPEC_MAX_VERIFY_M + sub) * D * 4ULL,
                            (uint64_t)cpy_m * D * 4ULL
                        };
                        vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_tap);
                        sc_vk_cmd_barrier_transfer_to_compute(cmd);
                        if (eng->df2_loaded && !eng->df2_pf_active && !eng->draft_cache_only &&
                            P <= SC_SPEC_MAX_VERIFY_M && il == eng->df2_last_tap_il &&
                            sub + cpy_m >= P) {
                            eng->df2_taps_ready = true;
                            eng->df2_prep_pos   = pos0;
                            eng->df2_prep_m     = P;
                        }
                        break;
                    }
                }
            }

            record_pf_attn_sub(eng, cmd, il, sb, sub, sm, pos, save_ckpts, ckpt_base, n_save, save_pre_ckpt0, tree);

            /* Fused HC Attn Combine + HC FFN Mix -> writes directly into bda_pf_cur_q8 & bda_pf_inject */
            cmd_hc_mix_ex(eng, cmd, res_sub, eng->bda_out, eng->bda_inject,
                          L->hc_ffn_norm, &L->hc_ffn_down_inj, NULL, &L->hc_ffn_up,
                          eng->bda_cur, cur_q8_sub, inj_sub, sm);
            if (eng->has_exl3) {
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                VkBufferCopy c_ex = {
                    eng->off_cur,
                    eng->off_exl3_pf_cur + (uint64_t)sub * D * 4ULL,
                    (uint64_t)sm * D * 4ULL
                };
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->exl3_act_slab.buffer, 1U, &c_ex);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
            } else {
                sc_vk_cmd_barrier_compute(cmd);
            }

            /* Router -> writes directly into rb_router_* + sub offsets (M <= 64!) */
            cmd_matvec(eng, cmd, &L->ffn_gate_inp, eng->bda_cur, cur_q8_sub, eng->bda_b0, sm, 0U, 1.0f);
            if (!eng->draft_cache_only && eng->cfg.toll_margin > 0.0f && il < eng->n_trunk && P <= SC_SPEC_MAX_VERIFY_M) {
                const uint32_t ne_tl = layer_n_experts(eng, il);
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                VkBufferCopy cr = {
                    eng->off_b0,
                    eng->rb_router_logits_off + (uint64_t)sub * ne_tl * 4ULL,
                    (uint64_t)sm * ne_tl * 4ULL
                };
                vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->rb_slab.buffer, 1U, &cr);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
            }
            sc_vk_cmd_barrier_compute(cmd);
            pc_router_t prt = {
                .x_bda            = eng->bda_cur,
                .w_router_bda     = eng->bda_b0,
                .w_shexp_gate_bda = L->ffn_gate_inp_shexp,
                .out_ids_bda      = eng->rb_router_ids_bda  + (uint64_t)sub * top_k * 4ULL,
                .out_weights_bda  = eng->rb_router_w_bda    + (uint64_t)sub * top_k * 4ULL,
                .out_shexp_bda    = eng->rb_shexp_gate_bda  + (uint64_t)sub * 4ULL,
                .K = D, .n_experts = layer_n_experts(eng, il), .top_k = top_k, .M = sm, .weight_scale = 1.0f, .pad = 1U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_router, &prt, sm, 1U, 1U);

            /* M8-1 / DF-4 Mod #2: async L+1 lookahead router for M=5..8 verify steps */
            if (use_la_m8) {
                const sc_gpu_layer_t *LN = &eng->layers[il + 1U];
                cmd_matvec(eng, cmd, &LN->ffn_gate_inp, eng->bda_cur, cur_q8_sub, eng->bda_b5, sm, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                if (use_q4la_m8) {
                    cmd_q4la_predict(eng, cmd, il + 1U, res_sub, eng->bda_b0, eng->bda_b5,
                                     eng->rb_q4la_logits_bda + (uint64_t)sub * SC_Q4LA_EXPERTS * 4ULL,
                                     sm, 0ULL, 0ULL, 0ULL);
                } else {
                    const uint32_t la_off = SC_SPEC_MAX_VERIFY_M * 16U + sub * top_k;
                    pc_router_t prt_la = {
                        .x_bda            = eng->bda_cur,
                        .w_router_bda     = eng->bda_b5,
                        .w_shexp_gate_bda = 0ULL,
                        .out_ids_bda      = eng->rb_router_ids_bda + (uint64_t)la_off * 4ULL,
                        .out_weights_bda  = eng->rb_router_w_bda   + (uint64_t)la_off * 4ULL,
                        .out_shexp_bda    = 0ULL,
                        .K = D, .n_experts = layer_n_experts(eng, il + 1U), .top_k = top_k, .M = sm, .weight_scale = 1.0f, .pad = 1U
                    };
                    sc_vk_cmd_dispatch(cmd, &eng->p_router, &prt_la, sm, 1U, 1U);
                }
            }

            /* Non-fused shared expert fallback runs inline inside Phase A (M <= 16!) */
            if (!shexp_fused && L->ffn_gate_shexp.bda != 0ULL) {
                cmd_matvec(eng, cmd, &L->ffn_gate_shexp, eng->bda_cur, cur_q8_sub, eng->bda_shexp_g, sm, 0U, 1.0f);
                cmd_matvec(eng, cmd, &L->ffn_up_shexp,   eng->bda_cur, cur_q8_sub, eng->bda_shexp_u, sm, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                pc_moe_reduce_t pm1 = {
                    .exp_bda = eng->bda_shexp_g, .shexp_bda = eng->bda_shexp_u,
                    .map_bda = eng->rb_shexp_gate_bda + (uint64_t)sub * 4ULL,
                    .res_hc_bda = eng->bda_pf_shexp_q8,
                    .D = Fsh, .hc = hc, .M = sm, .top_k = 0U, .mode = 1U
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm1, ((Fsh >> 5U) + 3U) / 4U, sm, 1U);
                sc_vk_cmd_barrier_compute(cmd);
                cmd_matvec(eng, cmd, &L->ffn_down_shexp, 0ULL, eng->bda_pf_shexp_q8, shexp_sub, sm, 0U, 1.0f);
            }
        }
        uint64_t vr = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);

        /* Track 5A: overlap Phase-A (DeltaNet/QSA 18..60ms) with sequential cold-expert NVMe prefetch.
         * Uses staging banks 0 (slots 0..15) and (for P>=400) 1 (slots 16..31), packed 2x <=2 MiB/slot.
         * Lossless: unrouted or shadow-mismatched prefetches are waited on and discarded cleanly. */
        enum { PA_BANK_SLOTS = 16, PA_MAX_PER_BANK = 32 };
        typedef struct {
            uint32_t       eid;
            uint32_t       st_slot;
            uint32_t       st_off;
            uint64_t       tag;
            bool           done;
            bool           is_q2k;
            bool           from_soa;
            sc_slice_loc_t loc[SC_EXP_N_PROJS];
            uint32_t       data_off[SC_EXP_N_PROJS];
        } sc_pa_pf_t;
        sc_pa_pf_t pa_pf[2][PA_MAX_PER_BANK];
        uint32_t   pa_cnt[2] = { 0U, 0U };
        static int s_pf_pa_init = 0;
        static int s_pf_pa_en   = 1;
        if (!s_pf_pa_init) {
            const char *ev = getenv("SC_NO_PF_PA");
            if (ev && ev[0] == '1') s_pf_pa_en = 0;
            s_pf_pa_init = 1;
        }
        const uint32_t pa_bank_slots = 16U;
        if (s_pf_pa_en && P >= 256U && P <= 1024U && !use_la_m8 && eng->pf_count == 0U &&
            eng->has_expert_stripe && !eng->draft_cache_only && eng->cfg.toll_margin <= 0.0f) {
            double t_papf = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            const uint32_t max_pa_banks = 1U;
            const uint32_t n_exp_l = layer_n_experts(eng, il);
            const bool force_b_pa = eng->has_hobbit && eng->pool_b_q3s &&
                                    (sc_cache_pool_for_layer(cl) == SC_POOL_B);
            const bool use_sh_pa = force_b_pa || (eng->has_hobbit && il < eng->n_trunk &&
                                   eng->cfg.prefill_shadow_max_cnt >= 256U &&
                                   eng->cfg.prefill_shadow_thresh <= 0.0f);
            uint32_t cur_pa_b = 0U, cur_pa_s = 0U, cur_pa_sub = 0U;
            uint32_t pa_slot_base = 0U;
            bool pa_ok = true;
            promo_pool_wait_range(&eng->promo_pool, 0U, max_pa_banks * pa_bank_slots);
            for (uint32_t eid = 0U; eid < n_exp_l && cur_pa_b < max_pa_banks && pa_ok; ++eid) {
                if (eng->in_cache[cl][eid] != 0U) continue;
                bool has_sh = use_sh_pa && (eng->hobbit_off[eid & 1U][il][eid] != UINT64_MAX);
                bool uq = has_sh;
                uint32_t est = eng_expert_est_bytes(eng, il, eid, uq);
                uint32_t st_idx = 0U, st_off = 0U;
                if (est <= 2093056U) {
                    if (cur_pa_s >= pa_bank_slots) {
                        cur_pa_b++; cur_pa_s = 0U; cur_pa_sub = 0U; pa_slot_base += pa_bank_slots;
                        if (cur_pa_b >= max_pa_banks) break;
                    }
                    st_idx = pa_slot_base + cur_pa_s;
                    st_off = cur_pa_sub * 2097152U;
                    cur_pa_sub++;
                    if (cur_pa_sub == 2U) { cur_pa_sub = 0U; cur_pa_s++; }
                } else {
                    if (cur_pa_sub > 0U) { cur_pa_sub = 0U; cur_pa_s++; }
                    if (cur_pa_s >= pa_bank_slots) {
                        cur_pa_b++; cur_pa_s = 0U; cur_pa_sub = 0U; pa_slot_base += pa_bank_slots;
                        if (cur_pa_b >= max_pa_banks) break;
                    }
                    st_idx = pa_slot_base + cur_pa_s++;
                    st_off = 0U;
                }
                if (pa_cnt[cur_pa_b] >= (uint32_t)PA_MAX_PER_BANK) {
                    cur_pa_b++; cur_pa_s = 0U; cur_pa_sub = 0U; pa_slot_base += pa_bank_slots;
                    if (cur_pa_b >= max_pa_banks) break;
                    st_idx = pa_slot_base + cur_pa_s;
                    st_off = 0U;
                    if (est <= 2093056U) { cur_pa_sub = 1U; }
                    else { cur_pa_s++; }
                }
                sc_pa_pf_t *pe = &pa_pf[cur_pa_b][pa_cnt[cur_pa_b]];
                pe->eid      = eid;
                pe->st_slot  = st_idx;
                pe->st_off   = st_off;
                pe->tag      = ++eng->io_tag_seq;
                pe->done     = false;
                pe->is_q2k   = uq;
                pe->from_soa = eng_expert_is_soa_stripe(eng, il, eid, uq);
                for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) pe->loc[p] = eng->gguf->expert_loc[il][eid][p];
                if (eng_submit_expert_io_off(eng, il, eid, pe->loc, pe->data_off,
                                             st_idx, st_off, pe->tag, uq, NULL) == SC_IO_OK) {
                    pa_cnt[cur_pa_b]++;
                } else {
                    pa_ok = false;
                }
            }
            if (pa_cnt[0] > 0U || pa_cnt[1] > 0U) (void)sc_io_flush(eng->io);
            if (eng->cfg.enable_profile) eng->prof_pf_sync_ms += now_ms(eng) - t_papf;
        }

        comp_wait(eng, vr);
        reap_flush_pending(eng);
        if (eng->cfg.enable_profile) {
            double pa_ms = now_ms(eng) - t_pa;
            if (is_recr) eng->prof_deltanet_ms += pa_ms;
            else         eng->prof_qsa_ms      += pa_ms;
        }

        /* ---- Phase B: Expert-Grouped P=64 MoE (Sorted High-QD Double-Buffered IoRing + 4-Tok Load-Once) ---- */
        double t_pbs = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        uint32_t *map_bar = (uint32_t *)eng->bar_pf_ctrl_ptr;
        int32_t   eid_to_u[SC_N_EXPERTS];
        memset(eid_to_u, 0xFF, sizeof(eid_to_u));
        uint8_t   pf_skip[SC_PREFILL_MAX_P][16];
        uint32_t  n_exps = 0U;
        for (uint32_t m = 0U; m < P; ++m) {
            uint32_t id_m[16];
            float    w_m[16];
            for (uint32_t k = 0U; k < top_k; ++k) {
                id_m[k] = eng->rb_router_ids[m * top_k + k];
                w_m[k]  = eng->rb_router_w[m * top_k + k];
            }
            if (eng->markov && il > 0U && pf_prev_top0[m] < SC_N_EXPERTS) {
                markov_observe(eng, il - 1U, pf_prev_top0[m]);
                for (uint32_t k = 0U; k < top_k; ++k) {
                    markov_update(eng, il - 1U, pf_prev_top0[m], id_m[k]);
                }
            }
            pf_prev_top0[m] = id_m[0];
            apply_ace_skip_token(eng, il, top_k, id_m, w_m);
            if (!eng->draft_cache_only && eng->cfg.toll_margin > 0.0f && il < eng->n_trunk && P <= SC_SPEC_MAX_VERIFY_M) {
                const uint32_t ne_tl = layer_n_experts(eng, il);
                if (apply_toll_route_token(eng, cl, ne_tl, top_k,
                                           eng->rb_router_logits + (size_t)m * ne_tl,
                                           id_m, w_m) > 0U) {
                    for (uint32_t k = 0U; k < top_k; ++k) {
                        eng->rb_router_ids[m * top_k + k] = id_m[k];
                        eng->rb_router_w[m * top_k + k]   = w_m[k];
                    }
                }
            }
            for (uint32_t k = 0U; k < top_k; ++k) {
                if (w_m[k] <= 0.0f) {
                    pf_skip[m][k] = 1U;
                    continue;
                }
                pf_skip[m][k] = 0U;
                uint32_t eid = id_m[k];
                float    rw  = w_m[k];
                int32_t  u   = eid_to_u[eid];
                if (u < 0) {
                    u = (int32_t)n_exps++;
                    eid_to_u[eid] = u;
                    memset(&exps[u], 0, sizeof(sc_pf_exp_t));
                    exps[u].eid = eid;
                }
                sc_pf_exp_t *e = &exps[u];
                e->tok_m[e->cnt] = (uint16_t)m;
                e->tok_w[e->cnt] = rw;
                e->cnt++;
            }
        }
        uint32_t cur_slot = 0U;
        uint32_t df2_refs_start = eng->df2_step_refs_n;
        eng->exl3_pf_cur_layer = il;
        eng->exl3_pf_exact_only = (P <= SC_SPEC_MAX_VERIFY_M);
        eng->exl3_m64_cnt = 0U;
        for (uint32_t u = 0U; u < n_exps; ++u) {
            exps[u].out_slot_base = cur_slot;
            cur_slot += exps[u].cnt;
            for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) {
                exps[u].loc[p] = eng->gguf->expert_loc[il][exps[u].eid][p];
            }
            eng->total_expert_lookups += exps[u].cnt;
            eng->exp_freq[cl][exps[u].eid] += exps[u].cnt;
            if (!eng->draft_cache_only && (eng->df2_loaded || eng->ds2_loaded) && P <= SC_SPEC_MAX_VERIFY_M && eng->df2_step_refs_n < 2048U) {
                uint8_t m_key = 0U;
                bool keep_ref = false;
                if (tree) {
                    for (uint32_t c = 0U; c < exps[u].cnt; ++c) m_key |= (uint8_t)(1U << exps[u].tok_m[c]);
                    keep_ref = ((m_key & 1U) == 0U) && (m_key != 0U);
                } else {
                    m_key = (uint8_t)exps[u].tok_m[0];
                    keep_ref = (m_key >= 1U);
                }
                if (keep_ref) {
                    uint32_t ri = eng->df2_step_refs_n++;
                    eng->df2_step_refs[ri].cl    = (uint8_t)cl;
                    eng->df2_step_refs[ri].eid   = (uint8_t)exps[u].eid;
                    eng->df2_step_refs[ri].min_m = m_key;
                    eng->df2_step_refs[ri].cnt   = (uint8_t)exps[u].cnt;
                }
            }
        }
        /* Build exact canonical rank-order flat slot map [P, top_k] */
        uint32_t exp_cursor[SC_N_EXPERTS];
        memset(exp_cursor, 0, sizeof(exp_cursor));
        for (uint32_t m = 0U; m < P; ++m) {
            for (uint32_t k = 0U; k < top_k; ++k) {
                if (pf_skip[m][k] != 0U) {
                    map_bar[m * top_k + k] = UINT32_MAX;
                    continue;
                }
                uint32_t eid = eng->rb_router_ids[m * top_k + k];
                int32_t  u   = eid_to_u[eid];
                map_bar[m * top_k + k] = exps[u].out_slot_base + exp_cursor[u]++;
            }
        }

        if (eng->pf_count > 0U) {
            uint64_t rtags[48];
            int got = sc_io_poll_completions(eng->io, rtags, 48U, 0U);
            for (int g = 0; g < got; ++g) handle_bg_io_tag(eng, rtags[g]);
        }

        uint32_t hit_gpu_u[SC_N_EXPERTS],  n_hit_gpu  = 0U;
        uint32_t hit_t2_u[SC_N_EXPERTS],   n_hit_t2   = 0U;
        uint32_t pf_match_u[SC_N_EXPERTS], n_pf_match = 0U;
        uint32_t miss_eids[SC_N_EXPERTS],  n_misses   = 0U;
        for (uint32_t u = 0U; u < n_exps; ++u) {
            sc_pf_exp_t *e = &exps[u];
            bool matched_pf = false;
            if (eng->pf_count > 0U && P <= SC_SPEC_MAX_VERIFY_M) {
                for (uint32_t p = 0U; p < eng->pf_count; ++p) {
                    sc_markov_pf_t *pf = &eng->pf_inflight[p];
                    if (pf->active && pf->layer == il && pf->eid == e->eid) {
                        bool force_b = (eng->pool_b_q3s && sc_cache_pool_for_layer(cl) == SC_POOL_B);
                        if (pf->is_q2k && !force_b && eng->cfg.hobbit_full_thresh > 0.0f) {
                            float max_rw = 0.0f;
                            for (uint32_t c = 0U; c < e->cnt; ++c) {
                                if (e->tok_w[c] > max_rw) max_rw = e->tok_w[c];
                            }
                            if (max_rw >= eng->cfg.hobbit_full_thresh) continue;
                        }
                        e->is_pf_match = true;
                        e->pf_done     = pf->completed;
                        e->pf_st_slot  = pf->st_slot;
                        e->pf_io_tag   = pf->io_tag;
                        e->is_q2k      = pf->is_q2k;
                        e->from_soa    = pf->from_soa;
                        memcpy(e->loc, pf->loc, sizeof(e->loc));
                        memcpy(e->data_off, pf->data_off, sizeof(e->data_off));
                        pf->active = false;
                        if (pf->is_lookahead) eng->la_pf_hits++;
                        if (pf->is_q4la) {
                            eng->q4la_pf_hits++;
                            sc_q4la_cb_record(&eng->q4la_cb, 1U, 0U);
                        }
                        if (!pf->is_lookahead) {
                            eng->markov_pf_hits++;
                            if (pf->is_l2) eng->markov_l2_hits++;
                        }
                        pf_match_u[n_pf_match++] = u;
                        matched_pf = true;
                        break;
                    }
                }
            }
            if (matched_pf) continue;
            if (sc_cache_lookup(eng->cache, cl, e->eid, &e->cslot)) {
                if (eng->in_cache_q2k[cl][e->eid] != 0U) {
                    e->is_q2k = true;
                    for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) e->loc[p].logical_len = shadow_proj_len(eng, &e->loc[p]);
                }
                if (e->cslot.tier == SC_TIER_1A || e->cslot.tier == SC_TIER_1B) {
                    sc_cache_pin(eng->cache, cl, e->eid);
                    e->is_hit_gpu = true;
                    hit_gpu_u[n_hit_gpu++] = u;
                } else {
                    e->is_hit_t2 = true;
                    hit_t2_u[n_hit_t2++] = u;
                }
            } else {
                e->is_miss = true;
                bool has_shadow = eng->has_hobbit && il < eng->n_trunk &&
                                  (eng->hobbit_off[e->eid & 1U][il][e->eid] != UINT64_MAX);
                bool force_b = has_shadow && eng->pool_b_q3s && (sc_cache_pool_for_layer(cl) == SC_POOL_B);
                if (has_shadow && (force_b || P <= 16U ||
                                   (eng->cfg.prefill_shadow_max_cnt > 0U &&
                                    e->cnt <= eng->cfg.prefill_shadow_max_cnt))) {
                    bool keep_full = false;
                    if (!force_b) {
                        float thresh = (P <= 16U) ? eng->cfg.hobbit_full_thresh : eng->cfg.prefill_shadow_thresh;
                        if (thresh > 0.0f) {
                            for (uint32_t c = 0U; c < e->cnt; ++c) {
                                if (e->tok_w[c] >= thresh) { keep_full = true; break; }
                            }
                        }
                    }
                    if (!keep_full) {
                        e->is_q2k = true;
                        uint32_t orig_len = 0U, q2_tot = 0U;
                        for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) {
                            orig_len += e->loc[p].logical_len;
                            q2_tot   += shadow_proj_len(eng, &e->loc[p]);
                        }
                        eng->hobbit_q2k_loads++;
                        if (orig_len > q2_tot) eng->hobbit_saved_bytes += (uint64_t)(orig_len - q2_tot);
                    }
                }
                miss_eids[n_misses++] = e->eid;
            }
        }
        /* Opt-in MoE-Spec expert budget (Track B): drop lowest-scoring draft-only (m>=1) NVMe misses.
         * Anchor token m == 0 is NEVER modified, guaranteeing exact m == 0 logits (diff=0.00e+00). */
        if (eng->cfg.moe_spec_budget > 0U && !eng->draft_cache_only &&
            P >= 2U && P <= SC_SPEC_MAX_VERIFY_M && n_misses > 0U) {
            const uint32_t B = eng->cfg.moe_spec_budget;
            const uint32_t n_hits = n_hit_gpu + n_hit_t2 + n_pf_match;
            eng->moe_spec_layers++;
            eng->moe_spec_hits_sum     += n_hits;
            eng->moe_spec_miss_pre_sum += n_misses;
            if (n_hits + n_misses > B) {
                struct { uint32_t u; float score; } dmiss[SC_N_EXPERTS];
                uint32_t n_draft = 0U, anchor_misses = 0U;
                for (uint32_t i = 0U; i < n_misses; ++i) {
                    uint32_t u = (uint32_t)eid_to_u[miss_eids[i]];
                    const sc_pf_exp_t *e = &exps[u];
                    bool has_anchor = false;
                    for (uint32_t c = 0U; c < e->cnt; ++c) {
                        if (e->tok_m[c] == 0U) { has_anchor = true; break; }
                    }
                    if (has_anchor) { anchor_misses++; continue; }
                    float sc = 0.0f;
                    for (uint32_t c = 0U; c < e->cnt; ++c) {
                        uint32_t tm = (uint32_t)e->tok_m[c];
                        float pw = 1.0f;
                        if (tree) pw = tree->node_prob[tm];
                        else if (eng->df2_loaded || eng->ds2_loaded) pw = eng->df2_pos_acc_ema[(tm - 1U < 8U) ? (tm - 1U) : 7U];
                        sc += e->tok_w[c] * pw;
                    }
                    uint32_t ins = n_draft++;
                    while (ins > 0U && dmiss[ins - 1U].score > sc) {
                        dmiss[ins] = dmiss[ins - 1U];
                        ins--;
                    }
                    dmiss[ins].u     = u;
                    dmiss[ins].score = sc;
                }
                uint32_t keep_misses = (B > n_hits) ? (B - n_hits) : 0U;
                uint32_t miss_budget = (keep_misses > anchor_misses) ? keep_misses : anchor_misses;
                if (n_misses > miss_budget) {
                    uint32_t n_drop = n_misses - miss_budget;
                    if (n_drop > n_draft) n_drop = n_draft;
                    float kept_w_sum[SC_SPEC_MAX_VERIFY_M];
                    memset(kept_w_sum, 0, sizeof(kept_w_sum));
                    for (uint32_t u = 0U; u < n_exps; ++u) {
                        const sc_pf_exp_t *e = &exps[u];
                        for (uint32_t c = 0U; c < e->cnt; ++c) {
                            uint32_t tm = (uint32_t)e->tok_m[c];
                            if (tm >= 1U && tm < P) kept_w_sum[tm] += e->tok_w[c];
                        }
                    }
                    uint8_t dropped_u[SC_N_EXPERTS];
                    memset(dropped_u, 0, n_exps);
                    uint32_t dropped_cnt = 0U;
                    for (uint32_t d = 0U; d < n_draft && dropped_cnt < n_drop; ++d) {
                        uint32_t u = dmiss[d].u;
                        sc_pf_exp_t *e = &exps[u];
                        bool safe = true;
                        for (uint32_t c = 0U; c < e->cnt; ++c) {
                            uint32_t tm = (uint32_t)e->tok_m[c];
                            if (tm >= 1U && tm < P && (kept_w_sum[tm] - e->tok_w[c]) < 0.72f) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) continue;
                        for (uint32_t c = 0U; c < e->cnt; ++c) {
                            uint32_t tm = (uint32_t)e->tok_m[c];
                            if (tm >= 1U && tm < P) kept_w_sum[tm] -= e->tok_w[c];
                        }
                        dropped_u[u] = 1U;
                        e->is_miss   = false;
                        dropped_cnt++;
                        if (eng->exp_freq[cl][e->eid] >= e->cnt) eng->exp_freq[cl][e->eid] -= e->cnt;
                        else eng->exp_freq[cl][e->eid] = 0U;
                        if (e->is_q2k && eng->hobbit_q2k_loads > 0ULL) {
                            uint32_t orig_len = 0U, q2_tot = 0U;
                            for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) {
                                q2_tot   += e->loc[p].logical_len;
                                orig_len += eng->gguf->expert_loc[il][e->eid][p].logical_len;
                            }
                            eng->hobbit_q2k_loads--;
                            if (orig_len > q2_tot) {
                                uint64_t sb = (uint64_t)(orig_len - q2_tot);
                                eng->hobbit_saved_bytes = (eng->hobbit_saved_bytes >= sb) ? (eng->hobbit_saved_bytes - sb) : 0ULL;
                            }
                        }
                    }
                    if (dropped_cnt > 0U) {
                        uint32_t dropped_tok_mask = 0U;
                        for (uint32_t m = 1U; m < P; ++m) {
                            for (uint32_t k = 0U; k < top_k; ++k) {
                                if (pf_skip[m][k] != 0U) continue;
                                int32_t u = eid_to_u[eng->rb_router_ids[m * top_k + k]];
                                if (u >= 0 && dropped_u[u] != 0U) {
                                    map_bar[m * top_k + k] = UINT32_MAX;
                                    pf_skip[m][k] = 1U;
                                    dropped_tok_mask |= (1U << m);
                                }
                            }
                        }
                        for (uint32_t u = 0U; u < n_exps; ++u) {
                            if (dropped_u[u] != 0U) continue;
                            sc_pf_exp_t *e = &exps[u];
                            for (uint32_t c = 0U; c < e->cnt; ++c) {
                                uint32_t tm = (uint32_t)e->tok_m[c];
                                if (tm >= 1U && (dropped_tok_mask & (1U << tm)) != 0U && kept_w_sum[tm] > 0.0f) {
                                    e->tok_w[c] /= kept_w_sum[tm];
                                }
                            }
                        }
                        uint32_t wr = 0U;
                        for (uint32_t i = 0U; i < n_misses; ++i) {
                            if (dropped_u[eid_to_u[miss_eids[i]]] == 0U) miss_eids[wr++] = miss_eids[i];
                        }
                        n_misses = wr;
                        if (eng->df2_step_refs_n > df2_refs_start) {
                            uint32_t rw = df2_refs_start;
                            for (uint32_t r = df2_refs_start; r < eng->df2_step_refs_n; ++r) {
                                int32_t u = eid_to_u[eng->df2_step_refs[r].eid];
                                if (u < 0 || dropped_u[u] == 0U) eng->df2_step_refs[rw++] = eng->df2_step_refs[r];
                            }
                            eng->df2_step_refs_n = rw;
                        }
                        eng->moe_spec_dropped += dropped_cnt;
                    }
                }
            }
        }
        /* Sort NVMe misses by ascending eid (= strictly sequential Shard-1 file offset!) */
        if (n_misses > 1U) qsort(miss_eids, n_misses, sizeof(uint32_t), cmp_pf_exp_eid_asc);
        if (!eng->draft_cache_only && il < eng->n_trunk && P <= SC_SPEC_MAX_VERIFY_M) {
            eng->step_act_exps  += n_hit_gpu + n_hit_t2 + n_pf_match + n_misses;
            eng->step_miss_exps += n_misses;
        }

        const uint32_t exp_class = exp_class_for_types(
            eng->gguf->expert_loc[il][0][SC_EXP_GATE].ggml_type,
            eng->gguf->expert_loc[il][0][SC_EXP_DOWN].ggml_type);
        sc_moe_desc_t     *descs_base  = (sc_moe_desc_t *)(eng->bar_pf_ctrl_ptr + eng->pf_descs_off);
        VkDeviceAddress    descs_bda0  = eng->bar_pf_ctrl_bda + eng->pf_descs_off;
        uint32_t           desc_used   = 0U;
        sc_pf_gemm_desc_t *gdescs_base = (sc_pf_gemm_desc_t *)(eng->bar_pf_ctrl_ptr + eng->pf_gdescs_off);
        VkDeviceAddress    gdescs_bda0 = eng->bar_pf_ctrl_bda + eng->pf_gdescs_off;
        uint32_t           gdesc_used  = 0U;

        /* Track 5A: 2-per-slot packed dual-buffered banks (0..15 / 16..31) + dedicated T2 (32..47).
         * Keeps Bank 0 & Bank 1 NVMe continuously saturated across Wave A and Wave T2. */
        enum { PF_BANK = 16, PF_MAX_PER_BANK = 32 };
        uint64_t bank_tag[2][PF_MAX_PER_BANK];
        bool     bank_done[2][PF_MAX_PER_BANK];
        uint32_t bank_slot[2][PF_MAX_PER_BANK];
        uint32_t bank_off[2][PF_MAX_PER_BANK];
        uint32_t bank_u[2][PF_MAX_PER_BANK];
        uint64_t bank_gpu_val[2] = { 0ULL, 0ULL };
        uint32_t bank_cnt[2]     = { 0U, 0U };
        bool     bank_ready[2]   = { false, false };
        uint32_t miss_next       = 0U;
        memset(bank_tag, 0, sizeof(bank_tag));
        memset(bank_done, 0, sizeof(bank_done));
        memset(bank_slot, 0, sizeof(bank_slot));
        memset(bank_off, 0, sizeof(bank_off));
        memset(bank_u, 0xFF, sizeof(bank_u));

        /* Adopt Phase-A prefetched cold experts into bank_ready[0..1] (exact is_q2k/from_soa match). */
        if (pa_cnt[0] > 0U || pa_cnt[1] > 0U) {
            uint8_t miss_taken[SC_N_EXPERTS];
            memset(miss_taken, 0, sizeof(miss_taken));
            for (int pb = 0; pb < 2; ++pb) {
                if (pa_cnt[pb] == 0U) continue;
                bank_ready[pb] = true;
                bank_cnt[pb]   = pa_cnt[pb];
                for (uint32_t k = 0U; k < pa_cnt[pb]; ++k) {
                    const sc_pa_pf_t *pe = &pa_pf[pb][k];
                    bank_tag[pb][k]  = pe->tag;
                    bank_done[pb][k] = pe->done;
                    bank_slot[pb][k] = pe->st_slot;
                    bank_off[pb][k]  = pe->st_off;
                    bank_u[pb][k]    = UINT32_MAX;
                    int32_t u = eid_to_u[pe->eid];
                    if (u >= 0 && exps[u].is_miss && exps[u].is_q2k == pe->is_q2k &&
                        eng_expert_is_soa_stripe(eng, il, pe->eid, pe->is_q2k) == pe->from_soa) {
                        sc_pf_exp_t *e = &exps[u];
                        e->from_soa = pe->from_soa;
                        memcpy(e->loc, pe->loc, sizeof(e->loc));
                        memcpy(e->data_off, pe->data_off, sizeof(e->data_off));
                        bank_u[pb][k] = (uint32_t)u;
                        miss_taken[pe->eid] = 1U;
                    }
                }
            }
            uint32_t wr = 0U;
            for (uint32_t i = 0U; i < n_misses; ++i) {
                if (miss_taken[miss_eids[i]] == 0U) miss_eids[wr++] = miss_eids[i];
            }
            n_misses = wr;
            /* Reap any Phase-A CQEs that already completed while DeltaNet/QSA ran on GPU. */
            uint64_t rtags[64];
            int32_t  rsts[64];
            int got = sc_io_poll_completions_ex(eng->io, rtags, rsts, 64U, 0U, 0U);
            for (int g = 0; g < got; ++g) {
                bool matched = false;
                for (int pb = 0; pb < 2 && !matched; ++pb) {
                    for (uint32_t k = 0U; k < bank_cnt[pb]; ++k) {
                        if (bank_tag[pb][k] == rtags[g]) { bank_done[pb][k] = true; matched = true; break; }
                    }
                }
                if (!matched) handle_bg_io_tag(eng, rtags[g]);
            }
        }

        const bool pack_2x = (P > SC_SPEC_MAX_VERIFY_M) && (eng->has_expert_stripe || eng->has_hobbit);
        const uint32_t pf_bank_slots = (uint32_t)PF_BANK;
#define PF_SUBMIT_BANK(B) do { \
    if (bank_gpu_val[(B)] != 0ULL) { \
        double _twb = eng->cfg.enable_profile ? now_ms(eng) : 0.0; \
        comp_wait(eng, bank_gpu_val[(B)]); \
        bank_gpu_val[(B)] = 0ULL; \
        if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - _twb; \
    } \
    double _tsub = eng->cfg.enable_profile ? now_ms(eng) : 0.0; \
    uint32_t _base = (uint32_t)(B) * pf_bank_slots; \
    promo_pool_wait_range(&eng->promo_pool, _base, pf_bank_slots); \
    uint32_t _cur_s = 0U, _cur_sub = 0U, _n = 0U; \
    while (miss_next < n_misses && _n < (pack_2x ? (pf_bank_slots * 2U) : pf_bank_slots)) { \
        uint32_t _eid = miss_eids[miss_next]; \
        sc_pf_exp_t *_e = &exps[eid_to_u[_eid]]; \
        uint32_t _s = 0U, _off = 0U; \
        bool _can_pack = pack_2x && ((_e->is_q2k && eng->has_hobbit && eng->hobbit_off[_eid & 1U][il][_eid] != UINT64_MAX) || \
                                     (eng->has_expert_stripe && eng->stripe_off[_eid & 1U][il][_eid] != UINT64_MAX)); \
        if (_can_pack) { \
            uint32_t _est = eng_expert_est_bytes(eng, il, _eid, _e->is_q2k); \
            if (_est <= 2093056U) { \
                if (_cur_s >= pf_bank_slots) break; \
                _s = _base + _cur_s; _off = _cur_sub * 2097152U; \
                _cur_sub++; if (_cur_sub == 2U) { _cur_sub = 0U; _cur_s++; } \
            } else { \
                if (_cur_sub > 0U) { _cur_sub = 0U; _cur_s++; } \
                if (_cur_s >= pf_bank_slots) break; \
                _s = _base + _cur_s++; _off = 0U; \
            } \
        } else { \
            if (_cur_sub > 0U) { _cur_sub = 0U; _cur_s++; } \
            if (_cur_s >= pf_bank_slots) break; \
            _s = _base + _cur_s++; _off = 0U; \
        } \
        uint64_t _tag = ++eng->io_tag_seq; \
        bank_tag[(B)][_n]  = _tag; \
        bank_done[(B)][_n] = false; \
        bank_slot[(B)][_n] = _s; \
        bank_off[(B)][_n]  = _off; \
        bank_u[(B)][_n]    = (uint32_t)eid_to_u[_eid]; \
        _e->from_soa       = eng_expert_is_soa_stripe(eng, il, _e->eid, _e->is_q2k); \
        if (eng_submit_expert_io_off(eng, il, _e->eid, _e->loc, _e->data_off, _s, _off, _tag, _e->is_q2k, NULL) != SC_IO_OK) { rc = -11; break; } \
        _n++; \
        miss_next++; \
    } \
    bank_cnt[(B)]   = _n; \
    bank_ready[(B)] = (_n > 0U); \
    if (rc == 0 && _n > 0U && sc_io_flush(eng->io) != SC_IO_OK) rc = -12; \
    if (eng->cfg.enable_profile) eng->prof_pf_sync_ms += now_ms(eng) - _tsub; \
} while (0)

        if (eng->cfg.enable_profile) eng->prof_pf_sync_ms += now_ms(eng) - t_pbs;
        if (!bank_ready[0] && miss_next < n_misses) PF_SUBMIT_BANK(0);
        if (rc == 0 && pack_2x && !use_la_m8 && eng->pf_count == 0U && !bank_ready[1] && miss_next < n_misses) {
            PF_SUBMIT_BANK(1);
        }
        if (rc != 0) break;

        /* Wave A: GPU hits (T1A/T1B) + exact-Q8 shexp (if needed) IN PARALLEL with Bank 0 NVMe! */
        double t_mgpu = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        uint32_t wa_off[2]  = {0}, wa_cnt[2]  = {0};
        uint32_t gwa_off[2] = {0}, gwa_cnt[2] = {0};
        for (int q2p = 0; q2p < (eng->has_hobbit ? 2 : 1); ++q2p) {
            wa_off[q2p]  = desc_used;
            gwa_off[q2p] = gdesc_used;
            for (uint32_t i = 0U; i < n_hit_gpu; ++i) {
                const sc_pf_exp_t *e = &exps[hit_gpu_u[i]];
                if ((e->is_q2k ? 1 : 0) != q2p) continue;
                VkDeviceAddress g_b = e->cslot.gpu_bda;
                VkDeviceAddress u_b = g_b + e->loc[SC_EXP_GATE].logical_len;
                VkDeviceAddress d_b = u_b + e->loc[SC_EXP_UP].logical_len;
                if (exp_class == 0U && !e->is_q2k && eng->in_cache_soa[cl][e->eid] != 0U) g_b |= 1ULL;
                build_pf_exp_descs_split(eng, e, g_b, u_b, d_b, descs_base, &desc_used, gdescs_base, &gdesc_used);
            }
            wa_cnt[q2p]  = desc_used  - wa_off[q2p];
            gwa_cnt[q2p] = gdesc_used - gwa_off[q2p];
        }
        uint64_t wave_a_val  = 0ULL;
        uint64_t t2_last_val = 0ULL;
        uint64_t comp_tail   = 0ULL;
        if (wa_cnt[0] > 0U || gwa_cnt[0] > 0U || wa_cnt[1] > 0U || gwa_cnt[1] > 0U || eng->exl3_m64_cnt > 0U || shexp_fused) {
            cmd = comp_begin(eng);
            if (shexp_fused) {
                const uint64_t inter_slot_stride = (uint64_t)SC_MAX_BATCH_GPU * (hp->moe_ff_dim > 512U ? hp->moe_ff_dim : 512U) * 4ULL;
                const uint64_t inter_q8_stride   = (uint64_t)SC_MAX_BATCH_GPU * ((hp->moe_ff_dim > 512U ? hp->moe_ff_dim : 512U) / 32ULL) * 36ULL;
                const VkDeviceAddress sh_inter    = eng->bda_moe_inter    + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_slot_stride;
                const VkDeviceAddress sh_inter_q8 = eng->bda_moe_inter_q8 + (uint64_t)SC_MAX_ACTIVE_EXPS * inter_q8_stride;
                for (uint32_t sub = 0U; sub < P; sub += SC_MAX_BATCH_GPU) {
                    uint32_t sm = P - sub; if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
                    uint32_t sms = m_spec_idx(sm);
                    const sc_vk_pipeline_t *ps0 = &eng->p_moe_swiglu[sh_ec][0][sms];
                    const sc_vk_pipeline_t *ps1 = &eng->p_moe_swiglu[sh_ec][1][sms];
                    uint32_t srpw0 = 64U / (ps0->subgroup_size ? ps0->subgroup_size : 32U);
                    uint32_t ssg1  = ps1->subgroup_size ? ps1->subgroup_size : 32U;
                    uint32_t srpw1 = moe_s1_rpw((uint32_t)sh_ec, Fsh, ssg1);
                    if (sub > 0U) sc_vk_cmd_barrier_compute(cmd);
                    float sgv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (uint32_t m = 0U; m < sm; ++m) sgv[m] = eng->rb_shexp_gate[sub + m];
                    pc_moe_swiglu_t pc = {
                        .gate_bda = L->ffn_gate_shexp.bda, .up_bda = L->ffn_up_shexp.bda, .down_bda = L->ffn_down_shexp.bda,
                        .x_q8_bda = eng->bda_pf_cur_q8 + (uint64_t)sub * (D >> 5U) * 36ULL, .out_bda = sh_inter,
                        .hidden = D, .ff_dim = Fsh, .M = sm, .accum = 0U,
                        .rw = { sgv[0], sgv[1], sgv[2], sgv[3] }
                    };
                    sc_vk_cmd_dispatch(cmd, ps0, &pc, (Fsh + srpw0 - 1U) / srpw0, 1U, 1U);
                    sc_vk_cmd_barrier_compute(cmd);
                    cmd_quant_q8_1(eng, cmd, sh_inter, sh_inter_q8, Fsh, sm);
                    sc_vk_cmd_barrier_compute(cmd);
                    pc.x_q8_bda = sh_inter_q8;
                    pc.out_bda  = eng->bda_pf_shexp + (uint64_t)sub * D * 4ULL;
                    sc_vk_cmd_dispatch(cmd, ps1, &pc, (D + srpw1 - 1U) / srpw1, 1U, 1U);
                }
                if (wa_cnt[0] > 0U || gwa_cnt[0] > 0U || wa_cnt[1] > 0U || gwa_cnt[1] > 0U) sc_vk_cmd_barrier_compute(cmd);
            }
            dispatch_pf_descs_classes(eng, cmd, exp_class, descs_base, descs_bda0, wa_off, wa_cnt,
                                      gdescs_base, gdescs_bda0, gwa_off, gwa_cnt);
            wave_a_val = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_tail  = wave_a_val;
        }

        /* Wave T2 (P8-6B): pack 2 experts/4MiB slot (<=2MiB each) into 1 CB/layer!
         * Clamp to 36 when L+1 lookahead owns slots 36..47 so zero overlap occurs. */
        const bool t2_dedicated_hi = (P > SC_SPEC_MAX_VERIFY_M) && !use_la_m8 && (eng->pf_count == 0U);
        const uint32_t t2_slot_lim = (use_la_m8 || eng->pf_count > 0U) ? 36U : SC_STAGING_EXP_SLOTS;
        bool t2_used_bank1 = false;
        if (n_hit_t2 > 0U) {
            uint32_t t2_cb_arr[SC_N_EXPERTS];
            bool all_fit_32_35 = true;
            uint32_t sim_s = 32U, sim_sub = 0U;
            for (uint32_t i = 0U; i < n_hit_t2; ++i) {
                const sc_pf_exp_t *e = &exps[hit_t2_u[i]];
                uint32_t cb = e->is_q2k ? (e->loc[0].logical_len + e->loc[1].logical_len + e->loc[2].logical_len)
                                        : eng->pool_slot_bytes[e->cslot.pool];
                t2_cb_arr[i] = cb;
                if (!t2_dedicated_hi) {
                    if (cb <= 2097152U) {
                        if (sim_s >= t2_slot_lim) all_fit_32_35 = false;
                        else { sim_sub++; if (sim_sub == 2U) { sim_sub = 0U; sim_s++; } }
                    } else {
                        if (sim_sub > 0U) { sim_sub = 0U; sim_s++; }
                        if (sim_s >= t2_slot_lim) all_fit_32_35 = false;
                        else sim_s++;
                    }
                }
            }
            const uint32_t t2_slot_base = t2_dedicated_hi ? (2U * pf_bank_slots) : (all_fit_32_35 ? 32U : 16U);
            t2_used_bank1 = (!t2_dedicated_hi && !all_fit_32_35);
            uint32_t off = 0U;
            while (off < n_hit_t2) {
                if (t2_last_val != 0ULL) {
                    comp_wait(eng, t2_last_val);
                    t2_last_val = 0ULL;
                }
                uint32_t cur_s = t2_slot_base, cur_sub = 0U;
                uint32_t t2_slot_of[SC_N_EXPERTS];
                uint32_t t2_off_of[SC_N_EXPERTS];
                uint32_t batch_cnt = 0U;
                while (off + batch_cnt < n_hit_t2) {
                    uint32_t cb = t2_cb_arr[off + batch_cnt];
                    if (cb <= 2097152U) {
                        if (cur_s >= t2_slot_lim) break;
                        t2_slot_of[batch_cnt] = cur_s;
                        t2_off_of[batch_cnt]  = cur_sub * 2097152U;
                        cur_sub++;
                        if (cur_sub == 2U) { cur_sub = 0U; cur_s++; }
                    } else {
                        if (cur_sub > 0U) { cur_sub = 0U; cur_s++; }
                        if (cur_s >= t2_slot_lim) break;
                        t2_slot_of[batch_cnt] = cur_s++;
                        t2_off_of[batch_cnt]  = 0U;
                    }
                    batch_cnt++;
                }
                for (uint32_t k = 0U; k < batch_cnt; ++k) {
                    const sc_pf_exp_t *e = &exps[hit_t2_u[off + k]];
                    if (e->cslot.host_ptr) {
                        promo_pool_wait_dst(&eng->promo_pool, e->cslot.host_ptr);
                        promo_pool_sync_copy(&eng->promo_pool,
                                             staging_slot_ptr(eng, t2_slot_of[k]) + t2_off_of[k],
                                             e->cslot.host_ptr, t2_cb_arr[off + k]);
                    }
                }
                uint32_t t2_off[2]  = {0}, t2_cnt[2]  = {0};
                uint32_t gt2_off[2] = {0}, gt2_cnt[2] = {0};
                for (int q2p = 0; q2p < (eng->has_hobbit ? 2 : 1); ++q2p) {
                    t2_off[q2p]  = desc_used;
                    gt2_off[q2p] = gdesc_used;
                    for (uint32_t k = 0U; k < batch_cnt; ++k) {
                        const sc_pf_exp_t *e = &exps[hit_t2_u[off + k]];
                        if ((e->is_q2k ? 1 : 0) != q2p) continue;
                        VkDeviceAddress g_b = staging_slot_bda(eng, t2_slot_of[k]) + t2_off_of[k];
                        VkDeviceAddress u_b = g_b + e->loc[SC_EXP_GATE].logical_len;
                        VkDeviceAddress d_b = u_b + e->loc[SC_EXP_UP].logical_len;
                        if (exp_class == 0U && !e->is_q2k && eng->in_cache_soa[cl][e->eid] != 0U) g_b |= 1ULL;
                        build_pf_exp_descs_split(eng, e, g_b, u_b, d_b, descs_base, &desc_used, gdescs_base, &gdesc_used);
                    }
                    t2_cnt[q2p]  = desc_used  - t2_off[q2p];
                    gt2_cnt[q2p] = gdesc_used - gt2_off[q2p];
                }
                cmd = comp_begin(eng);
                cmd_barrier_host_to_gpu(cmd);
                if (comp_tail != 0ULL) sc_vk_cmd_barrier_compute(cmd);
                dispatch_pf_descs_classes(eng, cmd, exp_class, descs_base, descs_bda0, t2_off, t2_cnt,
                                          gdescs_base, gdescs_bda0, gt2_off, gt2_cnt);
                t2_last_val = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                comp_tail   = t2_last_val;
                off += batch_cnt;
            }
        }
        /* P8-6B: Do NOT stall on Wave A comp_tail before Bank 1 NVMe! Submit Bank 1 immediately when 16..31 are free. */
        if (!t2_used_bank1 && !bank_ready[1] && miss_next < n_misses) {
            PF_SUBMIT_BANK(1);
            if (rc != 0) {
                if (wave_a_val != 0ULL) comp_wait(eng, wave_a_val);
                if (t2_last_val != 0ULL) comp_wait(eng, t2_last_val);
                for (uint32_t i = 0U; i < n_hit_gpu; ++i) sc_cache_unpin(eng->cache, cl, exps[hit_gpu_u[i]].eid);
                break;
            }
        }
        if (eng->cfg.enable_profile) eng->prof_moe_gpu_ms += now_ms(eng) - t_mgpu;

        /* DF-4 Mod #1 (M=5..8): Hide DFlash2 context fusion (fc + hidden_norm + 5L K/V) inside L36-39 MoE_IO wait! */
        if (eng->df2_loaded && eng->df2_taps_ready && !eng->df2_pf_active && !eng->draft_cache_only &&
            n_misses > 0U && P <= SC_SPEC_MAX_VERIFY_M && eng->df2.kv_pos == eng->df2_prep_pos) {
            VkCommandBuffer pcmd = comp_begin(eng);
            cmd_barrier_compute_to_all(pcmd);
            if (sc_df2_vk_cmd_prepare_context_planar(&eng->df2, pcmd, eng->bda_df2_taps,
                                                     SC_SPEC_MAX_VERIFY_M, eng->df2_prep_m,
                                                     eng->df2_prep_pos) == 0) {
                cmd_barrier_compute_to_all(pcmd);
                (void)comp_submit(eng, pcmd, VK_NULL_HANDLE, 0);
                eng->df2_taps_ready = false;
                eng->df2_prep_valid = true;
                eng->df2_prep_overlaps++;
            } else {
                sc_vk_cmd_free_one(&eng->vk, false, pcmd);
            }
        }

        /* Wave PF (M8-1): execute L+1 lookahead hits sitting in disjoint slots 36..47 */
        uint64_t pf_gpu_val = 0ULL;
        if (n_pf_match > 0U) {
            double pf_io_t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            while (rc == 0) {
                uint32_t need = 0U;
                for (uint32_t i = 0U; i < n_pf_match; ++i) {
                    if (!exps[pf_match_u[i]].pf_done) need++;
                }
                if (need == 0U) break;
                uint64_t tags[48];
                int32_t  sts[48];
                int got = sc_io_poll_completions_ex(eng->io, tags, sts, 48U, need, INFINITE);
                if (got <= 0) { rc = -13; break; }
                for (int g = 0; g < got; ++g) {
                    if (sts[g] != SC_IO_OK) { rc = -13; break; }
                    bool matched = false;
                    for (uint32_t i = 0U; i < n_pf_match; ++i) {
                        sc_pf_exp_t *e = &exps[pf_match_u[i]];
                        if (!e->pf_done && e->pf_io_tag == tags[g]) {
                            e->pf_done = true;
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        for (int pb = 0; pb < 2 && !matched; ++pb) {
                            for (uint32_t k = 0U; k < bank_cnt[pb]; ++k) {
                                if (bank_tag[pb][k] == tags[g]) { bank_done[pb][k] = true; matched = true; break; }
                            }
                        }
                    }
                    if (!matched) handle_bg_io_tag(eng, tags[g]);
                }
            }
            if (eng->cfg.enable_profile) eng->prof_moe_io_ms += now_ms(eng) - pf_io_t0;
            if (rc == 0) {
                double pf_g_t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
                uint32_t wpf_off[2]  = {0}, wpf_cnt[2]  = {0};
                uint32_t gwpf_off[2] = {0}, gwpf_cnt[2] = {0};
                for (int q2p = 0; q2p < (eng->has_hobbit ? 2 : 1); ++q2p) {
                    wpf_off[q2p]  = desc_used;
                    gwpf_off[q2p] = gdesc_used;
                    for (uint32_t i = 0U; i < n_pf_match; ++i) {
                        const sc_pf_exp_t *e = &exps[pf_match_u[i]];
                        if ((e->is_q2k ? 1 : 0) != q2p) continue;
                        VkDeviceAddress sb = staging_slot_bda(eng, e->pf_st_slot);
                        VkDeviceAddress g_b = sb + e->data_off[SC_EXP_GATE];
                        if (exp_class == 0U && !e->is_q2k && e->from_soa) g_b |= 1ULL;
                        build_pf_exp_descs_split(eng, e,
                                                 g_b,
                                                 sb + e->data_off[SC_EXP_UP],
                                                 sb + e->data_off[SC_EXP_DOWN],
                                                 descs_base, &desc_used, gdescs_base, &gdesc_used);
                    }
                    wpf_cnt[q2p]  = desc_used  - wpf_off[q2p];
                    gwpf_cnt[q2p] = gdesc_used - gwpf_off[q2p];
                }
                cmd = comp_begin(eng);
                cmd_barrier_host_to_gpu(cmd);
                if (comp_tail != 0ULL) { cmd_barrier_compute_to_all(cmd); comp_tail = 0ULL; }
                dispatch_pf_descs_classes(eng, cmd, exp_class, descs_base, descs_bda0, wpf_off, wpf_cnt,
                                          gdescs_base, gdescs_bda0, gwpf_off, gwpf_cnt);
                sc_pending_promo_t pf_promos[SC_PF_PER_LAYER];
                uint32_t n_pf_promos = 0U;
                for (uint32_t i = 0U; i < n_pf_match && n_pf_promos < SC_PF_PER_LAYER; ++i) {
                    const sc_pf_exp_t *e = &exps[pf_match_u[i]];
                    bool force_b = eng->pool_b_q3s && (sc_cache_pool_for_layer(cl) == SC_POOL_B);
                    if (P > 16U && e->is_q2k && !force_b) continue;
                    if (e->cnt < 2U && (n_misses + n_pf_match) > 24U) continue;
                    if (!eng->draft_cache_only && (eng->df2_loaded || eng->ds2_loaded) && P <= SC_SPEC_MAX_VERIFY_M &&
                        e->cnt < 2U && (tree ? tree->depths[e->tok_m[0]] : e->tok_m[0]) >= 4U) continue;
                    sc_pending_promo_t *pr = &pf_promos[n_pf_promos];
                    memset(pr, 0, sizeof(*pr));
                    if (sc_cache_insert(eng->cache, cl, e->eid, &pr->plan) == 0) {
                        if (pr->plan.evicted_any) {
                            eng->in_cache[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                            eng->in_cache_q2k[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                            eng->in_cache_soa[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                        }
                        eng->in_cache[cl][e->eid]     = 1U;
                        eng->in_cache_q2k[cl][e->eid] = e->is_q2k ? 1U : 0U;
                        eng->in_cache_soa[cl][e->eid] = 0U;
                        sync_gpu_exp_bda_plan(eng, &pr->plan, cl, e->eid, e->is_q2k);
                        pr->st_slot       = e->pf_st_slot;
                        pr->src_is_padded = true;
                        pr->from_soa      = e->from_soa;
                        pr->cache_layer   = cl;
                        pr->eid           = e->eid;
                        memcpy(pr->loc, e->loc, sizeof(pr->loc));
                        memcpy(pr->data_off, e->data_off, sizeof(pr->data_off));
                        n_pf_promos++;
                    }
                }
                double pf_pt0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
                if (record_promotions_inline(eng, cmd, pf_promos, n_pf_promos, NULL, false)) {
                    pf_gpu_val = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                    comp_tail  = pf_gpu_val;
                }
                if (eng->cfg.enable_profile) {
                    double pms = now_ms(eng) - pf_pt0;
                    eng->prof_promo_ms   += pms;
                    eng->prof_moe_gpu_ms += (now_ms(eng) - pf_g_t0) - pms;
                }
            }
        }

        /* Wave B: Double-Buffered High-QD Sequential Sorted NVMe Misses + Overlapped GPU + Hot Promotion */
        int cur_b = 0;
        while (rc == 0 && bank_ready[cur_b]) {
            int nxt_b = 1 - cur_b;
            if (!bank_ready[nxt_b] && miss_next < n_misses) {
                if (nxt_b == 1 && t2_used_bank1 && t2_last_val != 0ULL) {
                    comp_wait(eng, t2_last_val);
                    t2_last_val = 0ULL;
                    t2_used_bank1 = false;
                }
                PF_SUBMIT_BANK(nxt_b);
            }
            if (rc != 0) break;

            uint32_t cnt = bank_cnt[cur_b];
            double io_t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            while (rc == 0) {
                uint32_t need = 0U;
                for (uint32_t k = 0U; k < cnt; ++k) if (!bank_done[cur_b][k]) need++;
                if (need == 0U) break;
                uint64_t tags[48];
                int32_t  sts[48];
                int got = sc_io_poll_completions_ex(eng->io, tags, sts, 48U, need, INFINITE);
                if (got <= 0) { rc = -13; break; }
                for (int g = 0; g < got; ++g) {
                    if (sts[g] != SC_IO_OK) { rc = -13; break; }
                    bool matched = false;
                    for (int pb = 0; pb < 2 && !matched; ++pb) {
                        for (uint32_t k = 0U; k < bank_cnt[pb]; ++k) {
                            if (bank_tag[pb][k] == tags[g]) { bank_done[pb][k] = true; matched = true; break; }
                        }
                    }
                    if (!matched) {
                        for (uint32_t i = 0U; i < n_pf_match; ++i) {
                            sc_pf_exp_t *e = &exps[pf_match_u[i]];
                            if (!e->pf_done && e->pf_io_tag == tags[g]) { e->pf_done = true; matched = true; break; }
                        }
                    }
                    if (!matched) handle_bg_io_tag(eng, tags[g]);
                }
            }
            if (eng->cfg.enable_profile) eng->prof_moe_io_ms += now_ms(eng) - io_t0;
            if (rc != 0) break;

            /* Wait previous bank's GPU compute/promo (already done during this bank's NVMe read!)
             * so bda_moe_inter and T1B promotions have zero cross-bank overlap. */
            double t_wbw = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            if (pf_gpu_val != 0ULL) {
                comp_wait(eng, pf_gpu_val);
                pf_gpu_val = 0ULL;
            }
            if (bank_gpu_val[nxt_b] != 0ULL) {
                comp_wait(eng, bank_gpu_val[nxt_b]);
                bank_gpu_val[nxt_b] = 0ULL;
            }
            finish_open_promo_gpu(eng);
            if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - t_wbw;

            double g_t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            uint32_t wb_off[2]  = {0}, wb_cnt[2]  = {0};
            uint32_t gwb_off[2] = {0}, gwb_cnt[2] = {0};
            for (int q2p = 0; q2p < (eng->has_hobbit ? 2 : 1); ++q2p) {
                wb_off[q2p]  = desc_used;
                gwb_off[q2p] = gdesc_used;
                for (uint32_t k = 0U; k < cnt; ++k) {
                    if (bank_u[cur_b][k] == UINT32_MAX) continue;
                    const sc_pf_exp_t *e = &exps[bank_u[cur_b][k]];
                    if ((e->is_q2k ? 1 : 0) != q2p) continue;
                    VkDeviceAddress sb = staging_slot_bda(eng, bank_slot[cur_b][k]) + bank_off[cur_b][k];
                    VkDeviceAddress g_b = sb + e->data_off[SC_EXP_GATE];
                    if (exp_class == 0U && !e->is_q2k && e->from_soa) g_b |= 1ULL;
                    build_pf_exp_descs_split(eng, e,
                                             g_b,
                                             sb + e->data_off[SC_EXP_UP],
                                             sb + e->data_off[SC_EXP_DOWN],
                                             descs_base, &desc_used, gdescs_base, &gdesc_used);
                }
                wb_cnt[q2p]  = desc_used  - wb_off[q2p];
                gwb_cnt[q2p] = gdesc_used - gwb_off[q2p];
            }
            bool bank_has_work = (wb_cnt[0] > 0U || gwb_cnt[0] > 0U || wb_cnt[1] > 0U || gwb_cnt[1] > 0U || eng->exl3_m64_cnt > 0U);
            sc_pending_promo_t promos[PF_MAX_PER_BANK];
            uint32_t n_promos = 0U;
            if (bank_has_work) {
                cmd = comp_begin(eng);
                cmd_barrier_host_to_gpu(cmd);
                if (comp_tail != 0ULL) { cmd_barrier_compute_to_all(cmd); comp_tail = 0ULL; }
                dispatch_pf_descs_classes(eng, cmd, exp_class, descs_base, descs_bda0, wb_off, wb_cnt,
                                          gdescs_base, gdescs_bda0, gwb_off, gwb_cnt);

                /* Promote hot missed experts (cnt >= 2 or low-miss layer) inline on this bank's cmd */
                for (uint32_t k = 0U; k < cnt; ++k) {
                    if (bank_u[cur_b][k] == UINT32_MAX) continue;
                    const sc_pf_exp_t *e = &exps[bank_u[cur_b][k]];
                    bool force_b = eng->pool_b_q3s && (sc_cache_pool_for_layer(cl) == SC_POOL_B);
                    if (P > 16U && e->is_q2k && !force_b) continue;
                    if (e->cnt < 2U && n_misses > 24U) continue;
                    if (!eng->draft_cache_only && (eng->df2_loaded || eng->ds2_loaded) && P <= SC_SPEC_MAX_VERIFY_M &&
                        e->cnt < 2U && (tree ? tree->depths[e->tok_m[0]] : e->tok_m[0]) >= 4U) continue;
                    sc_pending_promo_t *pr = &promos[n_promos];
                    memset(pr, 0, sizeof(*pr));
                    if (sc_cache_insert(eng->cache, cl, e->eid, &pr->plan) == 0) {
                        if (pr->plan.evicted_any) {
                            eng->in_cache[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                            eng->in_cache_q2k[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                            eng->in_cache_soa[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                        }
                        eng->in_cache[cl][e->eid]     = 1U;
                        eng->in_cache_q2k[cl][e->eid] = e->is_q2k ? 1U : 0U;
                        eng->in_cache_soa[cl][e->eid] = 0U;
                        sync_gpu_exp_bda_plan(eng, &pr->plan, cl, e->eid, e->is_q2k);
                        pr->st_slot       = bank_slot[cur_b][k];
                        pr->src_is_padded = true;
                        pr->from_soa      = e->from_soa;
                        pr->cache_layer   = cl;
                        pr->eid           = e->eid;
                        memcpy(pr->loc, e->loc, sizeof(pr->loc));
                        for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) pr->data_off[p] = bank_off[cur_b][k] + e->data_off[p];
                        n_promos++;
                    }
                }
                double pt0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
                if (record_promotions_inline(eng, cmd, promos, n_promos, NULL, false)) {
                    bank_gpu_val[cur_b] = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                } else {
                    bank_gpu_val[cur_b] = 0ULL;
                }
                if (eng->cfg.enable_profile) {
                    double pms = now_ms(eng) - pt0;
                    eng->prof_promo_ms   += pms;
                    eng->prof_moe_gpu_ms += (now_ms(eng) - g_t0) - pms;
                }
            }
            bank_ready[cur_b] = false;
            bank_cnt[cur_b]   = 0U;
            cur_b = nxt_b;
        }
#undef PF_SUBMIT_BANK

        double t_wbend = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        if (pf_gpu_val != 0ULL) comp_wait(eng, pf_gpu_val);
        for (int b = 0; b < 2; ++b) {
            if (bank_gpu_val[b] != 0ULL) comp_wait(eng, bank_gpu_val[b]);
        }
        if (t2_last_val != 0ULL) comp_wait(eng, t2_last_val);
        if (wave_a_val != 0ULL)  comp_wait(eng, wave_a_val);
        for (uint32_t i = 0U; i < n_hit_gpu; ++i) {
            sc_cache_unpin(eng->cache, cl, exps[hit_gpu_u[i]].eid);
        }
        finish_open_promo_gpu(eng);
        if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - t_wbend;
        double t_ppw = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        promo_pool_wait_all(&eng->promo_pool);
        if (eng->cfg.enable_profile) eng->prof_pf_sync_ms += now_ms(eng) - t_ppw;
        if (rc != 0) break;

        /* Reclaim any unmatched layer-il prefetch slots before issuing il+1 prefetches */
        if (eng->pf_count > 0U) {
            markov_drain_layer(eng, il, false);
        }
        if (use_la_m8) {
            if (use_q4la_m8) {
                q4la_select_and_submit_prefetches(eng, il, P, eng->rb_q4la_logits, 0U, NULL, true);
            } else {
                uint32_t pf_ids[SC_SPEC_MAX_VERIFY_M][16];
                float    pf_w[SC_SPEC_MAX_VERIFY_M][16];
                const uint32_t la_base = SC_SPEC_MAX_VERIFY_M * 16U;
                for (uint32_t m = 0U; m < P; ++m) {
                    for (uint32_t k = 0U; k < top_k; ++k) {
                        pf_ids[m][k] = eng->rb_router_ids[la_base + m * top_k + k];
                        pf_w[m][k]   = eng->rb_router_w[la_base + m * top_k + k];
                    }
                }
                submit_pf_la_m8(eng, il, P, top_k, pf_ids, pf_w);
            }
        }

        /* ---- Canonical Rank-Order Reduction (mode 3) + HC FFN Post-Combine chained into L+1 Phase A! ---- */
        double t_red_rec = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        cmd = comp_begin(eng);
        if (eng->has_writer_overlay && il < eng->n_trunk) {
            if (cur_slot > 0U) cmd_writer_overlay(eng, cmd, eng->bda_pf_moe_exp, cur_slot);
            if (L->ffn_gate_shexp.bda != 0ULL) cmd_writer_overlay(eng, cmd, eng->bda_pf_shexp, P);
            sc_vk_cmd_barrier_compute(cmd);
        }
        pc_moe_reduce_t pmr = {
            .exp_bda    = eng->bda_pf_moe_exp,
            .shexp_bda  = (L->ffn_gate_shexp.bda != 0ULL) ? eng->bda_pf_shexp : 0ULL,
            .map_bda    = eng->bar_pf_ctrl_bda,
            .res_hc_bda = eng->bda_pf_res_hc,
            .inj_bda    = eng->bda_pf_inject,
            .D = D, .hc = hc, .M = P, .top_k = top_k, .mode = 3U
        };
        sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pmr, (D + 127U) / 128U, P, 1U);
        if (eng->reap && il < eng->n_trunk) {
            pc_moe_reduce_t pm_reap = {
                .exp_bda   = eng->bda_pf_moe_exp,
                .shexp_bda = eng->rb_reap_norms_bda,
                .map_bda   = eng->bar_pf_ctrl_bda,
                .D = D, .hc = hc, .M = P, .top_k = top_k, .mode = 5U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm_reap, top_k, P, 1U);
            reap_stage_pending(eng, il, save_ckpts ? 1U : P, top_k,
                               eng->rb_router_ids, eng->rb_router_w, top_k);
            cmd_barrier_compute_to_all(cmd);
        } else {
            sc_vk_cmd_barrier_compute(cmd);
        }
        chained_cmd = cmd;
        if (eng->cfg.enable_profile) eng->prof_pf_reduce_ms += now_ms(eng) - t_red_rec;
    }

    if (eng->ple_inflight) {
        while (!eng->ple_completed) {
            uint64_t ptags[48];
            int32_t  psts[48];
            int got = sc_io_poll_completions_ex(eng->io, ptags, psts, 48U, 1U, INFINITE);
            if (got <= 0) break;
            for (int g = 0; g < got; ++g) handle_bg_io_tag(eng, ptags[g]);
        }
        eng->ple_inflight = false;
    }
    markov_drain_unused(eng);
    free(exps);
    free(ple_rows);
    if (rc != 0) {
        if (chained_cmd != VK_NULL_HANDLE) {
            uint64_t v_ch = comp_submit(eng, chained_cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, v_ch);
        }
        if (eng->reap) eng->reap->pend_valid = false;
        return rc;
    }

    /* DF-4 Mod #1 fallback (M=5..8): if L36-39 had zero NVMe misses, record context prep before LM head */
    if (eng->df2_loaded && eng->df2_taps_ready && !eng->df2_pf_active && !eng->draft_cache_only &&
        P <= SC_SPEC_MAX_VERIFY_M && eng->df2.kv_pos == eng->df2_prep_pos) {
        VkCommandBuffer pcmd = (chained_cmd != VK_NULL_HANDLE) ? chained_cmd : comp_begin(eng);
        cmd_barrier_compute_to_all(pcmd);
        if (sc_df2_vk_cmd_prepare_context_planar(&eng->df2, pcmd, eng->bda_df2_taps,
                                                 SC_SPEC_MAX_VERIFY_M, eng->df2_prep_m,
                                                 eng->df2_prep_pos) == 0) {
            cmd_barrier_compute_to_all(pcmd);
            chained_cmd         = pcmd;
            eng->df2_taps_ready = false;
            eng->df2_prep_valid = true;
        } else if (pcmd != chained_cmd) {
            sc_vk_cmd_free_one(&eng->vk, false, pcmd);
        }
    }

    eng->pos += P;

    /* 3. Optional h_nextn readback / GPU-save + LM Head + GPU argmax */
    double t_tail = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
    const bool cb_logits = (eng->eval_logits_cb != NULL) && compute_all_logits &&
                           (out_logits == NULL) && (out_argmax_ids == NULL) && (topk == NULL);
    const bool need_logits = (cb_logits || out_logits != NULL || out_argmax_ids != NULL || topk != NULL) && (compute_all_logits || compute_last_logits_only);
    const bool need_h      = (out_h_nextn != NULL);
    const bool save_gpu_h  = eng->has_mtp && (gpu_h_slot_base != UINT32_MAX);
    const uint32_t lm_M    = (compute_last_logits_only && P > 1U) ? 1U : P;
    const bool lm_via_pf_buf = (out_logits != NULL || out_argmax_ids != NULL || topk != NULL) && need_logits && (lm_M > SC_MAX_BATCH_GPU);
    if (cb_logits) {
        if (chained_cmd != VK_NULL_HANDLE) {
            uint64_t v_ch = comp_submit(eng, chained_cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, v_ch);
            chained_cmd = VK_NULL_HANDLE;
            reap_flush_pending(eng);
        }
        const uint32_t pf_pos0 = eng->pos - P;
        const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);
        const uint32_t pf_topk = (hp->n_experts_used > 0U && hp->n_experts_used <= 16U) ? hp->n_experts_used : 8U;
        const uint64_t pf_moe_bytes = (uint64_t)SC_PREFILL_MAX_P * pf_topk * (uint64_t)D * 4ULL;
        uint32_t lm_step = (uint32_t)(pf_moe_bytes / ((uint64_t)hp->vocab_size * 4ULL));
        if (lm_step > 64U) lm_step = 64U;
        if (lm_step < 1U)  lm_step = 1U;
        for (uint32_t m0 = 0U; m0 < lm_M; m0 += lm_step) {
            uint32_t sm = lm_M - m0;
            if (sm > lm_step) sm = lm_step;
            const VkDeviceAddress h_src = eng->bda_pf_res_hc + (uint64_t)m0 * hc_dim * 4ULL;
            const VkDeviceAddress dst_b = (sm <= SC_MAX_BATCH_GPU) ? eng->rb_logits_bda : eng->bda_pf_moe_exp;
            cmd = comp_begin(eng);
            cmd_hc_mix(eng, cmd, h_src, eng->output_hc_norm, NULL,
                       &eng->output_hc_down, &eng->output_hc_up, eng->bda_cur,
                       lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, sm);
            sc_vk_cmd_barrier_compute(cmd);
            if (eng->lm_lora_loaded) cmd_lm_lora_compute_z(eng, cmd, eng->bda_cur, sm);
            cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur,
                       lm_q8 ? eng->bda_cur_q8 : 0ULL, dst_b, sm, 0U, 1.0f);
            if (eng->lm_lora_loaded) {
                sc_vk_cmd_barrier_compute(cmd);
                cmd_lm_lora_add_y(eng, cmd, dst_b, sm);
            }
            uint64_t vlm = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vlm);
            reap_flush_pending(eng);
            if (sm <= SC_MAX_BATCH_GPU) {
                eng->eval_logits_cb(pf_pos0 + m0, sm, eng->rb_logits, eng->eval_logits_user);
            } else {
                for (uint32_t r0 = 0U; r0 < sm; r0 += SC_MAX_BATCH_GPU) {
                    uint32_t cm = sm - r0;
                    if (cm > SC_MAX_BATCH_GPU) cm = SC_MAX_BATCH_GPU;
                    uint64_t cbytes = (uint64_t)cm * hp->vocab_size * 4ULL;
                    if (!copy_buf_on_compute(eng, eng->scratch_slab.buffer,
                                             eng->off_pf_moe_exp + (uint64_t)r0 * hp->vocab_size * 4ULL,
                                             eng->rb_slab.buffer, eng->rb_logits_off, cbytes)) {
                        return -19;
                    }
                    eng->eval_logits_cb(pf_pos0 + m0 + r0, cm, eng->rb_logits, eng->eval_logits_user);
                }
            }
        }
    } else if (need_h || save_gpu_h || need_logits) {
        const uint64_t last_off = (uint64_t)(P - 1U) * hc_dim * 4ULL;
        if (chained_cmd != VK_NULL_HANDLE) {
            cmd = chained_cmd;
            chained_cmd = VK_NULL_HANDLE;
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
        } else {
            cmd = comp_begin(eng);
        }
        if (need_h) {
            uint64_t h_src_off = last_h_only ? (eng->off_pf_res_hc + last_off) : eng->off_pf_res_hc;
            uint64_t h_csz     = (uint64_t)(last_h_only ? 1U : P) * hc_dim * 4ULL;
            VkBufferCopy ch = { h_src_off, eng->rb_h_nextn_off, h_csz };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->rb_slab.buffer, 1U, &ch);
        }
        if (save_gpu_h) {
            uint64_t h_src_off = last_h_only ? (eng->off_pf_res_hc + last_off) : eng->off_pf_res_hc;
            uint64_t h_csz     = (uint64_t)(last_h_only ? 1U : P) * hc_dim * 4ULL;
            VkBufferCopy cg = { h_src_off, eng->off_mtp_h_trunk + (uint64_t)gpu_h_slot_base * hc_dim * 4ULL, h_csz };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &cg);
        }
        if (need_logits) {
            const VkDeviceAddress h_src = (compute_last_logits_only && P > 1U)
                                      ? (eng->bda_pf_res_hc + last_off) : eng->bda_pf_res_hc;
            const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);
            cmd_hc_mix(eng, cmd, h_src, eng->output_hc_norm, NULL,
                       &eng->output_hc_down, &eng->output_hc_up, eng->bda_cur,
                       lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, lm_M);
            sc_vk_cmd_barrier_compute(cmd);
            if (eng->ds2_loaded && lm_M >= 1U) {
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                if (!eng->ds2_pf_active && lm_M <= SC_SPEC_MAX_VERIFY_M) {
                    VkBufferCopy c_hp = { eng->off_cur, eng->off_ds2_h_prev, (uint64_t)lm_M * D * 4ULL };
                    vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_hp);
                    eng->ds2_last_h_m = lm_M;
                } else {
                    VkBufferCopy c_hp = {
                        eng->off_cur + (uint64_t)(lm_M - 1U) * D * 4ULL,
                        eng->off_ds2_h_prev,
                        (uint64_t)D * 4ULL
                    };
                    vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &c_hp);
                    eng->ds2_last_h_m = 1U;
                }
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
            }
            if (eng->lm_lora_loaded) {
                cmd_lm_lora_compute_z(eng, cmd, eng->bda_cur, lm_M);
                sc_vk_cmd_barrier_compute(cmd);
            }
            if (topk != NULL && out_logits == NULL && out_argmax_ids == NULL) {
                int32_t pe[3], d_ids[4];
                bool has_pen = false, has_draft = false;
                uint64_t pen_bda = prep_topk_inputs(eng, tokens, lm_M, topk, 0U, pe, d_ids, &has_pen, &has_draft);
                if (pen_bda != 0ULL || has_draft) cmd_barrier_host_to_gpu(cmd);
                if (lm_M <= SC_MAX_BATCH_GPU && lm_head_supports_fused_argmax(eng->output_weight.type)) {
                    cmd_lm_head_topk_q4k(eng, cmd, &eng->output_weight, eng->bda_cur_q8,
                                         lm_M, hp->vocab_size, 0U, 0U,
                                         topk->sp, pen_bda, pe, d_ids, has_draft, eng->lm_lora_loaded);
                } else {
                    cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur,
                               lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->bda_pf_moe_exp, lm_M, 0U, 1.0f);
                    if (eng->lm_lora_loaded) {
                        sc_vk_cmd_barrier_compute(cmd);
                        cmd_lm_lora_add_y(eng, cmd, eng->bda_pf_moe_exp, lm_M);
                        sc_vk_cmd_barrier_compute(cmd);
                    }
                    cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, lm_M, hp->vocab_size,
                                        hp->vocab_size, 0U, 0U,
                                        topk->sp, pen_bda, has_pen && lm_M > 1U, has_draft);
                }
            } else {
                int32_t d_ids[4] = { -1, -1, -1, -1 };
                const bool want_reg = (out_regrets != NULL) && (out_argmax_ids != NULL) &&
                                      prep_asd_regret_inputs(eng, tokens, lm_M, d_ids);
                if (lm_M <= SC_MAX_BATCH_GPU) {
                    if (out_argmax_ids != NULL && out_logits == NULL &&
                        lm_head_supports_fused_argmax(eng->output_weight.type)) {
                        cmd_lm_head_argmax_q4k_ex(eng, cmd, &eng->output_weight, eng->bda_cur_q8,
                                                  lm_M, hp->vocab_size, 0U, 0U, d_ids, want_reg, eng->lm_lora_loaded);
                    } else {
                        cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur,
                                   lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->rb_logits_bda, lm_M, 0U, 1.0f);
                        if (eng->lm_lora_loaded) {
                            sc_vk_cmd_barrier_compute(cmd);
                            cmd_lm_lora_add_y(eng, cmd, eng->rb_logits_bda, lm_M);
                        }
                        if (out_argmax_ids != NULL) {
                            if (eng->lm_lora_loaded) sc_vk_cmd_barrier_compute(cmd);
                            cmd_argmax_logits_bda_ex(eng, cmd, eng->rb_logits_bda, lm_M, hp->vocab_size,
                                                     hp->vocab_size, 0U, 0U, want_reg);
                        }
                    }
                } else {
                    /* Reuse dead 32 MiB bda_pf_moe_exp buffer on heap[0] for single-pass M=5..12 logits + GPU argmax */
                    cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur,
                               lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->bda_pf_moe_exp, lm_M, 0U, 1.0f);
                    if (eng->lm_lora_loaded) {
                        sc_vk_cmd_barrier_compute(cmd);
                        cmd_lm_lora_add_y(eng, cmd, eng->bda_pf_moe_exp, lm_M);
                    }
                    if (out_argmax_ids != NULL) {
                        if (eng->lm_lora_loaded) sc_vk_cmd_barrier_compute(cmd);
                        cmd_argmax_logits_bda_ex(eng, cmd, eng->bda_pf_moe_exp, lm_M, hp->vocab_size,
                                                 hp->vocab_size, 0U, 0U, want_reg);
                    }
                }
            }
        }
        uint64_t vlm = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, vlm);
        reap_flush_pending(eng);
        if (need_h) {
            size_t h_cnt = (size_t)(last_h_only ? 1U : P) * hc_dim;
            memcpy(out_h_nextn, eng->rb_h_nextn, h_cnt * sizeof(float));
        }
        if (need_logits) {
            if (topk != NULL && out_logits == NULL && out_argmax_ids == NULL) {
                memcpy(topk->out_rows, eng->rb_topk, (size_t)lm_M * sizeof(sc_gpu_topk_row_t));
            }
            if (out_argmax_ids != NULL) {
                readback_argmax_results(eng, lm_M, argmax_top3, out_argmax_ids, out_regrets);
            }
            if (out_logits != NULL) {
                if (!lm_via_pf_buf) {
                    memcpy(out_logits, eng->rb_logits, (size_t)lm_M * hp->vocab_size * sizeof(float));
                } else {
                    for (uint32_t m0 = 0U; m0 < lm_M; m0 += SC_MAX_BATCH_GPU) {
                        uint32_t sm = lm_M - m0;
                        if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
                        uint64_t cbytes = (uint64_t)sm * hp->vocab_size * 4ULL;
                        if (!copy_buf_on_compute(eng, eng->scratch_slab.buffer,
                                                 eng->off_pf_moe_exp + (uint64_t)m0 * hp->vocab_size * 4ULL,
                                                 eng->rb_slab.buffer, eng->rb_logits_off, cbytes)) {
                            return -19;
                        }
                        memcpy(out_logits + (size_t)m0 * hp->vocab_size, eng->rb_logits, (size_t)cbytes);
                    }
                }
            }
        }
        if (eng->cfg.enable_profile) {
            double tail_ms = now_ms(eng) - t_tail;
            if (need_logits) eng->prof_lm_head_ms   += tail_ms;
            else             eng->prof_pf_reduce_ms += tail_ms;
        }
    } else if (chained_cmd != VK_NULL_HANDLE) {
        uint64_t v_ch = comp_submit(eng, chained_cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, v_ch);
        chained_cmd = VK_NULL_HANDLE;
        reap_flush_pending(eng);
        if (eng->cfg.enable_profile) eng->prof_pf_reduce_ms += now_ms(eng) - t_tail;
    }

    if (!eng->draft_cache_only && P <= SC_SPEC_MAX_VERIFY_M && eng->step_act_exps > 0U) {
        float sr = (float)eng->step_miss_exps / (float)eng->step_act_exps;
        eng->step_miss_rate_ema = (eng->step_miss_rate_ema <= 0.0f) ? sr : (0.7f * eng->step_miss_rate_ema + 0.3f * sr);
        if (df2_pf_t0 > 0.0 && P >= 2U && P <= 8U) {
            double v_ms = now_ms(eng) - df2_pf_t0;
            if (v_ms > 5.0 && v_ms < 2000.0) {
                eng->df2_m_verify_ms_ema[P] = 0.85f * eng->df2_m_verify_ms_ema[P] + 0.15f * (float)v_ms;
            }
        }
    }
    if (eng->kv_tokens && pos0 + P <= eng->max_ctx) {
        memcpy(eng->kv_tokens + pos0, tokens, (size_t)P * sizeof(int32_t));
        eng->kv_len = pos0 + P;
    }
    record_mem_peaks(eng);
    return eng->vk_fatal ? -20 : 0;
}

static int df2_ingest_planar(sc_engine_t *eng, const float *planar,
                             uint32_t stride_toks, uint32_t n_toks, uint32_t pos0) {
    if (!eng->df2_loaded || !planar || n_toks == 0U) return 0;
    const uint32_t D      = eng->hp.hidden_size;
    const uint32_t n_taps = eng->df2_n_taps;
    const uint32_t tap_d  = n_taps * D;
    uint32_t done = 0U;
    char err[192] = {0};
    while (done < n_toks) {
        uint32_t m = n_toks - done;
        if (m > SC_SPEC_MAX_VERIFY_M) m = SC_SPEC_MAX_VERIFY_M;
        for (uint32_t i = 0U; i < m; ++i) {
            float *dst = eng->df2_taps_host + (size_t)i * tap_d;
            for (uint32_t ti = 0U; ti < n_taps; ++ti) {
                memcpy(dst + (size_t)ti * D,
                       planar + ((size_t)ti * stride_toks + done + i) * D,
                       (size_t)D * sizeof(float));
            }
        }
        int rc = sc_df2_vk_ingest_context(&eng->df2, eng->df2_taps_host, m, pos0 + done, NULL, err, sizeof(err));
        if (rc != 0) {
            fprintf(stderr, "[scoria] dflash2 ingest failed: %s\n", err);
            return rc;
        }
        done += m;
    }
    eng->df2_synced_pos = eng->df2.kv_pos;
    return 0;
}

/* Layer-Major EXL3 Prefill: runs all P_major tokens through one layer at a time so every
 * uncached expert is read from Dual-NVMe ONCE per P_major chunk (and hits high M in TM_CFG=64!). */
typedef struct {
    uint32_t        eid;
    uint32_t        cnt;
    uint16_t       *tok_m;
    float          *tok_w;
    sc_cache_slot_t cslot;
    sc_slice_loc_t  loc[SC_EXP_N_PROJS];
    uint32_t        data_off[SC_EXP_N_PROJS];
    bool            is_hit_gpu;
    bool            is_hit_t2;
    bool            is_miss;
    bool            from_soa;
} sc_lm_exp_t;

typedef struct {
    uint32_t       *csr_toks[2];
    uint32_t       *csr_off[2];
    uint32_t       *csr_slots[2];
    VkDeviceAddress csr_toks_bda[2];
    VkDeviceAddress csr_off_bda[2];
    VkDeviceAddress csr_slots_bda[2];
    int32_t        *tok_head;
    uint32_t       *tok_gen;
    uint32_t       *slot_next;
    uint16_t       *pend_tok;
    uint32_t        gen;
    uint32_t        P;
    uint32_t        max_slots;
    VkDeviceAddress lm_moe_acc_bda;
} sc_lm_csr_ctx_t;

static void lm_record_csr_reduce(
    sc_engine_t     *eng,
    VkCommandBuffer  cmd,
    sc_lm_csr_ctx_t *ctx,
    uint32_t         bank,
    uint32_t         slot_cur
) {
    if (slot_cur == 0U) return;
    uint32_t g = ++ctx->gen;
    if (g == 0U) {
        memset(ctx->tok_gen, 0, (size_t)ctx->P * sizeof(uint32_t));
        g = ++ctx->gen;
    }
    uint32_t *ctoks  = ctx->csr_toks[bank];
    uint32_t *coff   = ctx->csr_off[bank];
    uint32_t *cslots = ctx->csr_slots[bank];
    uint32_t n_touch = 0U;
    uint32_t min_tid = ctx->P, max_tid = 0U;
    for (uint32_t s = 0U; s < slot_cur; ++s) {
        uint32_t tid = (uint32_t)ctx->pend_tok[s];
        if (ctx->tok_gen[tid] != g) {
            ctx->tok_gen[tid]  = g;
            ctx->tok_head[tid] = -1;
            if (tid < min_tid) min_tid = tid;
            if (tid > max_tid) max_tid = tid;
        }
        ctx->slot_next[s]  = (uint32_t)ctx->tok_head[tid];
        ctx->tok_head[tid] = (int32_t)s;
    }
    uint32_t w = 0U;
    for (uint32_t tid = min_tid; tid <= max_tid; ++tid) {
        if (ctx->tok_gen[tid] != g) continue;
        ctoks[n_touch] = tid;
        coff[n_touch]  = w;
        int32_t cur = ctx->tok_head[tid];
        while (cur >= 0) {
            cslots[w++] = (uint32_t)cur;
            cur = (int32_t)ctx->slot_next[(uint32_t)cur];
        }
        n_touch++;
    }
    coff[n_touch] = w;
    sc_vk_cmd_barrier_compute(cmd);
    cmd_barrier_host_to_gpu(cmd);
    pc_moe_reduce_t pm7 = {
        .exp_bda    = eng->bda_pf_moe_exp,
        .shexp_bda  = ctx->lm_moe_acc_bda,
        .map_bda    = ctx->csr_toks_bda[bank],
        .res_hc_bda = ctx->csr_off_bda[bank],
        .inj_bda    = ctx->csr_slots_bda[bank],
        .D = eng->hp.hidden_size, .hc = eng->hp.hc_count, .M = n_touch, .top_k = 0U, .mode = 7U
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm7, (eng->hp.hidden_size + 127U) / 128U, n_touch, 1U);
}

static uint64_t lm_exec_experts_batched(
    sc_engine_t        *eng,
    sc_lm_csr_ctx_t    *ctx,
    uint32_t            csr_bank,
    const sc_lm_exp_t  *exps,
    const uint32_t     *exp_idx,
    const VkDeviceAddress *g_b_arr,
    uint32_t            n_items,
    sc_moe_desc_t      *descs_base,
    VkDeviceAddress     descs_bda0,
    sc_pf_gemm_desc_t  *gdescs_base,
    VkDeviceAddress     gdescs_bda0,
    uint64_t            wait_before_first,
    sc_pending_promo_t *promos,
    uint32_t            n_promos,
    bool               *out_did_work
) {
    uint64_t tail_val = wait_before_first;
    uint32_t slot_cur = 0U, desc_used = 0U, gdesc_used = 0U;
    eng->exl3_m64_cnt = 0U;
    *out_did_work = false;
    bool promo_done = (n_promos == 0U);
    uint32_t ei = 0U, e_off = 0U;
    while (ei < n_items) {
        while (ei < n_items) {
            const sc_lm_exp_t *e = &exps[exp_idx[ei]];
            uint32_t rem = e->cnt - e_off;
            uint32_t avail = ctx->max_slots - slot_cur;
            if (avail == 0U || desc_used >= 3000U || gdesc_used >= 1500U || eng->exl3_m64_cnt >= 1800U) break;
            uint32_t take = (rem < avail) ? rem : avail;
            if (take > 16U) {
                if (take > 64U) take = 64U;
                sc_exl3_m64_job_t *jb = &eng->exl3_m64_jobs[eng->exl3_m64_cnt++];
                jb->exp_bda       = g_b_arr[ei];
                jb->eid           = e->eid;
                jb->off           = 0U;
                jb->cnt           = take;
                jb->out_slot_base = slot_cur;
                jb->tok_m         = e->tok_m + e_off;
                jb->tok_w         = e->tok_w + e_off;
            } else {
                sc_pf_exp_t tmp;
                memset(&tmp, 0, sizeof(tmp));
                tmp.eid           = e->eid;
                tmp.cnt           = take;
                tmp.out_slot_base = slot_cur;
                memcpy(tmp.tok_m, e->tok_m + e_off, (size_t)take * sizeof(uint16_t));
                memcpy(tmp.tok_w, e->tok_w + e_off, (size_t)take * sizeof(float));
                build_pf_exp_descs_split(eng, &tmp, g_b_arr[ei], 0ULL, 0ULL,
                                         descs_base, &desc_used, gdescs_base, &gdesc_used);
            }
            for (uint32_t c = 0U; c < take; ++c) ctx->pend_tok[slot_cur + c] = e->tok_m[e_off + c];
            slot_cur += take;
            e_off += take;
            if (e_off >= e->cnt) { ei++; e_off = 0U; }
        }
        if (slot_cur == 0U) break;
        bool is_last = (ei >= n_items);
        if (*out_did_work && tail_val != 0ULL) {
            double tw = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            comp_wait(eng, tail_val);
            tail_val = 0ULL;
            if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - tw;
        }
        VkCommandBuffer cmd = comp_begin(eng);
        cmd_barrier_host_to_gpu(cmd);
        if (tail_val != 0ULL) { cmd_barrier_compute_to_all(cmd); tail_val = 0ULL; }
        uint32_t m4_off[2]  = { 0U, 0U }, m4_cnt[2]  = { desc_used, 0U };
        uint32_t m16_off[2] = { 0U, 0U }, m16_cnt[2] = { gdesc_used, 0U };
        dispatch_pf_descs_classes(eng, cmd, 0U, descs_base, descs_bda0, m4_off, m4_cnt,
                                  gdescs_base, gdescs_bda0, m16_off, m16_cnt);
        lm_record_csr_reduce(eng, cmd, ctx, csr_bank, slot_cur);
        if (is_last && !promo_done) {
            double pt0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            if (record_promotions_inline(eng, cmd, promos, n_promos, NULL, false)) {
                tail_val = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            } else {
                tail_val = 0ULL;
            }
            if (eng->cfg.enable_profile) eng->prof_promo_ms += now_ms(eng) - pt0;
            promo_done = true;
        } else {
            tail_val = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        }
        *out_did_work = true;
        slot_cur = 0U; desc_used = 0U; gdesc_used = 0U; eng->exl3_m64_cnt = 0U;
        if (!is_last) {
            double tw = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            comp_wait(eng, tail_val);
            tail_val = 0ULL;
            if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - tw;
        }
    }
    return tail_val;
}

static int prefill_layer_major_exl3(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       P,
    float         *out_last_logits,
    float         *out_last_h_nextn
) {
    if (!eng || !tokens || P == 0U || P > 65535U || !eng->has_exl3) return -1;
    if (!ensure_kv_capacity(eng, eng->pos + P)) return -2;
    if (!ensure_live_in_state_slab(eng)) return -2;

    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D       = hp->hidden_size;
    const uint32_t hc      = hp->hc_count;
    const uint32_t hc_dim  = hc * D;
    const uint32_t top_k   = hp->n_experts_used;
    const uint32_t Fsh     = hp->shared_ff_dim;
    const uint32_t pos0    = eng->pos;
    const uint32_t pf_topk = (top_k > 0U && top_k <= 16U) ? top_k : 8U;
    const uint32_t max_slots = SC_PREFILL_MAX_P * pf_topk;

    const uint64_t sz_res  = ((uint64_t)P * hc_dim * 4ULL + 63ULL) & ~63ULL;
    const uint64_t sz_cur  = ((uint64_t)P * D * 4ULL + 63ULL) & ~63ULL;
    const uint64_t sz_acc  = ((uint64_t)P * D * 4ULL + 63ULL) & ~63ULL;
    const uint64_t sz_inj  = ((uint64_t)P * hc * 4ULL + 63ULL) & ~63ULL;
    sc_vk_slab_t lm_slab = { 0 }, lm_csr_slab = { 0 };
    if (!sc_vk_slab_alloc(&eng->vk, sz_res + sz_cur + sz_acc + sz_inj, SC_VK_MEM_DEVICE_LOCAL, 0, &lm_slab)) {
        return -3;
    }
    if (!sc_vk_slab_alloc(&eng->vk, 2ULL * 131072ULL, SC_VK_MEM_HOST_CACHED, 0, &lm_csr_slab)) {
        sc_vk_slab_free(&eng->vk, &lm_slab);
        return -3;
    }
    uint64_t off_lm_res = 0ULL, off_lm_cur = 0ULL, off_lm_acc = 0ULL, off_lm_inj = 0ULL;
    VkDeviceAddress bda_lm_res = 0ULL, bda_lm_cur = 0ULL, bda_lm_acc = 0ULL, bda_lm_inj = 0ULL;
    sc_vk_slab_suballoc(&lm_slab, sz_res, 64, &off_lm_res, &bda_lm_res, NULL);
    sc_vk_slab_suballoc(&lm_slab, sz_cur, 64, &off_lm_cur, &bda_lm_cur, NULL);
    sc_vk_slab_suballoc(&lm_slab, sz_acc, 64, &off_lm_acc, &bda_lm_acc, NULL);
    sc_vk_slab_suballoc(&lm_slab, sz_inj, 64, &off_lm_inj, &bda_lm_inj, NULL);

    uint32_t *lm_rids    = (uint32_t *)malloc((size_t)P * top_k * sizeof(uint32_t));
    float    *lm_rw      = (float *)malloc((size_t)P * top_k * sizeof(float));
    float    *lm_sg      = (float *)malloc((size_t)P * sizeof(float));
    uint16_t *all_tok_m  = (uint16_t *)malloc((size_t)P * top_k * sizeof(uint16_t));
    float    *all_tok_w  = (float *)malloc((size_t)P * top_k * sizeof(float));
    sc_lm_exp_t *exps    = (sc_lm_exp_t *)calloc(SC_N_EXPERTS, sizeof(sc_lm_exp_t));
    uint32_t *ple_rows   = NULL;
    uint32_t  ple_nh     = 0U;
    sc_lm_csr_ctx_t csr;
    memset(&csr, 0, sizeof(csr));
    csr.P              = P;
    csr.max_slots      = max_slots;
    csr.lm_moe_acc_bda = bda_lm_acc;
    csr.tok_head       = (int32_t *)malloc((size_t)P * sizeof(int32_t));
    csr.tok_gen        = (uint32_t *)calloc((size_t)P, sizeof(uint32_t));
    csr.slot_next      = (uint32_t *)malloc((size_t)max_slots * sizeof(uint32_t));
    csr.pend_tok       = (uint16_t *)malloc((size_t)max_slots * sizeof(uint16_t));
    for (int b = 0; b < 2; ++b) {
        uint8_t *bp = (uint8_t *)lm_csr_slab.mapped + (size_t)b * 131072U;
        uint64_t bb = lm_csr_slab.bda + (uint64_t)b * 131072ULL;
        csr.csr_toks[b]      = (uint32_t *)(bp + 0U);
        csr.csr_off[b]       = (uint32_t *)(bp + 36864U);
        csr.csr_slots[b]     = (uint32_t *)(bp + 73728U);
        csr.csr_toks_bda[b]  = bb + 0ULL;
        csr.csr_off_bda[b]   = bb + 36864ULL;
        csr.csr_slots_bda[b] = bb + 73728ULL;
    }
    int rc = 0;
    if (!lm_rids || !lm_rw || !lm_sg || !all_tok_m || !all_tok_w || !exps ||
        !csr.tok_head || !csr.tok_gen || !csr.slot_next || !csr.pend_tok) {
        rc = -5; goto cleanup;
    }

    eng->exp_freq_tokens += P;
    double t_embd = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
    if (hp->n_ple_layers > 0U && eng->gguf->ple_table.present) {
        ple_nh   = (hp->ple_ngram_size - 1U) * hp->ple_heads_per_ngram;
        ple_rows = (uint32_t *)malloc((size_t)P * ple_nh * sizeof(uint32_t));
        if (!ple_rows) { rc = -5; goto cleanup; }
        for (uint32_t m = 0U; m < P; ++m) {
            sc_ple_compute_rows(hp, tokens[m], eng->ple_prev_tok[0], eng->ple_prev_tok[1], &ple_rows[m * ple_nh]);
            eng->ple_prev_tok[1] = eng->ple_prev_tok[0];
            eng->ple_prev_tok[0] = tokens[m];
        }
    }
    flush_conv_alt_to_state(eng);
    float *bar_hc = (float *)eng->bar_pf_res_ptr;
    for (uint32_t c0 = 0U; c0 < P; c0 += SC_PF_BAR_RES_CHUNK) {
        uint32_t cn = P - c0;
        if (cn > SC_PF_BAR_RES_CHUNK) cn = SC_PF_BAR_RES_CHUNK;
        for (uint32_t sub = 0U; sub < cn; sub += SC_MAX_BATCH_GPU) {
            uint32_t sm = cn - sub;
            if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
            float emb_tmp[SC_MAX_BATCH_GPU * SC_HIDDEN_SIZE];
            if (!fetch_token_embeddings(eng, tokens + c0 + sub, sm, emb_tmp)) { rc = -4; goto cleanup; }
            for (uint32_t m = 0U; m < sm; ++m) {
                for (uint32_t s = 0U; s < hc; ++s) {
                    memcpy(bar_hc + ((size_t)(sub + m) * hc + s) * D,
                           emb_tmp + (size_t)m * D, (size_t)D * sizeof(float));
                }
            }
        }
        VkCommandBuffer cmd = comp_begin(eng);
        VkBufferCopy c_in = {
            eng->bar_pf_res_off,
            off_lm_res + (uint64_t)c0 * hc_dim * 4ULL,
            (uint64_t)cn * hc_dim * 4ULL
        };
        vkCmdCopyBuffer(cmd, eng->bar_slab.buffer, lm_slab.buffer, 1U, &c_in);
        if (c0 + cn >= P) sc_vk_cmd_barrier_transfer_to_compute(cmd);
        uint64_t v_init = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, v_init);
    }
    if (eng->cfg.enable_profile) eng->prof_embd_ms += now_ms(eng) - t_embd;

    VkDeviceAddress saved_exl3_pf_cur = eng->bda_exl3_pf_cur;
    sc_moe_desc_t     *descs_base  = (sc_moe_desc_t *)(eng->bar_pf_ctrl_ptr + eng->pf_descs_off);
    VkDeviceAddress    descs_bda0  = eng->bar_pf_ctrl_bda + eng->pf_descs_off;
    sc_pf_gemm_desc_t *gdescs_base = (sc_pf_gemm_desc_t *)(eng->bar_pf_ctrl_ptr + eng->pf_gdescs_off);
    VkDeviceAddress    gdescs_bda0 = eng->bar_pf_ctrl_bda + eng->pf_gdescs_off;

    for (uint32_t il = 0U; il < eng->n_trunk && rc == 0; ++il) {
        const sc_gpu_layer_t *L = &eng->layers[il];
        const uint32_t cl       = cache_layer_id(eng, il);
        const bool is_recr      = (hp->recurrent_layers[il] != 0U);

        /* Optional PLE pass (Layer 1 only): double-buffered IoRing + batched M=32 p0/key/val/p1 */
        if (L->has_ple && ple_rows) {
            double t_ple = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            sc_io_info_t io_info;
            sc_io_get_info(eng->io, &io_info);
            uint32_t max_sq  = (io_info.sq_size > 0U && io_info.sq_size < 256U) ? io_info.sq_size : 256U;
            uint32_t ple_blk = (ple_nh > 0U) ? ((max_sq / ple_nh) & ~3U) : SC_MAX_BATCH_GPU;
            if (ple_blk < SC_MAX_BATCH_GPU) ple_blk = SC_MAX_BATCH_GPU;
            if (ple_blk > 32U) ple_blk = 32U;
            if (ple_nh > 0U && ple_blk * ple_nh > 256U) ple_blk = 256U / ple_nh;
            if (ple_blk == 0U) ple_blk = 1U;
            const uint32_t ple_slot[2] = { SC_STAGING_PLE_SLOT, 0U };
            uint32_t pb_sub[2] = { 0U, 0U }, pb_cnt[2] = { 0U, 0U };
            uint32_t pb_row_off[2][256];
            uint64_t pb_gpu[2] = { 0ULL, 0ULL };
            uint32_t next_sub  = 0U;
#define LM_PLE_SUBMIT(B) do { \
    if (pb_gpu[(B)] != 0ULL) { comp_wait(eng, pb_gpu[(B)]); pb_gpu[(B)] = 0ULL; } \
    uint32_t _cnt = P - next_sub; if (_cnt > ple_blk) _cnt = ple_blk; \
    pb_sub[(B)] = next_sub; pb_cnt[(B)] = _cnt; \
    if (_cnt > 0U) { \
        uint32_t _nr = _cnt * ple_nh, _nu = 0U; sc_ple_sort_t _ps[256]; uint32_t _uniq[256]; \
        for (uint32_t _i = 0U; _i < _nr; ++_i) { _ps[_i].row_id = ple_rows[next_sub * ple_nh + _i]; _ps[_i].orig_idx = _i; } \
        if (_nr > 1U) qsort(_ps, _nr, sizeof(sc_ple_sort_t), cmp_ple_sort_asc); \
        for (uint32_t _i = 0U; _i < _nr; ++_i) { \
            if (_i == 0U || _ps[_i].row_id != _ps[_i - 1U].row_id) _uniq[_nu++] = _ps[_i].row_id; \
            sc_slice_loc_t _loc = sc_gguf_ple_row_loc(eng->gguf, _ps[_i].row_id); \
            pb_row_off[(B)][_ps[_i].orig_idx] = (_nu - 1U) * SC_IO_PLE_SLOT_BYTES + _loc.head_pad; \
        } \
        uint64_t _ptag = ++eng->io_tag_seq; \
        eng->ple_inflight = true; eng->ple_completed = false; eng->ple_io_tag = _ptag; \
        if (sc_io_submit_ple_rows(eng->io, eng->gguf, _uniq, _nu, staging_slot_ptr(eng, ple_slot[(B)]), ple_slot[(B)], _ptag) != SC_IO_OK || \
            sc_io_flush(eng->io) != SC_IO_OK) { eng->ple_inflight = false; rc = -10; } \
        next_sub += _cnt; \
    } \
} while (0)
            LM_PLE_SUBMIT(0);
            int cur_pb = 0; bool first_pb = true;
            while (rc == 0 && pb_cnt[cur_pb] > 0U) {
                while (eng->ple_inflight && !eng->ple_completed) {
                    uint64_t ptags[48]; int32_t psts[48];
                    int got = sc_io_poll_completions_ex(eng->io, ptags, psts, 48U, 1U, INFINITE);
                    if (got <= 0) { rc = -10; break; }
                    for (int g = 0; g < got; ++g) { if (psts[g] != SC_IO_OK) { rc = -10; break; } handle_bg_io_tag(eng, ptags[g]); }
                    if (rc != 0) break;
                }
                eng->ple_inflight = false;
                if (rc != 0) break;
                int nxt_pb = 1 - cur_pb;
                if (next_sub < P) { LM_PLE_SUBMIT(nxt_pb); if (rc != 0) break; } else pb_cnt[nxt_pb] = 0U;
                const uint32_t bsub = pb_sub[cur_pb], bcnt = pb_cnt[cur_pb];
                memcpy(eng->bar_ctrl_ptr + (size_t)cur_pb * 2048U, pb_row_off[cur_pb], (size_t)bcnt * ple_nh * sizeof(uint32_t));
                VkCommandBuffer cmd = comp_begin(eng);
                cmd_barrier_host_to_gpu(cmd);
                if (!first_pb) sc_vk_cmd_barrier_compute(cmd);
                first_pb = false;
                VkDeviceAddress st_sub   = staging_slot_bda(eng, ple_slot[cur_pb]);
                VkDeviceAddress ctrl_sub = eng->bar_ctrl_bda + (uint64_t)cur_pb * 2048ULL;
                VkDeviceAddress res_blk  = bda_lm_res + (uint64_t)bsub * hc_dim * 4ULL;
                pc_ple_t p0 = { .a_bda = st_sub, .b_bda = eng->bda_b4, .c_bda = ctrl_sub, .M = bcnt, .mode = 0U, .eps = hp->rms_eps, .D = D };
                sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p0, SC_PLE_N_HEADS, bcnt, 1U);
                sc_vk_cmd_barrier_compute(cmd);
                VkDeviceAddress ple_q8 = 0ULL;
                if (mat_needs_q8_1(L->ple_key.type) || mat_needs_q8_1(L->ple_value.type)) {
                    cmd_quant_q8_1(eng, cmd, eng->bda_b4, eng->bda_tmp_q8, L->ple_key.ne0, bcnt);
                    sc_vk_cmd_barrier_compute(cmd);
                    ple_q8 = eng->bda_tmp_q8;
                }
                cmd_matvec(eng, cmd, &L->ple_key,   eng->bda_b4, ple_q8, eng->bda_b0, bcnt, 0U, 1.0f);
                cmd_matvec(eng, cmd, &L->ple_value, eng->bda_b4, ple_q8, eng->bda_b1, bcnt, 0U, 1.0f);
                if (eng->has_writer_overlay && L->ple_value.ne1 == eng->writer_ovl_dim) {
                    sc_vk_cmd_barrier_compute(cmd);
                    cmd_writer_overlay(eng, cmd, eng->bda_b1, bcnt);
                }
                sc_vk_cmd_barrier_compute(cmd);
                pc_ple_t p1 = { .a_bda = eng->bda_b0, .b_bda = eng->bda_b1, .c_bda = res_blk, .d_bda = L->ple_norm_key, .e_bda = L->ple_norm_query, .f_bda = L->ple_norm_conv, .g_bda = eng->bda_b2, .h_bda = eng->bda_b3, .M = bcnt, .mode = 1U, .eps = hp->rms_eps, .D = D };
                sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p1, hc, bcnt, 1U);
                sc_vk_cmd_barrier_compute(cmd);
                for (uint32_t m0 = 0U; m0 < bcnt; m0 += SC_MAX_BATCH_GPU) {
                    uint32_t cm = bcnt - m0; if (cm > SC_MAX_BATCH_GPU) cm = SC_MAX_BATCH_GPU;
                    uint64_t moff = (uint64_t)m0 * hc_dim * 4ULL;
                    pc_ple_t p2 = { .a_bda = eng->bda_b3 + moff, .b_bda = eng->ple_hist_bda, .c_bda = L->ple_conv1d, .d_bda = res_blk + moff, .e_bda = eng->bda_b2 + moff, .f_bda = res_blk + moff, .M = cm, .mode = 2U, .eps = hp->rms_eps, .D = D };
                    sc_vk_cmd_dispatch(cmd, &eng->p_ple, &p2, (hc * D + 127U) / 128U, 1U, 1U);
                    sc_vk_cmd_barrier_compute(cmd);
                }
                pb_gpu[cur_pb] = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
                cur_pb = nxt_pb;
            }
#undef LM_PLE_SUBMIT
            for (int b = 0; b < 2; ++b) if (pb_gpu[b] != 0ULL) comp_wait(eng, pb_gpu[b]);
            if (eng->cfg.enable_profile) eng->prof_ple_ms += now_ms(eng) - t_ple;
            if (rc != 0) break;
        }

        /* ---- Phase A: stream all P tokens through DeltaNet/QSA + Router in SC_PF_SUB chunks ---- */
        double t_pa = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        for (uint32_t sub = 0U; sub < P; sub += SC_PF_SUB) {
            uint32_t sm  = P - sub; if (sm > SC_PF_SUB) sm = SC_PF_SUB;
            uint32_t pos = pos0 + sub;
            VkDeviceAddress res_sub = bda_lm_res + (uint64_t)sub * hc_dim * 4ULL;
            VkDeviceAddress inj_sub = bda_lm_inj + (uint64_t)sub * hc * 4ULL;
            VkCommandBuffer cmd = comp_begin(eng);
            if (sub == 0U) {
                vkCmdFillBuffer(cmd, lm_slab.buffer, off_lm_acc, sz_acc, 0U);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
            }
            cmd_hc_mix(eng, cmd, res_sub, L->hc_attn_norm, &L->hc_attn_down_inj, NULL, &L->hc_attn_up,
                       eng->bda_cur, eng->bda_cur_q8, eng->bda_inject, sm);
            sc_vk_cmd_barrier_compute(cmd);
            record_pf_attn_sub(eng, cmd, il, 0U, 0U, sm, pos, false, 0U, 0U, false, NULL);
            cmd_hc_mix_ex(eng, cmd, res_sub, eng->bda_out, eng->bda_inject,
                          L->hc_ffn_norm, &L->hc_ffn_down_inj, NULL, &L->hc_ffn_up,
                          eng->bda_cur, eng->bda_pf_cur_q8, inj_sub, sm);
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy c_cur = { eng->off_cur, off_lm_cur + (uint64_t)sub * D * 4ULL, (uint64_t)sm * D * 4ULL };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, lm_slab.buffer, 1U, &c_cur);
            sc_vk_cmd_barrier_transfer_to_compute(cmd);
            cmd_matvec(eng, cmd, &L->ffn_gate_inp, eng->bda_cur, eng->bda_pf_cur_q8, eng->bda_b0, sm, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            pc_router_t prt = {
                .x_bda = eng->bda_cur, .w_router_bda = eng->bda_b0, .w_shexp_gate_bda = L->ffn_gate_inp_shexp,
                .out_ids_bda = eng->rb_router_ids_bda, .out_weights_bda = eng->rb_router_w_bda, .out_shexp_bda = eng->rb_shexp_gate_bda,
                .K = D, .n_experts = layer_n_experts(eng, il), .top_k = top_k, .M = sm, .weight_scale = 1.0f, .pad = 1U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_router, &prt, sm, 1U, 1U);
            uint64_t vr = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vr);
            memcpy(lm_rids + (size_t)sub * top_k, eng->rb_router_ids, (size_t)sm * top_k * sizeof(uint32_t));
            memcpy(lm_rw   + (size_t)sub * top_k, eng->rb_router_w,   (size_t)sm * top_k * sizeof(float));
            memcpy(lm_sg   + (size_t)sub,         eng->rb_shexp_gate, (size_t)sm * sizeof(float));
        }
        if (eng->cfg.enable_profile) {
            double pa_ms = now_ms(eng) - t_pa;
            if (is_recr) eng->prof_deltanet_ms += pa_ms; else eng->prof_qsa_ms += pa_ms;
        }

        /* ---- Phase B: Group ALL P tokens by expert, read each uncached expert ONCE! ---- */
        double t_pbs = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        uint32_t exp_cnt[SC_N_EXPERTS], exp_off[SC_N_EXPERTS], exp_cur[SC_N_EXPERTS];
        memset(exp_cnt, 0, sizeof(exp_cnt));
        for (uint32_t m = 0U; m < P; ++m) {
            for (uint32_t k = 0U; k < top_k; ++k) {
                if (lm_rw[(size_t)m * top_k + k] > 0.0f) exp_cnt[lm_rids[(size_t)m * top_k + k]]++;
            }
        }
        uint32_t n_exps = 0U, acc_off = 0U;
        int32_t eid_to_u[SC_N_EXPERTS];
        memset(eid_to_u, 0xFF, sizeof(eid_to_u));
        for (uint32_t eid = 0U; eid < SC_N_EXPERTS; ++eid) {
            if (exp_cnt[eid] == 0U) continue;
            exp_off[eid] = acc_off;
            exp_cur[eid] = acc_off;
            acc_off += exp_cnt[eid];
            int32_t u = (int32_t)n_exps++;
            eid_to_u[eid] = u;
            memset(&exps[u], 0, sizeof(sc_lm_exp_t));
            exps[u].eid   = eid;
            exps[u].cnt   = exp_cnt[eid];
            exps[u].tok_m = all_tok_m + exp_off[eid];
            exps[u].tok_w = all_tok_w + exp_off[eid];
            for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) exps[u].loc[p] = eng->gguf->expert_loc[il][eid][p];
            eng->total_expert_lookups += exp_cnt[eid];
            eng->exp_freq[cl][eid]    += exp_cnt[eid];
        }
        for (uint32_t m = 0U; m < P; ++m) {
            for (uint32_t k = 0U; k < top_k; ++k) {
                float rw = lm_rw[(size_t)m * top_k + k];
                if (rw <= 0.0f) continue;
                uint32_t eid = lm_rids[(size_t)m * top_k + k];
                uint32_t pos_w = exp_cur[eid]++;
                all_tok_m[pos_w] = (uint16_t)m;
                all_tok_w[pos_w] = rw;
            }
        }
        uint32_t hit_gpu_u[SC_N_EXPERTS], n_hit_gpu = 0U;
        uint32_t hit_t2_u[SC_N_EXPERTS],  n_hit_t2  = 0U;
        uint32_t miss_eids[SC_N_EXPERTS], n_misses  = 0U;
        for (uint32_t u = 0U; u < n_exps; ++u) {
            sc_lm_exp_t *e = &exps[u];
            if (sc_cache_lookup(eng->cache, cl, e->eid, &e->cslot)) {
                if (e->cslot.tier == SC_TIER_1A || e->cslot.tier == SC_TIER_1B) {
                    sc_cache_pin(eng->cache, cl, e->eid);
                    e->is_hit_gpu = true;
                    hit_gpu_u[n_hit_gpu++] = u;
                } else {
                    e->is_hit_t2 = true;
                    hit_t2_u[n_hit_t2++] = u;
                }
            } else {
                e->is_miss = true;
                miss_eids[n_misses++] = e->eid;
            }
        }
        if (n_misses > 1U) qsort(miss_eids, n_misses, sizeof(uint32_t), cmp_pf_exp_eid_asc);
        eng->exl3_pf_cur_layer  = il;
        eng->exl3_pf_exact_only = false;
        eng->bda_exl3_pf_cur    = bda_lm_cur;

        enum { PF_BANK = 16, PF_MAX_PER_BANK = 32 };
        uint64_t bank_tag[2][PF_MAX_PER_BANK];
        bool     bank_done[2][PF_MAX_PER_BANK];
        uint32_t bank_slot[2][PF_MAX_PER_BANK];
        uint32_t bank_off[2][PF_MAX_PER_BANK];
        uint32_t bank_u[2][PF_MAX_PER_BANK];
        uint64_t bank_gpu_val[2] = { 0ULL, 0ULL };
        uint32_t bank_cnt[2] = { 0U, 0U };
        bool     bank_ready[2] = { false, false };
        uint32_t miss_next = 0U;
        memset(bank_tag, 0, sizeof(bank_tag));
        memset(bank_done, 0, sizeof(bank_done));
        memset(bank_slot, 0, sizeof(bank_slot));
        memset(bank_off, 0, sizeof(bank_off));
        memset(bank_u, 0xFF, sizeof(bank_u));

#define LM_SUBMIT_BANK(B) do { \
    if (bank_gpu_val[(B)] != 0ULL) { \
        double _twb = eng->cfg.enable_profile ? now_ms(eng) : 0.0; \
        comp_wait(eng, bank_gpu_val[(B)]); bank_gpu_val[(B)] = 0ULL; \
        if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - _twb; \
    } \
    double _tsub = eng->cfg.enable_profile ? now_ms(eng) : 0.0; \
    uint32_t _base = (uint32_t)(B) * (uint32_t)PF_BANK; \
    promo_pool_wait_range(&eng->promo_pool, _base, (uint32_t)PF_BANK); \
    uint32_t _cur_s = 0U, _cur_sub = 0U, _n = 0U; \
    while (miss_next < n_misses && _n < (uint32_t)PF_MAX_PER_BANK) { \
        uint32_t _eid = miss_eids[miss_next]; \
        sc_lm_exp_t *_e = &exps[eid_to_u[_eid]]; \
        uint32_t _est = eng_expert_est_bytes(eng, il, _eid, false); \
        uint32_t _s = 0U, _off = 0U; \
        if (_est <= 2093056U && eng->has_expert_stripe && eng->stripe_off[_eid & 1U][il][_eid] != UINT64_MAX) { \
            if (_cur_s >= (uint32_t)PF_BANK) break; \
            _s = _base + _cur_s; _off = _cur_sub * 2097152U; \
            _cur_sub++; if (_cur_sub == 2U) { _cur_sub = 0U; _cur_s++; } \
        } else { \
            if (_cur_sub > 0U) { _cur_sub = 0U; _cur_s++; } \
            if (_cur_s >= (uint32_t)PF_BANK) break; \
            _s = _base + _cur_s++; _off = 0U; \
        } \
        uint64_t _tag = ++eng->io_tag_seq; \
        bank_tag[(B)][_n] = _tag; bank_done[(B)][_n] = false; bank_slot[(B)][_n] = _s; bank_off[(B)][_n] = _off; bank_u[(B)][_n] = (uint32_t)eid_to_u[_eid]; \
        _e->from_soa = eng_expert_is_soa_stripe(eng, il, _e->eid, false); \
        if (eng_submit_expert_io_off(eng, il, _e->eid, _e->loc, _e->data_off, _s, _off, _tag, false, NULL) != SC_IO_OK) { rc = -11; break; } \
        _n++; miss_next++; \
    } \
    bank_cnt[(B)] = _n; bank_ready[(B)] = (_n > 0U); \
    if (rc == 0 && _n > 0U && sc_io_flush(eng->io) != SC_IO_OK) rc = -12; \
    if (eng->cfg.enable_profile) eng->prof_pf_sync_ms += now_ms(eng) - _tsub; \
} while (0)

        if (eng->cfg.enable_profile) eng->prof_pf_sync_ms += now_ms(eng) - t_pbs;
        if (miss_next < n_misses) LM_SUBMIT_BANK(0);
        if (rc == 0 && miss_next < n_misses) LM_SUBMIT_BANK(1);
        if (rc != 0) { eng->bda_exl3_pf_cur = saved_exl3_pf_cur; for (uint32_t i = 0U; i < n_hit_gpu; ++i) sc_cache_unpin(eng->cache, cl, exps[hit_gpu_u[i]].eid); break; }

        /* Wave A: GPU hits (T1A/T1B) overlapped with Bank 0+1 NVMe */
        uint64_t comp_tail = 0ULL;
        double t_mgpu = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        if (n_hit_gpu > 0U) {
            VkDeviceAddress g_b_arr[SC_N_EXPERTS];
            for (uint32_t i = 0U; i < n_hit_gpu; ++i) g_b_arr[i] = exps[hit_gpu_u[i]].cslot.gpu_bda;
            bool dw = false;
            comp_tail = lm_exec_experts_batched(eng, &csr, 0U, exps, hit_gpu_u, g_b_arr, n_hit_gpu,
                                                descs_base, descs_bda0, gdescs_base, gdescs_bda0,
                                                0ULL, NULL, 0U, &dw);
        }
        /* Wave T2: use dedicated slots 32..47 */
        if (n_hit_t2 > 0U) {
            uint32_t off = 0U;
            while (off < n_hit_t2) {
                if (comp_tail != 0ULL) { comp_wait(eng, comp_tail); comp_tail = 0ULL; }
                uint32_t cur_s = 32U, cur_sub = 0U, batch_cnt = 0U;
                uint32_t t2_slot_of[SC_N_EXPERTS], t2_off_of[SC_N_EXPERTS], t2_cb[SC_N_EXPERTS];
                uint32_t t2_idx[SC_N_EXPERTS]; VkDeviceAddress g_b_arr[SC_N_EXPERTS];
                while (off + batch_cnt < n_hit_t2) {
                    const sc_lm_exp_t *e = &exps[hit_t2_u[off + batch_cnt]];
                    uint32_t cb = eng->pool_slot_bytes[e->cslot.pool];
                    t2_cb[batch_cnt] = cb;
                    if (cb <= 2097152U) {
                        if (cur_s >= SC_STAGING_EXP_SLOTS) break;
                        t2_slot_of[batch_cnt] = cur_s; t2_off_of[batch_cnt] = cur_sub * 2097152U;
                        cur_sub++; if (cur_sub == 2U) { cur_sub = 0U; cur_s++; }
                    } else {
                        if (cur_sub > 0U) { cur_sub = 0U; cur_s++; }
                        if (cur_s >= SC_STAGING_EXP_SLOTS) break;
                        t2_slot_of[batch_cnt] = cur_s++; t2_off_of[batch_cnt] = 0U;
                    }
                    t2_idx[batch_cnt] = hit_t2_u[off + batch_cnt];
                    g_b_arr[batch_cnt] = staging_slot_bda(eng, t2_slot_of[batch_cnt]) + t2_off_of[batch_cnt];
                    batch_cnt++;
                }
                for (uint32_t k = 0U; k < batch_cnt; ++k) {
                    const sc_lm_exp_t *e = &exps[t2_idx[k]];
                    if (e->cslot.host_ptr) {
                        promo_pool_wait_dst(&eng->promo_pool, e->cslot.host_ptr);
                        promo_pool_sync_copy(&eng->promo_pool, staging_slot_ptr(eng, t2_slot_of[k]) + t2_off_of[k],
                                             e->cslot.host_ptr, t2_cb[k]);
                    }
                }
                bool dw = false;
                comp_tail = lm_exec_experts_batched(eng, &csr, 0U, exps, t2_idx, g_b_arr, batch_cnt,
                                                    descs_base, descs_bda0, gdescs_base, gdescs_bda0,
                                                    0ULL, NULL, 0U, &dw);
                off += batch_cnt;
            }
        }
        if (eng->cfg.enable_profile) eng->prof_moe_gpu_ms += now_ms(eng) - t_mgpu;

        /* Wave B: double-buffered NVMe misses, each uncached expert read ONCE for all P tokens! */
        int cur_b = 0;
        while (rc == 0 && bank_ready[cur_b]) {
            int nxt_b = 1 - cur_b;
            if (!bank_ready[nxt_b] && miss_next < n_misses) LM_SUBMIT_BANK(nxt_b);
            if (rc != 0) break;
            uint32_t cnt = bank_cnt[cur_b];
            double io_t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            while (rc == 0) {
                uint32_t need = 0U;
                for (uint32_t k = 0U; k < cnt; ++k) if (!bank_done[cur_b][k]) need++;
                if (need == 0U) break;
                uint64_t tags[48]; int32_t sts[48];
                int got = sc_io_poll_completions_ex(eng->io, tags, sts, 48U, need, INFINITE);
                if (got <= 0) { rc = -13; break; }
                for (int g = 0; g < got; ++g) {
                    if (sts[g] != SC_IO_OK) { rc = -13; break; }
                    bool matched = false;
                    for (int pb = 0; pb < 2 && !matched; ++pb) {
                        for (uint32_t k = 0U; k < bank_cnt[pb]; ++k) {
                            if (bank_tag[pb][k] == tags[g]) { bank_done[pb][k] = true; matched = true; break; }
                        }
                    }
                    if (!matched) handle_bg_io_tag(eng, tags[g]);
                }
            }
            if (eng->cfg.enable_profile) eng->prof_moe_io_ms += now_ms(eng) - io_t0;
            if (rc != 0) break;

            double t_wbw = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            if (comp_tail != 0ULL) { comp_wait(eng, comp_tail); comp_tail = 0ULL; }
            if (bank_gpu_val[nxt_b] != 0ULL) { comp_wait(eng, bank_gpu_val[nxt_b]); bank_gpu_val[nxt_b] = 0ULL; }
            finish_open_promo_gpu(eng);
            if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - t_wbw;

            double g_t0 = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            uint32_t b_idx[PF_MAX_PER_BANK]; VkDeviceAddress g_b_arr[PF_MAX_PER_BANK];
            sc_pending_promo_t promos[PF_MAX_PER_BANK];
            uint32_t n_promos = 0U;
            for (uint32_t k = 0U; k < cnt; ++k) {
                uint32_t u = bank_u[cur_b][k];
                sc_lm_exp_t *e = &exps[u];
                b_idx[k] = u;
                VkDeviceAddress sb = staging_slot_bda(eng, bank_slot[cur_b][k]) + bank_off[cur_b][k];
                g_b_arr[k] = sb + e->data_off[SC_EXP_GATE];
                if (e->cnt >= 2U || n_misses <= 24U) {
                    sc_pending_promo_t *pr = &promos[n_promos];
                    memset(pr, 0, sizeof(*pr));
                    if (sc_cache_insert(eng->cache, cl, e->eid, &pr->plan) == 0) {
                        if (pr->plan.evicted_any) {
                            eng->in_cache[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                            eng->in_cache_q2k[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                            eng->in_cache_soa[pr->plan.evicted_layer][pr->plan.evicted_expert] = 0U;
                        }
                        eng->in_cache[cl][e->eid] = 1U; eng->in_cache_q2k[cl][e->eid] = 0U; eng->in_cache_soa[cl][e->eid] = 0U;
                        sync_gpu_exp_bda_plan(eng, &pr->plan, cl, e->eid, false);
                        pr->st_slot = bank_slot[cur_b][k]; pr->src_is_padded = true; pr->from_soa = e->from_soa;
                        pr->cache_layer = cl; pr->eid = e->eid;
                        memcpy(pr->loc, e->loc, sizeof(pr->loc));
                        for (uint32_t p = 0U; p < SC_EXP_N_PROJS; ++p) pr->data_off[p] = bank_off[cur_b][k] + e->data_off[p];
                        n_promos++;
                    }
                }
            }
            bool dw = false;
            bank_gpu_val[cur_b] = lm_exec_experts_batched(eng, &csr, (uint32_t)cur_b, exps, b_idx, g_b_arr, cnt,
                                                          descs_base, descs_bda0, gdescs_base, gdescs_bda0,
                                                          0ULL, promos, n_promos, &dw);
            if (eng->cfg.enable_profile) eng->prof_moe_gpu_ms += now_ms(eng) - g_t0;
            bank_ready[cur_b] = false; bank_cnt[cur_b] = 0U;
            cur_b = nxt_b;
        }
#undef LM_SUBMIT_BANK

        double t_wbend = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        if (comp_tail != 0ULL) comp_wait(eng, comp_tail);
        for (int b = 0; b < 2; ++b) if (bank_gpu_val[b] != 0ULL) comp_wait(eng, bank_gpu_val[b]);
        for (uint32_t i = 0U; i < n_hit_gpu; ++i) sc_cache_unpin(eng->cache, cl, exps[hit_gpu_u[i]].eid);
        finish_open_promo_gpu(eng);
        if (eng->cfg.enable_profile) eng->prof_wave_b_gpu_ms += now_ms(eng) - t_wbend;
        promo_pool_wait_all(&eng->promo_pool);
        eng->bda_exl3_pf_cur = saved_exl3_pf_cur;
        if (rc != 0) break;

        /* ---- Phase C: shexp + writer_overlay + HC FFN Post-Combine (mode=8) ---- */
        double t_red = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
        for (uint32_t sub = 0U; sub < P; sub += SC_PF_SUB) {
            uint32_t sm = P - sub; if (sm > SC_PF_SUB) sm = SC_PF_SUB;
            VkDeviceAddress cur_sub = bda_lm_cur + (uint64_t)sub * D * 4ULL;
            VkDeviceAddress acc_sub = bda_lm_acc + (uint64_t)sub * D * 4ULL;
            VkDeviceAddress res_sub = bda_lm_res + (uint64_t)sub * hc_dim * 4ULL;
            VkDeviceAddress inj_sub = bda_lm_inj + (uint64_t)sub * hc * 4ULL;
            VkCommandBuffer cmd = comp_begin(eng);
            bool has_sh = (L->ffn_gate_shexp.bda != 0ULL);
            if (has_sh) {
                memcpy(eng->rb_shexp_gate, lm_sg + sub, (size_t)sm * sizeof(float));
                cmd_barrier_host_to_gpu(cmd);
                cmd_quant_q8_1(eng, cmd, cur_sub, eng->bda_pf_cur_q8, D, sm);
                sc_vk_cmd_barrier_compute(cmd);
                /* Batch shared expert across all sm tokens via LDS GEMM instead of M=4 p_moe_swiglu loop */
                cmd_matvec(eng, cmd, &L->ffn_gate_shexp, cur_sub, eng->bda_pf_cur_q8, eng->bda_shexp_g, sm, 0U, 1.0f);
                cmd_matvec(eng, cmd, &L->ffn_up_shexp,   cur_sub, eng->bda_pf_cur_q8, eng->bda_shexp_u, sm, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                pc_moe_reduce_t pm1 = {
                    .exp_bda = eng->bda_shexp_g, .shexp_bda = eng->bda_shexp_u,
                    .map_bda = eng->rb_shexp_gate_bda, .res_hc_bda = eng->bda_pf_shexp_q8,
                    .D = Fsh, .hc = hc, .M = sm, .top_k = 0U, .mode = 1U
                };
                sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm1, ((Fsh >> 5U) + 3U) / 4U, sm, 1U);
                sc_vk_cmd_barrier_compute(cmd);
                cmd_matvec(eng, cmd, &L->ffn_down_shexp, 0ULL, eng->bda_pf_shexp_q8, eng->bda_pf_shexp, sm, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
            }
            if (eng->has_writer_overlay) {
                cmd_writer_overlay(eng, cmd, acc_sub, sm);
                if (has_sh) cmd_writer_overlay(eng, cmd, eng->bda_pf_shexp, sm);
                sc_vk_cmd_barrier_compute(cmd);
            }
            pc_moe_reduce_t pm8 = {
                .exp_bda = acc_sub, .shexp_bda = has_sh ? eng->bda_pf_shexp : 0ULL,
                .map_bda = 0ULL, .res_hc_bda = res_sub, .inj_bda = inj_sub,
                .D = D, .hc = hc, .M = sm, .top_k = 0U, .mode = 8U
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_moe_reduce, &pm8, (D + 127U) / 128U, sm, 1U);
            uint64_t vr = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vr);
        }
        if (eng->cfg.enable_profile) eng->prof_pf_reduce_ms += now_ms(eng) - t_red;
    }

    if (rc == 0) {
        eng->pos += P;
        if (out_last_h_nextn != NULL || out_last_logits != NULL) {
            double t_lm = eng->cfg.enable_profile ? now_ms(eng) : 0.0;
            uint64_t last_off = (uint64_t)(P - 1U) * hc_dim * 4ULL;
            VkCommandBuffer cmd = comp_begin(eng);
            if (out_last_h_nextn != NULL) {
                VkBufferCopy ch = { off_lm_res + last_off, eng->rb_h_nextn_off, (uint64_t)hc_dim * 4ULL };
                vkCmdCopyBuffer(cmd, lm_slab.buffer, eng->rb_slab.buffer, 1U, &ch);
            }
            if (out_last_logits != NULL) {
                const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);
                cmd_hc_mix(eng, cmd, bda_lm_res + last_off, eng->output_hc_norm, NULL,
                           &eng->output_hc_down, &eng->output_hc_up, eng->bda_cur,
                           lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, 1U);
                sc_vk_cmd_barrier_compute(cmd);
                if (eng->lm_lora_loaded) { cmd_lm_lora_compute_z(eng, cmd, eng->bda_cur, 1U); sc_vk_cmd_barrier_compute(cmd); }
                cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->rb_logits_bda, 1U, 0U, 1.0f);
                if (eng->lm_lora_loaded) { sc_vk_cmd_barrier_compute(cmd); cmd_lm_lora_add_y(eng, cmd, eng->rb_logits_bda, 1U); }
            }
            uint64_t vl = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vl);
            if (out_last_h_nextn != NULL) memcpy(out_last_h_nextn, eng->rb_h_nextn, (size_t)hc_dim * sizeof(float));
            if (out_last_logits != NULL)  memcpy(out_last_logits,  eng->rb_logits,  (size_t)hp->vocab_size * sizeof(float));
            if (eng->cfg.enable_profile) eng->prof_lm_head_ms += now_ms(eng) - t_lm;
        }
        if (eng->kv_tokens && pos0 + P <= eng->max_ctx) {
            memcpy(eng->kv_tokens + pos0, tokens, (size_t)P * sizeof(int32_t));
            eng->kv_len = pos0 + P;
        }
        record_mem_peaks(eng);
    }

cleanup:
    free(ple_rows); free(exps); free(all_tok_w); free(all_tok_m);
    free(lm_sg); free(lm_rw); free(lm_rids);
    free(csr.pend_tok); free(csr.slot_next); free(csr.tok_gen); free(csr.tok_head);
    if (lm_csr_slab.buffer != VK_NULL_HANDLE) sc_vk_slab_free(&eng->vk, &lm_csr_slab);
    if (lm_slab.buffer != VK_NULL_HANDLE)     sc_vk_slab_free(&eng->vk, &lm_slab);
    return (eng->vk_fatal) ? -20 : rc;
}

int sc_engine_prefill(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    float         *out_last_logits,
    float         *out_last_h_nextn
) {
    if (!eng || !tokens) return -1;
    if (n_tokens == 0U) return 0;

    eng->ckpt_count   = 0U;
    eng->in_mtp_draft = false;

    const bool df2_pf = eng->df2_loaded && eng->df2_taps_enabled;
    const bool ds2_pf = eng->ds2_loaded && eng->df2_taps_enabled;
    const uint32_t df2_win = df2_pf ? eng->df2.hdr.sliding_window : 0U;
    const uint32_t df2_tail_start = (df2_pf && n_tokens > df2_win) ? (n_tokens - df2_win) : 0U;
    const uint32_t D = eng->hp.hidden_size;
    static int s_lm_pf_init = 0, s_lm_pf_en = 1;
    if (!s_lm_pf_init) {
        const char *ev = getenv("SC_NO_LM_PREFILL");
        if (ev && ev[0] == '1') s_lm_pf_en = 0;
        s_lm_pf_init = 1;
    }
    const bool can_lm_pf = s_lm_pf_en && eng->has_exl3 && !ds2_pf && !eng->reap &&
                           !eng->eval_logits_cb && !eng->draft_cache_only &&
                           !eng->burst_cap_active && eng->cfg.toll_margin <= 0.0f &&
                           eng->pf_count == 0U;
    uint32_t lm_max_p = (eng->has_mtp || eng->df2_loaded) ? 4096U : 6400U;
    {
        const char *evp = getenv("SC_LM_MAX_P");
        if (evp && atoi(evp) >= 1024 && atoi(evp) <= 16384) lm_max_p = (uint32_t)atoi(evp);
    }

    double t0 = now_ms(eng);
    if (eng->cache) sc_cache_set_prefill_mode(eng->cache, true);
    int rc = 0;
    uint32_t done = 0;
    while (done < n_tokens) {
        uint32_t remain = n_tokens - done;
        uint32_t pf_pos0 = eng->pos;
        uint32_t lm_avail = (df2_pf && done < df2_tail_start) ? (df2_tail_start - done) : (df2_pf ? 0U : remain);
        if (can_lm_pf && lm_avail > SC_PREFILL_MAX_P) {
            uint32_t chunk = (lm_avail > lm_max_p) ? lm_max_p : lm_avail;
            bool is_last = (done + chunk == n_tokens);
            int lrc = prefill_layer_major_exl3(eng, tokens + done, chunk,
                                               is_last ? out_last_logits : NULL,
                                               is_last ? out_last_h_nextn : NULL);
            if (lrc == 0) {
                done += chunk;
                continue;
            }
            if (lrc != -3) { rc = lrc; break; }
            /* -3 = temp slab OOM -> fall through cleanly to chunk-major SC_PREFILL_MAX_P */
        }
        if (remain > SC_MAX_BATCH_GPU) {
            uint32_t chunk = (remain > SC_PREFILL_MAX_P) ? SC_PREFILL_MAX_P : remain;
            bool need_df2_cap = false;
            if (df2_pf) {
                if (done < df2_tail_start && done + chunk > df2_tail_start) {
                    chunk = df2_tail_start - done;
                } else if (done >= df2_tail_start) {
                    if (chunk > SC_DF2_PF_CHUNK) chunk = SC_DF2_PF_CHUNK;
                    if (eng->df2_pf_slab.buffer == VK_NULL_HANDLE) {
                        uint64_t sz = (uint64_t)eng->df2_n_taps * SC_DF2_PF_CHUNK * D * 4ULL;
                        if (sc_vk_slab_alloc(&eng->vk, sz, SC_VK_MEM_HOST_CACHED, 0, &eng->df2_pf_slab)) {
                            eng->df2_pf_cap = SC_DF2_PF_CHUNK;
                        }
                    }
                    need_df2_cap = (eng->df2_pf_slab.buffer != VK_NULL_HANDLE && eng->df2_pf_cap >= chunk);
                }
            }
            eng->df2_pf_active = need_df2_cap;
            eng->ds2_pf_active = ds2_pf;
            eng->ple_next_tokens = NULL;
            eng->ple_next_n      = 0U;
            if (!df2_pf && (remain - chunk) > SC_MAX_BATCH_GPU) {
                uint32_t nrem = remain - chunk;
                uint32_t nch  = (nrem > SC_PREFILL_MAX_P) ? SC_PREFILL_MAX_P : nrem;
                if (nch > 16U) {
                    eng->ple_next_tokens = tokens + done + chunk;
                    eng->ple_next_n      = nch;
                    eng->ple_next_pos0   = pf_pos0 + chunk;
                    eng->ple_next_prev0  = tokens[done + chunk - 1U];
                    eng->ple_next_prev1  = (chunk >= 2U) ? tokens[done + chunk - 2U] : eng->ple_prev_tok[0];
                }
            }
            bool is_last = (done + chunk == n_tokens);
            rc = forward_prefill_chunk_gpu(eng, tokens + done, chunk,
                                           false, is_last && (out_last_logits != NULL),
                                           is_last ? out_last_logits : NULL,
                                           NULL, false, NULL, NULL,
                                           is_last ? out_last_h_nextn : NULL,
                                           true, (is_last && eng->has_mtp) ? 0U : UINT32_MAX,
                                           false, false, 0U, 0U);
            eng->ple_next_tokens = NULL;
            eng->ple_next_n      = 0U;
            eng->df2_pf_active = false;
            eng->ds2_pf_active = false;
            if (rc != 0) break;
            if (need_df2_cap) {
                double td0 = now_ms(eng);
                rc = df2_ingest_planar(eng, (const float *)eng->df2_pf_slab.mapped,
                                       eng->df2_pf_cap, chunk, pf_pos0);
                eng->prof_df2_ms += now_ms(eng) - td0;
                if (rc != 0) break;
            }
            if (ds2_pf) {
                eng->ds2_pf_n = chunk;
                rc = sc_engine_df2_commit(eng, pf_pos0, chunk);
                eng->ds2_pf_n = 0U;
                if (rc != 0) break;
            }
            done += chunk;
        } else {
            uint32_t chunk = remain;
            bool is_last = (done + chunk == n_tokens);
            rc = forward_chunk_gpu(eng, tokens + done, chunk,
                                   false, is_last && (out_last_logits != NULL),
                                   is_last ? out_last_logits : NULL,
                                   NULL, false, NULL, NULL,
                                   is_last ? out_last_h_nextn : NULL,
                                   true, (is_last && eng->has_mtp) ? 0U : UINT32_MAX,
                                   false, 0U, 0U, 0U);
            if (rc != 0) break;
            if ((df2_pf && done + chunk > df2_tail_start) || ds2_pf) {
                rc = sc_engine_df2_commit(eng, pf_pos0, chunk);
                if (rc != 0) break;
            }
            done += chunk;
        }
    }
    if (eng->df2_pf_slab.buffer != VK_NULL_HANDLE) {
        sc_vk_slab_free(&eng->vk, &eng->df2_pf_slab);
        eng->df2_pf_cap = 0U;
    }
    if (eng->cache) sc_cache_set_prefill_mode(eng->cache, false);
    if (rc != 0) return rc;

    double elapsed = now_ms(eng) - t0;
    eng->prefill_tokens += n_tokens;
    eng->prefill_ms     += elapsed;
    return 0;
}

int sc_engine_prefill_dump_taps(
    sc_engine_t   *eng,
    const int32_t *tokens,
    uint32_t       n_tokens,
    uint32_t       doc_id,
    FILE          *fp,
    uint64_t      *io_tokens_written
) {
    if (!eng || !tokens || !fp || !eng->df2_loaded || !eng->df2_taps_enabled) return -1;
    if (n_tokens <= SC_MAX_BATCH_GPU) return 0;

    const uint32_t D      = eng->hp.hidden_size;
    const uint32_t n_taps = eng->df2_n_taps;
    const uint32_t tap_d  = n_taps * D;
    uint16_t *f16_buf = (uint16_t *)malloc((size_t)SC_DF2_PF_CHUNK * tap_d * sizeof(uint16_t));
    if (!f16_buf) return -2;

    if (eng->df2_pf_slab.buffer == VK_NULL_HANDLE) {
        uint64_t sz = (uint64_t)n_taps * SC_DF2_PF_CHUNK * D * 4ULL;
        if (!sc_vk_slab_alloc(&eng->vk, sz, SC_VK_MEM_HOST_CACHED, 0, &eng->df2_pf_slab)) {
            free(f16_buf);
            return -3;
        }
        eng->df2_pf_cap = SC_DF2_PF_CHUNK;
    }

    if (eng->cache) sc_cache_set_prefill_mode(eng->cache, true);
    int rc = 0;
    uint32_t done = 0U;
    double t0 = now_ms(eng);
    while (done + SC_MAX_BATCH_GPU < n_tokens) {
        uint32_t chunk = n_tokens - done;
        if (chunk > SC_DF2_PF_CHUNK) chunk = SC_DF2_PF_CHUNK;
        eng->df2_pf_active = true;
        rc = forward_prefill_chunk_gpu(eng, tokens + done, chunk,
                                       false, false, NULL, NULL, false, NULL, NULL, NULL,
                                       true, UINT32_MAX, false, false, 0U, 0U);
        eng->df2_pf_active = false;
        if (rc != 0) break;

        const float *planar = (const float *)eng->df2_pf_slab.mapped;
        for (uint32_t i = 0U; i < chunk; ++i) {
            uint16_t *dst = f16_buf + (size_t)i * tap_d;
            for (uint32_t ti = 0U; ti < n_taps; ++ti) {
                const float *src = planar + ((size_t)ti * eng->df2_pf_cap + i) * D;
                for (uint32_t d = 0U; d < D; ++d) {
                    dst[(size_t)ti * D + d] = sc_fp32_to_fp16(src[d]);
                }
            }
        }
        uint32_t ch_hdr[2] = { doc_id, chunk };
        if (fwrite(ch_hdr, sizeof(ch_hdr), 1U, fp) != 1U ||
            fwrite(tokens + done, sizeof(int32_t), chunk, fp) != chunk ||
            fwrite(f16_buf, sizeof(uint16_t), (size_t)chunk * tap_d, fp) != (size_t)chunk * tap_d) {
            rc = -4;
            break;
        }
        if (io_tokens_written) *io_tokens_written += (uint64_t)chunk;
        done += chunk;
    }
    eng->df2_pf_active = false;
    if (eng->cache) sc_cache_set_prefill_mode(eng->cache, false);
    free(f16_buf);
    double elapsed = now_ms(eng) - t0;
    eng->prefill_tokens += done;
    eng->prefill_ms     += elapsed;
    return rc;
}

int sc_engine_eval_logits(
    sc_engine_t    *eng,
    const int32_t  *tokens,
    uint32_t        n_tokens,
    sc_logits_cb_t  cb,
    void           *user
) {
    if (!eng || !tokens || !cb || n_tokens == 0U) return -1;
    sc_engine_reset_state(eng);
    if (eng->cache) sc_cache_set_prefill_mode(eng->cache, true);
    eng->eval_logits_cb   = cb;
    eng->eval_logits_user = user;
    int rc = 0;
    uint32_t done = 0U;
    double t0 = now_ms(eng);
    while (done < n_tokens) {
        uint32_t remain = n_tokens - done;
        if (remain > SC_MAX_BATCH_GPU) {
            uint32_t max_pf = (eng->cfg.toll_margin > 0.0f) ? SC_SPEC_MAX_VERIFY_M : SC_PF_SUB;
            uint32_t chunk = (remain > max_pf) ? max_pf : remain;
            rc = forward_prefill_chunk_gpu(eng, tokens + done, chunk,
                                           true, false, NULL, NULL, false, NULL, NULL, NULL,
                                           false, UINT32_MAX, false, false, 0U, 0U);
            if (rc != 0) break;
            done += chunk;
        } else {
            uint32_t chunk = remain;
            size_t tbytes = (size_t)chunk * eng->hp.vocab_size * sizeof(float);
            float *tmp = (float *)malloc(tbytes);
            if (!tmp) { rc = -3; break; }
            rc = forward_chunk_gpu(eng, tokens + done, chunk,
                                   true, false, tmp, NULL, false, NULL, NULL, NULL,
                                   false, UINT32_MAX, false, 0U, 0U, 0U);
            if (rc == 0) cb(done, chunk, tmp, user);
            free(tmp);
            if (rc != 0) break;
            done += chunk;
        }
    }
    eng->eval_logits_cb   = NULL;
    eng->eval_logits_user = NULL;
    if (eng->cache) sc_cache_set_prefill_mode(eng->cache, false);
    if (rc == 0) {
        eng->prefill_tokens += n_tokens;
        eng->prefill_ms     += now_ms(eng) - t0;
    }
    return rc;
}

int sc_engine_mtp_step(
    sc_engine_t *eng,
    int32_t      token,
    const float *h_nextn,
    float       *out_logits,
    float       *out_h_nextn_next
) {
    if (!eng || !eng->has_mtp || !h_nextn) return -1;
    if (eng->mtp_pos >= eng->max_ctx) return -2;
    if (!ensure_kv_capacity(eng, eng->mtp_pos + 1U)) return -2;

    if (!eng->in_mtp_draft) {
        eng->mtp_draft_base = eng->mtp_pos;
        eng->in_mtp_draft   = true;
    }
    eng->pending_ffn_combine = false;

    double t0 = now_ms(eng);
    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D       = hp->hidden_size;
    const uint32_t hc      = hp->hc_count;
    const uint32_t hc_dim  = hc * D;
    const uint32_t il      = hp->n_layers - 1U;

    /* 1. Fetch embedding + exact full-width hnorm(8192) & enorm(2048) -> build [4, 4096] in BAR */
    float emb[SC_HIDDEN_SIZE];
    float e_norm[SC_HIDDEN_SIZE];
    float h_norm[SC_HC_WIDTH];
    if (!fetch_token_embeddings(eng, &token, 1U, emb)) return -3;

    sc_rms_norm_f32(e_norm, emb,     eng->mtp_enorm_host, D,      hp->rms_eps);
    sc_rms_norm_f32(h_norm, h_nextn, eng->mtp_hnorm_host, hc_dim, hp->rms_eps);

    for (uint32_t s = 0; s < hc; ++s) {
        float *dst = eng->bar_mtp_cat_ptr + (size_t)s * (2U * D);
        memcpy(dst,     e_norm,               (size_t)D * sizeof(float));
        memcpy(dst + D, h_norm + (size_t)s * D, (size_t)D * sizeof(float));
    }

    /* 2. Batched M=4 eh_proj ([4, 4096] -> res_hc [4, 2048]) fused into blk.40 open_cmd! */
    VkCommandBuffer cmd = comp_begin(eng);
    cmd_ts_reset_begin(eng, cmd, 16U);
    cmd_matvec(eng, cmd, &eng->mtp_eh_proj, eng->bar_mtp_cat_bda, 0ULL, eng->bda_res_hc, hc, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    eng->open_cmd            = cmd;
    eng->open_cmd_has_moe_ts = false;
    eng->open_moe_ts_pairs   = 0U;

    /* 3. Run blk.40 (MTP QSA + MoE Class C) */
    int rc = run_gpu_layer(eng, il, eng->mtp_pos, 1U, false, 0ULL, NULL, NULL, false, 0U, 0U);
    if (rc != 0) { flush_open_cmd(eng); return rc; }

    /* 4. Optional h_nextn_next + MTP head mix + shared output.weight (fused onto blk.40 open_cmd!) */
    if (out_h_nextn_next || out_logits) {
        bool has_prev_moe_ts = false, has_prev_ind_ts = false;
        uint32_t prev_moe_ts_pairs = 0U, prev_ind_ts_q0 = 0U;
        cmd = take_or_begin_cmd(eng, &has_prev_moe_ts, &prev_moe_ts_pairs, &has_prev_ind_ts, &prev_ind_ts_q0);
        if (out_h_nextn_next) {
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy ch = { eng->off_res_hc, eng->rb_h_nextn_off, (uint64_t)hc_dim * 4ULL };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->rb_slab.buffer, 1U, &ch);
        }
        const bool use_pruned_draft = (out_logits != NULL) && (hp->vocab_size >= 248080U) &&
                                      !(token >= 96000 && token < 248040);
        if (out_logits) {
            const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);
            cmd_hc_mix(eng, cmd, eng->bda_res_hc, eng->mtp_hc_head_norm, NULL,
                       &eng->mtp_hc_head_down, &eng->mtp_hc_head_up, eng->bda_cur,
                       lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            if (use_pruned_draft) {
                /* Lossless pruned draft head: 0..95,999 (full Qwen4 Latin/code block) + specials 248040..248079.
                 * Trunk verify still runs full 248,320 vocab; multilingual/CJK tokens auto-fallback to full. */
                cmd_matvec_rows(eng, cmd, &eng->output_weight, 0U, 96000U,
                                eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                                eng->rb_logits_bda, 1U, 0U, 1.0f);
                cmd_matvec_rows(eng, cmd, &eng->output_weight, 248040U, 40U,
                                eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                                eng->rb_logits_bda + 248040ULL * 4ULL, 1U, 0U, 1.0f);
            } else {
                cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->rb_logits_bda, 1U, 0U, 1.0f);
            }
        }
        uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, vh);
        finish_open_promo_gpu(eng);
        reap_flush_pending(eng);
        collect_prev_moe_ts(eng, has_prev_moe_ts, prev_moe_ts_pairs, has_prev_ind_ts, prev_ind_ts_q0);

        if (out_h_nextn_next) memcpy(out_h_nextn_next, eng->rb_h_nextn, (size_t)hc_dim * sizeof(float));
        if (out_logits) {
            if (use_pruned_draft) {
                memcpy(out_logits, eng->rb_logits, 96000U * sizeof(float));
                for (uint32_t v = 96000U; v < 248040U; ++v) out_logits[v] = -1e30f;
                memcpy(out_logits + 248040U, eng->rb_logits + 248040U, 40U * sizeof(float));
                for (uint32_t v = 248080U; v < hp->vocab_size; ++v) out_logits[v] = -1e30f;
            } else {
                memcpy(out_logits, eng->rb_logits, (size_t)hp->vocab_size * sizeof(float));
            }
        }
    } else {
        flush_open_cmd(eng);
    }

    eng->mtp_pos++;
    double elapsed = now_ms(eng) - t0;
    eng->prof_mtp_ms += elapsed;
    eng->decode_ms   += elapsed;
    return 0;
}

static int32_t vtrim_find_id(const uint32_t *ids, uint32_t n, uint32_t tok) {
    uint32_t lo = 0U, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1U);
        uint32_t v = ids[mid];
        if (v == tok) return (int32_t)mid;
        if (v < tok) lo = mid + 1U;
        else hi = mid;
    }
    return -1;
}

static uint64_t prep_vtrim_pen_bits(
    sc_engine_t                   *eng,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    uint32_t                       n_extra,
    bool                          *out_has_pen
) {
    const bool has_pen = sp && ((sp->repeat_penalty > 1.0f) || (sp->presence_penalty > 0.0f));
    if (out_has_pen) *out_has_pen = has_pen;
    if (!has_pen || !eng->bar_pen_bits_ptr || (!pen_bits && n_extra == 0U)) return 0ULL;
    const uint32_t vn = eng->df2_vtrim_n;
    const uint32_t vt_words = (vn + 31U) >> 5U;
    memset(eng->bar_pen_bits_ptr, 0, (size_t)vt_words * sizeof(uint32_t));
    if (pen_bits) {
        for (uint32_t i = 0U; i < vn; ++i) {
            uint32_t orig = eng->df2_vtrim_ids[i];
            if ((pen_bits[orig >> 5U] >> (orig & 31U)) & 1U) {
                eng->bar_pen_bits_ptr[i >> 5U] |= (1U << (i & 31U));
            }
        }
    }
    if (n_extra > 0U && pen_extra) {
        for (uint32_t k = 0U; k < n_extra; ++k) {
            if (pen_extra[k] < 0) continue;
            int32_t ci = vtrim_find_id(eng->df2_vtrim_ids, vn, (uint32_t)pen_extra[k]);
            if (ci >= 0) eng->bar_pen_bits_ptr[(uint32_t)ci >> 5U] |= (1U << ((uint32_t)ci & 31U));
        }
    }
    return eng->bar_pen_bits_bda;
}

int sc_engine_mtp_step_greedy_top3_margin(
    sc_engine_t *eng,
    int32_t      token,
    uint32_t     step_idx,
    uint32_t     h_select_idx,
    int32_t      out_top3_ids[3],
    float       *out_margin
) {
    if (!eng || !eng->has_mtp || !out_top3_ids || !eng->mtp_enorm_bda || !eng->mtp_hnorm_bda) return -1;
    if (eng->mtp_pos >= eng->max_ctx) return -2;
    if (!ensure_kv_capacity(eng, eng->mtp_pos + 1U)) return -2;
    if (step_idx == 0U && h_select_idx >= SC_SPEC_MAX_VERIFY_M) return -1;

    if (!eng->in_mtp_draft) {
        eng->mtp_draft_base = eng->mtp_pos;
        eng->in_mtp_draft   = true;
    }
    eng->pending_ffn_combine = false;

    double t0 = now_ms(eng);
    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D       = hp->hidden_size;
    const uint32_t hc      = hp->hc_count;
    const uint32_t hc_dim  = hc * D;
    const uint32_t il      = hp->n_layers - 1U;

    /* 1. Fetch ONLY emb[2048] (8 KB) into coherent BAR -> GPU enorm+hnorm+concat -> eh_proj */
    if (!fetch_token_embeddings(eng, &token, 1U, eng->bar_mtp_cat_ptr)) return -3;

    VkDeviceAddress h_src = (step_idx == 0U)
        ? (eng->bda_mtp_h_trunk + (uint64_t)h_select_idx * hc_dim * 4ULL)
        : (eng->bda_mtp_h_saved + (uint64_t)((step_idx - 1U) & 1U) * hc_dim * 4ULL);

    VkCommandBuffer cmd = comp_begin(eng);
    cmd_ts_reset_begin(eng, cmd, 16U);
    cmd_barrier_host_to_gpu(cmd);
    pc_argmax_t pcat = {
        .a_bda = eng->bar_mtp_cat_bda, .b_bda = h_src,
        .c_bda = eng->mtp_enorm_bda,   .d_bda = eng->mtp_hnorm_bda,
        .e_bda = eng->bda_mtp_cat,
        .vocab = 0U, .r0_len = D, .r1_start = hc, .r1_len = 0U, .mode = 2U, .eps = hp->rms_eps
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_argmax, &pcat, 1U, 1U, 1U);
    sc_vk_cmd_barrier_compute(cmd);
    cmd_matvec(eng, cmd, &eng->mtp_eh_proj, eng->bda_mtp_cat, 0ULL, eng->bda_res_hc, hc, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    eng->open_cmd            = cmd;
    eng->open_cmd_has_moe_ts = false;
    eng->open_moe_ts_pairs   = 0U;

    /* 2. Run blk.40 (MTP QSA + MoE Class C) */
    int rc = run_gpu_layer(eng, il, eng->mtp_pos, 1U, false, 0ULL, NULL, NULL, false, 0U, 0U);
    if (rc != 0) { flush_open_cmd(eng); return rc; }

    /* 3. Save h_nextn_next on GPU + MTP head mix + pruned/full output.weight + GPU argmax (4 B readback!) */
    bool has_prev_moe_ts = false, has_prev_ind_ts = false;
    uint32_t prev_moe_ts_pairs = 0U, prev_ind_ts_q0 = 0U;
    cmd = take_or_begin_cmd(eng, &has_prev_moe_ts, &prev_moe_ts_pairs, &has_prev_ind_ts, &prev_ind_ts_q0);
    sc_vk_cmd_barrier_compute_to_transfer(cmd);
    VkBufferCopy ch = {
        eng->off_res_hc,
        eng->off_mtp_h_saved + (uint64_t)(step_idx & 1U) * hc_dim * 4ULL,
        (uint64_t)hc_dim * 4ULL
    };
    vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &ch);

    const bool force_full_v = (getenv("SC_MTP_FULL_VOCAB") && getenv("SC_MTP_FULL_VOCAB")[0] == '1');
    const bool use_vtrim = !force_full_v && !(getenv("SC_MTP_NO_VTRIM") && getenv("SC_MTP_NO_VTRIM")[0] == '1') &&
                           (eng->df2_vtrim_mat.bda != 0ULL && eng->df2_vtrim_mat.type == SC_TYPE_Q4_K &&
                            eng->df2_vtrim_ids != NULL && eng->df2_vtrim_n >= 256U &&
                            lm_head_supports_fused_argmax(eng->output_weight.type) &&
                            token >= 0 && vtrim_find_id(eng->df2_vtrim_ids, eng->df2_vtrim_n, (uint32_t)token) >= 0);
    const bool use_pruned_draft = !force_full_v && !use_vtrim && (hp->vocab_size >= 248080U) && !(token >= 96000 && token < 248040);
    const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);
    cmd_hc_mix(eng, cmd, eng->bda_res_hc, eng->mtp_hc_head_norm, NULL,
               &eng->mtp_hc_head_down, &eng->mtp_hc_head_up, eng->bda_cur,
               lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, 1U);
    sc_vk_cmd_barrier_compute(cmd);
    if (out_margin) {
        eng->rb_argmax_vals[0]                    = 0.0f;
        eng->rb_argmax_vals[SC_SPEC_MAX_VERIFY_M] = 0.0f;
    }
    if (use_vtrim) {
        if (out_margin) {
            cmd_lm_head_argmax_q4k_margin(eng, cmd, &eng->df2_vtrim_mat, eng->bda_cur_q8, 1U,
                                          eng->df2_vtrim_n, 0U, 0U, false);
        } else {
            cmd_lm_head_argmax_q4k(eng, cmd, &eng->df2_vtrim_mat, eng->bda_cur_q8, 1U,
                                   eng->df2_vtrim_n, 0U, 0U);
        }
    } else if (lm_head_supports_fused_argmax(eng->output_weight.type)) {
        if (out_margin) {
            cmd_lm_head_argmax_q4k_margin(eng, cmd, &eng->output_weight, eng->bda_cur_q8, 1U,
                                          use_pruned_draft ? 96000U : hp->vocab_size,
                                          use_pruned_draft ? 248040U : 0U,
                                          use_pruned_draft ? 40U : 0U, false);
        } else {
            cmd_lm_head_argmax_q4k(eng, cmd, &eng->output_weight, eng->bda_cur_q8, 1U,
                                   use_pruned_draft ? 96000U : hp->vocab_size,
                                   use_pruned_draft ? 248040U : 0U,
                                   use_pruned_draft ? 40U : 0U);
        }
    } else {
        if (use_pruned_draft) {
            cmd_matvec_rows(eng, cmd, &eng->output_weight, 0U, 96000U,
                            eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                            eng->rb_logits_bda, 1U, 0U, 1.0f);
            cmd_matvec_rows(eng, cmd, &eng->output_weight, 248040U, 40U,
                            eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                            eng->rb_logits_bda + 248040ULL * 4ULL, 1U, 0U, 1.0f);
        } else {
            cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->rb_logits_bda, 1U, 0U, 1.0f);
        }
        if (out_margin) {
            cmd_argmax_logits_margin(eng, cmd, 1U, hp->vocab_size,
                                     use_pruned_draft ? 96000U : hp->vocab_size,
                                     use_pruned_draft ? 248040U : 0U,
                                     use_pruned_draft ? 40U : 0U);
        } else {
            cmd_argmax_logits(eng, cmd, 1U, hp->vocab_size,
                              use_pruned_draft ? 96000U : hp->vocab_size,
                              use_pruned_draft ? 248040U : 0U,
                              use_pruned_draft ? 40U : 0U);
        }
    }

    uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
    comp_wait(eng, vh);
    finish_open_promo_gpu(eng);
    collect_prev_moe_ts(eng, has_prev_moe_ts, prev_moe_ts_pairs, has_prev_ind_ts, prev_ind_ts_q0);

    memcpy(out_top3_ids, eng->rb_argmax, 3U * sizeof(int32_t));
    if (use_vtrim) {
        for (uint32_t j = 0U; j < 3U; ++j) {
            int32_t ci = out_top3_ids[j];
            if (ci >= 0 && (uint32_t)ci < eng->df2_vtrim_n) out_top3_ids[j] = (int32_t)eng->df2_vtrim_ids[ci];
        }
    }
    if (out_margin) {
        float m = eng->rb_argmax_vals[0] - eng->rb_argmax_vals[SC_SPEC_MAX_VERIFY_M];
        *out_margin = (m > 0.0f) ? m : 0.0f;
    }
    eng->mtp_pos++;
    double elapsed = now_ms(eng) - t0;
    eng->prof_mtp_ms += elapsed;
    eng->decode_ms   += elapsed;
    return 0;
}

int sc_engine_mtp_step_greedy_top3(
    sc_engine_t *eng,
    int32_t      token,
    uint32_t     step_idx,
    uint32_t     h_select_idx,
    int32_t      out_top3_ids[3]
) {
    return sc_engine_mtp_step_greedy_top3_margin(eng, token, step_idx, h_select_idx, out_top3_ids, NULL);
}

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
) {
    if (!eng || !eng->has_mtp || !sp || !out_row || !eng->mtp_enorm_bda || !eng->mtp_hnorm_bda) return -1;
    if (sp->top_k <= 0 || (uint32_t)sp->top_k > SC_GPU_TOPK_MAX) return -1;
    if (eng->mtp_pos >= eng->max_ctx) return -2;
    if (!ensure_kv_capacity(eng, eng->mtp_pos + 1U)) return -2;
    if (step_idx == 0U && h_select_idx >= SC_SPEC_MAX_VERIFY_M) return -1;

    if (!eng->in_mtp_draft) {
        eng->mtp_draft_base = eng->mtp_pos;
        eng->in_mtp_draft   = true;
    }
    eng->pending_ffn_combine = false;

    double t0 = now_ms(eng);
    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D       = hp->hidden_size;
    const uint32_t hc      = hp->hc_count;
    const uint32_t hc_dim  = hc * D;
    const uint32_t il      = hp->n_layers - 1U;

    if (!fetch_token_embeddings(eng, &token, 1U, eng->bar_mtp_cat_ptr)) return -3;

    VkDeviceAddress h_src = (step_idx == 0U)
        ? (eng->bda_mtp_h_trunk + (uint64_t)h_select_idx * hc_dim * 4ULL)
        : (eng->bda_mtp_h_saved + (uint64_t)((step_idx - 1U) & 1U) * hc_dim * 4ULL);

    VkCommandBuffer cmd = comp_begin(eng);
    cmd_ts_reset_begin(eng, cmd, 16U);
    cmd_barrier_host_to_gpu(cmd);
    pc_argmax_t pcat = {
        .a_bda = eng->bar_mtp_cat_bda, .b_bda = h_src,
        .c_bda = eng->mtp_enorm_bda,   .d_bda = eng->mtp_hnorm_bda,
        .e_bda = eng->bda_mtp_cat,
        .vocab = 0U, .r0_len = D, .r1_start = hc, .r1_len = 0U, .mode = 2U, .eps = hp->rms_eps
    };
    sc_vk_cmd_dispatch(cmd, &eng->p_argmax, &pcat, 1U, 1U, 1U);
    sc_vk_cmd_barrier_compute(cmd);
    cmd_matvec(eng, cmd, &eng->mtp_eh_proj, eng->bda_mtp_cat, 0ULL, eng->bda_res_hc, hc, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    eng->open_cmd            = cmd;
    eng->open_cmd_has_moe_ts = false;
    eng->open_moe_ts_pairs   = 0U;

    int rc = run_gpu_layer(eng, il, eng->mtp_pos, 1U, false, 0ULL, NULL, NULL, false, 0U, 0U);
    if (rc != 0) { flush_open_cmd(eng); return rc; }

    bool has_prev_moe_ts = false, has_prev_ind_ts = false;
    uint32_t prev_moe_ts_pairs = 0U, prev_ind_ts_q0 = 0U;
    cmd = take_or_begin_cmd(eng, &has_prev_moe_ts, &prev_moe_ts_pairs, &has_prev_ind_ts, &prev_ind_ts_q0);
    sc_vk_cmd_barrier_compute_to_transfer(cmd);
    VkBufferCopy ch = {
        eng->off_res_hc,
        eng->off_mtp_h_saved + (uint64_t)(step_idx & 1U) * hc_dim * 4ULL,
        (uint64_t)hc_dim * 4ULL
    };
    vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->scratch_slab.buffer, 1U, &ch);

    const bool force_full_v = (getenv("SC_MTP_FULL_VOCAB") && getenv("SC_MTP_FULL_VOCAB")[0] == '1');
    const bool use_vtrim = !force_full_v && !(getenv("SC_MTP_NO_VTRIM") && getenv("SC_MTP_NO_VTRIM")[0] == '1') &&
                           (eng->df2_vtrim_mat.bda != 0ULL && eng->df2_vtrim_mat.type == SC_TYPE_Q4_K &&
                            eng->df2_vtrim_ids != NULL && eng->df2_vtrim_n >= 256U &&
                            lm_head_supports_fused_argmax(eng->output_weight.type) &&
                            token >= 0 && vtrim_find_id(eng->df2_vtrim_ids, eng->df2_vtrim_n, (uint32_t)token) >= 0);
    const bool use_pruned_draft = !force_full_v && !use_vtrim && (hp->vocab_size >= 248080U) && !(token >= 96000 && token < 248040);
    const uint32_t r0_len   = use_vtrim ? eng->df2_vtrim_n : (use_pruned_draft ? 96000U : hp->vocab_size);
    const uint32_t r1_start = use_pruned_draft ? 248040U : 0U;
    const uint32_t r1_len   = use_pruned_draft ? 40U     : 0U;
    const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);

    cmd_hc_mix(eng, cmd, eng->bda_res_hc, eng->mtp_hc_head_norm, NULL,
               &eng->mtp_hc_head_down, &eng->mtp_hc_head_up, eng->bda_cur,
               lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, 1U);
    sc_vk_cmd_barrier_compute(cmd);

    bool has_pen = false, has_draft = false;
    int32_t pe[3] = { -1, -1, -1 }, d_ids[4] = { -1, -1, -1, -1 };
    uint64_t pen_bda = 0ULL;
    if (use_vtrim) {
        pen_bda = prep_vtrim_pen_bits(eng, sp, pen_bits, pen_extra, n_extra, &has_pen);
        if (pen_bda != 0ULL) cmd_barrier_host_to_gpu(cmd);
        cmd_lm_head_topk_q4k(eng, cmd, &eng->df2_vtrim_mat, eng->bda_cur_q8, 1U,
                             r0_len, 0U, 0U, sp, pen_bda, pe, d_ids, false, false);
    } else {
        sc_topk_req_t req = { .sp = sp, .pen_bits = pen_bits, .pen_extra = pen_extra, .out_rows = out_row };
        pen_bda = prep_topk_inputs(eng, NULL, 1U, &req, n_extra, pe, d_ids, &has_pen, &has_draft);
        if (pen_bda != 0ULL) cmd_barrier_host_to_gpu(cmd);
        if (lm_head_supports_fused_argmax(eng->output_weight.type)) {
            cmd_lm_head_topk_q4k(eng, cmd, &eng->output_weight, eng->bda_cur_q8, 1U,
                                 r0_len, r1_start, r1_len, sp, pen_bda, pe, d_ids, false, false);
        } else {
            if (use_pruned_draft) {
                cmd_matvec_rows(eng, cmd, &eng->output_weight, 0U, 96000U,
                                eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                                eng->bda_pf_moe_exp, 1U, 0U, 1.0f);
                cmd_matvec_rows(eng, cmd, &eng->output_weight, 248040U, 40U,
                                eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                                eng->bda_pf_moe_exp + 248040ULL * 4ULL, 1U, 0U, 1.0f);
            } else {
                cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                           eng->bda_pf_moe_exp, 1U, 0U, 1.0f);
            }
            cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, 1U, hp->vocab_size,
                                r0_len, r1_start, r1_len, sp, pen_bda, false, false);
        }
    }

    uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
    comp_wait(eng, vh);
    finish_open_promo_gpu(eng);
    collect_prev_moe_ts(eng, has_prev_moe_ts, prev_moe_ts_pairs, has_prev_ind_ts, prev_ind_ts_q0);

    memcpy(out_row, eng->rb_topk, sizeof(sc_gpu_topk_row_t));
    if (use_vtrim) {
        for (uint32_t c = 0U; c < out_row->k && c < SC_GPU_TOPK_MAX; ++c) {
            int32_t ci = out_row->ids[c];
            if (ci >= 0 && (uint32_t)ci < eng->df2_vtrim_n) out_row->ids[c] = (int32_t)eng->df2_vtrim_ids[ci];
        }
    }
    eng->mtp_pos++;
    double elapsed = now_ms(eng) - t0;
    eng->prof_mtp_ms += elapsed;
    eng->decode_ms   += elapsed;
    return 0;
}

static int self_draft_cache_only_impl(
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
) {
    if (!eng || !out_draft_ids || k_steps == 0U) return -1;
    if (pick_fn && (!sp || sp->top_k <= 0 || (uint32_t)sp->top_k > SC_GPU_TOPK_MAX)) return -1;
    if (eng->ckpt_cap < 1U || eng->ckpt_slab.buffer == VK_NULL_HANDLE) return 0;
    if (eng->pos + k_steps >= eng->max_ctx) return 0;

    double t0 = now_ms(eng);
    flush_open_cmd(eng);
    promo_pool_wait_all(&eng->promo_pool);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);

    if (eng->live_state_slot == 0U && !ensure_live_in_state_slab(eng)) return -2;
    uint64_t src_off = 0ULL, dst_off = 0ULL;
    VkBuffer src_buf = state_slot_buf(eng, eng->live_state_slot, &src_off, NULL);
    VkBuffer dst_buf = state_slot_buf(eng, 0U, &dst_off, NULL);
    if (!copy_buf_on_compute(eng, src_buf, src_off, dst_buf, dst_off, eng->state_slab.size)) {
        return -2;
    }

    const uint32_t pre_pos        = eng->pos;
    const uint64_t pre_decode_tok = eng->decode_tokens;
    const uint32_t pre_kv_len     = eng->kv_len;
    const uint32_t pre_mtp_pos    = eng->mtp_pos;
    const int32_t  pre_ple0       = eng->ple_prev_tok[0];
    const int32_t  pre_ple1       = eng->ple_prev_tok[1];
    const bool     pre_in_mtp     = eng->in_mtp_draft;
    const uint32_t pre_mtp_base   = eng->mtp_draft_base;

    eng->ckpt_count          = 1U;
    eng->ckpt_pos[0]         = pre_pos;
    eng->ckpt_ring_slot[0]   = 0U;
    eng->ckpt_ple_prev[0][0] = pre_ple0;
    eng->ckpt_ple_prev[0][1] = pre_ple1;
    eng->ckpt_pre_pos        = pre_pos;
    eng->ckpt_had_mtp_draft  = false;

    int32_t  local_extra[SC_SPEC_MAX_K * 2U];
    uint32_t cur_extra = 0U;
    if (pick_fn && pen_extra && n_extra > 0U) {
        uint32_t copy_n = (n_extra <= SC_SPEC_MAX_K) ? n_extra : SC_SPEC_MAX_K;
        for (uint32_t i = 0U; i < copy_n; ++i) local_extra[cur_extra++] = pen_extra[i];
    }

    eng->draft_cache_only = true;
    int32_t  cur       = seed_tok;
    uint32_t n_drafted = 0U;
    float    cum_p     = 1.0f;
    float    exp_tok   = 1.0f;
    for (uint32_t j = 0U; j < k_steps; ++j) {
        int32_t next_id = -1;
        float   conf    = 0.0f;
        int     rc      = 0;
        if (pick_fn) {
            sc_gpu_topk_row_t row;
            sc_topk_req_t req = {
                .sp = sp,
                .pen_bits = pen_bits,
                .pen_extra = (cur_extra > 0U) ? local_extra : NULL,
                .out_rows = &row
            };
            rc = forward_chunk_gpu(eng, &cur, 1U, true, false, NULL, NULL, false,
                                   NULL, &req, NULL, false, UINT32_MAX, false, 0U, 0U, 0U);
            if (rc != 0) break;
            next_id = pick_fn(pick_ctx, j, &row, &conf);
            if (next_id < 0) break;
            if (cur_extra < SC_SPEC_MAX_K * 2U) local_extra[cur_extra++] = next_id;
        } else {
            rc = forward_chunk_gpu(eng, &cur, 1U, true, false, NULL, &next_id, false,
                                   NULL, NULL, NULL, false, UINT32_MAX, false, 0U, 0U, 0U);
            if (rc != 0 || next_id < 0) break;
            float margin = eng->rb_argmax_vals[0] - eng->rb_argmax_vals[SC_SPEC_MAX_VERIFY_M];
            if (margin < 0.0f) margin = 0.0f;
            conf = 1.0f / (1.0f + expf(-margin));
        }
        out_draft_ids[n_drafted] = next_id;
        if (out_draft_confs) out_draft_confs[n_drafted] = conf;
        n_drafted++;
        cur = next_id;
        cum_p *= conf;
        exp_tok += cum_p;
        if (evict_penalty > 0.0f && (cum_p * (1.0f + evict_penalty * (float)n_drafted)) <= (evict_penalty * exp_tok)) break;
    }
    eng->draft_cache_only = false;

    int trc = sc_engine_state_truncate(eng, pre_pos);
    eng->kv_len          = pre_kv_len;
    eng->decode_tokens   = pre_decode_tok;
    eng->mtp_pos         = pre_mtp_pos;
    eng->ple_prev_tok[0] = pre_ple0;
    eng->ple_prev_tok[1] = pre_ple1;
    eng->in_mtp_draft    = pre_in_mtp;
    eng->mtp_draft_base  = pre_mtp_base;
    eng->decode_ms      += now_ms(eng) - t0;
    return (trc < 0) ? trc : (int)n_drafted;
}

int sc_engine_self_draft_cache_only(
    sc_engine_t *eng,
    int32_t      seed_tok,
    uint32_t     k_steps,
    float        evict_penalty,
    int32_t     *out_draft_ids,
    float       *out_draft_confs
) {
    return self_draft_cache_only_impl(eng, seed_tok, k_steps, evict_penalty,
                                      NULL, NULL, NULL, 0U, NULL, NULL,
                                      out_draft_ids, out_draft_confs);
}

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
) {
    if (!pick_fn) return -1;
    return self_draft_cache_only_impl(eng, seed_tok, k_steps, evict_penalty,
                                      sp, pen_bits, pen_extra, n_extra, pick_fn, pick_ctx,
                                      out_draft_ids, out_draft_confs);
}

float sc_engine_draft_miss_risk(const sc_engine_t *eng, int32_t token, uint32_t step_idx) {
    (void)token;
    if (!eng || eng->total_expert_lookups == 0ULL) return -1.0f;
    float trunk = eng->step_miss_rate_ema;
    float risk  = (step_idx > 0U)
                ? (0.60f * trunk + 0.25f * eng->last_mtp_miss_rate + 0.15f * eng->last_markov_miss_risk)
                : (0.80f * trunk + 0.20f * eng->last_markov_miss_risk);
    if (risk < 0.0f) risk = 0.0f;
    if (risk > 1.0f) risk = 1.0f;
    return risk;
}

int sc_engine_mtp_step_greedy(
    sc_engine_t *eng,
    int32_t      token,
    uint32_t     step_idx,
    uint32_t     h_select_idx,
    int32_t     *out_argmax_id
) {
    if (!out_argmax_id) return -1;
    int32_t top3[3];
    int rc = sc_engine_mtp_step_greedy_top3(eng, token, step_idx, h_select_idx, top3);
    if (rc == 0) *out_argmax_id = top3[0];
    return rc;
}

/* ---- State Snapshot / Rollback / Truncate ---- */

sc_engine_state_snap_t *sc_engine_state_snap_create(const sc_engine_t *eng) {
    if (!eng) return NULL;
    sc_engine_state_snap_t *s = (sc_engine_state_snap_t *)calloc(1, sizeof(sc_engine_state_snap_t));
    if (!s) return NULL;
    s->state_bytes = (size_t)eng->state_slab.size;
    s->state_host  = VirtualAlloc(NULL, s->state_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!s->state_host) { free(s); return NULL; }
    return s;
}

int sc_engine_state_snap_capture(sc_engine_t *eng, sc_engine_state_snap_t *snap) {
    if (!eng || !snap || snap->state_bytes != (size_t)eng->state_slab.size) return -1;
    flush_open_cmd(eng);
    promo_pool_wait_all(&eng->promo_pool);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);
    markov_drain_unused(eng);

    /* Copy live state slot -> staging_slab -> host VirtualAlloc in <= 64 MiB chunks */
    flush_conv_alt_to_state(eng);
    uint64_t live_off = 0ULL;
    VkBuffer live_buf = state_slot_buf(eng, eng->live_state_slot, &live_off, NULL);
    uint64_t done = 0;
    while (done < eng->state_slab.size) {
        uint64_t chunk = eng->state_slab.size - done;
        if (chunk > SC_UPLOAD_CHUNK_BYTES) chunk = SC_UPLOAD_CHUNK_BYTES;
        if (!copy_buf_on_compute(eng, live_buf, live_off + done,
                                 eng->staging_slab.buffer, 0ULL, chunk)) {
            return -2;
        }
        memcpy((uint8_t *)snap->state_host + done, eng->staging_slab.mapped, (size_t)chunk);
        done += chunk;
    }
    snap->pos             = eng->pos;
    snap->mtp_pos         = eng->mtp_pos;
    snap->kv_f16          = eng->cfg.kv_f16 ? 1U : 0U;
    snap->ple_prev_tok[0] = eng->ple_prev_tok[0];
    snap->ple_prev_tok[1] = eng->ple_prev_tok[1];
    if (eng->pos > 0U && eng->kv_tokens && eng->kv_len >= eng->pos) {
        if (snap->snap_cap < eng->pos) {
            int32_t *nt = (int32_t *)realloc(snap->snap_tokens, (size_t)eng->pos * sizeof(int32_t));
            if (!nt) return -3;
            snap->snap_tokens = nt;
            snap->snap_cap    = eng->pos;
        }
        memcpy(snap->snap_tokens, eng->kv_tokens, (size_t)eng->pos * sizeof(int32_t));
    }
    return 0;
}

int sc_engine_state_snap_restore(sc_engine_t *eng, const sc_engine_state_snap_t *snap) {
    if (!eng || !snap || snap->state_bytes != (size_t)eng->state_slab.size) return -1;
    if (snap->kv_f16 != (eng->cfg.kv_f16 ? 1U : 0U)) return -4;
    if (snap->pos > 0U &&
        (eng->kv_len < snap->pos || !eng->kv_tokens || !snap->snap_tokens ||
         memcmp(eng->kv_tokens, snap->snap_tokens, (size_t)snap->pos * sizeof(int32_t)) != 0)) {
        return -3; /* QSA KV cache was overwritten by another sequence; caller must re-prefill */
    }
    flush_open_cmd(eng);
    promo_pool_wait_all(&eng->promo_pool);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);
    markov_drain_unused(eng);

    /* Fast zero-copy path when GPU live state already sits at exact snapshot position */
    if (eng->pos == snap->pos && eng->mtp_pos == snap->mtp_pos &&
        eng->ple_prev_tok[0] == snap->ple_prev_tok[0] &&
        eng->ple_prev_tok[1] == snap->ple_prev_tok[1]) {
        eng->kv_len       = snap->pos;
        eng->ckpt_count   = 0U;
        eng->in_mtp_draft = false;
        return 0;
    }

    set_live_state_slot(eng, eng->ckpt_cap);
    uint64_t done = 0;
    while (done < eng->state_slab.size) {
        uint64_t chunk = eng->state_slab.size - done;
        if (chunk > SC_UPLOAD_CHUNK_BYTES) chunk = SC_UPLOAD_CHUNK_BYTES;
        memcpy(eng->staging_slab.mapped, (const uint8_t *)snap->state_host + done, (size_t)chunk);
        if (!copy_buf_on_compute(eng, eng->staging_slab.buffer, 0ULL,
                                 eng->state_slab.buffer, done, chunk)) {
            return -2;
        }
        done += chunk;
    }
    eng->pos             = snap->pos;
    eng->mtp_pos         = snap->mtp_pos;
    eng->kv_len          = snap->pos;
    if (eng->df2_loaded) {
        sc_df2_vk_set_kv_pos(&eng->df2, snap->pos);
        if (eng->df2_synced_pos > snap->pos) eng->df2_synced_pos = snap->pos;
        eng->df2_taps_ready = false;
        eng->df2_prep_valid = false;
    }
    eng->ple_prev_tok[0] = snap->ple_prev_tok[0];
    eng->ple_prev_tok[1] = snap->ple_prev_tok[1];
    eng->ckpt_count      = 0U;
    eng->in_mtp_draft    = false;
    memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
    return 0;
}

bool sc_engine_has_checkpoint(const sc_engine_t *eng, uint32_t pos) {
    if (!eng) return false;
    if (pos == eng->pos) return true;
    for (uint32_t c = 0U; c < eng->ckpt_count; ++c) {
        if (eng->ckpt_pos[c] == pos) return true;
    }
    return false;
}

uint32_t sc_engine_ckpt_pre_pos(const sc_engine_t *eng) {
    return eng ? eng->ckpt_pre_pos : 0U;
}

/* Invariant (P8-2A): idx_raw is a 1024-token circular ring; rollback <= 1024 tokens keeps
 * pool tail rows intact. Rollback > 1024 tokens must align new_pos to a pool-4 boundary or re-eval <= 3 tail tokens. */
int sc_engine_state_truncate(sc_engine_t *eng, uint32_t new_pos) {
    if (!eng || new_pos > eng->max_ctx) return -1;
    double t0 = now_ms(eng);
    flush_open_cmd(eng);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);

    uint32_t rolled_back = (eng->pos > new_pos) ? (eng->pos - new_pos) : 0U;

    if (new_pos != eng->pos) {
        uint32_t found = UINT32_MAX;
        for (uint32_t c = 0U; c < eng->ckpt_count; ++c) {
            if (eng->ckpt_pos[c] == new_pos) { found = c; break; }
        }
        if (found != UINT32_MAX && eng->ckpt_slab.buffer != VK_NULL_HANDLE) {
            const bool need_rp = (eng->dn_replay_valid && found >= 1U && found < eng->dn_replay_n_save &&
                                  eng->dn_replay_slab.buffer != VK_NULL_HANDLE && eng->n_recr > 0U);
            if (eng->slim_ckpt && need_rp) {
                /* INF-2: replay directly ckpt[0] -> state_slab to skip next-step 63 MiB restore copy */
                set_live_state_slot(eng, eng->ckpt_cap);
            } else {
                /* Zero-copy O(1) slot swap: promote ckpt_ring_slot[found] directly as live state! */
                set_live_state_slot(eng, eng->ckpt_ring_slot[found]);
            }
            if (need_rp) {
                VkDeviceAddress ck0_bda = 0ULL;
                (void)state_slot_buf(eng, 0U, NULL, &ck0_bda);
                VkCommandBuffer rcmd = comp_begin(eng);
                if (eng->slim_ckpt && eng->state_ple_bytes > 0U) {
                    VkBufferCopy c_ple = {
                        eng->ckpt_ple_extra_off + (uint64_t)(found - 1U) * eng->state_ple_bytes,
                        eng->ple_hist_off,
                        eng->state_ple_bytes
                    };
                    vkCmdCopyBuffer(rcmd, eng->ckpt_slab.buffer, eng->state_slab.buffer, 1U, &c_ple);
                }
                for (uint32_t r = 0U; r < eng->n_recr; ++r) {
                    const sc_gpu_recr_t *rs = &eng->recr[r];
                    pc_deltanet_ckpt_t rp = {
                        .state_bda    = rs->ssm_bda,
                        .M            = found,
                        .mode         = 3U,
                        .eps          = eng->hp.rms_eps,
                        .n_k_heads    = eng->hp.ssm_group_count,
                        .ckpt_bda     = ck0_bda + rs->ssm_off,
                        .n_save       = 1U,
                        .conv_rel_off = (int32_t)((int64_t)rs->conv_off - (int64_t)rs->ssm_off),
                        .replay_bda   = eng->dn_replay_slab.bda + (uint64_t)r * eng->dn_replay_layer_stride
                    };
                    sc_vk_cmd_dispatch(rcmd, &eng->p_deltanet_ckpt_m8, &rp, eng->hp.ssm_time_step_rank, 1U, 1U);
                }
                if (eng->slim_ckpt && eng->state_ple_bytes > 0U) {
                    sc_vk_cmd_barrier_transfer_to_compute(rcmd);
                }
                sc_vk_cmd_barrier_compute(rcmd);
                uint64_t rv = comp_submit(eng, rcmd, VK_NULL_HANDLE, 0);
                comp_wait(eng, rv);
            }
            memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
            eng->pos             = new_pos;
            eng->ple_prev_tok[0] = eng->ckpt_ple_prev[found][0];
            eng->ple_prev_tok[1] = eng->ckpt_ple_prev[found][1];
            if (eng->ckpt_had_mtp_draft) {
                uint32_t accepted = (new_pos > eng->ckpt_pre_pos) ? (new_pos - eng->ckpt_pre_pos - 1U) : 0U;
                eng->mtp_pos = eng->ckpt_mtp_base + accepted;
            } else if (eng->mtp_pos > new_pos) {
                eng->mtp_pos = new_pos;
            }
        } else {
            eng->pos = new_pos;
            if (eng->mtp_pos > new_pos) eng->mtp_pos = new_pos;
        }
    }
    if (eng->mtp_pos > new_pos) eng->mtp_pos = new_pos;

    if (eng->kv_len > new_pos) eng->kv_len = new_pos;
    if (eng->df2_loaded) {
        sc_df2_vk_set_kv_pos(&eng->df2, new_pos);
        if (eng->df2_synced_pos > new_pos) eng->df2_synced_pos = new_pos;
    }
    eng->ckpt_count = 0U;
    eng->dn_replay_valid = false;
    eng->dn_replay_n_save = 0U;
    if (rolled_back > 0U) {
        if (eng->decode_tokens >= rolled_back) eng->decode_tokens -= rolled_back;
        else eng->decode_tokens = 0U;
    }
    eng->decode_ms += now_ms(eng) - t0;
    return 0;
}

void sc_engine_state_snap_free(sc_engine_state_snap_t *snap) {
    if (!snap) return;
    if (snap->state_host) VirtualFree(snap->state_host, 0, MEM_RELEASE);
    free(snap->snap_tokens);
    free(snap);
}

/* ---- P8-7C: Persistent Full-State Prefix Cache (Disk, 0 extra resident RAM) ---- */

#define SC_PREFIX_MAGIC   0x52504353U /* "SCPR" */
#define SC_PREFIX_VERSION 1U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
    uint32_t mtp_pos;
    int32_t  ple_prev_tok[2];
    uint32_t n_qsa;
    uint32_t n_recr;
    uint32_t n_heads_kv;
    uint32_t key_length;
    uint32_t idx_key_length;
    uint32_t kv_f16;
    uint32_t kv_head_bytes;
    uint32_t idx_raw_ring;
    uint32_t n_pools;
    uint32_t pad0;
    uint64_t state_bytes;
    uint64_t kv_tok_bytes;
    uint64_t idx_raw_bytes;
    uint64_t idx_pool_bytes;
    uint64_t payload_fnv64;
} sc_prefix_file_hdr_t;

static uint64_t prefix_fnv64_update(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool prefix_write_all(HANDLE hf, const void *buf, uint64_t n, uint64_t *fnv) {
    const uint8_t *p = (const uint8_t *)buf;
    if (fnv) *fnv = prefix_fnv64_update(*fnv, p, (size_t)n);
    uint64_t done = 0;
    while (done < n) {
        DWORD chunk = (DWORD)((n - done > (1ULL << 26)) ? (1ULL << 26) : (n - done));
        DWORD wr = 0;
        if (!WriteFile(hf, p + done, chunk, &wr, NULL) || wr != chunk) return false;
        done += wr;
    }
    return true;
}

static bool prefix_read_all(HANDLE hf, void *buf, uint64_t n, uint64_t *fnv) {
    uint8_t *p = (uint8_t *)buf;
    uint64_t done = 0;
    while (done < n) {
        DWORD chunk = (DWORD)((n - done > (1ULL << 26)) ? (1ULL << 26) : (n - done));
        DWORD rd = 0;
        if (!ReadFile(hf, p + done, chunk, &rd, NULL) || rd != chunk) return false;
        done += rd;
    }
    if (fnv) *fnv = prefix_fnv64_update(*fnv, p, (size_t)n);
    return true;
}

static void prefix_kv_chunk_loc(const sc_engine_t *eng, uint32_t j, uint32_t c, bool is_v,
                                VkBuffer *out_buf, uint64_t *out_off) {
    const sc_gpu_qsa_t *q = &eng->qsa[j];
    if (c < eng->kv_init_chunks) {
        *out_buf = q->buf;
        *out_off = (is_v ? q->v_off : q->k_off) + (uint64_t)c * eng->kv_chunk_layer_bytes;
    } else if (eng->kv_chunk_borrowed[c]) {
        uint16_t sid = eng->kv_chunk_slab_id[c];
        *out_buf = eng->t1a_slabs[SC_POOL_A][sid].buffer;
        *out_off = ((uint64_t)j * 2ULL + (is_v ? 1ULL : 0ULL)) * eng->kv_chunk_layer_bytes;
    } else {
        *out_buf = eng->kv_extra_slabs[c].buffer;
        *out_off = ((uint64_t)j * 2ULL + (is_v ? 1ULL : 0ULL)) * eng->kv_chunk_layer_bytes;
    }
}

static bool prefix_dump_gpu(sc_engine_t *eng, HANDLE hf, VkBuffer src, uint64_t src_off,
                            uint64_t n_bytes, uint64_t *fnv) {
    uint64_t done = 0;
    while (done < n_bytes) {
        uint64_t chunk = n_bytes - done;
        if (chunk > SC_UPLOAD_CHUNK_BYTES) chunk = SC_UPLOAD_CHUNK_BYTES;
        if (!copy_buf_on_compute(eng, src, src_off + done, eng->staging_slab.buffer, 0ULL, chunk)) return false;
        if (!prefix_write_all(hf, eng->staging_slab.mapped, chunk, fnv)) return false;
        done += chunk;
    }
    return true;
}

static bool prefix_load_gpu(sc_engine_t *eng, HANDLE hf, VkBuffer dst, uint64_t dst_off,
                            uint64_t n_bytes, uint64_t *fnv) {
    uint64_t done = 0;
    while (done < n_bytes) {
        uint64_t chunk = n_bytes - done;
        if (chunk > SC_UPLOAD_CHUNK_BYTES) chunk = SC_UPLOAD_CHUNK_BYTES;
        if (!prefix_read_all(hf, eng->staging_slab.mapped, chunk, fnv)) return false;
        if (!copy_buf_on_compute(eng, eng->staging_slab.buffer, 0ULL, dst, dst_off + done, chunk)) return false;
        done += chunk;
    }
    return true;
}

int sc_engine_prefix_save_file(sc_engine_t *eng, const char *path) {
    if (!eng || !path || !path[0]) return -1;
    if (eng->pos == 0U || !eng->kv_tokens || eng->kv_len < eng->pos) return -1;

    flush_open_cmd(eng);
    promo_pool_wait_all(&eng->promo_pool);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);
    markov_drain_unused(eng);
    flush_conv_alt_to_state(eng);

    const sc_hparams_t *hp = &eng->hp;
    const uint32_t pos = eng->pos;
    const uint32_t chunk_tok = (eng->n_kv_chunks == 1U) ? eng->max_ctx : SC_KV_CHUNK_TOK;
    const uint32_t n_pools = pos / 4U;
    const uint64_t kv_tok_bytes   = (uint64_t)pos * sizeof(int32_t);
    const uint64_t idx_raw_bytes  = (uint64_t)SC_IDX_RAW_RING * hp->idx_key_length * 4ULL;
    const uint64_t idx_pool_bytes = (uint64_t)n_pools * hp->idx_key_length * 2ULL;

    char tmp_path[MAX_PATH];
    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path) >= (int)sizeof(tmp_path)) return -2;

    HANDLE hf = CreateFileA(tmp_path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hf == INVALID_HANDLE_VALUE) return -3;

    sc_prefix_file_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = SC_PREFIX_MAGIC;
    hdr.version        = SC_PREFIX_VERSION;
    hdr.pos            = pos;
    hdr.mtp_pos        = eng->mtp_pos;
    hdr.ple_prev_tok[0]= eng->ple_prev_tok[0];
    hdr.ple_prev_tok[1]= eng->ple_prev_tok[1];
    hdr.n_qsa          = eng->n_qsa;
    hdr.n_recr         = eng->n_recr;
    hdr.n_heads_kv     = hp->n_heads_kv;
    hdr.key_length     = hp->key_length;
    hdr.idx_key_length = hp->idx_key_length;
    hdr.kv_f16         = eng->cfg.kv_f16 ? 1U : 0U;
    hdr.kv_head_bytes  = (eng->n_qsa > 0U) ? eng->qsa[0].kv_head_bytes : 0U;
    hdr.idx_raw_ring   = SC_IDX_RAW_RING;
    hdr.n_pools        = n_pools;
    hdr.state_bytes    = eng->state_slab.size;
    hdr.kv_tok_bytes   = kv_tok_bytes;
    hdr.idx_raw_bytes  = idx_raw_bytes;
    hdr.idx_pool_bytes = idx_pool_bytes;

    DWORD wr = 0;
    if (!WriteFile(hf, &hdr, sizeof(hdr), &wr, NULL) || wr != sizeof(hdr)) goto fail;

    uint64_t fnv = 14695981039346656037ULL;
    if (!prefix_write_all(hf, eng->kv_tokens, kv_tok_bytes, &fnv)) goto fail;

    uint64_t live_off = 0ULL;
    VkBuffer live_buf = state_slot_buf(eng, eng->live_state_slot, &live_off, NULL);
    if (!prefix_dump_gpu(eng, hf, live_buf, live_off, eng->state_slab.size, &fnv)) goto fail;

    for (uint32_t j = 0U; j < eng->n_qsa; ++j) {
        const sc_gpu_qsa_t *q = &eng->qsa[j];
        uint32_t rem = pos, c = 0U;
        while (rem > 0U && c < eng->kv_alloc_chunks) {
            uint32_t ct = (rem > chunk_tok) ? chunk_tok : rem;
            uint64_t cb = (uint64_t)ct * hp->n_heads_kv * q->kv_head_bytes;
            VkBuffer kb = VK_NULL_HANDLE, vb = VK_NULL_HANDLE;
            uint64_t ko = 0ULL, vo = 0ULL;
            prefix_kv_chunk_loc(eng, j, c, false, &kb, &ko);
            prefix_kv_chunk_loc(eng, j, c, true,  &vb, &vo);
            if (!prefix_dump_gpu(eng, hf, kb, ko, cb, &fnv)) goto fail;
            if (!prefix_dump_gpu(eng, hf, vb, vo, cb, &fnv)) goto fail;
            rem -= ct;
            c++;
        }
        if (rem > 0U) goto fail;
        if (!prefix_dump_gpu(eng, hf, q->buf, q->idx_raw_off, idx_raw_bytes, &fnv)) goto fail;
        if (idx_pool_bytes > 0ULL && !prefix_dump_gpu(eng, hf, q->buf, q->idx_pool_off, idx_pool_bytes, &fnv)) goto fail;
    }

    hdr.payload_fnv64 = fnv;
    LARGE_INTEGER z = { 0 };
    if (!SetFilePointerEx(hf, z, NULL, FILE_BEGIN)) goto fail;
    if (!WriteFile(hf, &hdr, sizeof(hdr), &wr, NULL) || wr != sizeof(hdr)) goto fail;
    CloseHandle(hf);
    if (!MoveFileExA(tmp_path, path, MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileA(tmp_path);
        return -5;
    }
    return 0;

fail:
    CloseHandle(hf);
    DeleteFileA(tmp_path);
    return -4;
}

int sc_engine_prefix_load_file(sc_engine_t *eng, const char *path,
                               const int32_t *prompt_tokens, uint32_t n_prompt,
                               uint32_t *out_restored_pos) {
    if (out_restored_pos) *out_restored_pos = 0U;
    if (!eng || !path || !path[0] || !prompt_tokens || n_prompt < 2U) return -1;

    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hf == INVALID_HANDLE_VALUE) return -2;

    sc_prefix_file_hdr_t hdr;
    DWORD rd = 0;
    const sc_hparams_t *hp = &eng->hp;
    int32_t *toks = NULL;
    int rc = -3;
    if (!ReadFile(hf, &hdr, sizeof(hdr), &rd, NULL) || rd != sizeof(hdr)) goto done;
    if (hdr.magic != SC_PREFIX_MAGIC || hdr.version != SC_PREFIX_VERSION) goto done;
    if (hdr.pos == 0U || hdr.pos >= n_prompt || hdr.pos > eng->max_ctx) goto done;
    if (hdr.n_qsa != eng->n_qsa || hdr.n_recr != eng->n_recr ||
        hdr.n_heads_kv != hp->n_heads_kv || hdr.key_length != hp->key_length ||
        hdr.idx_key_length != hp->idx_key_length ||
        hdr.kv_f16 != (eng->cfg.kv_f16 ? 1U : 0U) ||
        hdr.idx_raw_ring != SC_IDX_RAW_RING ||
        hdr.state_bytes != eng->state_slab.size ||
        hdr.kv_tok_bytes != (uint64_t)hdr.pos * sizeof(int32_t) ||
        hdr.n_pools != hdr.pos / 4U ||
        hdr.idx_raw_bytes != (uint64_t)SC_IDX_RAW_RING * hp->idx_key_length * 4ULL ||
        hdr.idx_pool_bytes != (uint64_t)hdr.n_pools * hp->idx_key_length * 2ULL) {
        goto done;
    }
    if (eng->n_qsa > 0U && hdr.kv_head_bytes != eng->qsa[0].kv_head_bytes) goto done;

    toks = (int32_t *)malloc((size_t)hdr.kv_tok_bytes);
    if (!toks) { rc = -4; goto done; }
    uint64_t fnv = 14695981039346656037ULL;
    if (!prefix_read_all(hf, toks, hdr.kv_tok_bytes, &fnv)) goto done;
    if (memcmp(toks, prompt_tokens, (size_t)hdr.kv_tok_bytes) != 0) { rc = 1; goto done; } /* prefix mismatch */

    if (!ensure_kv_capacity(eng, hdr.pos)) { rc = -5; goto done; }
    flush_open_cmd(eng);
    promo_pool_wait_all(&eng->promo_pool);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);
    markov_drain_unused(eng);

    set_live_state_slot(eng, eng->ckpt_cap);
    if (!prefix_load_gpu(eng, hf, eng->state_slab.buffer, 0ULL, eng->state_slab.size, &fnv)) {
        rc = -6;
        goto fail_corrupt;
    }

    const uint32_t chunk_tok = (eng->n_kv_chunks == 1U) ? eng->max_ctx : SC_KV_CHUNK_TOK;
    for (uint32_t j = 0U; j < eng->n_qsa; ++j) {
        const sc_gpu_qsa_t *q = &eng->qsa[j];
        uint32_t rem = hdr.pos, c = 0U;
        while (rem > 0U && c < eng->kv_alloc_chunks) {
            uint32_t ct = (rem > chunk_tok) ? chunk_tok : rem;
            uint64_t cb = (uint64_t)ct * hp->n_heads_kv * q->kv_head_bytes;
            VkBuffer kb = VK_NULL_HANDLE, vb = VK_NULL_HANDLE;
            uint64_t ko = 0ULL, vo = 0ULL;
            prefix_kv_chunk_loc(eng, j, c, false, &kb, &ko);
            prefix_kv_chunk_loc(eng, j, c, true,  &vb, &vo);
            if (!prefix_load_gpu(eng, hf, kb, ko, cb, &fnv) ||
                !prefix_load_gpu(eng, hf, vb, vo, cb, &fnv)) {
                rc = -6;
                goto fail_corrupt;
            }
            rem -= ct;
            c++;
        }
        if (rem > 0U ||
            !prefix_load_gpu(eng, hf, q->buf, q->idx_raw_off, hdr.idx_raw_bytes, &fnv) ||
            (hdr.idx_pool_bytes > 0ULL && !prefix_load_gpu(eng, hf, q->buf, q->idx_pool_off, hdr.idx_pool_bytes, &fnv))) {
            rc = -6;
            goto fail_corrupt;
        }
    }
    if (fnv != hdr.payload_fnv64) { rc = -7; goto fail_corrupt; }

    memcpy(eng->kv_tokens, toks, (size_t)hdr.kv_tok_bytes);
    eng->pos             = hdr.pos;
    eng->mtp_pos         = hdr.mtp_pos;
    eng->kv_len          = hdr.pos;
    eng->ple_prev_tok[0] = hdr.ple_prev_tok[0];
    eng->ple_prev_tok[1] = hdr.ple_prev_tok[1];
    eng->ckpt_count      = 0U;
    eng->in_mtp_draft    = false;
    memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
    if (out_restored_pos) *out_restored_pos = hdr.pos;
    rc = 0;
    goto done;

fail_corrupt:
    sc_engine_reset_state(eng);
done:
    free(toks);
    CloseHandle(hf);
    return rc;
}

static uint32_t prefix_probe_match_pos(const sc_engine_t *eng, const char *path,
                                       const int32_t *prompt_tokens, uint32_t n_prompt) {
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hf == INVALID_HANDLE_VALUE) return 0U;
    sc_prefix_file_hdr_t hdr;
    DWORD rd = 0;
    const sc_hparams_t *hp = &eng->hp;
    uint32_t match_pos = 0U;
    if (!ReadFile(hf, &hdr, sizeof(hdr), &rd, NULL) || rd != sizeof(hdr)) goto p_done;
    if (hdr.magic != SC_PREFIX_MAGIC || hdr.version != SC_PREFIX_VERSION) goto p_done;
    if (hdr.pos == 0U || hdr.pos >= n_prompt || hdr.pos > eng->max_ctx) goto p_done;
    if (hdr.n_qsa != eng->n_qsa || hdr.n_recr != eng->n_recr ||
        hdr.n_heads_kv != hp->n_heads_kv || hdr.key_length != hp->key_length ||
        hdr.idx_key_length != hp->idx_key_length ||
        hdr.kv_f16 != (eng->cfg.kv_f16 ? 1U : 0U) ||
        hdr.idx_raw_ring != SC_IDX_RAW_RING ||
        hdr.state_bytes != eng->state_slab.size ||
        hdr.kv_tok_bytes != (uint64_t)hdr.pos * sizeof(int32_t) ||
        hdr.n_pools != hdr.pos / 4U ||
        hdr.idx_raw_bytes != (uint64_t)SC_IDX_RAW_RING * hp->idx_key_length * 4ULL ||
        hdr.idx_pool_bytes != (uint64_t)hdr.n_pools * hp->idx_key_length * 2ULL) {
        goto p_done;
    }
    if (eng->n_qsa > 0U && hdr.kv_head_bytes != eng->qsa[0].kv_head_bytes) goto p_done;
    int32_t *toks = (int32_t *)malloc((size_t)hdr.kv_tok_bytes);
    if (!toks) goto p_done;
    uint64_t fnv = 14695981039346656037ULL;
    if (prefix_read_all(hf, toks, hdr.kv_tok_bytes, &fnv) &&
        memcmp(toks, prompt_tokens, (size_t)hdr.kv_tok_bytes) == 0) {
        match_pos = hdr.pos;
    }
    free(toks);
p_done:
    CloseHandle(hf);
    return match_pos;
}

int sc_engine_prefix_load_best(sc_engine_t *eng, const char *base_path,
                               const int32_t *prompt_tokens, uint32_t n_prompt,
                               uint32_t min_pos, uint32_t *out_restored_pos) {
    if (out_restored_pos) *out_restored_pos = 0U;
    if (!eng || !base_path || !base_path[0] || !prompt_tokens || n_prompt < 2U) return -1;
    static const char *k_ext[4] = { "", ".b2", ".b1", ".b0" };
    char paths[4][600];
    uint32_t pos[4] = { 0U, 0U, 0U, 0U };
    uint32_t order[4] = { 0U, 1U, 2U, 3U };
    for (uint32_t i = 0U; i < 4U; ++i) {
        int nw = snprintf(paths[i], sizeof(paths[i]), "%s%s", base_path, k_ext[i]);
        if (nw <= 0 || (size_t)nw >= sizeof(paths[i])) continue;
        uint32_t p = prefix_probe_match_pos(eng, paths[i], prompt_tokens, n_prompt);
        if (p > min_pos) pos[i] = p;
    }
    /* Sort descending by match position so longest valid checkpoint wins, falling back on corrupt files */
    for (uint32_t i = 0U; i < 4U; ++i) {
        for (uint32_t j = i + 1U; j < 4U; ++j) {
            if (pos[order[j]] > pos[order[i]]) {
                uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
        uint32_t idx = order[i];
        if (pos[idx] <= min_pos) break;
        uint32_t restored = 0U;
        if (sc_engine_prefix_load_file(eng, paths[idx], prompt_tokens, n_prompt, &restored) == 0 &&
            restored > min_pos) {
            if (out_restored_pos) *out_restored_pos = restored;
            return 0;
        }
    }
    return 1;
}

/* ---- Accessors & Telemetry ---- */

const sc_hparams_t *sc_engine_hparams(const sc_engine_t *eng) { return eng ? &eng->hp : NULL; }
uint32_t            sc_engine_pos(const sc_engine_t *eng)     { return eng ? eng->pos : 0U; }
uint32_t            sc_engine_mtp_pos(const sc_engine_t *eng) { return eng ? eng->mtp_pos : 0U; }
bool                sc_engine_has_mtp(const sc_engine_t *eng) { return eng ? eng->has_mtp : false; }

void sc_engine_reset_telemetry(sc_engine_t *eng) {
    if (!eng) return;
    sc_cache_reset_stats(eng->cache);
    eng->prefill_tokens          = 0; eng->prefill_ms = 0.0;
    eng->decode_tokens           = 0; eng->decode_ms  = 0.0;
    eng->decode_forwarded_tokens = 0;
    eng->total_expert_lookups = 0;
    eng->experts_pruned       = 0;
    eng->toll_subs            = 0;
    eng->toll_miss_seen       = 0;
    eng->moe_spec_dropped     = 0;
    eng->moe_spec_layers      = 0;
    eng->moe_spec_hits_sum    = 0;
    eng->moe_spec_miss_pre_sum = 0;
    eng->ace_k_sum            = 0;
    eng->ace_k_cnt            = 0;
    eng->markov_pf_submitted  = 0;
    eng->markov_pf_hits       = 0;
    eng->markov_l2_submitted  = 0;
    eng->markov_l2_hits       = 0;
    eng->la_pf_submitted      = 0;
    eng->la_pf_hits           = 0;
    eng->q4la_pf_submitted    = 0;
    eng->q4la_pf_hits         = 0;
    eng->q4la_pf_wasted       = 0;
    eng->mk_gate_win_done     = 0;
    eng->mk_gate_win_hit      = 0;
    eng->mk_gate_obs          = 0;
    eng->mk_gate_hit_ema      = 0.0f;
    eng->mk_gate_probe_sub    = 0;
    eng->mk_gate_pause_left   = 0;
    eng->mk_gate_pause_cur    = 0;
    eng->mk_gate_paused       = false;
    eng->mk_gate_probing      = false;
    eng->mk_gate_pauses       = 0;
    eng->mk_gate_resumes      = 0;
    eng->hobbit_q2k_loads     = 0;
    eng->hobbit_saved_bytes   = 0;
    eng->prof_ple_ms = eng->prof_hc_ms = eng->prof_deltanet_ms = 0.0;
    eng->prof_qsa_ms = eng->prof_router_ms = eng->prof_moe_gpu_ms = 0.0;
    eng->prof_moe_io_ms = eng->prof_lm_head_ms = eng->prof_mtp_ms = 0.0;
    eng->prof_embd_ms = eng->prof_wave_b_gpu_ms = eng->prof_pf_reduce_ms = eng->prof_pf_sync_ms = 0.0;
    eng->prof_df2_ms = eng->prof_df2_blk_ms = eng->prof_df2_lm_ms = eng->prof_df2_sel_ms = 0.0;
    eng->prof_promo_ms = eng->prof_promo_scan_ms = eng->prof_promo_step_a_ms = 0.0;
    eng->prof_promo_gpu_ms = eng->prof_promo_sync_ms = eng->prof_promo_q1_ms = 0.0;
    eng->prof_promo_t1bt2_ms = eng->prof_promo_st_ms = 0.0;
    eng->prof_promo_syncs = eng->prof_promo_t1bt2 = eng->prof_promo_t1at1b = 0ULL;
    eng->prof_promo_sync_gpu_st = eng->prof_promo_sync_t1a_cap = 0ULL;
    eng->prof_promo_sync_t1b_alias = eng->prof_promo_sync_dem_alias = eng->prof_promo_sync_no_st = 0ULL;
    eng->prof_promo_repromo_1b1a = eng->prof_promo_repromo_2b = eng->prof_promo_q1_cnt = 0ULL;
}

void sc_engine_get_telemetry(const sc_engine_t *eng, sc_engine_telemetry_t *out) {
    if (!eng || !out) return;
    memset(out, 0, sizeof(*out));
    sc_cache_stats_t cs;
    sc_cache_get_stats(eng->cache, &cs);
    sc_cache_sizing_t sz;
    sc_cache_get_sizing(eng->cache, &sz);

    uint64_t total_lu = cs.tier1a_hits + cs.tier1b_hits + cs.tier2_hits + cs.nvme_misses;
    if (total_lu > 0ULL) {
        out->tier1a_hit_pct = 100.0 * (double)cs.tier1a_hits / (double)total_lu;
        out->tier1b_hit_pct = 100.0 * (double)cs.tier1b_hits / (double)total_lu;
        out->tier2_hit_pct  = 100.0 * (double)cs.tier2_hits  / (double)total_lu;
        out->nvme_miss_pct  = 100.0 * (double)cs.nvme_misses / (double)total_lu;
    }
    uint64_t tot_toks = eng->prefill_tokens + eng->decode_tokens;
    if (tot_toks > 0ULL) {
        out->nvme_mb_per_tok = ((double)cs.bytes_read_nvme / 1e6) / (double)tot_toks;
    }

    out->prefill_tokens          = eng->prefill_tokens;
    out->decode_tokens           = eng->decode_tokens;
    out->decode_forwarded_tokens = eng->decode_forwarded_tokens;
    out->prefill_ms              = eng->prefill_ms;
    out->decode_ms      = eng->decode_ms;
    out->prefill_tok_s  = (eng->prefill_ms > 0.0) ? ((double)eng->prefill_tokens * 1000.0 / eng->prefill_ms) : 0.0;
    out->decode_tok_s   = (eng->decode_ms  > 0.0) ? ((double)eng->decode_tokens  * 1000.0 / eng->decode_ms)  : 0.0;

    out->total_expert_lookups      = eng->total_expert_lookups;
    out->experts_pruned            = eng->experts_pruned;
    out->ace_avg_k                 = (eng->ace_k_cnt > 0ULL) ? ((double)eng->ace_k_sum / (double)eng->ace_k_cnt) : 0.0;
    out->markov_prefetch_submitted    = eng->markov_pf_submitted;
    out->markov_prefetch_hits         = eng->markov_pf_hits;
    out->lookahead_prefetch_submitted = eng->la_pf_submitted;
    out->lookahead_prefetch_hits      = eng->la_pf_hits;
    out->hobbit_q2k_loads          = eng->hobbit_q2k_loads;
    out->hobbit_saved_mb           = (double)eng->hobbit_saved_bytes / 1e6;

    out->peak_vk_mb   = eng->peak_vk_mb;
    out->peak_host_mb = eng->peak_host_mb;
    /* Total engine footprint = Vulkan slabs (excl. double-counted ext_host) + Tier-2 + runtime */
    double tier2_mb = sz.tier_mib[SC_TIER_2] * 1.048576;
    double df2_host_mb = eng->df2_loaded ? ((double)sc_df2_vk_host_bytes(&eng->df2) / 1e6) : 0.0;
    out->total_mem_gb = (eng->peak_vk_mb + tier2_mb + df2_host_mb + 20.0) / 1000.0;
    out->backbone_mib = eng->backbone_mib;
    out->requant_ms   = eng->requant_ms;

    out->vk_validation_errors   = eng->vk.validation_errors;
    out->vk_validation_warnings = eng->vk.validation_warnings;

    out->prof_ple_ms      = eng->prof_ple_ms;
    out->prof_hc_ms       = eng->prof_hc_ms;
    out->prof_deltanet_ms = eng->prof_deltanet_ms;
    out->prof_qsa_ms      = eng->prof_qsa_ms;
    out->prof_router_ms   = eng->prof_router_ms;
    out->prof_moe_gpu_ms  = eng->prof_moe_gpu_ms;
    out->prof_moe_io_ms   = eng->prof_moe_io_ms;
    out->prof_lm_head_ms    = eng->prof_lm_head_ms;
    out->prof_mtp_ms        = eng->prof_mtp_ms;
    out->prof_embd_ms       = eng->prof_embd_ms;
    out->prof_wave_b_gpu_ms = eng->prof_wave_b_gpu_ms;
    out->prof_pf_reduce_ms  = eng->prof_pf_reduce_ms;
    out->prof_pf_sync_ms    = eng->prof_pf_sync_ms;
    out->prof_df2_ms        = eng->prof_df2_ms;
}

void sc_engine_print_telemetry(const sc_engine_t *eng, FILE *fp) {
    if (!eng || !fp) return;
    sc_engine_telemetry_t t;
    sc_engine_get_telemetry(eng, &t);
    fprintf(fp,
        "\n[scoria telemetry] prefill: %.2f tok/s (%llu tok / %.1f ms) | decode: %.2f tok/s (%llu emitted / %llu fwd / %.1f ms)\n"
        "  cache: T1A %.1f%% | T1B %.1f%% | T2 %.1f%% | NVMe miss %.1f%% (%.2f MB/tok) | pruned=%llu | markov=%llu/%llu",
        t.prefill_tok_s, (unsigned long long)t.prefill_tokens, t.prefill_ms,
        t.decode_tok_s,  (unsigned long long)t.decode_tokens, (unsigned long long)t.decode_forwarded_tokens, t.decode_ms,
        t.tier1a_hit_pct, t.tier1b_hit_pct, t.tier2_hit_pct, t.nvme_miss_pct, t.nvme_mb_per_tok,
        (unsigned long long)t.experts_pruned,
        (unsigned long long)t.markov_prefetch_hits, (unsigned long long)t.markov_prefetch_submitted);
    if (eng->cache) {
        sc_cache_stats_t cs_p;
        sc_cache_get_stats(eng->cache, &cs_p);
        if (cs_p.admit_bypasses > 0ULL) {
            fprintf(fp, " | admit_bypass=%llu", (unsigned long long)cs_p.admit_bypasses);
        }
    }
    if (eng->mk_gate_pauses > 0ULL) {
        fprintf(fp, " (gate pause=%llu resume=%llu)",
                (unsigned long long)eng->mk_gate_pauses, (unsigned long long)eng->mk_gate_resumes);
    }
    if (eng->markov_l2_submitted > 0ULL) {
        fprintf(fp, " | markov_l2=%llu/%llu",
                (unsigned long long)eng->markov_l2_hits, (unsigned long long)eng->markov_l2_submitted);
    }
    if (t.lookahead_prefetch_submitted > 0ULL) {
        fprintf(fp, " | lookahead=%llu/%llu",
                (unsigned long long)t.lookahead_prefetch_hits, (unsigned long long)t.lookahead_prefetch_submitted);
    }
    if (eng->q4la_loaded) {
        uint64_t q_tot = eng->q4la_pf_hits + eng->q4la_pf_wasted;
        double q_prec = q_tot > 0ULL ? (100.0 * (double)eng->q4la_pf_hits / (double)q_tot) : 0.0;
        fprintf(fp, " | q4la=%llu/%llu (%.1f%% prec, waste=%llu, tau=%.2f, esc=%llu, byp=%llu, rec=%llu)",
                (unsigned long long)eng->q4la_pf_hits,
                (unsigned long long)eng->q4la_pf_submitted,
                q_prec,
                (unsigned long long)eng->q4la_pf_wasted,
                (double)eng->q4la_cb.active_tau,
                (unsigned long long)eng->q4la_cb.escalations,
                (unsigned long long)eng->q4la_cb.bypass_trips,
                (unsigned long long)eng->q4la_cb.recoveries);
    }
    fprintf(fp,
        "\n  memory: backbone=%.1f MiB (requant=%.1f ms) | peak_vk=%.1f MB | peak_ws=%.1f MB | total=%.2f GB | vk_val=%u/%u\n",
        t.backbone_mib, t.requant_ms, t.peak_vk_mb, t.peak_host_mb, t.total_mem_gb,
        t.vk_validation_errors, t.vk_validation_warnings);
    if (t.ace_avg_k > 0.0) {
        fprintf(fp, "  ace: avg_k=%.2f (thresh=%.3f, min_k=%u)",
                t.ace_avg_k, eng->cfg.ace_thresh, eng->cfg.ace_min_k ? eng->cfg.ace_min_k : 1U);
        if (eng->cfg.mtp_ace_thresh > 0.0f) {
            fprintf(fp, " | mtp_ace=(thresh=%.3f, min_k=%u)",
                    eng->cfg.mtp_ace_thresh, eng->cfg.mtp_min_k ? eng->cfg.mtp_min_k : 1U);
        }
        fprintf(fp, "\n");
    } else if (eng->cfg.mtp_ace_thresh > 0.0f) {
        fprintf(fp, "  mtp_ace: thresh=%.3f, min_k=%u (lossless blk.40)\n",
                eng->cfg.mtp_ace_thresh, eng->cfg.mtp_min_k ? eng->cfg.mtp_min_k : 1U);
    }
    if (t.hobbit_q2k_loads > 0ULL) {
        fprintf(fp, "  %s: loads=%llu | io_saved=%.1f MB\n",
                eng->has_q3s ? "q3s_moe" : (eng->has_kbvq ? "kbvq_moe" : "hobbit_q2k"),
                (unsigned long long)t.hobbit_q2k_loads, t.hobbit_saved_mb);
    }
    if (eng->df2_loaded) {
        fprintf(fp, "  df2_gov: enabled=%d turbo=%d al_ema=%.2f trunc=%llu fallback_steps=%llu prep_ovl=%llu prep_cmt=%llu",
                eng->df2_governor ? 1 : 0, eng->df2_turbo ? 1 : 0,
                eng->df2_al_ema, (unsigned long long)eng->df2_gov_trunc,
                (unsigned long long)eng->df2_fallback_steps,
                (unsigned long long)eng->df2_prep_overlaps,
                (unsigned long long)eng->df2_prep_commits);
        if (eng->cfg.enable_profile) {
            fprintf(fp, " | split(blk=%.1f lm=%.1f sel=%.1f ms)",
                    eng->prof_df2_blk_ms, eng->prof_df2_lm_ms, eng->prof_df2_sel_ms);
        }
        fprintf(fp, "\n");
    }
    if (eng->cfg.toll_margin > 0.0f) {
        double rate = eng->toll_miss_seen ? (100.0 * (double)eng->toll_subs / (double)eng->toll_miss_seen) : 0.0;
        fprintf(fp, "  toll_route: margin=%.2f max_subs=%u min_rank=%u subs=%llu/%llu (rate=%.1f%%)\n",
                eng->cfg.toll_margin,
                eng->cfg.toll_max_subs ? eng->cfg.toll_max_subs : 2U,
                eng->cfg.toll_min_rank,
                (unsigned long long)eng->toll_subs,
                (unsigned long long)eng->toll_miss_seen,
                rate);
    }
    if (eng->cfg.moe_spec_budget > 0U) {
        double ml = (eng->moe_spec_layers > 0ULL) ? (double)eng->moe_spec_layers : 1.0;
        double ah = (double)eng->moe_spec_hits_sum / ml;
        double am = (double)eng->moe_spec_miss_pre_sum / ml;
        double ad = (double)eng->moe_spec_dropped / ml;
        fprintf(fp, "  moe_spec: budget=%u dropped=%llu layers=%llu avg_hits=%.1f avg_miss_pre=%.1f avg_kept=%.1f\n",
                eng->cfg.moe_spec_budget, (unsigned long long)eng->moe_spec_dropped,
                (unsigned long long)eng->moe_spec_layers, ah, am, ah + am - ad);
    }
    if (eng->cfg.enable_profile) {
        double gpu_sum = t.prof_ple_ms + t.prof_hc_ms + t.prof_deltanet_ms + t.prof_qsa_ms +
                         t.prof_router_ms + t.prof_moe_gpu_ms + t.prof_lm_head_ms + t.prof_mtp_ms;
        double wall_ms = t.prefill_ms + t.decode_ms;
        fprintf(fp,
            "  profile (ms): PLE=%.2f HC=%.2f DeltaNet=%.2f QSA=%.2f Router=%.2f MoE_GPU=%.2f MoE_IO=%.2f LM=%.2f MTP=%.2f DF2=%.2f | Promo=%.2f (t1bt2=%.1f/%llu st=%.1f t1a1b=%llu sync=%llu)\n"
            "  promo_split (ms): scan=%.2f stepA=%.2f gpu=%.2f (q1=%.2f/%llu) sync=%.2f (gst=%llu cap=%llu t1ba=%llu dema=%llu nost=%llu) | repromo=(1b1a=%llu 2b=%llu)\n"
            "  prefill_extra (ms): embd_ms=%.2f wave_b_gpu_ms=%.2f pf_reduce_ms=%.2f pf_sync_ms=%.2f | gpu_sum=%.1f wall=%.1f\n",
            t.prof_ple_ms, t.prof_hc_ms, t.prof_deltanet_ms, t.prof_qsa_ms,
            t.prof_router_ms, t.prof_moe_gpu_ms, t.prof_moe_io_ms, t.prof_lm_head_ms, t.prof_mtp_ms, t.prof_df2_ms,
            eng->prof_promo_ms, eng->prof_promo_t1bt2_ms, (unsigned long long)eng->prof_promo_t1bt2,
            eng->prof_promo_st_ms, (unsigned long long)eng->prof_promo_t1at1b, (unsigned long long)eng->prof_promo_syncs,
            eng->prof_promo_scan_ms, eng->prof_promo_step_a_ms, eng->prof_promo_gpu_ms,
            eng->prof_promo_q1_ms, (unsigned long long)eng->prof_promo_q1_cnt,
            eng->prof_promo_sync_ms,
            (unsigned long long)eng->prof_promo_sync_gpu_st, (unsigned long long)eng->prof_promo_sync_t1a_cap,
            (unsigned long long)eng->prof_promo_sync_t1b_alias, (unsigned long long)eng->prof_promo_sync_dem_alias,
            (unsigned long long)eng->prof_promo_sync_no_st,
            (unsigned long long)eng->prof_promo_repromo_1b1a, (unsigned long long)eng->prof_promo_repromo_2b,
            t.prof_embd_ms, t.prof_wave_b_gpu_ms, t.prof_pf_reduce_ms, t.prof_pf_sync_ms,
            gpu_sum, wall_ms);
    }
}

int sc_engine_save_hot_cache(const sc_engine_t *eng, const char *path) {
    if (!eng || !path || path[0] == '\0') return -1;
    sc_hot_cache_file_t  *hf = (sc_hot_cache_file_t *)calloc(1, sizeof(sc_hot_cache_file_t));
    sc_hot_markov_tail_t *mt = (sc_hot_markov_tail_t *)calloc(1, sizeof(sc_hot_markov_tail_t));
    if (!hf || !mt) { free(hf); free(mt); return -2; }

    FILE *fp = fopen(path, "rb");
    bool merged = false;
    bool has_mt = false;
    if (fp) {
        if (fread(hf, 1U, sizeof(*hf), fp) == sizeof(*hf) &&
            hf->magic == SC_HOT_CACHE_MAGIC &&
            (hf->version == SC_HOT_CACHE_VERSION_V1 || hf->version == SC_HOT_CACHE_VERSION) &&
            hf->n_layers == eng->hp.n_layers &&
            hf->n_experts == eng->hp.n_experts) {
            merged = true;
            if (hf->version == SC_HOT_CACHE_VERSION &&
                fread(mt, 1U, sizeof(*mt), fp) == sizeof(*mt)) {
                has_mt = true;
            }
        }
        fclose(fp);
    }
    if (!merged) {
        memset(hf, 0, sizeof(*hf));
        hf->magic     = SC_HOT_CACHE_MAGIC;
        hf->n_layers  = eng->hp.n_layers;
        hf->n_experts = eng->hp.n_experts;
    } else if (hf->total_tokens > 500000ULL) {
        /* Gentle halving decay so counts stay bounded and adapt over long usage */
        hf->total_tokens >>= 1;
        for (uint32_t l = 0U; l < SC_N_LAYERS; ++l)
            for (uint32_t e = 0U; e < SC_N_EXPERTS; ++e)
                hf->freq[l][e] >>= 1;
        if (has_mt) {
            for (uint32_t l = 0U; l < SC_N_LAYERS; ++l) {
                for (uint32_t e = 0U; e < SC_N_EXPERTS; ++e) {
                    mt->obs[l][e] >>= 1;
                    mt->cnt[l][e][0] >>= 1;
                    mt->cnt[l][e][1] >>= 1;
                }
            }
        }
    }
    hf->version = SC_HOT_CACHE_VERSION;

    hf->total_tokens += eng->exp_freq_tokens;
    uint32_t nonzero = 0U;
    for (uint32_t l = 0U; l < SC_N_LAYERS; ++l) {
        for (uint32_t e = 0U; e < SC_N_EXPERTS; ++e) {
            uint64_t sum = (uint64_t)hf->freq[l][e] + (uint64_t)eng->exp_freq[l][e];
            hf->freq[l][e] = (sum > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : (uint32_t)sum;
            if (hf->freq[l][e] > 0U) nonzero++;
        }
    }

    /* Merge live eng->markov top-2 transitions into mt */
    uint32_t mk_rules = 0U;
    if (eng->markov) {
        for (uint32_t l = 0U; l < eng->hp.n_layers && l < SC_N_LAYERS; ++l) {
            for (uint32_t e = 0U; e < eng->hp.n_experts && e < SC_N_EXPERTS; ++e) {
                const sc_markov_entry_t *me = &eng->markov[l * SC_N_EXPERTS + e];
                if (me->obs > 0U) {
                    /* eng->markov already includes loaded mt counts, so take live state directly */
                    mt->obs[l][e] = me->obs;
                    uint16_t b_exp[2] = { 0U, 0U }, b_cnt[2] = { 0U, 0U };
                    for (uint32_t i = 0U; i < SC_MARKOV_SLOTS; ++i) {
                        uint16_t c = me->cnt[i];
                        if (c == 0U) continue;
                        if (c > b_cnt[0]) {
                            b_cnt[1] = b_cnt[0]; b_exp[1] = b_exp[0];
                            b_cnt[0] = c;        b_exp[0] = me->exp[i];
                        } else if (c > b_cnt[1]) {
                            b_cnt[1] = c;        b_exp[1] = me->exp[i];
                        }
                    }
                    mt->exp[l][e][0] = b_exp[0]; mt->cnt[l][e][0] = b_cnt[0];
                    mt->exp[l][e][1] = b_exp[1]; mt->cnt[l][e][1] = b_cnt[1];
                }
                if (mt->cnt[l][e][0] >= 2U) mk_rules++;
                if (mt->cnt[l][e][1] >= 2U) mk_rules++;
            }
        }
    }

    fp = fopen(path, "wb");
    if (!fp) { free(hf); free(mt); return -3; }
    bool wok = (fwrite(hf, 1U, sizeof(*hf), fp) == sizeof(*hf)) &&
               (fwrite(mt, 1U, sizeof(*mt), fp) == sizeof(*mt));
    fclose(fp);
    fprintf(stderr, "[scoria] saved hot-cache '%s' (%u active experts, %u Markov rules, %llu tokens)\n",
            path, nonzero, mk_rules, (unsigned long long)hf->total_tokens);
    free(hf);
    free(mt);
    return wok ? 0 : -4;
}

int sc_engine_save_reap_calib(const sc_engine_t *eng, const char *path) {
    if (!eng || !eng->reap || !path || path[0] == '\0') return -1;
    return sc_reap_calib_save_merge(&eng->reap->file, path);
}

int sc_engine_get_reap_calib(const sc_engine_t *eng, sc_reap_calib_file_t *out) {
    if (!eng || !eng->reap || !out) return -1;
    *out = eng->reap->file;
    return 0;
}

int sc_engine_df2_enable_taps(sc_engine_t *eng, const int32_t *target_layer_ids, uint32_t n_taps) {
    if (!eng || !target_layer_ids || n_taps == 0U || n_taps > 5U) return -1;
    if (eng->bda_df2_taps == 0ULL) return -2;
    uint32_t max_il = 0U;
    for (uint32_t i = 0U; i < n_taps; ++i) {
        int32_t tid = target_layer_ids[i];
        /* SGLang qwen4_exp.py captures attn_hyper_connection.mix at entry of (target_layer_id + 1). */
        if (tid < 0 || (uint32_t)(tid + 1) >= eng->hp.n_layers) return -3;
        eng->df2_tap_layers[i] = (uint32_t)(tid + 1);
        if (eng->df2_tap_layers[i] > max_il) max_il = eng->df2_tap_layers[i];
    }
    eng->df2_n_taps       = n_taps;
    eng->df2_last_tap_il  = max_il;
    eng->df2_taps_enabled = true;
    return 0;
}

uint64_t sc_engine_df2_tap_bda(const sc_engine_t *eng) {
    return (eng && eng->df2_taps_enabled) ? (uint64_t)eng->bda_df2_taps : 0ULL;
}

uint32_t sc_engine_df2_tap_stride_toks(const sc_engine_t *eng) {
    (void)eng;
    return SC_SPEC_MAX_VERIFY_M;
}

bool sc_engine_has_dflash2(const sc_engine_t *eng) {
    return eng ? (eng->df2_loaded || eng->ds2_loaded) : false;
}

int sc_engine_df2_commit(sc_engine_t *eng, uint32_t pre_pos, uint32_t n_verified) {
    if (!eng || n_verified == 0U || !eng->df2_taps_enabled) return 0;
    if (eng->ds2_loaded) {
        if (pre_pos != eng->ds2_synced_pos) return 0;
        flush_open_cmd(eng);
        comp_wait(eng, eng->comp_val);
        const uint32_t D = eng->hp.hidden_size;
        const uint64_t row_b = (uint64_t)D * 4ULL;
        const bool is_pf = (eng->ds2_pf_n > 0U);
        const uint32_t aux_slot = is_pf ? 0U : (n_verified - 1U);
        const uint32_t k_tail = (n_verified < 3U) ? n_verified : 3U;
        const uint32_t b_src0 = is_pf ? 0U : (n_verified - k_tail);
        const uint32_t h_slot = is_pf ? 0U
                              : ((eng->ds2_last_h_m > 1U && n_verified <= eng->ds2_last_h_m)
                                 ? (n_verified - 1U)
                                 : ((eng->ds2_last_h_m > 0U) ? (eng->ds2_last_h_m - 1U) : 0U));
        if (is_pf || n_verified <= SC_SPEC_MAX_VERIFY_M) {
            for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
                uint64_t src = eng->off_df2_taps + ((uint64_t)ti * SC_SPEC_MAX_VERIFY_M + aux_slot) * row_b;
                if (!sc_vk_copy_buffer_sync(&eng->vk, eng->scratch_slab.buffer, src,
                                            eng->ds2.io_slab.buffer, 0ULL, row_b)) return -2;
                memcpy(eng->df2_taps_host + (size_t)ti * D, eng->ds2.io_ptr, (size_t)row_b);
            }
            if (eng->ds2_last_h_m > 0U) {
                uint64_t hsrc = eng->off_ds2_h_prev + (uint64_t)h_slot * row_b;
                if (!sc_vk_copy_buffer_sync(&eng->vk, eng->scratch_slab.buffer, hsrc,
                                            eng->ds2.io_slab.buffer, 0ULL, row_b)) return -2;
                memcpy(eng->ds2_h_prev_host, eng->ds2.io_ptr, (size_t)row_b);
                eng->ds2_h_prev_ready = true;
            }
            for (uint32_t s = 0; s < 3U - k_tail; ++s) {
                memcpy(eng->ds2_bnd34_host + (size_t)s * D, eng->ds2_bnd34_host + (size_t)(s + k_tail) * D, (size_t)row_b);
                memcpy(eng->ds2_bnd38_host + (size_t)s * D, eng->ds2_bnd38_host + (size_t)(s + k_tail) * D, (size_t)row_b);
                eng->ds2_bnd_valid[s] = eng->ds2_bnd_valid[s + k_tail];
            }
            if (!sc_vk_copy_buffer_sync(&eng->vk, eng->scratch_slab.buffer, eng->off_ds2_bnd34 + (uint64_t)b_src0 * row_b,
                                        eng->ds2.io_slab.buffer, 0ULL, (uint64_t)k_tail * row_b)) return -2;
            memcpy(eng->ds2_bnd34_host + (size_t)(3U - k_tail) * D, eng->ds2.io_ptr, (size_t)k_tail * (size_t)row_b);
            if (!sc_vk_copy_buffer_sync(&eng->vk, eng->scratch_slab.buffer, eng->off_ds2_bnd38 + (uint64_t)b_src0 * row_b,
                                        eng->ds2.io_slab.buffer, 0ULL, (uint64_t)k_tail * row_b)) return -2;
            memcpy(eng->ds2_bnd38_host + (size_t)(3U - k_tail) * D, eng->ds2.io_ptr, (size_t)k_tail * (size_t)row_b);
            for (uint32_t s = 3U - k_tail; s < 3U; ++s) eng->ds2_bnd_valid[s] = 1U;
        }
        eng->ds2_synced_pos = pre_pos + n_verified;
        eng->df2_synced_pos = eng->ds2_synced_pos;
        eng->ds2_last_h_m   = 0U;
        return 0;
    }
    if (!eng->df2_loaded) return 0;
    if (n_verified == 0U) return 0;
    if (n_verified > SC_SPEC_MAX_VERIFY_M) return -1;
    if (pre_pos != eng->df2.kv_pos) return 0;

    double t0 = now_ms(eng);
    flush_open_cmd(eng);
    comp_wait(eng, eng->comp_val);

    /* DF-4 Mod #1 fast path: commit GPU-prepared K_ctx/V_ctx directly into F16 ring cache */
    if (eng->df2_prep_valid && eng->df2_prep_pos == pre_pos && n_verified <= eng->df2_prep_m) {
        VkCommandBuffer ccmd = comp_begin(eng);
        if (sc_df2_vk_cmd_commit_prepared_kv(&eng->df2, ccmd, n_verified, pre_pos) == 0) {
            sc_vk_cmd_barrier_compute(ccmd);
            uint64_t vc = comp_submit(eng, ccmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vc);
            if (pre_pos + n_verified > eng->df2.kv_pos) eng->df2.kv_pos = pre_pos + n_verified;
            eng->df2_synced_pos = eng->df2.kv_pos;
            eng->df2_prep_valid = false;
            eng->df2_prep_commits++;
            eng->prof_df2_ms += now_ms(eng) - t0;
            return 0;
        }
        sc_vk_cmd_free_one(&eng->vk, false, ccmd);
    }
    eng->df2_prep_valid = false;

    const uint32_t D      = eng->hp.hidden_size;
    const uint32_t n_taps = eng->df2_n_taps;
    const uint32_t tap_d  = n_taps * D;
    const uint64_t row_b  = (uint64_t)D * 4ULL;
    const uint64_t io_cap_rows = eng->df2.io_slab.alloc_size / row_b;
    const uint32_t chunk_m = (io_cap_rows >= 1ULL && io_cap_rows < n_verified)
                           ? (uint32_t)io_cap_rows : n_verified;

    for (uint32_t ti = 0U; ti < n_taps; ++ti) {
        for (uint32_t m0 = 0U; m0 < n_verified; m0 += chunk_m) {
            uint32_t cm = n_verified - m0;
            if (cm > chunk_m) cm = chunk_m;
            uint64_t src_off = eng->off_df2_taps +
                               ((uint64_t)ti * SC_SPEC_MAX_VERIFY_M + m0) * row_b;
            if (!sc_vk_copy_buffer_sync(&eng->vk, eng->scratch_slab.buffer, src_off,
                                        eng->df2.io_slab.buffer, 0ULL, (uint64_t)cm * row_b)) {
                return -2;
            }
            const float *src = (const float *)eng->df2.io_slab.mapped;
            for (uint32_t m = 0U; m < cm; ++m) {
                memcpy(eng->df2_taps_host + (size_t)(m0 + m) * tap_d + (size_t)ti * D,
                       src + (size_t)m * D, (size_t)row_b);
            }
        }
    }

    char err[192] = {0};
    int rc = sc_df2_vk_ingest_context(&eng->df2, eng->df2_taps_host, n_verified,
                                      pre_pos, NULL, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "[scoria] sc_engine_df2_commit failed: %s\n", err);
        return rc;
    }
    eng->df2_synced_pos = eng->df2.kv_pos;
    eng->prof_df2_ms += now_ms(eng) - t0;
    return 0;
}

int sc_engine_df2_govern(
    sc_engine_t *eng,
    uint32_t     req_k,
    uint32_t    *out_k_cap,
    bool        *out_use_fallback
) {
    if (!eng || !out_k_cap || !out_use_fallback) return -1;
    *out_use_fallback = false;
    *out_k_cap = req_k;
    if (!eng->df2_loaded && !eng->ds2_loaded) return 0;
    if (!eng->df2_governor) return 0;

    if (eng->has_mtp) {
        if (eng->df2_fallback_left > 0U) {
            eng->df2_fallback_left--;
            eng->df2_fallback_steps++;
            *out_use_fallback = true;
            *out_k_cap = 0U;
            return 0;
        }
    } else {
        eng->df2_fallback_left = 0U;
    }

    float r_miss = eng->step_miss_rate_ema;
    bool low_al = ((r_miss > 0.14f && eng->df2_al_ema < 2.2f) ||
                   (eng->df2_al_ema < 2.05f)) && eng->decode_step_epoch > 8U;
    if (low_al) {
        if (eng->has_mtp) {
            eng->df2_fallback_left = 16U;
            eng->df2_fallback_steps++;
            *out_use_fallback = true;
            *out_k_cap = 0U;
            return 0;
        }
        if (req_k > 3U) {
            eng->df2_gov_trunc++;
            *out_k_cap = 3U;
            return 0;
        }
    }

    uint32_t eff = req_k;
    if (r_miss > 0.22f && eng->df2_al_ema < 3.5f && eff > 3U) {
        eff = 3U; /* M = 4 fast path only under severe cold misses + low acceptance */
        eng->df2_gov_trunc++;
    } else if (r_miss > 0.12f && eng->df2_al_ema < 4.5f && eff > 5U) {
        eff = 5U; /* M = 6 keeps L+1 lookahead active without paying M=8 cold miss blowup */
        eng->df2_gov_trunc++;
    }
    *out_k_cap = eff;
    return 0;
}

void sc_engine_df2_record_outcome(sc_engine_t *eng, uint32_t k_drafted, uint32_t accepted) {
    if (!eng || (!eng->df2_loaded && !eng->ds2_loaded) || k_drafted == 0U) return;
    float al = 1.0f + (float)accepted;
    eng->df2_al_ema = 0.85f * eng->df2_al_ema + 0.15f * al;
    for (uint32_t j = 0U; j < k_drafted && j < 8U; ++j) {
        float hit = (j < accepted) ? 1.0f : 0.0f;
        eng->df2_pos_acc_ema[j] = 0.90f * eng->df2_pos_acc_ema[j] + 0.10f * hit;
    }
    if (eng->df2_step_refs_n > 0U && eng->cache) {
        for (uint32_t i = 0U; i < eng->df2_step_refs_n; ++i) {
            if ((uint32_t)eng->df2_step_refs[i].min_m > accepted) {
                uint32_t cl  = eng->df2_step_refs[i].cl;
                uint32_t eid = eng->df2_step_refs[i].eid;
                uint32_t cnt = eng->df2_step_refs[i].cnt;
                sc_cache_demote_cold(eng->cache, cl, eid);
                if (eng->exp_freq[cl][eid] >= cnt) eng->exp_freq[cl][eid] -= cnt;
                else eng->exp_freq[cl][eid] = 0U;
            }
        }
        eng->df2_step_refs_n = 0U;
    }
}

uint32_t sc_engine_df2_select_k(
    sc_engine_t *eng,
    const float *p_sel,
    uint32_t     k_drafted,
    float        conf_thresh
) {
    if (!eng || !p_sel || k_drafted == 0U) return 0U;
    if (!eng->df2_loaded || !eng->df2_governor) {
        if (conf_thresh <= 0.0f) return k_drafted;
        float bail_tau = (conf_thresh < 0.35f) ? conf_thresh : 0.35f;
        if (p_sel[0] < bail_tau) return 0U;
        float cum_p = 1.0f;
        uint32_t keep = 0U;
        for (uint32_t j = 0U; j < k_drafted; ++j) {
            cum_p *= (p_sel[j] > 0.0f) ? p_sel[j] : 0.05f;
            if (keep >= 1U && cum_p < conf_thresh) break;
            keep++;
        }
        return (keep < 1U) ? 1U : keep;
    }

    const float r_miss = eng->step_miss_rate_ema;
    const float alpha  = 0.65f;
    float cum_p = 1.0f;
    float exp_emitted = 1.0f;
    float best_ratio = -1.0f;
    uint32_t best_k = 1U;
    const uint32_t n_lim = (k_drafted <= 7U) ? k_drafted : 7U;

    for (uint32_t k = 1U; k <= n_lim; ++k) {
        float ps = (p_sel[k - 1U] > 0.0f) ? p_sel[k - 1U] : 0.05f;
        float pe = alpha * ps + (1.0f - alpha) * eng->df2_pos_acc_ema[k - 1U];
        if (pe < 0.05f) pe = 0.05f;
        if (pe > 0.99f) pe = 0.99f;
        cum_p *= pe;
        exp_emitted += cum_p;

        if (conf_thresh > 0.0f && k > 1U && cum_p < conf_thresh * 0.5f) {
            break;
        }

        uint32_t M = k + 1U;
        float v_ms = (M <= 8U && eng->df2_m_verify_ms_ema[M] > 1.0f)
                   ? eng->df2_m_verify_ms_ema[M]
                   : (eng->df2_dense_base_ms_ema + 14.0f * (float)k);
        float est_cost = eng->df2_draft_ms_ema + v_ms;
        if (M > 4U && r_miss > 0.20f) est_cost *= 1.0f + 1.5f * (r_miss - 0.20f);
        if (est_cost < 1.0f) est_cost = 1.0f;
        float ratio = exp_emitted / est_cost;
        if (ratio > best_ratio) {
            best_ratio = ratio;
            best_k = k;
        }
    }
    if (best_k < k_drafted) eng->df2_gov_trunc++;
    return best_k;
}

static void df2_merge_specials_topk(
    sc_gpu_topk_row_t *row,
    const float       *spec40,
    uint32_t           r1_start,
    uint32_t           r1_len,
    uint32_t           top_k
) {
    for (uint32_t s = 0U; s < r1_len; ++s) {
        float v = spec40[s];
        if (!isfinite(v)) continue;
        int32_t id = (int32_t)(r1_start + s);
        uint32_t pos = row->k;
        while (pos > 0U &&
               (v > row->vals[pos - 1U] || (v == row->vals[pos - 1U] && id < row->ids[pos - 1U]))) {
            pos--;
        }
        if (pos >= top_k) continue;
        uint32_t new_k = (row->k < top_k) ? (row->k + 1U) : top_k;
        for (uint32_t j = new_k - 1U; j > pos; --j) {
            row->vals[j] = row->vals[j - 1U];
            row->ids[j]  = row->ids[j - 1U];
        }
        row->vals[pos] = v;
        row->ids[pos]  = id;
        row->k = new_k;
    }
}

int sc_engine_df2_draft_block_sp(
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
) {
    (void)h_select_idx;
    if (!eng || !out_draft_ids || !out_draft_confs || !out_k_drafted) return -1;
    *out_k_drafted = 0U;
    if (eng->ds2_loaded) {
        if (max_draft_k == 0U) return -2;
        if (eng->ds2_synced_pos != eng->pos || !eng->ds2_h_prev_ready) return -3;
        if (eng->pos > eng->hp.idx_top_k) return -3; /* dense QSA target KV window check */
        uint32_t k_max = max_draft_k;
        if (k_max > eng->df2_max_k) k_max = eng->df2_max_k;
        if (!getenv("SC_DS2_NO_ADAPT_K")) {
            float ema = eng->df2_al_ema;
            if (ema < 1.95f && k_max > 2U) k_max = 2U;
            else if (ema < 2.5f && k_max > 3U) k_max = 3U;
            else if (ema < 3.0f && k_max > 4U) k_max = 4U;
        }
        if (k_max == 0U) return -2;

        double t0 = now_ms(eng);
        flush_open_cmd(eng);
        comp_wait(eng, eng->comp_val);

        sc_ds2_target_view_t tv;
        memset(&tv, 0, sizeof(tv));
        for (uint32_t i = 0; i < SC_DS2_N_LAYERS; ++i) {
            const sc_gpu_qsa_t *qc = &eng->qsa[eng->qsa_slot[eng->ds2.hdr.qsa_target_layers[i]]];
            tv.qsa_k_tbl_bda[i] = qc->k_tbl_bda;
            tv.qsa_v_tbl_bda[i] = qc->v_tbl_bda;
        }
        tv.qsa_n_heads_kv = eng->hp.n_heads_kv;
        tv.qsa_kv_mode    = eng->cfg.kv_f16 ? 0U : 1U;
        tv.gdn_ssm_bda[0] = eng->recr[eng->recr_slot[34]].ssm_bda;
        tv.gdn_ssm_bda[1] = eng->recr[eng->recr_slot[38]].ssm_bda;
        tv.anc_pos        = eng->pos;
        tv.valid_prev     = 1U;
        tv.h_prev         = eng->ds2_h_prev_host;
        tv.aux_prev       = eng->df2_taps_host;
        tv.gdn_bnd34      = eng->ds2_bnd34_host;
        tv.gdn_bnd38      = eng->ds2_bnd38_host;
        tv.gdn_bnd_valid  = eng->ds2_bnd_valid;
        tv.lm_w_bda       = eng->output_weight.bda;
        tv.lm_w_type      = eng->output_weight.type;
        tv.lm_w_flags     = (eng->output_weight.is_q4k_soa ? 1U : 0U) | (eng->output_weight.is_q8_soa ? 2U : 0U);
        tv.lm_vocab       = eng->hp.vocab_size;
        if (eng->df2_vtrim_mat.bda != 0ULL && eng->df2_vtrim_ids != NULL && eng->df2_vtrim_n >= 256U) {
            tv.vtrim_w_bda   = eng->df2_vtrim_mat.bda;
            tv.vtrim_w_type  = eng->df2_vtrim_mat.type;
            tv.vtrim_w_flags = eng->df2_vtrim_mat.is_q4k_soa ? 1U : 0U;
            tv.vtrim_n       = eng->df2_vtrim_n;
            tv.vtrim_ids     = eng->df2_vtrim_ids;
        }
        tv.fetch_emb  = ds2_fetch_emb_cb;
        tv.fetch_user = eng;

        sc_ds2_sample_opts_t ds_sopts;
        const sc_ds2_sample_opts_t *ds_sopts_ptr = NULL;
        if (sp && sp->temperature > 0.0f && rng_state) {
            memset(&ds_sopts, 0, sizeof(ds_sopts));
            ds_sopts.temperature      = sp->temperature;
            ds_sopts.top_k            = sp->top_k;
            ds_sopts.top_p            = sp->top_p;
            ds_sopts.repeat_penalty   = sp->repeat_penalty;
            ds_sopts.presence_penalty = sp->presence_penalty;
            ds_sopts.pen_bits         = pen_bits;
            ds_sopts.pen_vocab        = eng->hp.vocab_size;
            ds_sopts.rng_state        = rng_state;
            ds_sopts_ptr              = &ds_sopts;
        }
        uint32_t got_k = 0U;
        char err[192] = {0};
        int rc = sc_ds2_vk_draft_block_ex(&eng->ds2, &tv, anchor_tok, k_max,
                                          eng->cfg.dflash2_conf_thresh, ds_sopts_ptr,
                                          out_draft_ids, out_draft_confs,
                                          out_q_ids, out_q_probs, out_q_n,
                                          &got_k, NULL, err, sizeof(err));
        if (rc != 0) {
            fprintf(stderr, "[scoria] sc_ds2_vk_draft_block failed: %s\n", err);
            return rc;
        }
        *out_k_drafted = got_k;
        double elapsed = now_ms(eng) - t0;
        eng->prof_df2_blk_ms += elapsed;
        eng->prof_df2_ms     += elapsed;
        eng->decode_ms       += elapsed;
        return 0;
    }
    if (!eng->df2_loaded || max_draft_k == 0U) return -2;
    if (eng->df2.kv_pos != eng->pos) return -3;

    uint32_t k_max = max_draft_k;
    if (k_max > eng->df2_max_k) k_max = eng->df2_max_k;
    if (eng->cfg.dflash2_adapt_k && k_max > 4U && eng->df2_al_ema < 2.2f) k_max = 4U;
    if (k_max == 0U) return -2;
    const uint32_t block_len = 1U + k_max;
    const uint32_t D         = eng->hp.hidden_size;
    const uint32_t top_k     = eng->df2.hdr.selector_top_k;
    if (top_k == 0U || top_k > SC_GPU_TOPK_MAX) return -2;

    double t0 = now_ms(eng);
    flush_open_cmd(eng);
    comp_wait(eng, eng->comp_val);

    if (!eng->df2_mask_ready) {
        int32_t mid = (int32_t)eng->df2.hdr.mask_token_id;
        if (!fetch_token_embeddings(eng, &mid, 1U, eng->df2_mask_emb)) return -4;
        eng->df2_mask_ready = true;
    }
    if (!fetch_token_embeddings(eng, &anchor_tok, 1U, eng->df2_blk_emb_host)) return -4;
    for (uint32_t s = 1U; s < block_len; ++s) {
        memcpy(eng->df2_blk_emb_host + (size_t)s * D, eng->df2_mask_emb, (size_t)D * sizeof(float));
    }

    double tb0 = now_ms(eng);
    char err[192] = {0};
    int rc = sc_df2_vk_forward_block(&eng->df2, eng->df2_blk_emb_host, block_len,
                                     eng->pos, eng->df2_draft_hid_host, err, sizeof(err));
    eng->prof_df2_blk_ms += now_ms(eng) - tb0;
    if (rc != 0) {
        fprintf(stderr, "[scoria] sc_df2_vk_forward_block failed: %s\n", err);
        return rc;
    }

    double tlm0 = now_ms(eng);
    /* Reuse VocabTrim (Q4_K SOA, 100% lossless since target verifies full vocab) or output.weight */
    const float *pred_hidden = eng->df2_draft_hid_host + D;
    const uint64_t h_bytes = (uint64_t)k_max * D * 4ULL;
    const bool use_vtrim = (eng->df2_vtrim_mat.bda != 0ULL && eng->df2_vtrim_mat.type == SC_TYPE_Q4_K &&
                            eng->df2_vtrim_ids != NULL && eng->df2_vtrim_n >= 256U);
    const bool use_pruned = !use_vtrim && (eng->hp.vocab_size >= 248080U) &&
                            !(anchor_tok >= 96000 && anchor_tok < 248040);
    const uint32_t r0_len   = use_pruned ? 96000U : eng->hp.vocab_size;
    const uint32_t r1_start = 248040U;
    const uint32_t r1_len   = 40U;
    const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);

    memcpy(eng->bar_pf_res_ptr, pred_hidden, (size_t)h_bytes);
    sc_spec_sample_params_t sp_df2 = {
        .temperature = 0.0f, .top_k = (int32_t)top_k, .top_p = 1.0f,
        .repeat_penalty = 1.0f, .presence_penalty = 0.0f
    };
    int32_t cand_ids[7U * 32U];
    float   unary_logits[7U * 32U];
    if (use_vtrim) {
        const int32_t pe_none[3] = { -1, -1, -1 };
        const int32_t d_none[4]  = { -1, -1, -1, -1 };
        const uint64_t xq_step = (uint64_t)(D >> 5U) * 36ULL;
        for (uint32_t m0 = 0U; m0 < k_max; m0 += SC_MAX_BATCH_GPU) {
            uint32_t sm = k_max - m0;
            if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
            VkCommandBuffer cmd = comp_begin(eng);
            if (m0 == 0U) {
                VkBufferCopy c_in = { eng->bar_pf_res_off, eng->off_cur, h_bytes };
                vkCmdCopyBuffer(cmd, eng->bar_slab.buffer, eng->scratch_slab.buffer, 1U, &c_in);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                cmd_quant_q8_1(eng, cmd, eng->bda_cur, eng->bda_cur_q8, D, k_max);
                sc_vk_cmd_barrier_compute(cmd);
            }
            cmd_lm_head_topk_q4k(eng, cmd, &eng->df2_vtrim_mat, eng->bda_cur_q8 + (uint64_t)m0 * xq_step,
                                 sm, eng->df2_vtrim_n, 0U, 0U, &sp_df2, 0ULL, pe_none, d_none, false, false);
            uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vh);
            for (uint32_t e = 0U; e < sm; ++e) {
                const sc_gpu_topk_row_t row = eng->rb_topk[e];
                const uint32_t ge = m0 + e;
                for (uint32_t c = 0U; c < top_k; ++c) {
                    if (c < row.k && (uint32_t)row.ids[c] < eng->df2_vtrim_n) {
                        cand_ids[(size_t)ge * top_k + c]     = (int32_t)eng->df2_vtrim_ids[row.ids[c]];
                        unary_logits[(size_t)ge * top_k + c] = row.vals[c];
                    } else {
                        cand_ids[(size_t)ge * top_k + c]     = 0;
                        unary_logits[(size_t)ge * top_k + c] = -1e30f;
                    }
                }
            }
        }
    } else {
        VkCommandBuffer cmd = comp_begin(eng);
        VkBufferCopy c_in = { eng->bar_pf_res_off, eng->off_cur, h_bytes };
        vkCmdCopyBuffer(cmd, eng->bar_slab.buffer, eng->scratch_slab.buffer, 1U, &c_in);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);
        if (lm_q8) {
            cmd_quant_q8_1(eng, cmd, eng->bda_cur, eng->bda_cur_q8, D, k_max);
            sc_vk_cmd_barrier_compute(cmd);
        }
        const uint64_t spec_off = (uint64_t)k_max * r0_len * 4ULL;
        const uint64_t spec_bytes = (uint64_t)k_max * r1_len * 4ULL;
        if (use_pruned) {
            cmd_matvec_rows(eng, cmd, &eng->output_weight, 0U, r0_len,
                            eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                            eng->bda_pf_moe_exp, k_max, 0U, 1.0f);
            cmd_matvec_rows(eng, cmd, &eng->output_weight, r1_start, r1_len,
                            eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                            eng->bda_pf_moe_exp + spec_off, k_max, 0U, 1.0f);
            cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, k_max, r0_len,
                                r0_len, 0U, 0U, &sp_df2, 0ULL, false, false);
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy c_sp = { eng->off_pf_moe_exp + spec_off, eng->rb_logits_off, spec_bytes };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->rb_slab.buffer, 1U, &c_sp);
        } else {
            cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur,
                       lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->bda_pf_moe_exp, k_max, 0U, 1.0f);
            cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, k_max, eng->hp.vocab_size,
                                eng->hp.vocab_size, 0U, 0U, &sp_df2, 0ULL, false, false);
        }
        uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, vh);
        for (uint32_t e = 0U; e < k_max; ++e) {
            sc_gpu_topk_row_t row = eng->rb_topk[e];
            if (use_pruned) {
                df2_merge_specials_topk(&row, eng->rb_logits + (size_t)e * r1_len, r1_start, r1_len, top_k);
            }
            for (uint32_t c = 0U; c < top_k; ++c) {
                if (c < row.k) {
                    cand_ids[(size_t)e * top_k + c]     = row.ids[c];
                    unary_logits[(size_t)e * top_k + c] = row.vals[c];
                } else {
                    cand_ids[(size_t)e * top_k + c]     = 0;
                    unary_logits[(size_t)e * top_k + c] = -1e30f;
                }
            }
        }
    }
    eng->prof_df2_lm_ms += now_ms(eng) - tlm0;
    double tsel0 = now_ms(eng);

    sc_df2_sample_opts_t sopts;
    const sc_df2_sample_opts_t *sopts_ptr = NULL;
    if (sp && sp->temperature > 0.0f && rng_state) {
        memset(&sopts, 0, sizeof(sopts));
        sopts.temperature      = sp->temperature;
        sopts.top_k            = sp->top_k;
        sopts.top_p            = sp->top_p;
        sopts.repeat_penalty   = sp->repeat_penalty;
        sopts.presence_penalty = sp->presence_penalty;
        sopts.pen_bits         = pen_bits;
        sopts.pen_vocab        = eng->hp.vocab_size;
        sopts.rng_state        = rng_state;
        sopts_ptr              = &sopts;
    }
    rc = sc_df2_vk_selector_walk_ex(&eng->df2, pred_hidden, k_max, anchor_tok,
                                    cand_ids, unary_logits, NULL, NULL,
                                    sopts_ptr, out_draft_ids, out_draft_confs,
                                    out_q_ids, out_q_probs, out_q_n, err, sizeof(err));
    eng->prof_df2_sel_ms += now_ms(eng) - tsel0;
    if (rc != 0) {
        fprintf(stderr, "[scoria] sc_df2_vk_selector_walk_ex failed: %s\n", err);
        return rc;
    }

    *out_k_drafted = k_max;
    double elapsed = now_ms(eng) - t0;
    if (elapsed > 0.5 && elapsed < 200.0) {
        eng->df2_draft_ms_ema = 0.85f * eng->df2_draft_ms_ema + 0.15f * (float)elapsed;
    }
    eng->prof_df2_ms += elapsed;
    eng->decode_ms   += elapsed;
    return 0;
}

int sc_engine_df2_draft_block(
    sc_engine_t *eng,
    int32_t      anchor_tok,
    uint32_t     max_draft_k,
    uint32_t     h_select_idx,
    int32_t     *out_draft_ids,
    float       *out_draft_confs,
    uint32_t    *out_k_drafted
) {
    return sc_engine_df2_draft_block_sp(eng, anchor_tok, max_draft_k, h_select_idx,
                                        NULL, NULL, NULL, out_draft_ids, out_draft_confs,
                                        NULL, NULL, NULL, out_k_drafted);
}

int sc_engine_df2_draft_tree_sp(
    sc_engine_t                   *eng,
    int32_t                        anchor_tok,
    uint32_t                       max_nodes,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    sc_df2_tree_t                 *out_tree
) {
    if (!eng || !eng->df2_loaded || !out_tree || max_nodes < 2U) return -1;
    if (max_nodes > 8U) max_nodes = 8U;
    uint32_t k_max = max_nodes - 1U;
    if (k_max > eng->df2_max_k) k_max = eng->df2_max_k;
    if (k_max > eng->df2.hdr.block_size - 1U) k_max = eng->df2.hdr.block_size - 1U;
    if (k_max == 0U) return -1;
    const uint32_t block_len = k_max + 1U;
    if (eng->df2.kv_pos + block_len > eng->max_ctx) return -2;

    double t0 = now_ms(eng);
    const uint32_t D = eng->hp.hidden_size;
    const uint32_t top_k = eng->df2.hdr.selector_top_k;
    if (!eng->df2_mask_ready) {
        int32_t mid = (int32_t)eng->df2.hdr.mask_token_id;
        if (!fetch_token_embeddings(eng, &mid, 1U, eng->df2_mask_emb)) return -4;
        eng->df2_mask_ready = true;
    }
    if (!fetch_token_embeddings(eng, &anchor_tok, 1U, eng->df2_blk_emb_host)) return -4;
    for (uint32_t s = 1U; s < block_len; ++s) {
        memcpy(eng->df2_blk_emb_host + (size_t)s * D, eng->df2_mask_emb, (size_t)D * sizeof(float));
    }
    double tb0 = now_ms(eng);
    char err[192] = {0};
    int rc = sc_df2_vk_forward_block(&eng->df2, eng->df2_blk_emb_host, block_len,
                                     eng->pos, eng->df2_draft_hid_host, err, sizeof(err));
    eng->prof_df2_blk_ms += now_ms(eng) - tb0;
    if (rc != 0) return rc;

    double tlm0 = now_ms(eng);
    const float *pred_hidden = eng->df2_draft_hid_host + D;
    const uint64_t h_bytes = (uint64_t)k_max * D * 4ULL;
    const bool use_vtrim = (eng->df2_vtrim_mat.bda != 0ULL && eng->df2_vtrim_mat.type == SC_TYPE_Q4_K &&
                            eng->df2_vtrim_ids != NULL && eng->df2_vtrim_n >= 256U);
    const bool use_pruned = !use_vtrim && (eng->hp.vocab_size >= 248080U) &&
                            !(anchor_tok >= 96000 && anchor_tok < 248040);
    const uint32_t r0_len = use_pruned ? 96000U : eng->hp.vocab_size;
    const uint32_t r1_start = 248040U, r1_len = 40U;
    const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);

    memcpy(eng->bar_pf_res_ptr, pred_hidden, (size_t)h_bytes);
    sc_spec_sample_params_t sp_df2 = {
        .temperature = 0.0f, .top_k = (int32_t)top_k, .top_p = 1.0f,
        .repeat_penalty = 1.0f, .presence_penalty = 0.0f
    };
    int32_t cand_ids[7U * 32U];
    float   unary_logits[7U * 32U];
    if (use_vtrim) {
        const int32_t pe_none[3] = { -1, -1, -1 };
        const int32_t d_none[4]  = { -1, -1, -1, -1 };
        const uint64_t xq_step = (uint64_t)(D >> 5U) * 36ULL;
        for (uint32_t m0 = 0U; m0 < k_max; m0 += SC_MAX_BATCH_GPU) {
            uint32_t sm = k_max - m0;
            if (sm > SC_MAX_BATCH_GPU) sm = SC_MAX_BATCH_GPU;
            VkCommandBuffer cmd = comp_begin(eng);
            if (m0 == 0U) {
                VkBufferCopy c_in = { eng->bar_pf_res_off, eng->off_cur, h_bytes };
                vkCmdCopyBuffer(cmd, eng->bar_slab.buffer, eng->scratch_slab.buffer, 1U, &c_in);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                cmd_quant_q8_1(eng, cmd, eng->bda_cur, eng->bda_cur_q8, D, k_max);
                sc_vk_cmd_barrier_compute(cmd);
            }
            cmd_lm_head_topk_q4k(eng, cmd, &eng->df2_vtrim_mat, eng->bda_cur_q8 + (uint64_t)m0 * xq_step,
                                 sm, eng->df2_vtrim_n, 0U, 0U, &sp_df2, 0ULL, pe_none, d_none, false, false);
            uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vh);
            for (uint32_t e = 0U; e < sm; ++e) {
                const sc_gpu_topk_row_t row = eng->rb_topk[e];
                const uint32_t ge = m0 + e;
                for (uint32_t c = 0U; c < top_k; ++c) {
                    if (c < row.k && (uint32_t)row.ids[c] < eng->df2_vtrim_n) {
                        cand_ids[(size_t)ge * top_k + c]     = (int32_t)eng->df2_vtrim_ids[row.ids[c]];
                        unary_logits[(size_t)ge * top_k + c] = row.vals[c];
                    } else {
                        cand_ids[(size_t)ge * top_k + c]     = 0;
                        unary_logits[(size_t)ge * top_k + c] = -1e30f;
                    }
                }
            }
        }
    } else {
        VkCommandBuffer cmd = comp_begin(eng);
        VkBufferCopy c_in = { eng->bar_pf_res_off, eng->off_cur, h_bytes };
        vkCmdCopyBuffer(cmd, eng->bar_slab.buffer, eng->scratch_slab.buffer, 1U, &c_in);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);
        if (lm_q8) {
            cmd_quant_q8_1(eng, cmd, eng->bda_cur, eng->bda_cur_q8, D, k_max);
            sc_vk_cmd_barrier_compute(cmd);
        }
        const uint64_t spec_off = (uint64_t)k_max * r0_len * 4ULL;
        const uint64_t spec_bytes = (uint64_t)k_max * r1_len * 4ULL;
        if (use_pruned) {
            cmd_matvec_rows(eng, cmd, &eng->output_weight, 0U, r0_len, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                            eng->bda_pf_moe_exp, k_max, 0U, 1.0f);
            cmd_matvec_rows(eng, cmd, &eng->output_weight, r1_start, r1_len, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL,
                            eng->bda_pf_moe_exp + spec_off, k_max, 0U, 1.0f);
            cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, k_max, r0_len, r0_len, 0U, 0U, &sp_df2, 0ULL, false, false);
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy c_sp = { eng->off_pf_moe_exp + spec_off, eng->rb_logits_off, spec_bytes };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->rb_slab.buffer, 1U, &c_sp);
        } else {
            cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur, lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->bda_pf_moe_exp, k_max, 0U, 1.0f);
            cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, k_max, eng->hp.vocab_size, eng->hp.vocab_size, 0U, 0U, &sp_df2, 0ULL, false, false);
        }
        uint64_t vh = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, vh);
        for (uint32_t e = 0U; e < k_max; ++e) {
            sc_gpu_topk_row_t row = eng->rb_topk[e];
            if (use_pruned) df2_merge_specials_topk(&row, eng->rb_logits + (size_t)e * r1_len, r1_start, r1_len, top_k);
            for (uint32_t c = 0U; c < top_k; ++c) {
                cand_ids[(size_t)e * top_k + c]     = (c < row.k) ? row.ids[c] : 0;
                unary_logits[(size_t)e * top_k + c] = (c < row.k) ? row.vals[c] : -1e30f;
            }
        }
    }
    eng->prof_df2_lm_ms += now_ms(eng) - tlm0;
    double tsel0 = now_ms(eng);
    float *lattice = (float *)malloc((size_t)k_max * top_k * top_k * sizeof(float));
    if (!lattice) return -5;
    int32_t dummy_ids[8];
    float   dummy_p[8];
    rc = sc_df2_vk_selector_walk(&eng->df2, pred_hidden, k_max, anchor_tok,
                                 cand_ids, unary_logits, NULL, lattice,
                                 dummy_ids, dummy_p, err, sizeof(err));
    eng->prof_df2_sel_ms += now_ms(eng) - tsel0;
    if (rc == 0) {
        if (sp && sp->temperature > 0.0f) {
            const float inv_t = 1.0f / sp->temperature;
            const float rp = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
            const float pp = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
            const bool  hp_pen = (pen_bits != NULL) && (rp > 1.0f || pp > 0.0f);
            for (uint32_t e = 0U; e < k_max; ++e) {
                const int32_t *ce = cand_ids + (size_t)e * top_k;
                for (uint32_t p = 0U; p < top_k; ++p) {
                    float *row = lattice + ((size_t)e * top_k + p) * top_k;
                    for (uint32_t c = 0U; c < top_k; ++c) {
                        float v = row[c];
                        if (hp_pen && ce[c] >= 0 && (uint32_t)ce[c] < eng->hp.vocab_size &&
                            ((pen_bits[(uint32_t)ce[c] >> 5U] >> ((uint32_t)ce[c] & 31U)) & 1U) != 0U) {
                            v = (v > 0.0f) ? (v / rp) : (v * rp);
                            v -= pp;
                        }
                        row[c] = v * inv_t;
                    }
                }
            }
        }
        memset(out_tree, 0, sizeof(*out_tree));
        rc = sc_df2_build_ddtree(anchor_tok, k_max, top_k, cand_ids, lattice, k_max + 1U,
                                 out_tree->tokens, out_tree->parents, out_tree->depths,
                                 out_tree->anc_mask, out_tree->node_prob, &out_tree->n_nodes);
        if (rc == 0 && out_tree->n_nodes > 2U) {
            float e_tok = out_tree->node_prob[0] + out_tree->node_prob[1];
            float best_rate = e_tok / (eng->df2_draft_ms_ema + eng->df2_m_verify_ms_ema[2]);
            uint32_t best_m = 2U;
            for (uint32_t m = 3U; m <= out_tree->n_nodes; ++m) {
                e_tok += out_tree->node_prob[m - 1U];
                float rate = e_tok / (eng->df2_draft_ms_ema + eng->df2_m_verify_ms_ema[m]);
                if (rate >= best_rate) { best_rate = rate; best_m = m; }
            }
            out_tree->n_nodes = best_m;
        }
    }
    free(lattice);
    double elapsed = now_ms(eng) - t0;
    if (elapsed > 0.5 && elapsed < 200.0) eng->df2_draft_ms_ema = 0.85f * eng->df2_draft_ms_ema + 0.15f * (float)elapsed;
    eng->prof_df2_ms += elapsed;
    eng->decode_ms   += elapsed;
    return rc;
}

int sc_engine_df2_draft_tree(
    sc_engine_t   *eng,
    int32_t        anchor_tok,
    uint32_t       max_nodes,
    sc_df2_tree_t *out_tree
) {
    return sc_engine_df2_draft_tree_sp(eng, anchor_tok, max_nodes, NULL, NULL, out_tree);
}

int sc_engine_forward_tree_greedy_top3(
    sc_engine_t         *eng,
    const sc_df2_tree_t *tree,
    int32_t             *out_top3_ids
) {
    if (!eng || !tree || !out_top3_ids || tree->n_nodes < 2U || tree->n_nodes > 8U) return -1;
    if (eng->pos + tree->n_nodes > eng->hp.idx_top_k) return -3;
    if (eng->ckpt_cap < tree->n_nodes) return -4;

    double t0 = now_ms(eng);
    const uint32_t P = tree->n_nodes;
    eng->ckpt_pre_pos = eng->pos;
    eng->ckpt_had_mtp_draft = false;
    eng->active_tree = tree;
    int rc = forward_prefill_chunk_gpu(eng, tree->tokens, P, true, false, NULL,
                                       out_top3_ids, true, NULL, NULL, NULL,
                                       false, UINT32_MAX, true, false, 0U, P);
    eng->active_tree = NULL;
    if (rc == 0) {
        eng->pos += P;
        eng->decode_forwarded_tokens += P;
    }
    eng->decode_ms += now_ms(eng) - t0;
    return rc;
}

int sc_engine_forward_tree_topk(
    sc_engine_t                   *eng,
    const sc_df2_tree_t           *tree,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    sc_gpu_topk_row_t             *out_rows
) {
    if (!eng || !tree || !sp || !out_rows || tree->n_nodes < 2U || tree->n_nodes > 8U) return -1;
    if (eng->pos + tree->n_nodes > eng->hp.idx_top_k) return -3;
    if (eng->ckpt_cap < tree->n_nodes) return -4;

    double t0 = now_ms(eng);
    const uint32_t P = tree->n_nodes;
    sc_spec_sample_params_t sp_q = *sp;
    if ((sp->repeat_penalty > 1.0f || sp->presence_penalty > 0.0f) && sp_q.top_k > 0 && sp_q.top_k < 32) {
        sp_q.top_k = 32;
    }
    sc_topk_req_t req = {
        .sp        = &sp_q,
        .pen_bits  = pen_bits,
        .pen_extra = NULL,
        .out_rows  = out_rows
    };
    eng->ckpt_pre_pos = eng->pos;
    eng->ckpt_had_mtp_draft = false;
    eng->active_tree = tree;
    int rc = forward_prefill_chunk_gpu(eng, tree->tokens, P, true, false, NULL,
                                       NULL, false, NULL, &req, NULL,
                                       false, UINT32_MAX, true, false, 0U, P);
    eng->active_tree = NULL;
    if (rc == 0) {
        eng->pos += P;
        eng->decode_forwarded_tokens += P;
    }
    eng->decode_ms += now_ms(eng) - t0;
    return rc;
}

int sc_engine_commit_tree_path(
    sc_engine_t         *eng,
    const sc_df2_tree_t *tree,
    uint32_t             pre_pos,
    const uint32_t      *path_nodes,
    uint32_t             n_path
) {
    if (!eng || !tree || !path_nodes || n_path == 0U || n_path > tree->n_nodes) return -1;
    const uint32_t win_node = path_nodes[n_path - 1U];
    if (win_node >= tree->n_nodes) return -1;
    double t0 = now_ms(eng);
    flush_open_cmd(eng);
    comp_wait(eng, eng->comp_val);
    xfer_wait(eng, eng->xfer_val);

    const sc_hparams_t *hp = &eng->hp;
    const uint32_t n_hkv = hp->n_heads_kv;
    const uint64_t idx_row_b = (uint64_t)hp->idx_key_length * 4ULL;
    bool need_kv_copy = false;
    for (uint32_t k = 1U; k < n_path; ++k) if (path_nodes[k] != k) { need_kv_copy = true; break; }

    /* Compact winning K/V + idx_raw rows into pre_pos + [0..n_path-1] (ascending k: path[k] >= k guaranteed!).
     * Insert a TRANSFER_READ -> TRANSFER_WRITE barrier only when k overwrites an earlier copy's source slot. */
    if (need_kv_copy) {
        VkCommandBuffer cmd = comp_begin(eng);
        uint8_t read_mask = 0U;
        for (uint32_t k = 1U; k < n_path; ++k) {
            uint32_t src_n = path_nodes[k];
            if (src_n == k) continue;
            if ((read_mask & (1U << k)) != 0U) {
                VkMemoryBarrier2 mb = {
                    .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                    .dstStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT
                };
                VkDependencyInfo dep = {
                    .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = 1U,
                    .pMemoryBarriers    = &mb
                };
                vkCmdPipelineBarrier2(cmd, &dep);
                read_mask = 0U;
            }
            uint32_t c_src = pre_pos + src_n;
            uint32_t c_dst = pre_pos + k;
            for (uint32_t il = 0U; il < eng->n_trunk; ++il) {
                if (hp->recurrent_layers[il]) continue;
                const sc_gpu_qsa_t *qc = &eng->qsa[eng->qsa_slot[il]];
                uint64_t row_b = (uint64_t)n_hkv * qc->kv_head_bytes;
                VkBufferCopy ck = { qc->k_off + (uint64_t)c_src * row_b, qc->k_off + (uint64_t)c_dst * row_b, row_b };
                VkBufferCopy cv = { qc->v_off + (uint64_t)c_src * row_b, qc->v_off + (uint64_t)c_dst * row_b, row_b };
                vkCmdCopyBuffer(cmd, qc->buf, qc->buf, 1U, &ck);
                vkCmdCopyBuffer(cmd, qc->buf, qc->buf, 1U, &cv);
                if (hp->compress_ratios[il] > 0) {
                    VkBufferCopy ci = {
                        qc->idx_raw_off + (uint64_t)(c_src & SC_IDX_RAW_RING_MASK) * idx_row_b,
                        qc->idx_raw_off + (uint64_t)(c_dst & SC_IDX_RAW_RING_MASK) * idx_row_b,
                        idx_row_b
                    };
                    vkCmdCopyBuffer(cmd, qc->buf, qc->buf, 1U, &ci);
                }
            }
            read_mask |= (uint8_t)(1U << src_n);
        }
        sc_vk_cmd_barrier_transfer_to_compute(cmd);
        uint64_t vc = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, vc);
    }

    /* Rebuild any QSA idx_pool rows crossed by compacted path [pre_pos .. pre_pos + n_path - 1] */
    for (uint32_t il = 0U; il < eng->n_trunk; ++il) {
        if (hp->recurrent_layers[il]) continue;
        const uint32_t kpool = (uint32_t)hp->compress_ratios[il];
        const sc_gpu_layer_t *L = &eng->layers[il];
        if (kpool == 0U || !L->idx_k_proj.bda || !L->idx_q_proj.bda) continue;
        uint32_t new_p[8], nn = 0U;
        int32_t  new_pos[8];
        for (uint32_t k = 0U; k < n_path; ++k) {
            uint32_t pt = pre_pos + k;
            if (((pt + 1U) % kpool) == 0U) {
                new_p[nn] = pt / kpool;
                new_pos[nn] = (int32_t)((pt / kpool) * kpool);
                nn++;
            }
        }
        if (nn > 0U) {
            const sc_gpu_qsa_t *qc = &eng->qsa[eng->qsa_slot[il]];
            memcpy(eng->bar_pf_ctrl_ptr + 0U, new_p, nn * sizeof(uint32_t));
            memcpy(eng->bar_pf_ctrl_ptr + SC_PF_SUB * 4U, new_pos, nn * sizeof(int32_t));
            VkCommandBuffer cmd = comp_begin(eng);
            pc_qsa_idx_t pi0 = {
                .a_bda = qc->idx_raw_bda, .b_bda = qc->idx_pool_bda, .c_bda = L->idx_k_norm,
                .d_bda = eng->bar_pf_ctrl_bda + 0ULL, .e_bda = eng->bar_pf_ctrl_bda + (uint64_t)SC_PF_SUB * 4ULL,
                .n_pool = nn, .top_k_pools = hp->idx_top_k / kpool, .max_sel = 2051U,
                .M = n_path, .mode = 0U, .eps = hp->rms_eps, .theta_base = hp->rope_freq_base,
                .rope_dim = hp->rope_dim,
                .sec0 = (uint32_t)hp->rope_sections[0], .sec1 = (uint32_t)hp->rope_sections[1],
                .sec2 = (uint32_t)hp->rope_sections[2]
            };
            sc_vk_cmd_dispatch(cmd, &eng->p_qsa_idx, &pi0, nn, 1U, 1U);
            uint64_t vp = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vp);
        }
    }

    /* Zero-copy O(1) swap live state to exact winning node checkpoint! */
    set_live_state_slot(eng, win_node);
    memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
    eng->pos             = pre_pos + n_path;
    eng->decode_tokens  += n_path;
    eng->decode_step_epoch++;
    if (eng->decode_step_epoch == 0U) eng->decode_step_epoch = 1U;
    eng->ple_prev_tok[0] = eng->ckpt_ple_prev[win_node][0];
    eng->ple_prev_tok[1] = eng->ckpt_ple_prev[win_node][1];
    eng->ckpt_count      = 0U;
    if (eng->df2_step_refs_n > 0U && eng->cache) {
        uint8_t win_mask = 0U;
        for (uint32_t k = 0U; k < n_path; ++k) win_mask |= (uint8_t)(1U << path_nodes[k]);
        for (uint32_t i = 0U; i < eng->df2_step_refs_n; ++i) {
            if ((eng->df2_step_refs[i].min_m & win_mask) == 0U) {
                uint32_t cl  = eng->df2_step_refs[i].cl;
                uint32_t eid = eng->df2_step_refs[i].eid;
                uint32_t cnt = eng->df2_step_refs[i].cnt;
                sc_cache_demote_cold(eng->cache, cl, eid);
                if (eng->exp_freq[cl][eid] >= cnt) eng->exp_freq[cl][eid] -= cnt;
                else eng->exp_freq[cl][eid] = 0U;
            }
        }
        eng->df2_step_refs_n = 0U;
    }
    if (eng->kv_tokens && pre_pos + n_path <= eng->max_ctx) {
        for (uint32_t k = 0U; k < n_path; ++k) eng->kv_tokens[pre_pos + k] = tree->tokens[path_nodes[k]];
        eng->kv_len = pre_pos + n_path;
    }

    /* Commit DFlash2 context taps for compacted winning path */
    if (eng->df2_loaded && eng->df2_taps_enabled && pre_pos == eng->df2.kv_pos) {
        if (!need_kv_copy && eng->df2_prep_valid && eng->df2_prep_pos == pre_pos && n_path <= eng->df2_prep_m) {
            (void)sc_engine_df2_commit(eng, pre_pos, n_path);
        } else {
            eng->df2_prep_valid = false;
            const uint32_t D = hp->hidden_size, n_taps = eng->df2_n_taps, tap_d = n_taps * D;
            const uint64_t row_b = (uint64_t)D * 4ULL;
            for (uint32_t ti = 0U; ti < n_taps; ++ti) {
                uint64_t src_off = eng->off_df2_taps + (uint64_t)ti * SC_SPEC_MAX_VERIFY_M * row_b;
                if (!sc_vk_copy_buffer_sync(&eng->vk, eng->scratch_slab.buffer, src_off,
                                            eng->df2.io_slab.buffer, 0ULL, (uint64_t)tree->n_nodes * row_b)) return -2;
                const float *src = (const float *)eng->df2.io_slab.mapped;
                for (uint32_t k = 0U; k < n_path; ++k) {
                    memcpy(eng->df2_taps_host + (size_t)k * tap_d + (size_t)ti * D,
                           src + (size_t)path_nodes[k] * D, (size_t)row_b);
                }
            }
            char err[192] = {0};
            int rc = sc_df2_vk_ingest_context(&eng->df2, eng->df2_taps_host, n_path, pre_pos, NULL, err, sizeof(err));
            if (rc != 0) return rc;
            eng->df2_synced_pos = eng->df2.kv_pos;
        }
    }
    eng->decode_ms += now_ms(eng) - t0;
    return 0;
}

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
) {
    if (!eng || !tokens || !out_accepted || !out_next_tok) return -1;
    if (n_tokens < 2U || n_tokens > 129U) return -1;
    if (eng->pos + n_tokens > eng->max_ctx) return -2;
    if (!ensure_kv_capacity(eng, eng->pos + n_tokens)) return -2;

    double t0 = now_ms(eng);
    const sc_hparams_t *hp = &eng->hp;
    const uint32_t D      = hp->hidden_size;
    const uint32_t hc     = hp->hc_count;
    const uint32_t hc_dim = hc * D;
    const uint32_t K      = n_tokens - 1U;
    const uint32_t pre_pos = eng->pos;
    const int32_t  pre_ple_prev[2] = { eng->ple_prev_tok[0], eng->ple_prev_tok[1] };

    eng->ckpt_count         = 0U;
    eng->in_mtp_draft       = false;
    eng->df2_taps_ready     = false;
    eng->df2_prep_valid     = false;
    eng->dn_replay_valid    = false;
    eng->dn_replay_n_save   = 0U;
    eng->step_act_exps      = 0U;
    eng->step_miss_exps     = 0U;

    flush_open_cmd(eng);
    if (eng->xfer_val > 0ULL) xfer_wait(eng, eng->xfer_val);
    comp_wait(eng, eng->comp_val);
    promo_pool_wait_all(&eng->promo_pool);
    markov_drain_unused(eng);
    if (!ensure_live_in_state_slab(eng)) return -2;
    flush_conv_alt_to_state(eng);
    memset(eng->conv_parity, 0, sizeof(eng->conv_parity));

    /* Check if zero-extra-VRAM DeltaNet+PLE+taps capture fits inside ckpt_slab[1..] */
    const uint64_t slot_bytes      = eng->state_slab.size;
    const uint64_t rp_layer_stride = (uint64_t)n_tokens * (8256ULL * 4ULL);
    const uint64_t rp_total        = (uint64_t)eng->n_recr * rp_layer_stride;
    const uint64_t ple_total       = (uint64_t)n_tokens * eng->state_ple_bytes;
    const uint64_t taps_total      = eng->df2_taps_enabled ? ((uint64_t)eng->df2_n_taps * (uint64_t)n_tokens * (uint64_t)D * 4ULL) : 0ULL;
    const uint64_t bnd_total       = eng->ds2_loaded ? ((uint64_t)n_tokens * (uint64_t)D * 4ULL) : 0ULL;

    const uint64_t rp_off    = slot_bytes;
    const uint64_t ple_off   = (rp_off + rp_total + 63ULL) & ~63ULL;
    const uint64_t taps_off  = (ple_off + ple_total + 63ULL) & ~63ULL;
    const uint64_t bnd34_off = (taps_off + taps_total + 63ULL) & ~63ULL;
    const uint64_t bnd38_off = (bnd34_off + bnd_total + 63ULL) & ~63ULL;
    const uint64_t hprev_off = (bnd38_off + bnd_total + 63ULL) & ~63ULL;
    const uint64_t end_off   = hprev_off + bnd_total;

    const bool can_fast_rp = (eng->ckpt_cap >= 1U) && (eng->ckpt_slab.buffer != VK_NULL_HANDLE) &&
                             (end_off <= eng->ckpt_slab.alloc_size);
    const bool has_ckpt0   = (eng->ckpt_cap >= 1U) && (eng->ckpt_slab.buffer != VK_NULL_HANDLE);
    if (!has_ckpt0) return -3;

    /* Save pre-burst state_slab -> ckpt_slab[0] before running prefill verifier */
    if (!copy_buf_on_compute(eng, eng->state_slab.buffer, 0ULL,
                             eng->ckpt_slab.buffer, 0ULL, slot_bytes)) {
        return -4;
    }

    eng->burst_cap_active      = can_fast_rp;
    eng->burst_cap_p           = n_tokens;
    eng->burst_rp_off          = rp_off;
    eng->burst_rp_layer_stride = rp_layer_stride;
    eng->burst_ple_off         = ple_off;
    eng->burst_taps_off        = taps_off;
    eng->burst_bnd34_off       = bnd34_off;
    eng->burst_bnd38_off       = bnd38_off;
    eng->burst_hprev_off       = hprev_off;

    const bool prev_df2_pf = eng->df2_pf_active;
    const bool prev_ds2_pf = eng->ds2_pf_active;
    eng->df2_pf_active = false;
    eng->ds2_pf_active = false;

    int rc = forward_prefill_chunk_gpu(eng, tokens, n_tokens,
                                       false, false, NULL, NULL, false, NULL, NULL,
                                       NULL, false, UINT32_MAX,
                                       false, false, 0U, 0U);
    eng->df2_pf_active    = prev_df2_pf;
    eng->ds2_pf_active    = prev_ds2_pf;
    eng->burst_cap_active = false;
    if (rc != 0) return rc;

    /* Chunked LM head verification with early stop on first reject.
     * Greedy (pick_fn == NULL): 64 rows/pass via bda_pf_moe_exp (1 output.weight read!).
     * Stochastic/penalty (pick_fn != NULL): 16 rows/pass via cmd_topk_logits_bda.
     */
    const bool lm_q8 = mat_needs_q8_1(eng->output_weight.type);
    const uint32_t lm_step = (pick_fn == NULL) ? SC_BURST_LM_MAX : 16U;
    const bool has_pen = (sp != NULL) && (sp->repeat_penalty > 1.0f || sp->presence_penalty > 0.0f);
    const uint32_t pen_words = (hp->vocab_size + 31U) >> 5U;
    uint32_t *cur_pen_bits = NULL;
    if (pick_fn != NULL && has_pen) {
        cur_pen_bits = (uint32_t *)calloc(pen_words, sizeof(uint32_t));
        if (!cur_pen_bits) return -5;
        if (pen_bits) memcpy(cur_pen_bits, pen_bits, (size_t)pen_words * sizeof(uint32_t));
    }

    uint32_t accepted = 0U;
    int32_t  next_tok = 0;
    bool     decided  = false;
    for (uint32_t m0 = 0U; m0 < n_tokens && !decided; m0 += lm_step) {
        uint32_t sm = n_tokens - m0;
        if (sm > lm_step) sm = lm_step;
        VkCommandBuffer cmd = comp_begin(eng);
        const VkDeviceAddress h_src = eng->bda_pf_res_hc + (uint64_t)m0 * hc_dim * 4ULL;
        cmd_hc_mix(eng, cmd, h_src, eng->output_hc_norm, NULL,
                   &eng->output_hc_down, &eng->output_hc_up, eng->bda_cur,
                   lm_q8 ? eng->bda_cur_q8 : 0ULL, 0ULL, sm);
        sc_vk_cmd_barrier_compute(cmd);
        if (can_fast_rp && eng->ds2_loaded) {
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy chp = {
                eng->off_cur,
                hprev_off + (uint64_t)m0 * D * 4ULL,
                (uint64_t)sm * D * 4ULL
            };
            vkCmdCopyBuffer(cmd, eng->scratch_slab.buffer, eng->ckpt_slab.buffer, 1U, &chp);
            sc_vk_cmd_barrier_transfer_to_compute(cmd);
        }
        if (eng->lm_lora_loaded) {
            cmd_lm_lora_compute_z(eng, cmd, eng->bda_cur, sm);
            sc_vk_cmd_barrier_compute(cmd);
        }
        cmd_matvec(eng, cmd, &eng->output_weight, eng->bda_cur,
                   lm_q8 ? eng->bda_cur_q8 : 0ULL, eng->bda_pf_moe_exp, sm, 0U, 1.0f);
        if (eng->lm_lora_loaded) {
            sc_vk_cmd_barrier_compute(cmd);
            cmd_lm_lora_add_y(eng, cmd, eng->bda_pf_moe_exp, sm);
            sc_vk_cmd_barrier_compute(cmd);
        }
        if (pick_fn == NULL) {
            cmd_argmax_logits_bda_ex(eng, cmd, eng->bda_pf_moe_exp, sm, hp->vocab_size,
                                     hp->vocab_size, 0U, 0U, false);
        } else {
            int32_t pen_extra[16];
            for (uint32_t j = 0U; j < 16U; ++j) pen_extra[j] = -1;
            for (uint32_t j = 0U; j < 16U && m0 + 1U + j < n_tokens; ++j) {
                pen_extra[j] = tokens[m0 + 1U + j];
            }
            sc_topk_req_t req = {
                .sp        = sp,
                .pen_bits  = cur_pen_bits,
                .pen_extra = has_pen ? pen_extra : NULL,
                .out_rows  = NULL
            };
            int32_t pe[3], d_ids[4];
            bool hp_out = false, hd_out = false;
            uint64_t pen_bda = prep_topk_inputs(eng, tokens + m0, sm, &req, 0U, pe, d_ids, &hp_out, &hd_out);
            if (pen_bda != 0ULL || hd_out) cmd_barrier_host_to_gpu(cmd);
            cmd_topk_logits_bda(eng, cmd, eng->bda_pf_moe_exp, sm, hp->vocab_size,
                                hp->vocab_size, 0U, 0U,
                                sp, pen_bda, hp_out && sm > 1U, hd_out);
        }
        uint64_t vlm = comp_submit(eng, cmd, VK_NULL_HANDLE, 0);
        comp_wait(eng, vlm);
        reap_flush_pending(eng);

        for (uint32_t r = 0U; r < sm; ++r) {
            uint32_t gm = m0 + r;
            if (pick_fn == NULL) {
                int32_t t_tok = eng->rb_argmax[r * 3U];
                if (gm < K) {
                    if (t_tok == tokens[gm + 1U]) {
                        accepted++;
                    } else {
                        next_tok = t_tok;
                        decided  = true;
                        break;
                    }
                } else {
                    next_tok = t_tok;
                    decided  = true;
                    break;
                }
            } else {
                int32_t d_tok = (gm < K) ? tokens[gm + 1U] : -1;
                int32_t chosen = 0;
                int pr = pick_fn(pick_ctx, gm, &eng->rb_topk[r], d_tok, &chosen);
                if (gm < K && pr == 1) {
                    accepted++;
                } else {
                    next_tok = chosen;
                    decided  = true;
                    break;
                }
            }
        }
        if (!decided && cur_pen_bits) {
            for (uint32_t r = 0U; r < sm; ++r) {
                uint32_t ti = m0 + 1U + r;
                if (ti < n_tokens) {
                    int32_t tok_id = tokens[ti];
                    if (tok_id >= 0 && (uint32_t)tok_id < hp->vocab_size) {
                        cur_pen_bits[(uint32_t)tok_id >> 5U] |= (1U << ((uint32_t)tok_id & 31U));
                    }
                }
            }
        }
    }
    free(cur_pen_bits);

    const uint32_t n_emitted = accepted + 1U;
    const uint32_t new_pos   = pre_pos + n_emitted;

    /* Save verified trunk hidden state for optional blk.40 MTP continuation */
    if (eng->has_mtp || out_last_h != NULL) {
        uint64_t h_src_off = eng->off_pf_res_hc + (uint64_t)(n_emitted - 1U) * hc_dim * 4ULL;
        if (eng->has_mtp) {
            (void)copy_buf_on_compute(eng, eng->scratch_slab.buffer, h_src_off,
                                      eng->scratch_slab.buffer, eng->off_mtp_h_trunk,
                                      (uint64_t)hc_dim * 4ULL);
        }
        if (out_last_h != NULL) {
            if (copy_buf_on_compute(eng, eng->scratch_slab.buffer, h_src_off,
                                    eng->rb_slab.buffer, eng->rb_h_nextn_off,
                                    (uint64_t)hc_dim * 4ULL)) {
                memcpy(out_last_h, eng->rb_h_nextn, (size_t)hc_dim * sizeof(float));
            }
        }
    }

    /* Exact state rollback when any draft was rejected (accepted < K) */
    if (accepted < K) {
        if (can_fast_rp) {
            VkCommandBuffer rcmd = comp_begin(eng);
            for (uint32_t il = 0U; il < hp->n_layers; ++il) {
                if (eng->recr_slot[il] < 0) continue;
                const uint32_t r = (uint32_t)eng->recr_slot[il];
                const sc_gpu_recr_t *rs = &eng->recr[r];
                pc_dn_burst_rp_t rp = {
                    .rp_bda       = eng->ckpt_slab.bda + rp_off + (uint64_t)r * rp_layer_stride,
                    .ck_ssm_bda   = eng->ckpt_slab.bda + rs->ssm_off,
                    .dst_ssm_bda  = eng->state_slab.bda + rs->ssm_off,
                    .ck_conv_bda  = eng->ckpt_slab.bda + rs->conv_off,
                    .dst_conv_bda = eng->state_slab.bda + rs->conv_off,
                    .w_conv_bda   = eng->layers[il].ssm_conv1d,
                    .ssm_dt_bda   = eng->layers[il].ssm_dt,
                    .ssm_a_bda    = eng->layers[il].ssm_a,
                    .M            = n_emitted,
                    .eps          = hp->rms_eps,
                    .n_k_heads    = hp->ssm_group_count,
                    .pad          = 0U
                };
                sc_vk_cmd_dispatch(rcmd, &eng->p_dn_burst_rp, &rp, hp->ssm_time_step_rank, 8U, 1U);
            }
            if (eng->state_ple_bytes > 0ULL) {
                sc_vk_cmd_barrier_compute_to_transfer(rcmd);
                VkBufferCopy c_ple = {
                    ple_off + (uint64_t)(n_emitted - 1U) * eng->state_ple_bytes,
                    eng->ple_hist_off,
                    eng->state_ple_bytes
                };
                vkCmdCopyBuffer(rcmd, eng->ckpt_slab.buffer, eng->state_slab.buffer, 1U, &c_ple);
                sc_vk_cmd_barrier_transfer_to_compute(rcmd);
            } else {
                sc_vk_cmd_barrier_compute(rcmd);
            }
            uint64_t vrp = comp_submit(eng, rcmd, VK_NULL_HANDLE, 0);
            comp_wait(eng, vrp);
            memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
            eng->pos             = new_pos;
            eng->kv_len          = new_pos;
            eng->ple_prev_tok[0] = tokens[n_emitted - 1U];
            eng->ple_prev_tok[1] = (n_emitted >= 2U) ? tokens[n_emitted - 2U] : pre_ple_prev[0];
        } else {
            /* Safe Strategy-1 fallback when ckpt_slab cannot hold burst replay buffers */
            if (!copy_buf_on_compute(eng, eng->ckpt_slab.buffer, 0ULL,
                                     eng->state_slab.buffer, 0ULL, slot_bytes)) {
                return -6;
            }
            memset(eng->conv_parity, 0, sizeof(eng->conv_parity));
            eng->pos             = pre_pos;
            eng->kv_len          = pre_pos;
            eng->ple_prev_tok[0] = pre_ple_prev[0];
            eng->ple_prev_tok[1] = pre_ple_prev[1];
            const bool df2_p = eng->df2_loaded && eng->df2_taps_enabled;
            const bool ds2_p = eng->ds2_loaded && eng->df2_taps_enabled;
            if (ds2_p) eng->ds2_pf_active = true;
            if (n_emitted <= SC_MAX_BATCH_GPU) {
                rc = forward_chunk_gpu(eng, tokens, n_emitted, false, false, NULL, NULL, false, NULL, NULL,
                                       out_last_h, true, eng->has_mtp ? 0U : UINT32_MAX,
                                       false, 0U, 0U, 0U);
            } else {
                rc = forward_prefill_chunk_gpu(eng, tokens, n_emitted, false, false, NULL, NULL, false, NULL, NULL,
                                               out_last_h, true, eng->has_mtp ? 0U : UINT32_MAX,
                                               false, false, 0U, 0U);
            }
            eng->ds2_pf_active = false;
            if (rc != 0) return rc;
            if (ds2_p) {
                eng->ds2_pf_n = n_emitted;
                (void)sc_engine_df2_commit(eng, pre_pos, n_emitted);
                eng->ds2_pf_n = 0U;
            } else if (df2_p && eng->df2.kv_pos == pre_pos) {
                sc_df2_vk_set_kv_pos(&eng->df2, new_pos);
                eng->df2_synced_pos = new_pos;
            }
        }
    }

    /* Post-burst DFlash2 / DSpine2 context tap sync from captured burst buffers */
    if (can_fast_rp && eng->ds2_loaded && eng->df2_taps_enabled && pre_pos == eng->ds2_synced_pos) {
        const uint64_t row_b = (uint64_t)D * 4ULL;
        const uint32_t last_m = n_emitted - 1U;
        const uint32_t k_tail = (n_emitted < 3U) ? n_emitted : 3U;
        for (uint32_t ti = 0U; ti < eng->df2_n_taps; ++ti) {
            uint64_t src = taps_off + ((uint64_t)ti * n_tokens + last_m) * row_b;
            if (sc_vk_copy_buffer_sync(&eng->vk, eng->ckpt_slab.buffer, src,
                                       eng->ds2.io_slab.buffer, 0ULL, row_b)) {
                memcpy(eng->df2_taps_host + (size_t)ti * D, eng->ds2.io_ptr, (size_t)row_b);
            }
        }
        if (sc_vk_copy_buffer_sync(&eng->vk, eng->ckpt_slab.buffer, hprev_off + (uint64_t)last_m * row_b,
                                   eng->ds2.io_slab.buffer, 0ULL, row_b)) {
            memcpy(eng->ds2_h_prev_host, eng->ds2.io_ptr, (size_t)row_b);
            eng->ds2_h_prev_ready = true;
        }
        for (uint32_t s = 0U; s < 3U - k_tail; ++s) {
            memcpy(eng->ds2_bnd34_host + (size_t)s * D, eng->ds2_bnd34_host + (size_t)(s + k_tail) * D, (size_t)row_b);
            memcpy(eng->ds2_bnd38_host + (size_t)s * D, eng->ds2_bnd38_host + (size_t)(s + k_tail) * D, (size_t)row_b);
            eng->ds2_bnd_valid[s] = eng->ds2_bnd_valid[s + k_tail];
        }
        if (sc_vk_copy_buffer_sync(&eng->vk, eng->ckpt_slab.buffer,
                                   bnd34_off + (uint64_t)(n_emitted - k_tail) * row_b,
                                   eng->ds2.io_slab.buffer, 0ULL, (uint64_t)k_tail * row_b)) {
            memcpy(eng->ds2_bnd34_host + (size_t)(3U - k_tail) * D, eng->ds2.io_ptr, (size_t)k_tail * (size_t)row_b);
        }
        if (sc_vk_copy_buffer_sync(&eng->vk, eng->ckpt_slab.buffer,
                                   bnd38_off + (uint64_t)(n_emitted - k_tail) * row_b,
                                   eng->ds2.io_slab.buffer, 0ULL, (uint64_t)k_tail * row_b)) {
            memcpy(eng->ds2_bnd38_host + (size_t)(3U - k_tail) * D, eng->ds2.io_ptr, (size_t)k_tail * (size_t)row_b);
        }
        for (uint32_t s = 3U - k_tail; s < 3U; ++s) eng->ds2_bnd_valid[s] = 1U;
        eng->ds2_synced_pos = new_pos;
        eng->df2_synced_pos = new_pos;
        eng->ds2_last_h_m   = 0U;
    } else if (can_fast_rp && eng->df2_loaded && eng->df2_taps_enabled && pre_pos == eng->df2.kv_pos) {
        const uint32_t n_taps = eng->df2_n_taps;
        const uint32_t tap_d  = n_taps * D;
        const uint64_t row_b  = (uint64_t)D * 4ULL;
        const uint32_t win    = eng->df2.hdr.sliding_window;
        const uint32_t m_start = (win > 0U && n_emitted > win) ? (n_emitted - win) : 0U;
        if (m_start > 0U) sc_df2_vk_set_kv_pos(&eng->df2, pre_pos + m_start);
        const uint64_t io_cap_rows = eng->df2.io_slab.alloc_size / row_b;
        uint32_t chunk_m = (io_cap_rows >= 1ULL && io_cap_rows < SC_SPEC_MAX_VERIFY_M)
                         ? (uint32_t)io_cap_rows : SC_SPEC_MAX_VERIFY_M;
        for (uint32_t m0 = m_start; m0 < n_emitted; m0 += chunk_m) {
            uint32_t cm = n_emitted - m0;
            if (cm > chunk_m) cm = chunk_m;
            for (uint32_t ti = 0U; ti < n_taps; ++ti) {
                uint64_t src_off = taps_off + ((uint64_t)ti * n_tokens + m0) * row_b;
                if (!sc_vk_copy_buffer_sync(&eng->vk, eng->ckpt_slab.buffer, src_off,
                                            eng->df2.io_slab.buffer, 0ULL, (uint64_t)cm * row_b)) {
                    return -7;
                }
                const float *src = (const float *)eng->df2.io_slab.mapped;
                for (uint32_t m = 0U; m < cm; ++m) {
                    memcpy(eng->df2_taps_host + (size_t)m * tap_d + (size_t)ti * D,
                           src + (size_t)m * D, (size_t)row_b);
                }
            }
            char err[192] = {0};
            rc = sc_df2_vk_ingest_context(&eng->df2, eng->df2_taps_host, cm, pre_pos + m0, NULL, err, sizeof(err));
            if (rc != 0) return rc;
        }
        eng->df2_synced_pos = eng->df2.kv_pos;
    }

    if (eng->kv_tokens && new_pos <= eng->max_ctx) {
        eng->kv_len = new_pos;
    }
    eng->ckpt_count              = 0U;
    eng->dn_replay_valid         = false;
    eng->dn_replay_n_save        = 0U;
    eng->decode_tokens          += n_emitted;
    eng->decode_forwarded_tokens += n_tokens;
    eng->decode_ms              += now_ms(eng) - t0;
    *out_accepted                = accepted;
    *out_next_tok                = next_tok;
    return 0;
}
