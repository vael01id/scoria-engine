#include "scoria_dflash2_vk.h"
#include "scoria_quant.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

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
} df2_pc_matvec_t;

typedef struct {
    uint64_t src_bda;
    uint64_t dst_bda;
    uint32_t K;
    uint32_t M;
} df2_pc_quant_t;

typedef struct {
    uint64_t x_bda;
    uint64_t res_bda;
    uint64_t w_bda;
    uint64_t out_bda;
    uint32_t M;
    uint32_t H;
    uint32_t block_size;
    uint32_t taps;
    uint32_t group_size;
    uint32_t mode;
    uint32_t flags;
    float    eps;
} df2_pc_conv_t;

typedef struct {
    uint64_t in_bda;
    uint64_t aux0_bda;
    uint64_t aux1_bda;
    uint64_t out_bda;
    uint64_t kv_cache_bda;
    uint64_t vc_cache_bda;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t window;
    uint32_t M;
    uint32_t pos0;
    uint32_t mode;
    float    eps;
    float    scale;
    uint32_t pad;
} df2_pc_attn_t;

_Static_assert(sizeof(df2_pc_matvec_t) == 48, "df2_pc_matvec_t");
_Static_assert(sizeof(df2_pc_quant_t)  == 24, "df2_pc_quant_t");
_Static_assert(sizeof(df2_pc_conv_t)   == 64, "df2_pc_conv_t");
_Static_assert(sizeof(df2_pc_attn_t)   == 88, "df2_pc_attn_t");

static void df2_vk_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0U) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static bool load_spv(sc_vk_ctx_t *vk, const char *spv_dir, const char *fname,
                     uint32_t push_sz, uint32_t sg_sz, sc_vk_pipeline_t *out) {
    char path[640];
    snprintf(path, sizeof(path), "%s/%s", spv_dir, fname);
    return sc_vk_pipeline_create_file(vk, path, push_sz, sg_sz, NULL, out);
}

static void cmd_quant_q8_1(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                           VkDeviceAddress src, VkDeviceAddress dst,
                           uint32_t K, uint32_t M) {
    df2_pc_quant_t pc = {
        .src_bda = src,
        .dst_bda = dst,
        .K       = K,
        .M       = M
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_quant_q8_1, &pc, K >> 5U, M, 1U);
}

static void cmd_gemm_quant(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                           const sc_df2_mat_t *w, VkDeviceAddress x_q8,
                           VkDeviceAddress y, uint32_t M) {
    df2_pc_matvec_t pc = {
        .w_bda = w->bda,
        .x_bda = x_q8,
        .y_bda = y,
        .N     = w->N,
        .K     = w->K,
        .M     = M,
        .accum = 0U,
        .scale = 1.0f,
        .pad   = 0U
    };
    if (w->ggml_type == SC_TYPE_Q4_K && w->K == 2048U && M >= 2U &&
        df2->p_gemm_q4_k_lds.pipeline != VK_NULL_HANDLE) {
        const uint32_t gx_lds = (w->N + 15U) / 16U;
        sc_vk_cmd_dispatch(cmd, &df2->p_gemm_q4_k_lds, &pc, gx_lds, 1U, 1U);
        return;
    }
    const sc_vk_pipeline_t *pipe = (w->ggml_type == SC_TYPE_Q4_K)
                                 ? &df2->p_gemm_q4_k
                                 : &df2->p_gemm_q8_0;
    const uint32_t rows_per_wg = 128U / 32U; /* 4 Wave32 subgroups/WG */
    const uint32_t gx = (w->N + rows_per_wg - 1U) / rows_per_wg;
    sc_vk_cmd_dispatch(cmd, pipe, &pc, gx, 1U, 1U);
}

static void cmd_gemm_f16(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                         const sc_df2_mat_t *w, VkDeviceAddress x_f32,
                         VkDeviceAddress y_f32, uint32_t M) {
    const uint32_t rows_per_wg = 128U / 32U;
    const uint32_t gx = (w->N + rows_per_wg - 1U) / rows_per_wg;
    uint32_t done = 0U;
    while (done < M) {
        uint32_t sm = M - done;
        if (sm > 4U) sm = 4U;
        df2_pc_matvec_t pc = {
            .w_bda = w->bda,
            .x_bda = x_f32 + (uint64_t)done * (uint64_t)w->K * 4ULL,
            .y_bda = y_f32 + (uint64_t)done * (uint64_t)w->N * 4ULL,
            .N     = w->N,
            .K     = w->K,
            .M     = sm,
            .accum = 0U,
            .scale = 1.0f,
            .pad   = 0U
        };
        sc_vk_cmd_dispatch(cmd, &df2->p_mv_f16, &pc, gx, 1U, 1U);
        done += sm;
    }
}

static void cmd_rmsnorm(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                        VkDeviceAddress x, VkDeviceAddress res,
                        VkDeviceAddress w, VkDeviceAddress out,
                        uint32_t M, uint32_t H, bool add_res) {
    df2_pc_conv_t pc = {
        .x_bda      = x,
        .res_bda    = res,
        .w_bda      = w,
        .out_bda    = out,
        .M          = M,
        .H          = H,
        .block_size = df2->hdr.block_size,
        .taps       = df2->hdr.conv_kernel_size,
        .group_size = df2->hdr.conv_group_size,
        .mode       = 0U,
        .flags      = add_res ? 1U : 0U,
        .eps        = df2->hdr.rms_eps
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_df2_conv, &pc, M, 1U, 1U);
}

static void cmd_grouped_conv(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                             VkDeviceAddress x, VkDeviceAddress delta,
                             VkDeviceAddress base_k, VkDeviceAddress out,
                             uint32_t M, uint32_t side) {
    df2_pc_conv_t pc = {
        .x_bda      = x,
        .res_bda    = delta,
        .w_bda      = base_k,
        .out_bda    = out,
        .M          = M,
        .H          = df2->hdr.hidden_size,
        .block_size = df2->hdr.block_size,
        .taps       = df2->hdr.conv_kernel_size,
        .group_size = df2->hdr.conv_group_size,
        .mode       = 1U,
        .flags      = side & 1U,
        .eps        = 0.0f
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_df2_conv, &pc, M, 1U, 1U);
}

static void cmd_gather_taps(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                            VkDeviceAddress planar_taps_bda, VkDeviceAddress dst_interleaved,
                            uint32_t stride_toks, uint32_t M) {
    const uint32_t total = M * df2->hdr.n_taps * df2->hdr.hidden_size;
    df2_pc_conv_t pc = {
        .x_bda      = planar_taps_bda,
        .res_bda    = 0ULL,
        .w_bda      = 0ULL,
        .out_bda    = dst_interleaved,
        .M          = M,
        .H          = df2->hdr.hidden_size,
        .block_size = df2->hdr.block_size,
        .taps       = df2->hdr.n_taps,
        .group_size = stride_toks,
        .mode       = 4U
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_df2_conv, &pc, (total + 255U) / 256U, 1U, 1U);
}

static void cmd_swiglu(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                       VkDeviceAddress gate, VkDeviceAddress up,
                       VkDeviceAddress out, uint32_t total) {
    df2_pc_conv_t pc = {
        .x_bda   = gate,
        .res_bda = up,
        .w_bda   = 0ULL,
        .out_bda = out,
        .M       = 1U,
        .H       = total,
        .mode    = 2U
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_df2_conv, &pc, (total + 255U) / 256U, 1U, 1U);
}

static void cmd_qk_norm_rope(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                             VkDeviceAddress x_in, VkDeviceAddress w_norm,
                             VkDeviceAddress out_f32, VkDeviceAddress k_cache,
                             uint32_t n_heads, uint32_t M, uint32_t pos0) {
    df2_pc_attn_t pc = {
        .in_bda       = x_in,
        .aux0_bda     = w_norm,
        .aux1_bda     = df2->bda_inv_freq,
        .out_bda      = out_f32,
        .kv_cache_bda = k_cache,
        .vc_cache_bda = 0ULL,
        .n_q          = n_heads,
        .n_kv         = df2->hdr.n_heads_kv,
        .head_dim     = df2->hdr.head_dim,
        .window       = df2->hdr.sliding_window,
        .M            = M,
        .pos0         = pos0,
        .mode         = 0U,
        .eps          = df2->hdr.rms_eps,
        .scale        = 1.0f / sqrtf((float)df2->hdr.head_dim)
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_df2_attn, &pc, n_heads, M, 1U);
}

static void cmd_v_store(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                        VkDeviceAddress v_in, VkDeviceAddress v_cache,
                        uint32_t M, uint32_t pos0) {
    df2_pc_attn_t pc = {
        .in_bda       = v_in,
        .kv_cache_bda = v_cache,
        .n_q          = df2->hdr.n_heads_q,
        .n_kv         = df2->hdr.n_heads_kv,
        .head_dim     = df2->hdr.head_dim,
        .window       = df2->hdr.sliding_window,
        .M            = M,
        .pos0         = pos0,
        .mode         = 1U
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_df2_attn, &pc, df2->hdr.n_heads_kv, M, 1U);
}

static void cmd_attn_gqa(sc_df2_vk_t *df2, VkCommandBuffer cmd,
                         VkDeviceAddress q, VkDeviceAddress k_blk, VkDeviceAddress v_blk,
                         VkDeviceAddress k_cache, VkDeviceAddress v_cache,
                         VkDeviceAddress out, uint32_t M, uint32_t pos0) {
    df2_pc_attn_t pc = {
        .in_bda       = q,
        .aux0_bda     = k_blk,
        .aux1_bda     = v_blk,
        .out_bda      = out,
        .kv_cache_bda = k_cache,
        .vc_cache_bda = v_cache,
        .n_q          = df2->hdr.n_heads_q,
        .n_kv         = df2->hdr.n_heads_kv,
        .head_dim     = df2->hdr.head_dim,
        .window       = df2->hdr.sliding_window,
        .M            = M,
        .pos0         = pos0,
        .mode         = 2U,
        .eps          = df2->hdr.rms_eps,
        .scale        = 1.0f / sqrtf((float)df2->hdr.head_dim)
    };
    sc_vk_cmd_dispatch(cmd, &df2->p_df2_attn, &pc, df2->hdr.n_heads_q, M, 1U);
}

static bool resolve_tensor_bda(const sc_df2_pack_t *pack, const sc_df2_vk_t *df2,
                               const char *name, VkDeviceAddress *out_bda,
                               sc_df2_mat_t *out_mat, char *err_buf, size_t err_cap) {
    const sc_df2_tensor_desc_t *t = sc_df2_find_tensor(pack, name);
    if (!t || t->placement != SC_DF2_PLACE_GPU) {
        df2_vk_err(err_buf, err_cap, "missing GPU tensor in .scdf2: %s", name);
        return false;
    }
    const VkDeviceAddress addr = df2->weight_slab.bda + t->slab_offset;
    if (out_bda) *out_bda = addr;
    if (out_mat) {
        out_mat->bda       = addr;
        out_mat->ggml_type = t->ggml_type;
        out_mat->K         = t->dims[0];
        out_mat->N         = (t->n_dims >= 2U) ? t->dims[1] : 1U;
    }
    return true;
}

static bool upload_slab_chunked(sc_df2_vk_t *df2, const char *path,
                                uint64_t file_off, uint64_t total_bytes,
                                VkBuffer dst_buf, char *err_buf, size_t err_cap) {
    const uint64_t chunk_cap = df2->io_slab.size;
    uint64_t done = 0ULL;
    while (done < total_bytes) {
        uint64_t n = total_bytes - done;
        if (n > chunk_cap) n = chunk_cap;
        if (sc_df2_read_region(path, file_off + done, n, df2->io_slab.mapped, err_buf, err_cap) != 0) {
            return false;
        }
        if (!sc_vk_copy_buffer_sync(df2->vk, df2->io_slab.buffer, 0ULL, dst_buf, done, n)) {
            df2_vk_err(err_buf, err_cap, "Vulkan upload copy failed at offset %llu", (unsigned long long)done);
            return false;
        }
        done += n;
    }
    return true;
}

int sc_df2_vk_init(
    sc_vk_ctx_t *vk,
    const char  *scdf2_path,
    const char  *spv_dir,
    sc_df2_vk_t *out,
    char        *err_buf,
    size_t       err_cap
) {
    if (!vk || !scdf2_path || !out) {
        df2_vk_err(err_buf, err_cap, "null argument to sc_df2_vk_init");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->vk = vk;

    /* 1. Metadata + FNV-64 verification + Host RAM selector tables only (zero mmap) */
    sc_df2_pack_t pack;
    if (sc_df2_open(scdf2_path, false, true, &pack, err_buf, err_cap) != 0) {
        return -2;
    }
    out->hdr = pack.hdr;
    const uint32_t L = out->hdr.n_layers;
    const uint32_t H = out->hdr.hidden_size;
    const uint32_t I = out->hdr.intermediate_size;
    const uint32_t n_q = out->hdr.n_heads_q;
    const uint32_t n_kv = out->hdr.n_heads_kv;
    const uint32_t D_h = out->hdr.head_dim;
    const uint32_t win = out->hdr.sliding_window;
    const uint32_t n_taps = out->hdr.n_taps;
    const uint32_t B_max = (out->hdr.block_size > 16U) ? out->hdr.block_size : 16U;
    out->max_batch = B_max;

    if (L == 0U || L > SC_DF2_MAX_LAYERS || D_h != 128U || (H % out->hdr.conv_group_size) != 0U) {
        df2_vk_err(err_buf, err_cap, "unsupported DFlash2 geometry (L=%u D_h=%u H=%u)", L, D_h, H);
        sc_df2_close(&pack);
        return -3;
    }
    if (out->hdr.selector_type != SC_TYPE_Q8_0 && out->hdr.selector_type != SC_TYPE_F16) {
        df2_vk_err(err_buf, err_cap, "unsupported selector_type=%u", out->hdr.selector_type);
        sc_df2_close(&pack);
        return -3;
    }

    /* Take ownership of VirtualAlloc host_buf for CandidateSelector codebooks */
    const sc_df2_tensor_desc_t *tp = sc_df2_find_tensor(&pack, "candidate_selector.predecessor_codebook");
    const sc_df2_tensor_desc_t *ts = sc_df2_find_tensor(&pack, "candidate_selector.successor_codebook");
    if (!tp || !ts || tp->placement != SC_DF2_PLACE_HOST || ts->placement != SC_DF2_PLACE_HOST) {
        df2_vk_err(err_buf, err_cap, "missing host CandidateSelector codebooks");
        sc_df2_close(&pack);
        return -4;
    }
    out->host_sel_buf   = pack.host_buf;
    pack.host_buf       = NULL; /* transferred ownership */
    out->sel_pred_table = out->host_sel_buf + tp->slab_offset;
    out->sel_succ_table = out->host_sel_buf + ts->slab_offset;
    out->sel_row_bytes  = (out->hdr.selector_type == SC_TYPE_F16)
                        ? ((uint64_t)out->hdr.selector_rank * 2ULL)
                        : (uint64_t)sc_quant_row_bytes(SC_TYPE_Q8_0, (size_t)out->hdr.selector_rank);

    /* 2. Locate SPV directory & load pipelines */
    char spv_buf[512];
    const char *dir = spv_dir;
    if (!dir || dir[0] == '\0') {
        snprintf(spv_buf, sizeof(spv_buf), "build/spv");
        dir = spv_buf;
    }
    bool ok = true;
    ok &= load_spv(vk, dir, "quantize_q8_1.spv",    sizeof(df2_pc_quant_t),  32U, &out->p_quant_q8_1);
    ok &= load_spv(vk, dir, "gemm_q4_k.spv",        sizeof(df2_pc_matvec_t), 32U, &out->p_gemm_q4_k);
    ok &= load_spv(vk, dir, "gemm_q4_k_lds.spv",    sizeof(df2_pc_matvec_t), 32U, &out->p_gemm_q4_k_lds);
    ok &= load_spv(vk, dir, "gemm_q8_0.spv",        sizeof(df2_pc_matvec_t), 32U, &out->p_gemm_q8_0);
    ok &= load_spv(vk, dir, "matvec_f16.spv",       sizeof(df2_pc_matvec_t), 32U, &out->p_mv_f16);
    ok &= load_spv(vk, dir, "df2_grouped_conv.spv", sizeof(df2_pc_conv_t),   32U, &out->p_df2_conv);
    ok &= load_spv(vk, dir, "df2_attn.spv",         sizeof(df2_pc_attn_t),   32U, &out->p_df2_attn);
    if (!ok) {
        df2_vk_err(err_buf, err_cap, "failed loading DFlash2 SPIR-V shaders from %s", dir);
        sc_df2_close(&pack);
        sc_df2_vk_destroy(out);
        return -5;
    }

    /* 3. Allocate DEVICE_LOCAL weight slab, sliding-window F16 KV slab, scratch slab, and HOST_CACHED io slab */
    const uint64_t w_sz = (out->hdr.gpu_data_bytes + 4095ULL) & ~4095ULL;
    const uint64_t kv_one_bytes = (uint64_t)win * n_kv * D_h * 2ULL; /* F16 */
    const uint64_t kv_sz = ((2ULL * L * kv_one_bytes) + 4095ULL) & ~4095ULL;
    const uint64_t io_sz = 16ULL * 1024ULL * 1024ULL; /* 16 MiB staging & readback */

    const uint64_t tap_bytes   = (uint64_t)B_max * n_taps * H * 4ULL;
    const uint64_t tap_q8_b    = (uint64_t)B_max * ((n_taps * H) >> 5U) * 36ULL;
    const uint64_t h_bytes     = (uint64_t)B_max * H * 4ULL;
    const uint64_t h_q8_b      = (uint64_t)B_max * (H >> 5U) * 36ULL;
    const uint64_t num_groups  = H / out->hdr.conv_group_size;
    const uint64_t delta_bytes = (uint64_t)B_max * 2ULL * out->hdr.conv_kernel_size * num_groups * 4ULL;
    const uint64_t kv_f32_b    = (uint64_t)B_max * n_kv * D_h * 4ULL;
    const uint64_t inter_b     = (uint64_t)B_max * I * 4ULL;
    const uint64_t inter_q8_b  = (uint64_t)B_max * (I >> 5U) * 36ULL;
    const uint64_t sel_h_b     = (uint64_t)B_max * out->hdr.selector_rank * 4ULL;
    const uint64_t inv_freq_b  = (uint64_t)(D_h >> 1U) * 4ULL;
    const uint32_t prep_max_m  = 17U; /* matches SC_SPEC_MAX_VERIFY_M */
    out->prep_max_m            = prep_max_m;
    const uint64_t prep_kv_b   = (uint64_t)prep_max_m * n_kv * D_h * 4ULL;
    const uint64_t scr_need =
        inv_freq_b + tap_bytes + tap_q8_b + 6ULL * h_bytes + 2ULL * h_q8_b +
        delta_bytes + h_bytes + 2ULL * kv_f32_b + h_bytes +
        3ULL * inter_b + inter_q8_b + h_bytes + sel_h_b +
        2ULL * (uint64_t)L * prep_kv_b + 16384ULL;
    const uint64_t scr_sz = (scr_need + 4095ULL) & ~4095ULL;

    if (!sc_vk_slab_alloc(vk, w_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &out->weight_slab) ||
        !sc_vk_slab_alloc(vk, kv_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &out->kv_slab) ||
        !sc_vk_slab_alloc(vk, scr_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &out->scratch_slab) ||
        !sc_vk_slab_alloc(vk, io_sz, SC_VK_MEM_HOST_CACHED, 0, &out->io_slab)) {
        df2_vk_err(err_buf, err_cap, "failed allocating DFlash2 Vulkan slabs");
        sc_df2_close(&pack);
        sc_df2_vk_destroy(out);
        return -6;
    }

    for (uint32_t l = 0U; l < L; ++l) {
        sc_vk_slab_suballoc(&out->kv_slab, kv_one_bytes, 64ULL, NULL, &out->k_cache_bda[l], NULL);
        sc_vk_slab_suballoc(&out->kv_slab, kv_one_bytes, 64ULL, NULL, &out->v_cache_bda[l], NULL);
    }

    bool ok_s = true;
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, inv_freq_b,  64ULL, NULL, &out->bda_inv_freq,   NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, tap_bytes,   64ULL, NULL, &out->bda_ctx_taps,   NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, tap_q8_b,    64ULL, NULL, &out->bda_ctx_q8,     NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_ctx_h,      NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_x,          NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_res,        NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_h,          NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_h_conv,     NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_q8_b,      64ULL, NULL, &out->bda_h_q8,       NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, delta_bytes, 64ULL, NULL, &out->bda_conv_delta, NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_q,          NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, kv_f32_b,    64ULL, NULL, &out->bda_k,          NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, kv_f32_b,    64ULL, NULL, &out->bda_v,          NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_attn_out,   NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_q8_b,      64ULL, NULL, &out->bda_attn_q8,    NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, inter_b,     64ULL, NULL, &out->bda_gate,       NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, inter_b,     64ULL, NULL, &out->bda_up,         NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, inter_b,     64ULL, NULL, &out->bda_swiglu,     NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, inter_q8_b,  64ULL, NULL, &out->bda_swiglu_q8,  NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, h_bytes,     64ULL, NULL, &out->bda_sub_out,    NULL);
    ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, sel_h_b,     64ULL, NULL, &out->bda_sel_h,      NULL);
    for (uint32_t l = 0U; l < L; ++l) {
        ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, prep_kv_b, 64ULL, NULL, &out->bda_prep_k[l], NULL);
        ok_s &= sc_vk_slab_suballoc(&out->scratch_slab, prep_kv_b, 64ULL, NULL, &out->bda_prep_v[l], NULL);
    }
    if (!ok_s) {
        df2_vk_err(err_buf, err_cap, "scratch_slab suballoc overflow");
        sc_df2_close(&pack);
        sc_df2_vk_destroy(out);
        return -7;
    }

    /* 4. Upload GPU weight slab zero-mmap in 16 MiB chunks */
    if (!upload_slab_chunked(out, scdf2_path, out->hdr.gpu_data_offset,
                             out->hdr.gpu_data_bytes, out->weight_slab.buffer, err_buf, err_cap)) {
        sc_df2_close(&pack);
        sc_df2_vk_destroy(out);
        return -8;
    }

    /* 5. Upload FP64-computed NeoX RoPE inv_freq[64] */
    {
        float *dst = (float *)out->io_slab.mapped;
        const uint32_t half_d = D_h >> 1U;
        for (uint32_t ic = 0U; ic < half_d; ++ic) {
            dst[ic] = (float)(1.0 / pow((double)out->hdr.rope_theta, (double)(2U * ic) / (double)D_h));
        }
        if (!sc_vk_copy_buffer_sync(vk, out->io_slab.buffer, 0ULL, out->scratch_slab.buffer,
                                    0ULL /* bda_inv_freq is first suballoc */, (uint64_t)half_d * 4ULL)) {
            df2_vk_err(err_buf, err_cap, "failed uploading RoPE inv_freq");
            sc_df2_close(&pack);
            sc_df2_vk_destroy(out);
            return -9;
        }
    }

    /* 6. Resolve tensor BDAs */
    bool ok_t = true;
    ok_t &= resolve_tensor_bda(&pack, out, "fc.weight", NULL, &out->fc, err_buf, err_cap);
    ok_t &= resolve_tensor_bda(&pack, out, "hidden_norm.weight", &out->hidden_norm, NULL, err_buf, err_cap);
    ok_t &= resolve_tensor_bda(&pack, out, "norm.weight", &out->final_norm, NULL, err_buf, err_cap);
    ok_t &= resolve_tensor_bda(&pack, out, "candidate_selector.hidden_projection.weight", NULL, &out->sel_h_proj, err_buf, err_cap);
    for (uint32_t l = 0U; l < L && ok_t; ++l) {
        char nm[96];
        sc_df2_vk_layer_t *ly = &out->layers[l];
        snprintf(nm, sizeof(nm), "layers.%u.input_layernorm.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, &ly->input_ln, NULL, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.post_attention_layernorm.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, &ly->post_attn_ln, NULL, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_norm.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, &ly->q_norm, NULL, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_norm.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, &ly->k_norm, NULL, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.attention_conv.base_kernel", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, &ly->attn_conv_base, NULL, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_conv.base_kernel", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, &ly->mlp_conv_base, NULL, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.attention_conv.kernel_projection.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->attn_conv_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_conv.kernel_projection.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->mlp_conv_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_proj.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->q_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_proj.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->k_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.v_proj.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->v_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.o_proj.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->o_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.gate_proj.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->gate_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.up_proj.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->up_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.down_proj.weight", l);
        ok_t &= resolve_tensor_bda(&pack, out, nm, NULL, &ly->down_proj, err_buf, err_cap);
    }

    sc_df2_close(&pack);
    if (!ok_t) {
        sc_df2_vk_destroy(out);
        return -10;
    }
    (void)n_q;
    return 0;
}

void sc_df2_vk_destroy(sc_df2_vk_t *df2) {
    if (!df2) return;
    if (df2->vk) {
        sc_vk_pipeline_destroy(df2->vk, &df2->p_quant_q8_1);
        sc_vk_pipeline_destroy(df2->vk, &df2->p_gemm_q4_k);
        sc_vk_pipeline_destroy(df2->vk, &df2->p_gemm_q4_k_lds);
        sc_vk_pipeline_destroy(df2->vk, &df2->p_gemm_q8_0);
        sc_vk_pipeline_destroy(df2->vk, &df2->p_mv_f16);
        sc_vk_pipeline_destroy(df2->vk, &df2->p_df2_conv);
        sc_vk_pipeline_destroy(df2->vk, &df2->p_df2_attn);
        sc_vk_slab_free(df2->vk, &df2->io_slab);
        sc_vk_slab_free(df2->vk, &df2->scratch_slab);
        sc_vk_slab_free(df2->vk, &df2->kv_slab);
        sc_vk_slab_free(df2->vk, &df2->weight_slab);
    }
    if (df2->host_sel_buf) {
#ifdef _WIN32
        VirtualFree(df2->host_sel_buf, 0, MEM_RELEASE);
#else
        free(df2->host_sel_buf);
#endif
    }
    memset(df2, 0, sizeof(*df2));
}

void sc_df2_vk_reset_kv(sc_df2_vk_t *df2) {
    if (df2) df2->kv_pos = 0U;
}

void sc_df2_vk_set_kv_pos(sc_df2_vk_t *df2, uint32_t new_pos) {
    if (df2 && new_pos <= df2->kv_pos) df2->kv_pos = new_pos;
}

int sc_df2_vk_cmd_prepare_context_planar(
    sc_df2_vk_t    *df2,
    VkCommandBuffer cmd,
    VkDeviceAddress planar_taps_bda,
    uint32_t        stride_toks,
    uint32_t        n_ctx,
    uint32_t        pos0
) {
    if (!df2 || cmd == VK_NULL_HANDLE || planar_taps_bda == 0ULL ||
        n_ctx == 0U || n_ctx > df2->prep_max_m || stride_toks < n_ctx) {
        return -1;
    }
    const uint32_t H = df2->hdr.hidden_size;
    const uint32_t tap_dim = df2->hdr.n_taps * H;
    const uint32_t L = df2->hdr.n_layers;
    const uint64_t kv_row_b = (uint64_t)df2->hdr.n_heads_kv * df2->hdr.head_dim * 4ULL;

    for (uint32_t done = 0U; done < n_ctx; ) {
        uint32_t m = n_ctx - done;
        if (m > df2->max_batch) m = df2->max_batch;
        if (m > 16U) m = 16U; /* gemm_q4_k/q8_0 TILE_M64=0 cap */
        if (done > 0U) sc_vk_cmd_barrier_compute(cmd);

        /* Gather planar [n_taps, stride_toks, H] slice starting at token `done` */
        cmd_gather_taps(df2, cmd, planar_taps_bda + (uint64_t)done * (uint64_t)H * 4ULL,
                        df2->bda_ctx_taps, stride_toks, m);
        sc_vk_cmd_barrier_compute(cmd);

        cmd_quant_q8_1(df2, cmd, df2->bda_ctx_taps, df2->bda_ctx_q8, tap_dim, m);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_gemm_quant(df2, cmd, &df2->fc, df2->bda_ctx_q8, df2->bda_h, m);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_rmsnorm(df2, cmd, df2->bda_h, 0ULL, df2->hidden_norm, df2->bda_ctx_h, m, H, false);
        sc_vk_cmd_barrier_compute(cmd);

        cmd_quant_q8_1(df2, cmd, df2->bda_ctx_h, df2->bda_h_q8, H, m);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t l = 0U; l < L; ++l) {
            const sc_df2_vk_layer_t *ly = &df2->layers[l];
            const VkDeviceAddress pk = df2->bda_prep_k[l] + (uint64_t)done * kv_row_b;
            const VkDeviceAddress pv = df2->bda_prep_v[l] + (uint64_t)done * kv_row_b;
            cmd_gemm_quant(df2, cmd, &ly->k_proj, df2->bda_h_q8, df2->bda_k, m);
            cmd_gemm_quant(df2, cmd, &ly->v_proj, df2->bda_h_q8, pv, m);
            sc_vk_cmd_barrier_compute(cmd);
            cmd_qk_norm_rope(df2, cmd, df2->bda_k, ly->k_norm, pk,
                             0ULL, df2->hdr.n_heads_kv, m, pos0 + done);
            sc_vk_cmd_barrier_compute(cmd);
        }
        done += m;
    }
    return 0;
}

int sc_df2_vk_cmd_commit_prepared_kv(
    sc_df2_vk_t    *df2,
    VkCommandBuffer cmd,
    uint32_t        n_verified,
    uint32_t        pos0
) {
    if (!df2 || cmd == VK_NULL_HANDLE || n_verified == 0U || n_verified > df2->prep_max_m) {
        return -1;
    }
    const uint32_t L = df2->hdr.n_layers;
    for (uint32_t l = 0U; l < L; ++l) {
        cmd_v_store(df2, cmd, df2->bda_prep_k[l], df2->k_cache_bda[l], n_verified, pos0);
        cmd_v_store(df2, cmd, df2->bda_prep_v[l], df2->v_cache_bda[l], n_verified, pos0);
    }
    return 0;
}

int sc_df2_vk_ingest_context(
    sc_df2_vk_t *df2,
    const float *taps_host,
    uint32_t     n_ctx,
    uint32_t     pos0,
    float       *out_ctx_hidden,
    char        *err_buf,
    size_t       err_cap
) {
    if (!df2 || !taps_host || n_ctx == 0U) {
        df2_vk_err(err_buf, err_cap, "invalid arguments to sc_df2_vk_ingest_context");
        return -1;
    }
    const uint32_t H = df2->hdr.hidden_size;
    const uint32_t tap_dim = df2->hdr.n_taps * H;
    const uint32_t L = df2->hdr.n_layers;
    const uint64_t taps_off = df2->bda_ctx_taps - df2->scratch_slab.bda;
    const uint64_t ctx_h_off = df2->bda_ctx_h - df2->scratch_slab.bda;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!sc_vk_cmd_alloc_one(df2->vk, false, &cmd)) {
        df2_vk_err(err_buf, err_cap, "failed allocating command buffer");
        return -2;
    }

    uint32_t done = 0U;
    while (done < n_ctx) {
        uint32_t m = n_ctx - done;
        if (m > df2->max_batch) m = df2->max_batch;
        const uint64_t tap_bytes = (uint64_t)m * tap_dim * 4ULL;
        const uint64_t h_bytes = (uint64_t)m * H * 4ULL;

        memcpy(df2->io_slab.mapped, taps_host + (size_t)done * tap_dim, (size_t)tap_bytes);

        sc_vk_cmd_begin_one_time(cmd);
        VkBufferCopy c_in = { 0ULL, taps_off, tap_bytes };
        vkCmdCopyBuffer(cmd, df2->io_slab.buffer, df2->scratch_slab.buffer, 1U, &c_in);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);

        /* fc(concat(h_19..35)) -> hidden_norm -> ctx_hidden [m, H] */
        cmd_quant_q8_1(df2, cmd, df2->bda_ctx_taps, df2->bda_ctx_q8, tap_dim, m);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_gemm_quant(df2, cmd, &df2->fc, df2->bda_ctx_q8, df2->bda_h, m);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_rmsnorm(df2, cmd, df2->bda_h, 0ULL, df2->hidden_norm, df2->bda_ctx_h, m, H, false);
        sc_vk_cmd_barrier_compute(cmd);

        /* Project ctx_hidden directly to K/V for each layer (no input_layernorm, no conv) */
        cmd_quant_q8_1(df2, cmd, df2->bda_ctx_h, df2->bda_h_q8, H, m);
        sc_vk_cmd_barrier_compute(cmd);
        for (uint32_t l = 0U; l < L; ++l) {
            const sc_df2_vk_layer_t *ly = &df2->layers[l];
            cmd_gemm_quant(df2, cmd, &ly->k_proj, df2->bda_h_q8, df2->bda_k, m);
            cmd_gemm_quant(df2, cmd, &ly->v_proj, df2->bda_h_q8, df2->bda_v, m);
            sc_vk_cmd_barrier_compute(cmd);
            cmd_qk_norm_rope(df2, cmd, df2->bda_k, ly->k_norm, 0ULL,
                             df2->k_cache_bda[l], df2->hdr.n_heads_kv, m, pos0 + done);
            cmd_v_store(df2, cmd, df2->bda_v, df2->v_cache_bda[l], m, pos0 + done);
            sc_vk_cmd_barrier_compute(cmd);
        }

        if (out_ctx_hidden) {
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            VkBufferCopy c_out = { ctx_h_off, 0ULL, h_bytes };
            vkCmdCopyBuffer(cmd, df2->scratch_slab.buffer, df2->io_slab.buffer, 1U, &c_out);
        }

        if (vkEndCommandBuffer(cmd) != VK_SUCCESS || !sc_vk_submit_sync(df2->vk, false, cmd)) {
            sc_vk_cmd_free_one(df2->vk, false, cmd);
            df2_vk_err(err_buf, err_cap, "GPU submit failed in sc_df2_vk_ingest_context");
            return -3;
        }
        if (out_ctx_hidden) {
            memcpy(out_ctx_hidden + (size_t)done * H, df2->io_slab.mapped, (size_t)h_bytes);
        }
        done += m;
    }

    sc_vk_cmd_free_one(df2->vk, false, cmd);
    if (pos0 + n_ctx > df2->kv_pos) df2->kv_pos = pos0 + n_ctx;
    return 0;
}

int sc_df2_vk_forward_block(
    sc_df2_vk_t *df2,
    const float *block_embeds_host,
    uint32_t     block_len,
    uint32_t     pos0,
    float       *out_draft_hidden,
    char        *err_buf,
    size_t       err_cap
) {
    if (!df2 || !block_embeds_host || !out_draft_hidden ||
        block_len == 0U || block_len > df2->max_batch) {
        df2_vk_err(err_buf, err_cap, "invalid arguments to sc_df2_vk_forward_block");
        return -1;
    }

    const uint32_t H = df2->hdr.hidden_size;
    const uint32_t I = df2->hdr.intermediate_size;
    const uint32_t L = df2->hdr.n_layers;
    const uint64_t h_bytes = (uint64_t)block_len * H * 4ULL;
    const uint64_t x_off   = df2->bda_x - df2->scratch_slab.bda;
    const uint64_t res_off = df2->bda_res - df2->scratch_slab.bda;
    const uint64_t out_off = df2->bda_h - df2->scratch_slab.bda;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!sc_vk_cmd_alloc_one(df2->vk, false, &cmd)) {
        df2_vk_err(err_buf, err_cap, "failed allocating command buffer");
        return -2;
    }

    memcpy(df2->io_slab.mapped, block_embeds_host, (size_t)h_bytes);

    sc_vk_cmd_begin_one_time(cmd);
    /* Seed residual = block_embeds */
    VkBufferCopy c_in = { 0ULL, res_off, h_bytes };
    vkCmdCopyBuffer(cmd, df2->io_slab.buffer, df2->scratch_slab.buffer, 1U, &c_in);
    sc_vk_cmd_barrier_transfer_to_compute(cmd);

    for (uint32_t l = 0U; l < L; ++l) {
        const sc_df2_vk_layer_t *ly = &df2->layers[l];
        const bool add_in = (l > 0U);

        /* 1. Pre-norm (adds previous layer MLP conv output into residual for l > 0) */
        cmd_rmsnorm(df2, cmd, add_in ? df2->bda_x : df2->bda_res, df2->bda_res,
                    ly->input_ln, df2->bda_h, block_len, H, add_in);
        sc_vk_cmd_barrier_compute(cmd);

        /* 2. attention_conv.prepare (side 0) */
        cmd_gemm_f16(df2, cmd, &ly->attn_conv_proj, df2->bda_h, df2->bda_conv_delta, block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_grouped_conv(df2, cmd, df2->bda_h, df2->bda_conv_delta, ly->attn_conv_base,
                         df2->bda_h_conv, block_len, 0U);
        sc_vk_cmd_barrier_compute(cmd);

        /* 3. QKV projections + QK-norm + NeoX RoPE (do NOT write draft K/V into committed cache) */
        cmd_quant_q8_1(df2, cmd, df2->bda_h_conv, df2->bda_h_q8, H, block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_gemm_quant(df2, cmd, &ly->q_proj, df2->bda_h_q8, df2->bda_q, block_len);
        cmd_gemm_quant(df2, cmd, &ly->k_proj, df2->bda_h_q8, df2->bda_k, block_len);
        cmd_gemm_quant(df2, cmd, &ly->v_proj, df2->bda_h_q8, df2->bda_v, block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_qk_norm_rope(df2, cmd, df2->bda_q, ly->q_norm, df2->bda_q, 0ULL,
                         df2->hdr.n_heads_q, block_len, pos0);
        cmd_qk_norm_rope(df2, cmd, df2->bda_k, ly->k_norm, df2->bda_k, 0ULL,
                         df2->hdr.n_heads_kv, block_len, pos0);
        sc_vk_cmd_barrier_compute(cmd);

        /* 4. Causal sliding-window GQA attention + o_proj */
        cmd_attn_gqa(df2, cmd, df2->bda_q, df2->bda_k, df2->bda_v,
                     df2->k_cache_bda[l], df2->v_cache_bda[l],
                     df2->bda_attn_out, block_len, pos0);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_quant_q8_1(df2, cmd, df2->bda_attn_out, df2->bda_attn_q8, H, block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_gemm_quant(df2, cmd, &ly->o_proj, df2->bda_attn_q8, df2->bda_sub_out, block_len);
        sc_vk_cmd_barrier_compute(cmd);

        /* 5. attention_conv.finish (side 1) + residual add + post_attention_layernorm */
        cmd_grouped_conv(df2, cmd, df2->bda_sub_out, df2->bda_conv_delta, ly->attn_conv_base,
                         df2->bda_x, block_len, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_rmsnorm(df2, cmd, df2->bda_x, df2->bda_res, ly->post_attn_ln, df2->bda_h,
                    block_len, H, true);
        sc_vk_cmd_barrier_compute(cmd);

        /* 6. mlp_conv.prepare (side 0) */
        cmd_gemm_f16(df2, cmd, &ly->mlp_conv_proj, df2->bda_h, df2->bda_conv_delta, block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_grouped_conv(df2, cmd, df2->bda_h, df2->bda_conv_delta, ly->mlp_conv_base,
                         df2->bda_h_conv, block_len, 0U);
        sc_vk_cmd_barrier_compute(cmd);

        /* 7. SwiGLU MLP */
        cmd_quant_q8_1(df2, cmd, df2->bda_h_conv, df2->bda_h_q8, H, block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_gemm_quant(df2, cmd, &ly->gate_proj, df2->bda_h_q8, df2->bda_gate, block_len);
        cmd_gemm_quant(df2, cmd, &ly->up_proj,   df2->bda_h_q8, df2->bda_up,   block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_swiglu(df2, cmd, df2->bda_gate, df2->bda_up, df2->bda_swiglu, block_len * I);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_quant_q8_1(df2, cmd, df2->bda_swiglu, df2->bda_swiglu_q8, I, block_len);
        sc_vk_cmd_barrier_compute(cmd);
        cmd_gemm_quant(df2, cmd, &ly->down_proj, df2->bda_swiglu_q8, df2->bda_sub_out, block_len);
        sc_vk_cmd_barrier_compute(cmd);

        /* 8. mlp_conv.finish (side 1) -> bda_x (consumed by next layer or final norm) */
        cmd_grouped_conv(df2, cmd, df2->bda_sub_out, df2->bda_conv_delta, ly->mlp_conv_base,
                         df2->bda_x, block_len, 1U);
        sc_vk_cmd_barrier_compute(cmd);
    }

    /* Final residual add + norm */
    cmd_rmsnorm(df2, cmd, df2->bda_x, df2->bda_res, df2->final_norm, df2->bda_h,
                block_len, H, true);
    sc_vk_cmd_barrier_compute_to_transfer(cmd);

    VkBufferCopy c_out = { out_off, 0ULL, h_bytes };
    vkCmdCopyBuffer(cmd, df2->scratch_slab.buffer, df2->io_slab.buffer, 1U, &c_out);

    (void)x_off;
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS || !sc_vk_submit_sync(df2->vk, false, cmd)) {
        sc_vk_cmd_free_one(df2->vk, false, cmd);
        df2_vk_err(err_buf, err_cap, "GPU submit failed in sc_df2_vk_forward_block");
        return -3;
    }
    sc_vk_cmd_free_one(df2->vk, false, cmd);

    memcpy(out_draft_hidden, df2->io_slab.mapped, (size_t)h_bytes);
    return 0;
}

static void decode_sel_row(uint32_t sel_type, const uint8_t *table, uint64_t row_bytes,
                           int32_t tok_id, uint32_t rank, float *dst) {
    const uint8_t *src = table + (uint64_t)(uint32_t)tok_id * row_bytes;
    if (sel_type == SC_TYPE_F16) {
        sc_dequant_row_f16((const uint16_t *)src, dst, (size_t)rank);
    } else {
        sc_dequant_row_q8_0((const sc_block_q8_0_t *)src, dst, (size_t)rank);
    }
}

static inline double df2_rng_u01(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

int sc_df2_vk_selector_walk_ex(
    sc_df2_vk_t                *df2,
    const float                *pred_hidden,
    uint32_t                    n_pred,
    int32_t                     anchor_token_id,
    const int32_t              *cand_ids,
    const float                *unary_logits,
    float                      *out_sel_h,
    float                      *out_lattice,
    const sc_df2_sample_opts_t *sample_opts,
    int32_t                    *out_draft_ids,
    float                      *out_p_sel,
    int32_t                    *out_q_ids,
    float                      *out_q_probs,
    uint32_t                   *out_q_n,
    char                       *err_buf,
    size_t                      err_cap
) {
    if (!df2 || !pred_hidden || !cand_ids || !unary_logits ||
        !out_draft_ids || !out_p_sel || n_pred == 0U || n_pred > df2->max_batch) {
        df2_vk_err(err_buf, err_cap, "invalid arguments to sc_df2_vk_selector_walk");
        return -1;
    }

    const uint32_t H = df2->hdr.hidden_size;
    const uint32_t rank = df2->hdr.selector_rank;
    const uint32_t K = df2->hdr.selector_top_k;
    const uint32_t V = df2->hdr.vocab_size;
    if (anchor_token_id < 0 || (uint32_t)anchor_token_id >= V || rank > 512U || K > 32U) {
        df2_vk_err(err_buf, err_cap, "selector bounds error");
        return -2;
    }

    /* 1. Compute sel_h = pred_hidden @ hidden_projection^T on GPU (F16 weight) */
    const uint64_t in_bytes  = (uint64_t)n_pred * H * 4ULL;
    const uint64_t out_bytes = (uint64_t)n_pred * rank * 4ULL;
    const uint64_t h_off     = df2->bda_h - df2->scratch_slab.bda;
    const uint64_t sel_off   = df2->bda_sel_h - df2->scratch_slab.bda;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!sc_vk_cmd_alloc_one(df2->vk, false, &cmd)) {
        df2_vk_err(err_buf, err_cap, "failed allocating command buffer");
        return -3;
    }

    memcpy(df2->io_slab.mapped, pred_hidden, (size_t)in_bytes);
    sc_vk_cmd_begin_one_time(cmd);
    VkBufferCopy c_in = { 0ULL, h_off, in_bytes };
    vkCmdCopyBuffer(cmd, df2->io_slab.buffer, df2->scratch_slab.buffer, 1U, &c_in);
    sc_vk_cmd_barrier_transfer_to_compute(cmd);
    cmd_gemm_f16(df2, cmd, &df2->sel_h_proj, df2->bda_h, df2->bda_sel_h, n_pred);
    sc_vk_cmd_barrier_compute_to_transfer(cmd);
    VkBufferCopy c_out = { sel_off, 0ULL, out_bytes };
    vkCmdCopyBuffer(cmd, df2->scratch_slab.buffer, df2->io_slab.buffer, 1U, &c_out);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS || !sc_vk_submit_sync(df2->vk, false, cmd)) {
        sc_vk_cmd_free_one(df2->vk, false, cmd);
        df2_vk_err(err_buf, err_cap, "GPU submit failed in selector hidden projection");
        return -4;
    }
    sc_vk_cmd_free_one(df2->vk, false, cmd);

    const float *sel_h = (const float *)df2->io_slab.mapped;
    if (out_sel_h) memcpy(out_sel_h, sel_h, (size_t)out_bytes);

    /* 2. Exact CandidateSelector lattice scoring & greedy walk on CPU over Host RAM tables */
    float A_rows[32][512];
    float B_rows[32][512];
    float mod_row[512];
    float row_scores[32];

    uint32_t prev_idx = 0U;
    for (uint32_t e = 0U; e < n_pred; ++e) {
        const float *he = sel_h + (size_t)e * rank;
        const int32_t *c_e = cand_ids + (size_t)e * K;
        const float   *u_e = unary_logits + (size_t)e * K;

        for (uint32_t c = 0U; c < K; ++c) {
            if (c_e[c] < 0 || (uint32_t)c_e[c] >= V) {
                df2_vk_err(err_buf, err_cap, "candidate id out of range: %d", c_e[c]);
                return -5;
            }
            decode_sel_row(df2->hdr.selector_type, df2->sel_succ_table,
                           df2->sel_row_bytes, c_e[c], rank, B_rows[c]);
        }

        const uint32_t n_preds = (e == 0U && !out_lattice) ? 1U : K;
        for (uint32_t p = 0U; p < n_preds; ++p) {
            const int32_t pid = (e == 0U) ? anchor_token_id : cand_ids[(size_t)(e - 1U) * K + p];
            decode_sel_row(df2->hdr.selector_type, df2->sel_pred_table,
                           df2->sel_row_bytes, pid, rank, A_rows[p]);
        }

        if (out_lattice) {
            for (uint32_t p = 0U; p < K; ++p) {
                const float *ap = (e == 0U) ? A_rows[0] : A_rows[p];
                for (uint32_t r = 0U; r < rank; ++r) mod_row[r] = ap[r] * he[r];
                for (uint32_t c = 0U; c < K; ++c) {
                    float dot = 0.0f;
                    const float *bc = B_rows[c];
                    for (uint32_t r = 0U; r < rank; ++r) dot += mod_row[r] * bc[r];
                    out_lattice[((size_t)e * K + p) * K + c] = u_e[c] + dot;
                }
            }
        }

        const float *ap_sel = (e == 0U) ? A_rows[0] : A_rows[prev_idx];
        for (uint32_t r = 0U; r < rank; ++r) mod_row[r] = ap_sel[r] * he[r];

        uint32_t best = 0U;
        float max_s = -3.402823466e+38f;
        const bool stoch = (sample_opts != NULL && sample_opts->temperature > 0.0f && sample_opts->rng_state != NULL);
        const float rp = (stoch && sample_opts->repeat_penalty > 1.0f) ? sample_opts->repeat_penalty : 1.0f;
        const float pp = (stoch && sample_opts->presence_penalty > 0.0f) ? sample_opts->presence_penalty : 0.0f;
        const float inv_t = stoch ? (1.0f / sample_opts->temperature) : 1.0f;
        for (uint32_t c = 0U; c < K; ++c) {
            float dot = 0.0f;
            const float *bc = B_rows[c];
            for (uint32_t r = 0U; r < rank; ++r) dot += mod_row[r] * bc[r];
            float s = u_e[c] + dot;
            if (stoch && (rp > 1.0f || pp > 0.0f)) {
                int32_t tid = c_e[c];
                bool seen = false;
                if (sample_opts->pen_bits && tid >= 0 && (uint32_t)tid < sample_opts->pen_vocab) {
                    seen = ((sample_opts->pen_bits[(uint32_t)tid >> 5U] >> ((uint32_t)tid & 31U)) & 1U) != 0U;
                }
                if (!seen) {
                    for (uint32_t pe = 0U; pe < e; ++pe) {
                        if (out_draft_ids[pe] == tid) { seen = true; break; }
                    }
                }
                if (seen) {
                    if (rp > 1.0f) s = (s > 0.0f) ? (s / rp) : (s * rp);
                    if (pp > 0.0f) s -= pp;
                }
            }
            s *= inv_t;
            row_scores[c] = s;
            if (c == 0U || s > max_s) {
                max_s = s;
                best  = c;
            }
        }
        if (stoch) {
            float probs[32];
            uint32_t ord[32];
            float sum_e = 0.0f;
            uint32_t n_valid = 0U;
            for (uint32_t c = 0U; c < K; ++c) {
                bool dup = false;
                for (uint32_t q = 0U; q < c; ++q) {
                    if (c_e[q] == c_e[c]) { dup = true; break; }
                }
                if (dup || !isfinite(row_scores[c])) { probs[c] = 0.0f; continue; }
                probs[c] = expf(row_scores[c] - max_s);
                sum_e += probs[c];
                ord[n_valid++] = c;
            }
            if (n_valid == 0U || sum_e <= 0.0f) {
                out_draft_ids[e] = c_e[best];
                out_p_sel[e]     = 1.0f;
                if (out_q_n) out_q_n[e] = 1U;
                if (out_q_ids) out_q_ids[(size_t)e * 32U] = c_e[best];
                if (out_q_probs) out_q_probs[(size_t)e * 32U] = 1.0f;
                prev_idx = best;
            } else {
                const float inv_sum = 1.0f / sum_e;
                for (uint32_t j = 0U; j < n_valid; ++j) probs[ord[j]] *= inv_sum;
                for (uint32_t a = 0U; a < n_valid; ++a) {
                    for (uint32_t b = a + 1U; b < n_valid; ++b) {
                        if (probs[ord[b]] > probs[ord[a]]) {
                            uint32_t tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
                        }
                    }
                }
                uint32_t n_kept = n_valid;
                if (sample_opts->top_k > 0 && (uint32_t)sample_opts->top_k < n_kept) {
                    n_kept = (uint32_t)sample_opts->top_k;
                }
                if (sample_opts->top_p > 0.0f && sample_opts->top_p < 1.0f) {
                    float cum = 0.0f;
                    uint32_t kp = 0U;
                    for (uint32_t j = 0U; j < n_kept; ++j) {
                        cum += probs[ord[j]];
                        kp++;
                        if (cum >= sample_opts->top_p) break;
                    }
                    n_kept = kp ? kp : 1U;
                }
                float ksum = 0.0f;
                for (uint32_t j = 0U; j < n_kept; ++j) ksum += probs[ord[j]];
                float q_p[32];
                const float inv_k = (ksum > 0.0f) ? (1.0f / ksum) : 1.0f;
                for (uint32_t j = 0U; j < n_kept; ++j) q_p[j] = probs[ord[j]] * inv_k;
                double u = df2_rng_u01(sample_opts->rng_state);
                double acc = 0.0;
                uint32_t pick = n_kept - 1U;
                for (uint32_t j = 0U; j < n_kept; ++j) {
                    acc += (double)q_p[j];
                    if (u < acc) { pick = j; break; }
                }
                best = ord[pick];
                out_draft_ids[e] = c_e[best];
                out_p_sel[e]     = q_p[pick];
                if (out_q_n) out_q_n[e] = n_kept;
                if (out_q_ids && out_q_probs) {
                    for (uint32_t j = 0U; j < n_kept; ++j) {
                        out_q_ids[(size_t)e * 32U + j]   = c_e[ord[j]];
                        out_q_probs[(size_t)e * 32U + j] = q_p[j];
                    }
                }
                prev_idx = best;
            }
        } else {
            float sum_e = 0.0f;
            for (uint32_t c = 0U; c < K; ++c) sum_e += expf(row_scores[c] - max_s);
            out_draft_ids[e] = c_e[best];
            out_p_sel[e]     = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            if (out_q_n) out_q_n[e] = 0U;
            prev_idx = best;
        }
    }

    return 0;
}

int sc_df2_vk_selector_walk(
    sc_df2_vk_t   *df2,
    const float   *pred_hidden,
    uint32_t       n_pred,
    int32_t        anchor_token_id,
    const int32_t *cand_ids,
    const float   *unary_logits,
    float         *out_sel_h,
    float         *out_lattice,
    int32_t       *out_draft_ids,
    float         *out_p_sel,
    char          *err_buf,
    size_t         err_cap
) {
    return sc_df2_vk_selector_walk_ex(df2, pred_hidden, n_pred, anchor_token_id,
                                      cand_ids, unary_logits, out_sel_h, out_lattice,
                                      NULL, out_draft_ids, out_p_sel, NULL, NULL, NULL,
                                      err_buf, err_cap);
}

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
) {
    if (!cand_ids || !lattice || !out_tokens || !out_parents || !out_depths ||
        !out_anc_mask || !out_node_prob || !out_n_nodes ||
        n_pred == 0U || top_k == 0U || top_k > 32U || max_nodes < 2U || max_nodes > 8U) {
        return -1;
    }

    typedef struct {
        float    cum_logp;
        int32_t  parent_node;
        uint32_t e;
        uint32_t cand_c;
        int32_t  tok_id;
    } ddt_cand_t;

    ddt_cand_t pool[64];
    uint32_t   n_pool = 0U;
    uint32_t   node_cand[8] = {0};

    out_tokens[0]    = anchor_token_id;
    out_parents[0]   = -1;
    out_depths[0]    = 0U;
    out_anc_mask[0]  = 1U;
    out_node_prob[0] = 1.0f;
    uint32_t n_nodes = 1U;

    /* Helper macro: expand node u at depth e (push top-4 children for root, top-3 otherwise) */
    #define DDT_PUSH_CHILDREN(u_idx, e_pos, p_slot, base_lp, k_branch) do { \
        if ((e_pos) < n_pred) { \
            const float   *row = lattice + ((size_t)(e_pos) * top_k + (p_slot)) * top_k; \
            const int32_t *cid = cand_ids + (size_t)(e_pos) * top_k; \
            float mx = row[0]; \
            for (uint32_t _c = 1U; _c < top_k; ++_c) if (row[_c] > mx) mx = row[_c]; \
            float sm = 0.0f; \
            for (uint32_t _c = 0U; _c < top_k; ++_c) sm += expf(row[_c] - mx); \
            float lse = mx + logf(sm > 0.0f ? sm : 1.0f); \
            uint32_t _picked[4] = {0}; \
            uint32_t _kb = (k_branch) < top_k ? (k_branch) : top_k; \
            if (_kb > 4U) _kb = 4U; \
            for (uint32_t _b = 0U; _b < _kb && n_pool < 64U; ++_b) { \
                float bv = -3.4e38f; uint32_t bi = 0U; bool ok = false; \
                for (uint32_t _c = 0U; _c < top_k; ++_c) { \
                    bool dup = false; \
                    for (uint32_t _q = 0U; _q < _b; ++_q) if (_picked[_q] == _c) { dup = true; break; } \
                    if (!dup && row[_c] > bv) { bv = row[_c]; bi = _c; ok = true; } \
                } \
                if (!ok) break; \
                _picked[_b] = bi; \
                pool[n_pool].cum_logp    = (base_lp) + (bv - lse); \
                pool[n_pool].parent_node = (int32_t)(u_idx); \
                pool[n_pool].e           = (e_pos); \
                pool[n_pool].cand_c      = bi; \
                pool[n_pool].tok_id      = cid[bi]; \
                n_pool++; \
            } \
        } \
    } while (0)

    DDT_PUSH_CHILDREN(0U, 0U, 0U, 0.0f, 4U);
    while (n_nodes < max_nodes && n_pool > 0U) {
        uint32_t best = 0U;
        for (uint32_t i = 1U; i < n_pool; ++i) {
            if (pool[i].cum_logp > pool[best].cum_logp) best = i;
        }
        ddt_cand_t pick = pool[best];
        pool[best] = pool[--n_pool];

        /* Skip duplicate token under same parent (safety if cand_ids had duplicates) */
        bool dup_sib = false;
        for (uint32_t u = 1U; u < n_nodes; ++u) {
            if (out_parents[u] == pick.parent_node && out_tokens[u] == pick.tok_id) { dup_sib = true; break; }
        }
        if (dup_sib) continue;

        uint32_t u = n_nodes++;
        out_tokens[u]    = pick.tok_id;
        out_parents[u]   = pick.parent_node;
        out_depths[u]    = pick.e + 1U;
        out_anc_mask[u]  = (uint8_t)(out_anc_mask[pick.parent_node] | (1U << u));
        out_node_prob[u] = expf(pick.cum_logp);
        node_cand[u]     = pick.cand_c;

        DDT_PUSH_CHILDREN(u, pick.e + 1U, pick.cand_c, pick.cum_logp, 3U);
    }
    #undef DDT_PUSH_CHILDREN

    *out_n_nodes = n_nodes;
    return 0;
}

uint64_t sc_df2_vk_device_bytes(const sc_df2_vk_t *df2) {
    if (!df2) return 0ULL;
    return df2->weight_slab.alloc_size + df2->kv_slab.alloc_size + df2->scratch_slab.alloc_size;
}

uint64_t sc_df2_vk_host_bytes(const sc_df2_vk_t *df2) {
    if (!df2) return 0ULL;
    return df2->hdr.host_data_bytes + df2->io_slab.alloc_size;
}
