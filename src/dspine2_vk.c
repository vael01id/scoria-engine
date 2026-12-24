#include "scoria_dspine2_vk.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double ds2_now_ms(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER c;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
static double ds2_now_ms(void) { return 0.0; }
#endif

typedef struct {
    uint64_t src_bda, dst_bda;
    uint32_t K, M;
} ds2_pc_q8_t;

typedef struct {
    uint64_t w_bda, x_bda, y_bda;
    uint32_t N, K, M, accum;
    float    scale;
    uint32_t pad;
} ds2_pc_mv_t;

typedef struct {
    uint64_t a, b, c, d, e, f, g, h;
    uint32_t mode, M, D, flags;
    float    eps, scale;
} ds2_pc_prep_t;

typedef struct {
    uint64_t q_raw, k_raw, v_raw, q_norm, k_norm, q_scale, inv_freq;
    uint64_t q_grp, k_blk, v_blk, k_tbl, v_tbl, sel_cells, sel_cnts;
    uint64_t sink, ao_out, stats_out;
    uint32_t mode, anc_pos, n_hq, n_hkv;
    float    eps;
} ds2_pc_qsa_t;

typedef struct {
    uint64_t q_draft, kv_draft, z_draft, ab_draft, bnd_qkv, bnd_valid;
    uint64_t conv_q, conv_kv, a_log, dt_bias, ssm, norm_w, out;
    uint32_t is_wy, valid_prev;
    float    eps;
} ds2_pc_gdn_t;

typedef struct {
    uint64_t a, b, c, d, e, f, g, h;
    uint32_t mode, K_core, K_dyn, flags;
    float    beta;
    uint32_t D;
} ds2_pc_qsp_t;

typedef struct {
    uint64_t w_bda, x_bda, x2_bda, ids_bda, mask_bda, out_bda;
    uint32_t mode, D, K_cnt, lm_vocab, flags;
    float    neg_fill;
} ds2_pc_gd_t;

typedef struct {
    uint64_t a, b, c, d, e, f, g, h;
    uint32_t mode, step_s, D, DS;
    float    eps;
    uint32_t flags;
} ds2_pc_tail_t;

typedef struct {
    uint64_t logits, s1_vals, s1_ids, vtrim_ids, out_ids;
    uint32_t mode, V, n_tiles, T, K_cand;
} ds2_pc_topk_t;

static void ds2_vk_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000U) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000U) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    uint32_t r = (mant + 0x1000U);
    if (r & 0x800000U) { r = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00U); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 1;
            while ((mant & 0x400U) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFU;
            out = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static void quantize_row_q8_0(const float *src, uint8_t *dst, uint32_t K) {
    uint32_t nb = K >> 5U;
    for (uint32_t b = 0; b < nb; ++b) {
        const float *x = src + b * 32U;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32U; ++i) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        uint16_t d16 = f32_to_f16_bits(amax / 127.0f);
        float d = f16_bits_to_f32(d16);
        float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
        memcpy(dst + b * 34U, &d16, 2);
        int8_t *q = (int8_t *)(dst + b * 34U + 2U);
        for (uint32_t i = 0; i < 32U; ++i) {
            float s = x[i] * inv;
            int qi = (int)(s >= 0.0f ? floorf(s + 0.5f) : ceilf(s - 0.5f));
            if (qi < -127) qi = -127;
            if (qi >  127) qi =  127;
            q[i] = (int8_t)qi;
        }
    }
}

static void dequant_row_q8_0(const uint8_t *src, float *dst, uint32_t K) {
    uint32_t nb = K >> 5U;
    for (uint32_t b = 0; b < nb; ++b) {
        uint16_t d16;
        memcpy(&d16, src + b * 34U, 2);
        float d = f16_bits_to_f32(d16);
        const int8_t *q = (const int8_t *)(src + b * 34U + 2U);
        float *o = dst + b * 32U;
        for (uint32_t i = 0; i < 32U; ++i) o[i] = d * (float)q[i];
    }
}

static uint32_t ds2_emb_hash(int32_t id) {
    uint32_t x = (uint32_t)id * 2654435761U;
    return (x ^ (x >> 16U)) & 16383U;
}

static bool ds2_fetch_emb_cached(sc_ds2_vk_t *ds, const sc_ds2_target_view_t *tv,
                                 const int32_t *ids, uint32_t count, float *out_f32) {
    const uint32_t H = ds->hdr.hidden_size;
    const uint32_t rb = (H >> 5U) * 34U;
    int32_t miss_ids[256];
    uint32_t miss_pos[256];
    uint32_t n_miss = 0U;

    for (uint32_t i = 0; i < count; ++i) {
        int32_t id = ids[i];
        bool hit = false;
        if (ds->emb_core_ht_id && ds->emb_core_q8_host) {
            uint32_t h = ds2_emb_hash(id);
            for (uint32_t p = 0; p < 16384U; ++p) {
                uint32_t slot = (h + p) & 16383U;
                int32_t key = ds->emb_core_ht_id[slot];
                if (key == id) {
                    dequant_row_q8_0(ds->emb_core_q8_host + (size_t)ds->emb_core_ht_row[slot] * rb,
                                     out_f32 + (size_t)i * H, H);
                    hit = true;
                    break;
                }
                if (key < 0) break;
            }
        }
        if (!hit && ds->emb_lru_id && ds->emb_lru_q8) {
            uint32_t ls = ((uint32_t)id * 2654435761U >> 22U) & 1023U;
            if (ds->emb_lru_id[ls] == id) {
                dequant_row_q8_0(ds->emb_lru_q8 + (size_t)ls * rb, out_f32 + (size_t)i * H, H);
                hit = true;
            }
        }
        if (!hit) {
            miss_ids[n_miss] = id;
            miss_pos[n_miss] = i;
            n_miss++;
        }
    }
    if (n_miss == 0U) return true;
    /* Fetch misses into contiguous scratch after checking stack bound */
    float *tmp = (n_miss == count) ? out_f32 : (float *)malloc((size_t)n_miss * H * sizeof(float));
    if (!tmp) return false;
    bool ok = tv->fetch_emb(tv->fetch_user, miss_ids, n_miss, tmp);
    if (ok) {
        for (uint32_t m = 0; m < n_miss; ++m) {
            const float *row = tmp + (size_t)m * H;
            if (tmp != out_f32) memcpy(out_f32 + (size_t)miss_pos[m] * H, row, (size_t)H * sizeof(float));
            if (ds->emb_lru_id && ds->emb_lru_q8) {
                uint32_t ls = ((uint32_t)miss_ids[m] * 2654435761U >> 22U) & 1023U;
                quantize_row_q8_0(row, ds->emb_lru_q8 + (size_t)ls * rb, H);
                ds->emb_lru_id[ls] = miss_ids[m];
                if (ds->emb_lru_n_dirty < 64U) ds->emb_lru_dirty[ds->emb_lru_n_dirty++] = (uint16_t)ls;
            }
        }
    }
    if (tmp != out_f32) free(tmp);
    return ok;
}

static bool load_pipe(sc_vk_ctx_t *vk, const char *spv_dir, const char *fname,
                      uint32_t push_sz, uint32_t sg, const VkSpecializationInfo *spec,
                      sc_vk_pipeline_t *out, char *err_buf, size_t err_cap) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", spv_dir, fname);
    if (!sc_vk_pipeline_create_file(vk, p, push_sz, sg, spec, out)) {
        ds2_vk_err(err_buf, err_cap, "failed to load shader %s", p);
        return false;
    }
    return true;
}

static bool bind_mat(const sc_ds2_pack_t *pack, VkDeviceAddress base, const char *name,
                     sc_ds2_mat_t *out, char *err_buf, size_t err_cap) {
    const sc_ds2_tensor_desc_t *t = sc_ds2_find_tensor(pack, name);
    if (!t || t->n_dims != 2) {
        ds2_vk_err(err_buf, err_cap, "missing/bad 2D tensor: %s", name);
        return false;
    }
    out->bda = base + t->slab_offset;
    out->ggml_type = t->ggml_type;
    out->K = t->dims[0];
    out->N = t->dims[1];
    return true;
}

static bool bind_bda(const sc_ds2_pack_t *pack, VkDeviceAddress base, const char *name,
                     VkDeviceAddress *out, char *err_buf, size_t err_cap) {
    const sc_ds2_tensor_desc_t *t = sc_ds2_find_tensor(pack, name);
    if (!t) {
        ds2_vk_err(err_buf, err_cap, "missing tensor: %s", name);
        return false;
    }
    *out = base + t->slab_offset;
    return true;
}

static uint32_t lm_type_to_idx(uint32_t ggml_type, uint32_t flags) {
    if (ggml_type == (uint32_t)SC_TYPE_Q4_K) return (flags & 1U) ? 1U : 0U;
    if (ggml_type == (uint32_t)SC_TYPE_Q5_K) return 2U;
    return (flags & 2U) ? 4U : 3U; /* Q8_0_SOA / Q8_0 */
}

static void ds2_quant_q8(sc_ds2_vk_t *ds, VkCommandBuffer cmd,
                         VkDeviceAddress src, VkDeviceAddress dst, uint32_t K, uint32_t M) {
    ds2_pc_q8_t pc = { src, dst, K, M };
    sc_vk_cmd_dispatch(cmd, &ds->p_quant_q8_1, &pc, K >> 5U, M, 1U);
}

static double ds2_rng_u01(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0ULL) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12U;
    x ^= x << 25U;
    x ^= x >> 27U;
    *state = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11U) * (1.0 / 9007199254740992.0);
}

static void ds2_flush_lru_to_gpu(sc_ds2_vk_t *ds) {
    if (!ds->emb_gpu_inited || ds->emb_lru_n_dirty == 0U) return;
    const uint32_t rb = (ds->hdr.hidden_size >> 5U) * 34U;
    const uint32_t nd = ds->emb_lru_n_dirty;
    for (uint32_t i = 0; i < nd; ++i) {
        uint32_t ls = ds->emb_lru_dirty[i];
        memcpy(ds->io_ptr + (size_t)i * rb, ds->emb_lru_q8 + (size_t)ls * rb, rb);
        memcpy(ds->io_ptr + (size_t)nd * rb + (size_t)i * 4U, &ds->emb_lru_id[ls], 4U);
    }
    VkCommandBuffer c;
    if (!sc_vk_cmd_alloc_one(ds->vk, false, &c)) return;
    if (sc_vk_cmd_begin_one_time(c)) {
        VkBufferCopy cps[128];
        uint32_t nc = 0U;
        for (uint32_t i = 0; i < nd; ++i) {
            uint32_t ls = ds->emb_lru_dirty[i];
            cps[nc++] = (VkBufferCopy){ (uint64_t)i * rb, ds->off_emb_lru_q8 + (uint64_t)ls * rb, rb };
            cps[nc++] = (VkBufferCopy){ (uint64_t)nd * rb + (uint64_t)i * 4U, ds->off_emb_lru_id + (uint64_t)ls * 4ULL, 4ULL };
        }
        vkCmdCopyBuffer(c, ds->io_slab.buffer, ds->scratch_slab.buffer, nc, cps);
        if (vkEndCommandBuffer(c) == VK_SUCCESS) sc_vk_submit_sync(ds->vk, false, c);
    }
    sc_vk_cmd_free_one(ds->vk, false, c);
    ds->emb_lru_n_dirty = 0U;
}

static void ds2_mv(sc_ds2_vk_t *ds, VkCommandBuffer cmd, const sc_ds2_mat_t *m,
                   VkDeviceAddress x_f32, VkDeviceAddress x_q8,
                   VkDeviceAddress y_f32, uint32_t M, uint32_t accum, float scale) {
    if (m->ggml_type == (uint32_t)SC_TYPE_Q4_K || m->ggml_type == (uint32_t)SC_TYPE_Q8_0) {
        VkDeviceAddress xq = x_q8;
        if (!xq) {
            ds2_quant_q8(ds, cmd, x_f32, ds->bda_q8_a, m->K, M);
            sc_vk_cmd_barrier_compute(cmd);
            xq = ds->bda_q8_a;
        }
        ds2_pc_mv_t pc = { m->bda, xq, y_f32, m->N, m->K, M, accum, scale, 0U };
        if (m->ggml_type == (uint32_t)SC_TYPE_Q4_K && m->K == 2048U && M >= 1U && M <= 8U &&
            ds->p_gemm_q4_k_lds.pipeline != VK_NULL_HANDLE) {
            sc_vk_cmd_dispatch(cmd, &ds->p_gemm_q4_k_lds, &pc, (m->N + 15U) / 16U, 1U, 1U);
        } else {
            const sc_vk_pipeline_t *pipe = (m->ggml_type == (uint32_t)SC_TYPE_Q4_K)
                ? &ds->p_gemm_q4_k : &ds->p_gemm_q8_0;
            sc_vk_cmd_dispatch(cmd, pipe, &pc, (m->N + 3U) / 4U, 1U, 1U);
        }
        if (!x_q8) sc_vk_cmd_barrier_compute(cmd);
    } else if (m->ggml_type == (uint32_t)SC_TYPE_F16) {
        uint32_t m0 = 0U;
        while (m0 < M) {
            uint32_t sm = M - m0;
            if (sm > 8U) sm = 8U;
            ds2_pc_mv_t pc = {
                m->bda,
                x_f32 + (uint64_t)m0 * m->K * 4ULL,
                y_f32 + (uint64_t)m0 * m->N * 4ULL,
                m->N, m->K, sm, accum, scale, 0U
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_mv_f16, &pc, (m->N + 3U) / 4U, 1U, 1U);
            m0 += sm;
        }
    } else {
        ds2_pc_mv_t pc = { m->bda, x_f32, y_f32, m->N, m->K, M, accum, scale, 0U };
        sc_vk_cmd_dispatch(cmd, &ds->p_mv_f32, &pc, (m->N + 3U) / 4U, 1U, 1U);
    }
}

static void ds2_prep(sc_ds2_vk_t *ds, VkCommandBuffer cmd, uint32_t mode,
                     VkDeviceAddress a, VkDeviceAddress b, VkDeviceAddress c, VkDeviceAddress d,
                     VkDeviceAddress e, VkDeviceAddress f, VkDeviceAddress g, VkDeviceAddress h,
                     uint32_t gx, uint32_t M, uint32_t D, uint32_t flags, float eps, float scale) {
    ds2_pc_prep_t pc = { a, b, c, d, e, f, g, h, mode, M, D, flags, eps, scale };
    sc_vk_cmd_dispatch(cmd, &ds->p_ds2_prep, &pc, gx, 1U, 1U);
}

int sc_ds2_vk_init(
    sc_vk_ctx_t *vk,
    const char  *scds2_path,
    const char  *spv_dir,
    uint32_t     k_cand,
    sc_ds2_vk_t *out,
    char        *err_buf,
    size_t       err_cap
) {
    if (!vk || !scds2_path || !spv_dir || !out) {
        ds2_vk_err(err_buf, err_cap, "invalid arguments");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->vk = vk;
    out->k_cand_max = 1024U;
    out->k_cand = (k_cand == 0U) ? 1024U : ((k_cand > 1024U) ? 1024U : k_cand);
    const char *kc_env = getenv("SC_DS2_KCAND");
    if (kc_env && kc_env[0] != '\0') {
        uint32_t kv = (uint32_t)strtoul(kc_env, NULL, 10);
        if (kv >= 64U && kv <= 1024U) out->k_cand = kv;
    }

    sc_ds2_pack_t pack;
    if (sc_ds2_open(scds2_path, true, &pack, err_buf, err_cap) != 0) {
        return -2;
    }
    out->hdr = pack.hdr;
    const uint32_t H = pack.hdr.hidden_size;
    const uint32_t B = pack.hdr.num_proposals;

    /* Cache core_ids / cluster tables on host for emb_core load */
    const sc_ds2_tensor_desc_t *tc = sc_ds2_find_tensor(&pack, "bridge.core_ids");
    const sc_ds2_tensor_desc_t *tct = sc_ds2_find_tensor(&pack, "bridge.cluster_token_ids");
    const sc_ds2_tensor_desc_t *tcn = sc_ds2_find_tensor(&pack, "bridge.cluster_is_novel");
    if (!tc || !tct || !tcn) {
        sc_ds2_close(&pack);
        ds2_vk_err(err_buf, err_cap, "missing QSP index tensors");
        return -3;
    }
    out->core_ids_host = (int32_t *)malloc((size_t)tc->nbytes);
    out->cluster_ids_host = (int32_t *)malloc((size_t)tct->nbytes);
    out->cluster_novel_host = (uint8_t *)malloc((size_t)tcn->nbytes);
    if (!out->core_ids_host || !out->cluster_ids_host || !out->cluster_novel_host) {
        sc_ds2_close(&pack);
        sc_ds2_vk_free(out);
        ds2_vk_err(err_buf, err_cap, "OOM allocating QSP host tables");
        return -3;
    }
    memcpy(out->core_ids_host, sc_ds2_tensor_ptr(&pack, tc), (size_t)tc->nbytes);
    memcpy(out->cluster_ids_host, sc_ds2_tensor_ptr(&pack, tct), (size_t)tct->nbytes);
    memcpy(out->cluster_novel_host, sc_ds2_tensor_ptr(&pack, tcn), (size_t)tcn->nbytes);

    /* Allocate DEVICE_LOCAL weight slab */
    uint64_t w_sz = (pack.hdr.gpu_data_bytes + 4095ULL) & ~4095ULL;
    if (!sc_vk_slab_alloc(vk, w_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &out->weight_slab)) {
        sc_ds2_close(&pack);
        sc_ds2_vk_free(out);
        ds2_vk_err(err_buf, err_cap, "weight_slab alloc (%llu B) failed", (unsigned long long)w_sz);
        return -4;
    }

    /* Allocate emb_core slab ([8192, H] Q8_0 = 17.0 MiB) */
    uint64_t ec_sz = ((uint64_t)pack.hdr.qsp_core_k * (uint64_t)(H >> 5U) * 34ULL + 4095ULL) & ~4095ULL;
    if (!sc_vk_slab_alloc(vk, ec_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &out->emb_core_slab)) {
        sc_ds2_close(&pack);
        sc_ds2_vk_free(out);
        ds2_vk_err(err_buf, err_cap, "emb_core_slab alloc failed");
        return -4;
    }

    /* Allocate IO staging slab (4 MiB HOST_CACHED for chunked upload + small readback) */
    uint64_t io_sz = 4ULL * 1024ULL * 1024ULL;
    sc_vk_mem_kind_t io_kind = (vk->mem_type_idx[SC_VK_MEM_HOST_CACHED] >= 0) ? SC_VK_MEM_HOST_CACHED : SC_VK_MEM_HOST_WC;
    if (!sc_vk_slab_alloc(vk, io_sz, io_kind, 0, &out->io_slab)) {
        sc_ds2_close(&pack);
        sc_ds2_vk_free(out);
        ds2_vk_err(err_buf, err_cap, "io_slab alloc failed");
        return -4;
    }
    out->io_ptr = (uint8_t *)out->io_slab.mapped;
    out->io_bda = out->io_slab.bda;
    out->io_bytes = io_sz;

    /* Chunked zero-mmap upload of gpu_buf -> weight_slab */
    for (uint64_t off = 0; off < pack.hdr.gpu_data_bytes; off += io_sz) {
        uint64_t ch = pack.hdr.gpu_data_bytes - off;
        if (ch > io_sz) ch = io_sz;
        memcpy(out->io_ptr, pack.gpu_buf + off, (size_t)ch);
        if (!sc_vk_copy_buffer_sync(vk, out->io_slab.buffer, 0, out->weight_slab.buffer, off, ch)) {
            sc_ds2_close(&pack);
            sc_ds2_vk_free(out);
            ds2_vk_err(err_buf, err_cap, "weight upload copy failed at off=%llu", (unsigned long long)off);
            return -5;
        }
    }

    /* Resolve all weight pointers */
    VkDeviceAddress wb = out->weight_slab.bda;
    char nm[128];
    bool ok = true;
    for (uint32_t i = 0; i < SC_DS2_N_LAYERS; ++i) {
        snprintf(nm, sizeof(nm), "aux_fusion.norms.%u.weight", i);
        ok &= bind_bda(&pack, wb, nm, &out->aux_norms[i], err_buf, err_cap);
    }
    ok &= bind_mat(&pack, wb, "aux_fusion.down.weight", &out->aux_down, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "aux_fusion.up.weight", &out->aux_up, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "mtp_slot0.enorm.weight", &out->mtp_enorm, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "mtp_slot0.hnorm.weight", &out->mtp_hnorm, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "mtp_slot0.eh_proj.weight", &out->mtp_eh, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "slot_init.enorm.weight", &out->si_enorm, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "slot_init.hnorm.weight", &out->si_hnorm, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "slot_init.down.weight", &out->si_down, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "slot_init.up", &out->si_up, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "slot_init.slot_embed", &out->si_slot_embed, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "context_proj.weight", &out->ctx_proj, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "context_norm.weight", &out->ctx_norm, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "layer_fusion_probs", &out->layer_fusion_probs, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "norm.weight", &out->final_norm, err_buf, err_cap);

    for (uint32_t li = 0; li < SC_DS2_N_LAYERS && ok; ++li) {
        sc_ds2_vk_layer_t *L = &out->layers[li];
        snprintf(nm, sizeof(nm), "layers.%u.ctx_inject_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->ctx_inject, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.input_layernorm.weight", li); ok &= bind_bda(&pack, wb, nm, &L->in_norm, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.post_attention_layernorm.weight", li); ok &= bind_bda(&pack, wb, nm, &L->post_norm, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.attn_conv.base_kernel", li); ok &= bind_bda(&pack, wb, nm, &L->attn_conv_base, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.attn_conv.kernel_projection.weight", li); ok &= bind_mat(&pack, wb, nm, &L->attn_conv_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_conv.base_kernel", li); ok &= bind_bda(&pack, wb, nm, &L->mlp_conv_base, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_conv.kernel_projection.weight", li); ok &= bind_mat(&pack, wb, nm, &L->mlp_conv_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.q_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->qsa_q, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.k_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->qsa_k, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.v_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->qsa_v, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.o_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->qsa_o, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.q_norm.weight", li); ok &= bind_bda(&pack, wb, nm, &L->qsa_q_norm, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.k_norm.weight", li); ok &= bind_bda(&pack, wb, nm, &L->qsa_k_norm, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.q_scale", li); ok &= bind_bda(&pack, wb, nm, &L->qsa_q_scale, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.sink_logits", li); ok &= bind_bda(&pack, wb, nm, &L->qsa_sink, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.o_adapt_down.weight", li); ok &= bind_mat(&pack, wb, nm, &L->qsa_oadapt_down, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.qsa_reader.o_adapt_up.weight", li); ok &= bind_mat(&pack, wb, nm, &L->qsa_oadapt_up, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.gate_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->mlp_gate, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.up_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->mlp_up, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.down_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->mlp_down, err_buf, err_cap);

        L->gdn_mode = pack.hdr.gdn_modes[li];
        L->gdn_target_lid = pack.hdr.gdn_layer_map[li];
        if (L->gdn_mode != SC_DS2_GDN_NONE) {
            snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.q_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->gdn_q, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.in_proj_z.weight", li); ok &= bind_mat(&pack, wb, nm, &L->gdn_z, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.out_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->gdn_out, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.conv_q_weight", li); ok &= bind_bda(&pack, wb, nm, &L->gdn_conv_q, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.norm.weight", li); ok &= bind_bda(&pack, wb, nm, &L->gdn_norm, err_buf, err_cap);
            if (L->gdn_mode == SC_DS2_GDN_INBLOCK_WY) {
                snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.kv_proj.weight", li); ok &= bind_mat(&pack, wb, nm, &L->gdn_kv, err_buf, err_cap);
                snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.conv_kv_weight", li); ok &= bind_bda(&pack, wb, nm, &L->gdn_conv_kv, err_buf, err_cap);
                snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.in_proj_a.weight", li); ok &= bind_mat(&pack, wb, nm, &L->gdn_a, err_buf, err_cap);
                snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.in_proj_b.weight", li); ok &= bind_mat(&pack, wb, nm, &L->gdn_b, err_buf, err_cap);
                snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.A_log", li); ok &= bind_bda(&pack, wb, nm, &L->gdn_a_log, err_buf, err_cap);
                snprintf(nm, sizeof(nm), "layers.%u.gdn_reader.dt_bias", li); ok &= bind_bda(&pack, wb, nm, &L->gdn_dt_bias, err_buf, err_cap);
            }
            snprintf(nm, sizeof(nm), "layers.%u.clsm_gate.base_scale", li); ok &= bind_bda(&pack, wb, nm, &L->clsm_base_scale, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.clsm_gate.h_down.weight", li); ok &= bind_mat(&pack, wb, nm, &L->clsm_h_down, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.clsm_gate.gate_up.weight", li); ok &= bind_mat(&pack, wb, nm, &L->clsm_gate_up, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.clsm_gate.s_down.weight", li); ok &= bind_bda(&pack, wb, nm, &L->clsm_s_down_w, err_buf, err_cap);
            snprintf(nm, sizeof(nm), "layers.%u.clsm_gate.s_down.bias", li); ok &= bind_bda(&pack, wb, nm, &L->clsm_s_down_b, err_buf, err_cap);
        }
    }

    ok &= bind_bda(&pack, wb, "bridge.core_ids", &out->core_ids_bda, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "bridge.cluster_token_ids", &out->cluster_ids_bda, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "bridge.cluster_is_novel", &out->cluster_novel_bda, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.pfx_q.weight", &out->pfx_q, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.pfx_k.weight", &out->pfx_k, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.pfx_v.weight", &out->pfx_v, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.adj_v.weight", &out->adj_v, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.gate_q.weight", &out->gate_q, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.gate_e.weight", &out->gate_e, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "bridge.gate_biases", &out->gate_biases, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "bridge.rec_gate_biases", &out->rec_gate_biases, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "bridge.write_scales", &out->write_scales, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "bridge.beta", &out->beta, err_buf, err_cap);
    const sc_ds2_tensor_desc_t *tbeta = sc_ds2_find_tensor(&pack, "bridge.beta");
    const float *beta_ptr = tbeta ? (const float *)sc_ds2_tensor_ptr(&pack, tbeta) : NULL;
    const sc_ds2_tensor_desc_t *tws = sc_ds2_find_tensor(&pack, "bridge.write_scales");
    const float *ws_ptr = tws ? (const float *)sc_ds2_tensor_ptr(&pack, tws) : NULL;
    for (uint32_t hop = 0; hop < SC_DS2_N_LAYERS - 1U; ++hop) {
        out->write_scales_host[hop] = ws_ptr ? ws_ptr[hop] : 1.0f;
    }
    for (uint32_t hop = 0; hop < SC_DS2_N_LAYERS - 1U && ok; ++hop) {
        sc_ds2_vk_hop_t *hv = &out->hops[hop];
        snprintf(nm, sizeof(nm), "bridge.read_norms.%u.weight", hop); ok &= bind_bda(&pack, wb, nm, &hv->read_norm, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.read_gate.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->read_gate, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.read_down.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->read_down, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.read_up.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->read_up, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.cluster_routers.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->router, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.emb_norms.%u.weight", hop); ok &= bind_bda(&pack, wb, nm, &hv->emb_norm, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.state_norms.%u.weight", hop); ok &= bind_bda(&pack, wb, nm, &hv->state_norm, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.ctx_mods.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->ctx_mod, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.steer_e_projs.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->steer_e, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.write_projs.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->write_proj, err_buf, err_cap);
        snprintf(nm, sizeof(nm), "bridge.steer_out_projs.%u.weight", hop); ok &= bind_mat(&pack, wb, nm, &hv->steer_out, err_buf, err_cap);
        hv->beta = beta_ptr ? beta_ptr[hop] : 1.0f;
    }
    ok &= bind_bda(&pack, wb, "bridge.innov_norm.weight", &out->innov_norm, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "bridge.spine_norm.weight", &out->spine_norm, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.innov_down.weight", &out->innov_down, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "bridge.innov_up.weight", &out->innov_up, err_buf, err_cap);

    ok &= bind_bda(&pack, wb, "tail_corrector.h_norm.weight", &out->tail_hn, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "tail_corrector.embed_norm.weight", &out->tail_en, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "tail_corrector.lm_norm.weight", &out->tail_ln, err_buf, err_cap);
    ok &= bind_bda(&pack, wb, "tail_corrector.pfx_norm.weight", &out->tail_pfx_norm, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "tail_corrector.gate_proj.weight", &out->tail_gate, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "tail_corrector.up_proj.weight", &out->tail_up, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "tail_corrector.down_proj.weight", &out->tail_down, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "tail_corrector.pfx_q.weight", &out->tail_q, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "tail_corrector.pfx_k.weight", &out->tail_k, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "tail_corrector.pfx_v.weight", &out->tail_v, err_buf, err_cap);
    ok &= bind_mat(&pack, wb, "tail_corrector.pfx_o.weight", &out->tail_o, err_buf, err_cap);
    /* Check aux_norms[0..4] contiguity */
    for (uint32_t i = 1; i < SC_DS2_N_LAYERS && ok; ++i) {
        if (out->aux_norms[i] != out->aux_norms[0] + (uint64_t)i * H * 4ULL) {
            ds2_vk_err(err_buf, err_cap, "aux_fusion.norms not contiguous");
            ok = false;
        }
    }
    if (!ok) {
        sc_ds2_close(&pack);
        sc_ds2_vk_free(out);
        return -5;
    }

    /* Scratch slab (~14.2 MiB including GPU emb_core hash, emb_lru Q8_0, and full-vocab Pass-1 scratch) */
    uint64_t scratch_sz = 16ULL * 1024ULL * 1024ULL;
    if (!sc_vk_slab_alloc(vk, scratch_sz, SC_VK_MEM_DEVICE_LOCAL, 0, &out->scratch_slab)) {
        sc_ds2_close(&pack);
        sc_ds2_vk_free(out);
        ds2_vk_err(err_buf, err_cap, "scratch_slab alloc failed");
        return -4;
    }

    bool s_ok = true;
    uint64_t off_rope, off_qa, off_ta, off_tnp;
#define SA(sz, p_off, p_bda) s_ok &= sc_vk_slab_suballoc(&out->scratch_slab, (uint64_t)(sz), 64ULL, (p_off), (p_bda), NULL)
    SA(32ULL * 4ULL, &off_rope, &out->bda_rope_inv);
    SA(8ULL * 7ULL * 7ULL * 4ULL, &off_qa, &out->bda_qsp_alibi);
    SA(16ULL * 7ULL * 7ULL * 4ULL, &off_ta, &out->bda_tail_alibi);
    SA((3ULL * H + 512ULL) * 4ULL, &off_tnp, &out->bda_tail_norm_pk);
    SA(5ULL * H * 4ULL, NULL, &out->bda_aux_in);
    SA(H * 4ULL, NULL, &out->bda_h_prev);
    SA(H * 4ULL, NULL, &out->bda_ea);
    SA(6ULL * H * 4ULL, NULL, &out->bda_taps6);
    SA(10240ULL * 4ULL, NULL, &out->bda_aux_cat);
    SA(512ULL * 4ULL, NULL, &out->bda_aux_lat);
    SA(H * 4ULL, &out->off_h_fused, &out->bda_h_fused);
    SA((4096ULL + 16ULL) * 4ULL, NULL, &out->bda_mtp_cat);
    SA(4096ULL * 4ULL, NULL, &out->bda_si_cat);
    SA(H * 4ULL, NULL, &out->bda_mtp_delta);
    SA(3072ULL * 4ULL, NULL, &out->bda_si_lat);
    SA(6ULL * H * 4ULL, NULL, &out->bda_tail_delta);
    SA(H * 4ULL, NULL, &out->bda_base_ctx);
    SA(5ULL * H * 4ULL, NULL, &out->bda_ctx5_n);
    SA(5ULL * H * 4ULL, NULL, &out->bda_all_ctx_d);
    /* Consecutive bda_h [7,H] and bda_hn [7,H] required by slot_init_with_ctx0 */
    SA(7ULL * H * 4ULL, &out->off_h, &out->bda_h);
    SA(7ULL * H * 4ULL, NULL, &out->bda_hn);
    SA(7ULL * H * 4ULL, NULL, &out->bda_hn_conv);
    SA(7ULL * H * 4ULL, NULL, &out->bda_hq);
    SA(7ULL * H * 4ULL, NULL, &out->bda_hkv);
    SA(7ULL * (12288ULL / 32ULL) * 36ULL, NULL, &out->bda_q8_a);
    SA(7ULL * (6144ULL / 32ULL) * 36ULL, NULL, &out->bda_q8_b);
    SA(7ULL * 512ULL * 4ULL, NULL, &out->bda_conv_k);
    SA(7ULL * H * 4ULL, NULL, &out->bda_res);
    SA(7ULL * 8192ULL * 4ULL, NULL, &out->bda_q_raw);
    SA(7ULL * 512ULL * 4ULL, NULL, &out->bda_k_raw);
    SA(7ULL * 512ULL * 4ULL, NULL, &out->bda_v_raw);
    SA(7ULL * 16ULL * 256ULL * 4ULL, NULL, &out->bda_q_grp);
    SA(7ULL * 2ULL * 256ULL * 4ULL, NULL, &out->bda_k_blk);
    SA(7ULL * 2ULL * 256ULL * 4ULL, NULL, &out->bda_v_blk);
    SA(7ULL * 4096ULL * 4ULL, NULL, &out->bda_ao);
    SA(7ULL * 32ULL * 4ULL, NULL, &out->bda_qsa_stats);
    SA(7ULL * H * 4ULL, NULL, &out->bda_ao_h);
    SA(7ULL * 256ULL * 4ULL, NULL, &out->bda_oa_lat);
    SA(7ULL * H * 4ULL, NULL, &out->bda_oa_up);
    SA(2ULL * 3ULL * H * 4ULL, NULL, &out->bda_gdn_bnd);
    SA(16ULL * 4ULL, NULL, &out->bda_gdn_bnd_v);
    SA(3ULL * 8192ULL * 4ULL, NULL, &out->bda_gdn_bnd_qkv);
    SA(7ULL * 2048ULL * 4ULL, NULL, &out->bda_gdn_q);
    SA(7ULL * 6144ULL * 4ULL, NULL, &out->bda_gdn_kv);
    SA(7ULL * 4096ULL * 4ULL, NULL, &out->bda_gdn_z);
    SA(7ULL * 64ULL * 4ULL, NULL, &out->bda_gdn_ab);
    SA(7ULL * 4096ULL * 4ULL, NULL, &out->bda_gdn_og);
    SA(7ULL * H * 4ULL, NULL, &out->bda_go);
    SA(7ULL * 128ULL * 4ULL, NULL, &out->bda_g_lat);
    SA(7ULL * H * 4ULL, NULL, &out->bda_g_dyn);
    SA(7ULL * 6144ULL * 4ULL, NULL, &out->bda_mlp_g);
    SA(7ULL * 6144ULL * 4ULL, NULL, &out->bda_mlp_u);
    SA(7ULL * 6144ULL * 4ULL, NULL, &out->bda_mlp_act);
    SA(7ULL * H * 4ULL, NULL, &out->bda_sub_out);
    SA(6ULL * H * 4ULL, NULL, &out->bda_hq_n);
    SA(6ULL * 384ULL * 4ULL, NULL, &out->bda_qsp_rg);
    SA(6ULL * 384ULL * 4ULL, NULL, &out->bda_qsp_rd);
    SA(6ULL * H * 4ULL, NULL, &out->bda_qsp_ru);
    SA(6ULL * H * 4ULL, NULL, &out->bda_h_q);
    SA(6ULL * 8192ULL * 4ULL, NULL, &out->bda_logits_core);
    SA(6ULL * 1024ULL * 4ULL, NULL, &out->bda_c_logits);
    SA(6ULL * 512ULL * 4ULL, &out->off_dyn_ids, &out->bda_dyn_ids);
    SA(6ULL * 512ULL * 4ULL, NULL, &out->bda_dyn_nov);
    SA(6ULL * 512ULL * 4ULL, NULL, &out->bda_logits_dyn);
    SA(6ULL * 8192ULL * 4ULL, NULL, &out->bda_p_core);
    SA(6ULL * 512ULL * 4ULL, &out->off_p_dyn, &out->bda_p_dyn);
    SA(7ULL * H * 4ULL, &out->off_e_in7, &out->bda_e_in7);
    SA(7ULL * H * 4ULL, NULL, &out->bda_en7);
    SA(7ULL * H * 4ULL, NULL, &out->bda_hn7);
    SA(7ULL * 1536ULL * 4ULL, NULL, &out->bda_hn_all);
    SA(7ULL * 2560ULL * 4ULL, NULL, &out->bda_en_all);
    SA(7ULL * 512ULL * 4ULL, NULL, &out->bda_u_spine);
    SA(7ULL * 512ULL * 4ULL, NULL, &out->bda_u_mod);
    SA(7ULL * 1024ULL * 4ULL, NULL, &out->bda_steer_in);
    SA(7ULL * H * 4ULL, NULL, &out->bda_wproj_out);
    SA(7ULL * H * 4ULL, NULL, &out->bda_q_steer);
    SA(7ULL * (uint64_t)pack.hdr.vocab_size * 4ULL, NULL, &out->bda_p1_logits);
    SA(7ULL * 4096ULL * 4ULL, NULL, &out->bda_s1_vals);
    SA(7ULL * 4096ULL * 4ULL, NULL, &out->bda_s1_ids);
    SA(7ULL * 1024ULL * 4ULL, NULL, &out->bda_cand_ids);
    SA(1024ULL * 4ULL, &out->off_cand_sc, &out->bda_cand_sc);
    SA(H * 4ULL, NULL, &out->bda_tail_lm_row);
    SA(6144ULL * 4ULL, NULL, &out->bda_tail_cat);
    SA(2560ULL * 4ULL, NULL, &out->bda_tail_innov);
    SA(384ULL * 4ULL, NULL, &out->bda_tail_in_lat);
    SA(H * 4ULL, NULL, &out->bda_tail_in_d);
    SA(H * 4ULL, NULL, &out->bda_tail_m);
    SA(H * 4ULL, NULL, &out->bda_tail_mn);
    SA(2048ULL * 4ULL, NULL, &out->bda_tail_g);
    SA(2048ULL * 4ULL, NULL, &out->bda_tail_u);
    SA(2048ULL * 4ULL, NULL, &out->bda_tail_sw);
    SA(H * 4ULL, NULL, &out->bda_tail_swd);
    SA(6144ULL * 4ULL, NULL, &out->bda_tail_qkv);
    SA(16ULL * 7ULL * 128ULL * 4ULL, NULL, &out->bda_tail_k);
    SA(16ULL * 7ULL * 128ULL * 4ULL, NULL, &out->bda_tail_v);
    SA(H * 4ULL, NULL, &out->bda_tail_ao);
    SA(H * 4ULL, NULL, &out->bda_tail_pfxd);
    SA(H * 4ULL, NULL, &out->bda_cur_emb);
    SA(16ULL, NULL, &out->bda_cur_tok);
    SA(128ULL, &out->off_out_toks, &out->bda_out_toks);
    SA((uint64_t)pack.hdr.vocab_size * 4ULL, NULL, &out->bda_p1_vtrim_ids);
    SA(16384ULL * 4ULL, &out->off_emb_core_ht_id, &out->bda_emb_core_ht_id);
    SA(16384ULL * 4ULL, &out->off_emb_core_ht_row, &out->bda_emb_core_ht_row);
    SA(1024ULL * 4ULL, &out->off_emb_lru_id, &out->bda_emb_lru_id);
    SA(1024ULL * (uint64_t)(H >> 5U) * 34ULL, &out->off_emb_lru_q8, &out->bda_emb_lru_q8);
    SA(256ULL, &out->off_qsp_miss, &out->bda_qsp_miss);
    SA(256ULL, &out->off_tail_top32, &out->bda_tail_top32);
    SA(7ULL * 8704ULL * 4ULL, NULL, &out->bda_p1_core_dyn);
#undef SA
    if (!s_ok || out->bda_hn != out->bda_h + (uint64_t)B * H * 4ULL) {
        sc_ds2_close(&pack);
        sc_ds2_vk_free(out);
        ds2_vk_err(err_buf, err_cap, "scratch_slab suballoc overflow");
        return -4;
    }

    /* Precompute RoPE inv_freq, QSP ALiBi, Tail ALiBi, and packed tail norms */
    float rope_inv[32];
    for (uint32_t i = 0; i < 32U; ++i) {
        rope_inv[i] = 1.0f / powf(pack.hdr.rope_theta, (float)(2U * i) / 64.0f);
    }
    float qsp_al[8U * 7U * 7U];
    for (uint32_t h = 0; h < 8U; ++h) {
        float slope = -0.25f * powf(2.0f, (float)h / 7.0f);
        for (uint32_t i = 0; i < 7U; ++i)
            for (uint32_t j = 0; j < 7U; ++j)
                qsp_al[(h * 7U + i) * 7U + j] = (i > j) ? (slope * (float)(i - j)) : 0.0f;
    }
    float tail_al[16U * 7U * 7U];
    for (uint32_t h = 0; h < 16U; ++h) {
        float slope = -0.25f * powf(2.0f, (float)h / 15.0f);
        for (uint32_t i = 0; i < 7U; ++i)
            for (uint32_t j = 0; j < 7U; ++j)
                tail_al[(h * 7U + i) * 7U + j] = (i > j) ? (slope * (float)(i - j)) : 0.0f;
    }
    float *tnp = (float *)out->io_ptr;
    memcpy(tnp + 0U * H, sc_ds2_tensor_ptr(&pack, sc_ds2_find_tensor(&pack, "tail_corrector.embed_norm.weight")), H * 4U);
    memcpy(tnp + 1U * H, sc_ds2_tensor_ptr(&pack, sc_ds2_find_tensor(&pack, "tail_corrector.lm_norm.weight")), H * 4U);
    memcpy(tnp + 2U * H, sc_ds2_tensor_ptr(&pack, sc_ds2_find_tensor(&pack, "bridge.innov_norm.weight")), H * 4U);
    memcpy(tnp + 3U * H, sc_ds2_tensor_ptr(&pack, sc_ds2_find_tensor(&pack, "bridge.spine_norm.weight")), 512U * 4U);
    bool c_ok = sc_vk_copy_buffer_sync(vk, out->io_slab.buffer, 0, out->scratch_slab.buffer, off_tnp, (3ULL * H + 512ULL) * 4ULL);
    memcpy(out->io_ptr, rope_inv, sizeof(rope_inv));
    c_ok &= sc_vk_copy_buffer_sync(vk, out->io_slab.buffer, 0, out->scratch_slab.buffer, off_rope, sizeof(rope_inv));
    memcpy(out->io_ptr, qsp_al, sizeof(qsp_al));
    c_ok &= sc_vk_copy_buffer_sync(vk, out->io_slab.buffer, 0, out->scratch_slab.buffer, off_qa, sizeof(qsp_al));
    memcpy(out->io_ptr, tail_al, sizeof(tail_al));
    c_ok &= sc_vk_copy_buffer_sync(vk, out->io_slab.buffer, 0, out->scratch_slab.buffer, off_ta, sizeof(tail_al));
    sc_ds2_close(&pack);
    if (!c_ok) {
        sc_ds2_vk_free(out);
        ds2_vk_err(err_buf, err_cap, "failed to upload precomputed tables");
        return -5;
    }

    /* Load pipelines */
    uint32_t spec_u0 = 0U;
    VkSpecializationMapEntry me0 = { 0U, 0U, sizeof(uint32_t) };
    VkSpecializationInfo si0 = { 1U, &me0, sizeof(uint32_t), &spec_u0 };
    uint32_t spec_mv32 = 2U; /* TILE_M64=2 -> M<=8 zero-spill */
    VkSpecializationMapEntry me5 = { 5U, 0U, sizeof(uint32_t) };
    VkSpecializationInfo si_mv32 = { 1U, &me5, sizeof(uint32_t), &spec_mv32 };

    uint32_t spec_soa = 1U;
    VkSpecializationMapEntry me3 = { 3U, 0U, sizeof(uint32_t) };
    VkSpecializationInfo si_soa = { 1U, &me3, sizeof(uint32_t), &spec_soa };

    bool p_ok = true;
    p_ok &= load_pipe(vk, spv_dir, "quantize_q8_1.spv", sizeof(ds2_pc_q8_t), 32U, NULL, &out->p_quant_q8_1, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "gemm_q4_k.spv", sizeof(ds2_pc_mv_t), 32U, NULL, &out->p_gemm_q4_k, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "gemm_q4_k.spv", sizeof(ds2_pc_mv_t), 32U, &si_soa, &out->p_gemm_q4_k_soa, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "gemm_q4_k_lds.spv", sizeof(ds2_pc_mv_t), 32U, NULL, &out->p_gemm_q4_k_lds, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "gemm_q8_0.spv", sizeof(ds2_pc_mv_t), 32U, NULL, &out->p_gemm_q8_0, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "matvec_q5_k.spv", sizeof(ds2_pc_mv_t), 32U, NULL, &out->p_mv_q5_k, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "matvec_f16.spv", sizeof(ds2_pc_mv_t), 32U, NULL, &out->p_mv_f16, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "matvec_f32.spv", sizeof(ds2_pc_mv_t), 32U, &si_mv32, &out->p_mv_f32, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "dspine2_prep.spv", sizeof(ds2_pc_prep_t), 32U, NULL, &out->p_ds2_prep, err_buf, err_cap);
    for (uint32_t m = 0; m < 2U; ++m) {
        spec_u0 = m;
        p_ok &= load_pipe(vk, spv_dir, "dspine2_qsa.spv", sizeof(ds2_pc_qsa_t), 32U, &si0, &out->p_ds2_qsa[m], err_buf, err_cap);
    }
    p_ok &= load_pipe(vk, spv_dir, "dspine2_gdn_clsm.spv", sizeof(ds2_pc_gdn_t), 32U, NULL, &out->p_ds2_gdn, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "dspine2_qsp.spv", sizeof(ds2_pc_qsp_t), 32U, NULL, &out->p_ds2_qsp, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "dspine2_tail.spv", sizeof(ds2_pc_tail_t), 32U, NULL, &out->p_ds2_tail, err_buf, err_cap);
    p_ok &= load_pipe(vk, spv_dir, "dspine2_topk.spv", sizeof(ds2_pc_topk_t), 32U, NULL, &out->p_ds2_topk, err_buf, err_cap);
    for (uint32_t m = 0; m < 5U; ++m) {
        spec_u0 = m;
        p_ok &= load_pipe(vk, spv_dir, "dspine2_gather_dot.spv", sizeof(ds2_pc_gd_t), 32U, &si0, &out->p_ds2_gather_dot[m], err_buf, err_cap);
    }
    if (!p_ok) {
        sc_ds2_vk_free(out);
        return -6;
    }

    out->device_bytes_total = out->weight_slab.alloc_size + out->emb_core_slab.alloc_size + out->scratch_slab.alloc_size;
    out->initialized = true;
    return 0;
}

void sc_ds2_vk_free(sc_ds2_vk_t *ds) {
    if (!ds || !ds->vk) return;
    sc_vk_ctx_t *vk = ds->vk;
    sc_vk_pipeline_destroy(vk, &ds->p_quant_q8_1);
    sc_vk_pipeline_destroy(vk, &ds->p_gemm_q4_k);
    sc_vk_pipeline_destroy(vk, &ds->p_gemm_q4_k_soa);
    sc_vk_pipeline_destroy(vk, &ds->p_gemm_q4_k_lds);
    sc_vk_pipeline_destroy(vk, &ds->p_gemm_q8_0);
    sc_vk_pipeline_destroy(vk, &ds->p_mv_q5_k);
    sc_vk_pipeline_destroy(vk, &ds->p_mv_f16);
    sc_vk_pipeline_destroy(vk, &ds->p_mv_f32);
    sc_vk_pipeline_destroy(vk, &ds->p_ds2_prep);
    sc_vk_pipeline_destroy(vk, &ds->p_ds2_qsa[0]);
    sc_vk_pipeline_destroy(vk, &ds->p_ds2_qsa[1]);
    sc_vk_pipeline_destroy(vk, &ds->p_ds2_gdn);
    sc_vk_pipeline_destroy(vk, &ds->p_ds2_qsp);
    sc_vk_pipeline_destroy(vk, &ds->p_ds2_tail);
    sc_vk_pipeline_destroy(vk, &ds->p_ds2_topk);
    for (uint32_t m = 0; m < 5U; ++m) sc_vk_pipeline_destroy(vk, &ds->p_ds2_gather_dot[m]);
    sc_vk_slab_free(vk, &ds->weight_slab);
    sc_vk_slab_free(vk, &ds->emb_core_slab);
    sc_vk_slab_free(vk, &ds->scratch_slab);
    sc_vk_slab_free(vk, &ds->io_slab);
    free(ds->core_ids_host);
    free(ds->cluster_ids_host);
    free(ds->cluster_novel_host);
    free(ds->emb_core_q8_host);
    free(ds->emb_core_ht_id);
    free(ds->emb_core_ht_row);
    free(ds->emb_lru_id);
    free(ds->emb_lru_q8);
    memset(ds, 0, sizeof(*ds));
}

int sc_ds2_vk_load_emb_core(
    sc_ds2_vk_t        *ds,
    sc_ds2_emb_fetch_fn fetch_emb,
    void               *user,
    char               *err_buf,
    size_t              err_cap
) {
    if (!ds || !ds->initialized || !fetch_emb) {
        ds2_vk_err(err_buf, err_cap, "invalid arguments");
        return -1;
    }
    const uint32_t K_core = ds->hdr.qsp_core_k;
    const uint32_t H = ds->hdr.hidden_size;
    const uint32_t row_bytes = (H >> 5U) * 34U;
    const uint32_t batch = 256U;
    float *tmp_f = (float *)malloc((size_t)batch * H * sizeof(float));
    ds->emb_core_q8_host = (uint8_t *)malloc((size_t)K_core * row_bytes);
    ds->emb_core_ht_id   = (int32_t *)malloc(16384U * sizeof(int32_t));
    ds->emb_core_ht_row  = (uint16_t *)malloc(16384U * sizeof(uint16_t));
    ds->emb_lru_id       = (int32_t *)malloc(1024U * sizeof(int32_t));
    ds->emb_lru_q8       = (uint8_t *)malloc((size_t)1024U * row_bytes);
    if (!tmp_f || !ds->emb_core_q8_host || !ds->emb_core_ht_id || !ds->emb_core_ht_row ||
        !ds->emb_lru_id || !ds->emb_lru_q8) {
        free(tmp_f);
        ds2_vk_err(err_buf, err_cap, "OOM in emb_core load");
        return -2;
    }
    for (uint32_t q = 0; q < 16384U; ++q) ds->emb_core_ht_id[q] = -1;
    for (uint32_t q = 0; q < 1024U; ++q) ds->emb_lru_id[q] = -1;
    for (uint32_t i0 = 0; i0 < K_core; i0 += batch) {
        uint32_t cnt = K_core - i0;
        if (cnt > batch) cnt = batch;
        if (!fetch_emb(user, ds->core_ids_host + i0, cnt, tmp_f)) {
            free(tmp_f);
            ds2_vk_err(err_buf, err_cap, "fetch_emb failed at row %u", i0);
            return -3;
        }
        for (uint32_t r = 0; r < cnt; ++r) {
            uint8_t *dst_r = ds->io_ptr + (size_t)r * row_bytes;
            quantize_row_q8_0(tmp_f + (size_t)r * H, dst_r, H);
            memcpy(ds->emb_core_q8_host + (size_t)(i0 + r) * row_bytes, dst_r, row_bytes);
            int32_t tid = ds->core_ids_host[i0 + r];
            uint32_t h = ds2_emb_hash(tid);
            for (uint32_t p = 0; p < 16384U; ++p) {
                uint32_t slot = (h + p) & 16383U;
                if (ds->emb_core_ht_id[slot] < 0) {
                    ds->emb_core_ht_id[slot]  = tid;
                    ds->emb_core_ht_row[slot] = (uint16_t)(i0 + r);
                    break;
                }
                if (ds->emb_core_ht_id[slot] == tid) break;
            }
        }
        if (!sc_vk_copy_buffer_sync(ds->vk, ds->io_slab.buffer, 0, ds->emb_core_slab.buffer,
                                    (uint64_t)i0 * row_bytes, (uint64_t)cnt * row_bytes)) {
            free(tmp_f);
            ds2_vk_err(err_buf, err_cap, "emb_core upload failed at row %u", i0);
            return -4;
        }
    }
    free(tmp_f);
    /* Upload GPU hash tables for zero-sync emb_core / emb_lru lookups */
    uint32_t *ht_row_u32 = (uint32_t *)malloc(16384U * sizeof(uint32_t));
    if (ht_row_u32) {
        for (uint32_t q = 0; q < 16384U; ++q) ht_row_u32[q] = (uint32_t)ds->emb_core_ht_row[q];
        memcpy(ds->io_ptr, ds->emb_core_ht_id, 16384U * 4U);
        bool gok = sc_vk_copy_buffer_sync(ds->vk, ds->io_slab.buffer, 0, ds->scratch_slab.buffer,
                                          ds->off_emb_core_ht_id, 16384U * 4U);
        memcpy(ds->io_ptr, ht_row_u32, 16384U * 4U);
        gok &= sc_vk_copy_buffer_sync(ds->vk, ds->io_slab.buffer, 0, ds->scratch_slab.buffer,
                                      ds->off_emb_core_ht_row, 16384U * 4U);
        memset(ds->io_ptr, 0xFF, 1024U * 4U); /* -1 = empty LRU slots */
        gok &= sc_vk_copy_buffer_sync(ds->vk, ds->io_slab.buffer, 0, ds->scratch_slab.buffer,
                                      ds->off_emb_lru_id, 1024U * 4U);
        free(ht_row_u32);
        ds->emb_gpu_inited = gok;
    }
    ds->emb_lru_n_dirty = 0U;
    ds->emb_core_ready = true;
    return 0;
}

uint64_t sc_ds2_vk_device_bytes(const sc_ds2_vk_t *ds) {
    return ds ? ds->device_bytes_total : 0ULL;
}

static int ds2_sample_top32(const int32_t *ids, const float *raw_scores, uint32_t n_cand,
                            uint32_t step_s, const int32_t *prev_toks,
                            const sc_ds2_sample_opts_t *so,
                            int32_t *out_tok, float *out_prob,
                            int32_t *out_q_ids, float *out_q_probs, uint32_t *out_q_n) {
    float sc[32];
    const float rp = (so->repeat_penalty > 1.0f) ? so->repeat_penalty : 1.0f;
    const float pp = (so->presence_penalty > 0.0f) ? so->presence_penalty : 0.0f;
    const float inv_t = 1.0f / so->temperature;
    float max_s = -3.402823466e+38f;
    uint32_t best = 0U;
    for (uint32_t c = 0U; c < n_cand; ++c) {
        float s = raw_scores[c];
        if (rp > 1.0f || pp > 0.0f) {
            int32_t tid = ids[c];
            bool seen = false;
            if (so->pen_bits && tid >= 0 && (uint32_t)tid < so->pen_vocab) {
                seen = ((so->pen_bits[(uint32_t)tid >> 5U] >> ((uint32_t)tid & 31U)) & 1U) != 0U;
            }
            if (!seen) {
                for (uint32_t pe = 0U; pe < step_s; ++pe) {
                    if (prev_toks[pe] == tid) { seen = true; break; }
                }
            }
            if (seen) {
                if (rp > 1.0f) s = (s > 0.0f) ? (s / rp) : (s * rp);
                if (pp > 0.0f) s -= pp;
            }
        }
        s *= inv_t;
        sc[c] = s;
        if (c == 0U || s > max_s) { max_s = s; best = c; }
    }
    float probs[32];
    uint32_t ord[32];
    float sum_e = 0.0f;
    uint32_t n_valid = 0U;
    for (uint32_t c = 0U; c < n_cand; ++c) {
        bool dup = false;
        for (uint32_t q = 0U; q < c; ++q) if (ids[q] == ids[c]) { dup = true; break; }
        if (dup || !isfinite(sc[c])) { probs[c] = 0.0f; continue; }
        probs[c] = expf(sc[c] - max_s);
        sum_e += probs[c];
        ord[n_valid++] = c;
    }
    if (n_valid == 0U || sum_e <= 0.0f) {
        *out_tok = ids[best];
        *out_prob = 1.0f;
        if (out_q_n) *out_q_n = 1U;
        if (out_q_ids) out_q_ids[0] = ids[best];
        if (out_q_probs) out_q_probs[0] = 1.0f;
        return 0;
    }
    const float inv_sum = 1.0f / sum_e;
    for (uint32_t j = 0U; j < n_valid; ++j) probs[ord[j]] *= inv_sum;
    for (uint32_t a = 0U; a < n_valid; ++a) {
        for (uint32_t b = a + 1U; b < n_valid; ++b) {
            if (probs[ord[b]] > probs[ord[a]]) { uint32_t tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp; }
        }
    }
    uint32_t n_kept = n_valid;
    if (so->top_k > 0 && (uint32_t)so->top_k < n_kept) n_kept = (uint32_t)so->top_k;
    if (so->top_p > 0.0f && so->top_p < 1.0f) {
        float cum = 0.0f; uint32_t kp = 0U;
        for (uint32_t j = 0U; j < n_kept; ++j) {
            cum += probs[ord[j]]; kp++;
            if (cum >= so->top_p) break;
        }
        n_kept = kp ? kp : 1U;
    }
    float ksum = 0.0f;
    for (uint32_t j = 0U; j < n_kept; ++j) ksum += probs[ord[j]];
    float q_p[32];
    const float inv_k = (ksum > 0.0f) ? (1.0f / ksum) : 1.0f;
    for (uint32_t j = 0U; j < n_kept; ++j) q_p[j] = probs[ord[j]] * inv_k;
    double u = ds2_rng_u01(so->rng_state);
    double acc = 0.0;
    uint32_t pick = n_kept - 1U;
    for (uint32_t j = 0U; j < n_kept; ++j) {
        acc += (double)q_p[j];
        if (u < acc) { pick = j; break; }
    }
    *out_tok = ids[ord[pick]];
    /* Calibrate confidence against un-truncated top-32 raw softmax (avoid top_p inflation causing wasted drafts) */
    float raw_max = raw_scores[0];
    for (uint32_t c = 1U; c < n_cand; ++c) if (raw_scores[c] > raw_max) raw_max = raw_scores[c];
    float raw_sum = 0.0f;
    for (uint32_t c = 0U; c < n_cand; ++c) raw_sum += expf(raw_scores[c] - raw_max);
    float raw_p = (raw_sum > 0.0f) ? (expf(raw_scores[ord[pick]] - raw_max) / raw_sum) : q_p[pick];
    *out_prob = raw_p;
    if (out_q_n) *out_q_n = n_kept;
    if (out_q_ids && out_q_probs) {
        for (uint32_t j = 0U; j < n_kept; ++j) {
            out_q_ids[j] = ids[ord[j]];
            out_q_probs[j] = q_p[j];
        }
    }
    return 0;
}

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
) {
    if (!ds || !ds->initialized || !tv || !out_toks || max_k == 0U) {
        ds2_vk_err(err_buf, err_cap, "invalid arguments");
        return -1;
    }
    if (!ds->emb_core_ready) {
        ds2_vk_err(err_buf, err_cap, "emb_core not loaded");
        return -2;
    }
    const uint32_t H = ds->hdr.hidden_size;
    const uint32_t B = ds->hdr.num_proposals; /* 7 */
    const uint32_t K_core = ds->hdr.qsp_core_k;
    const uint32_t K_dyn = ds->hdr.qsp_top_clusters * ds->hdr.qsp_cluster_cap; /* 512 */
    const float eps = ds->hdr.rms_eps;
    const uint32_t vp = tv->valid_prev ? 1U : 0U;
    const uint32_t lm_idx = lm_type_to_idx(tv->lm_w_type, tv->lm_w_flags);
    const bool do_prof = (getenv("SCORIA_DS2_PROF") != NULL);
    const bool fast_qsp = (!dbg && ds->emb_gpu_inited && !getenv("SC_DS2_SYNC_QSP"));
    const bool native_p1 = (!dbg && !getenv("SC_DS2_P1_VTRIM"));
    const bool stoch = (sample_opts != NULL && sample_opts->temperature > 0.0f && sample_opts->rng_state != NULL);
    const bool fast_tail = (!dbg && ds->emb_gpu_inited && !stoch && !getenv("SC_DS2_SYNC_TAIL"));
    double pt0 = do_prof ? ds2_now_ms() : 0.0, pt_a = pt0, pt_b = 0.0, pt_p1 = 0.0, pt_tk = 0.0, pt_tl = 0.0, pt_emb = 0.0;
    double pt_qsp_sync = 0.0;

    if (max_k > B) max_k = B;
    const uint32_t B_eff = (dbg != NULL) ? B : max_k;
    const uint32_t S_eff = (B_eff > 1U) ? (B_eff - 1U) : 0U;
    ds2_flush_lru_to_gpu(ds);

    /* Fetch anchor embedding */
    float *ea_host = (float *)ds->io_ptr;
    double _te0 = do_prof ? ds2_now_ms() : 0.0;
    if (!ds2_fetch_emb_cached(ds, tv, &anc_tok, 1U, ea_host)) {
        ds2_vk_err(err_buf, err_cap, "anchor fetch_emb failed");
        return -3;
    }
    if (do_prof) pt_emb += ds2_now_ms() - _te0;
    /* Stage inputs in io_slab: ea | h_prev | aux_prev | bnd34 | bnd38 | bnd_v | ot_init | miss_zero | anc_tok */
    uint64_t o_ea = 0ULL;
    uint64_t o_hp = o_ea + H * 4ULL;
    uint64_t o_ax = o_hp + H * 4ULL;
    uint64_t o_b34 = o_ax + 5ULL * H * 4ULL;
    uint64_t o_b38 = o_b34 + 3ULL * H * 4ULL;
    uint64_t o_bv  = o_b38 + 3ULL * H * 4ULL;
    uint64_t o_ot  = o_bv + 16ULL;
    uint64_t o_ms  = o_ot + 128ULL;
    uint64_t o_at  = o_ms + 16ULL;
    if (vp && tv->h_prev) memcpy(ds->io_ptr + o_hp, tv->h_prev, H * 4U);
    else memset(ds->io_ptr + o_hp, 0, H * 4U);
    if (vp && tv->aux_prev) memcpy(ds->io_ptr + o_ax, tv->aux_prev, 5U * H * 4U);
    else memset(ds->io_ptr + o_ax, 0, 5U * H * 4U);
    if (tv->gdn_bnd34) memcpy(ds->io_ptr + o_b34, tv->gdn_bnd34, 3U * H * 4U);
    else memset(ds->io_ptr + o_b34, 0, 3U * H * 4U);
    if (tv->gdn_bnd38) memcpy(ds->io_ptr + o_b38, tv->gdn_bnd38, 3U * H * 4U);
    else memset(ds->io_ptr + o_b38, 0, 3U * H * 4U);
    uint32_t bv3[3] = {
        tv->gdn_bnd_valid ? tv->gdn_bnd_valid[0] : 0U,
        tv->gdn_bnd_valid ? tv->gdn_bnd_valid[1] : 0U,
        tv->gdn_bnd_valid ? tv->gdn_bnd_valid[2] : 0U
    };
    memcpy(ds->io_ptr + o_bv, bv3, sizeof(bv3));
    {
        int32_t ot0[18];
        memset(ot0, 0, sizeof(ot0));
        float one_f = 1.0f;
        memcpy(&ot0[14], &one_f, 4U);
        memcpy(ds->io_ptr + o_ot, ot0, sizeof(ot0));
        memset(ds->io_ptr + o_ms, 0, 16U);
        memcpy(ds->io_ptr + o_at, &anc_tok, 4U);
    }

    VkCommandBuffer cmd;
    if (!sc_vk_cmd_alloc_one(ds->vk, false, &cmd)) return -4;

    /* Helper macro for running a single command buffer batch */
#define DS2_SUBMIT_AND_BEGIN() do { \
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) { sc_vk_cmd_free_one(ds->vk, false, cmd); return -5; } \
    if (!sc_vk_submit_sync(ds->vk, false, cmd)) { sc_vk_cmd_free_one(ds->vk, false, cmd); return -5; } \
    vkResetCommandBuffer(cmd, 0); \
    if (!sc_vk_cmd_begin_one_time(cmd)) { sc_vk_cmd_free_one(ds->vk, false, cmd); return -5; } \
} while (0)

    if (!sc_vk_cmd_begin_one_time(cmd)) { sc_vk_cmd_free_one(ds->vk, false, cmd); return -5; }

    /* Copy staged inputs into scratch_slab */
    VkBufferCopy cp[9] = {
        { o_ea,  ds->bda_ea        - ds->scratch_slab.bda, H * 4ULL },
        { o_hp,  ds->bda_h_prev    - ds->scratch_slab.bda, H * 4ULL },
        { o_ax,  ds->bda_aux_in    - ds->scratch_slab.bda, 5ULL * H * 4ULL },
        { o_b34, ds->bda_gdn_bnd   - ds->scratch_slab.bda, 3ULL * H * 4ULL },
        { o_b38, ds->bda_gdn_bnd   - ds->scratch_slab.bda + 3ULL * H * 4ULL, 3ULL * H * 4ULL },
        { o_bv,  ds->bda_gdn_bnd_v - ds->scratch_slab.bda, 12ULL },
        { o_ot,  ds->off_out_toks, 72ULL },
        { o_ms,  ds->off_qsp_miss, 16ULL },
        { o_at,  ds->bda_cur_tok   - ds->scratch_slab.bda, 4ULL }
    };
    vkCmdCopyBuffer(cmd, ds->io_slab.buffer, ds->scratch_slab.buffer, 9U, cp);
    sc_vk_cmd_barrier_transfer_to_compute(cmd);

    /* 1. Fused entry & 5-layer context conditioning */
    ds2_prep(ds, cmd, 0U, ds->bda_aux_in, ds->aux_norms[0], ds->bda_aux_cat, 0, 0, 0, 0, 0,
             5U, 5U, H, vp, eps, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    ds2_mv(ds, cmd, &ds->aux_down, ds->bda_aux_cat, 0, ds->bda_aux_lat, 1U, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    ds2_prep(ds, cmd, 6U, ds->bda_aux_lat, ds->bda_aux_lat, ds->bda_aux_lat, 0, 0, 0, 0, 0,
             1U, 1U, 512U, 1U, eps, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    ds2_mv(ds, cmd, &ds->aux_up, ds->bda_aux_lat, 0, ds->bda_h_fused, 1U, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    ds2_prep(ds, cmd, 10U, ds->bda_h_fused, ds->bda_h_prev, 0, 0, 0, 0, 0, 0,
             1U, 1U, H, 0U, eps, vp ? 1.0f : 0.0f);
    sc_vk_cmd_barrier_compute(cmd);

    ds2_prep(ds, cmd, 1U, ds->bda_ea, ds->bda_h_fused, ds->mtp_enorm, ds->mtp_hnorm,
             ds->si_enorm, ds->si_hnorm, ds->bda_mtp_cat, ds->bda_si_cat,
             1U, 1U, H, vp, eps, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    ds2_mv(ds, cmd, &ds->mtp_eh, ds->bda_mtp_cat, 0, ds->bda_mtp_delta, 1U, 0U, 1.0f);
    ds2_mv(ds, cmd, &ds->si_down, ds->bda_si_cat, 0, ds->bda_si_lat, 1U, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    /* silu(si_lat) [3072] */
    ds2_prep(ds, cmd, 6U, ds->bda_si_lat, ds->bda_si_lat, ds->bda_si_lat, 0, 0, 0, 0, 0,
             1U, 1U, 3072U, 1U, eps, 1.0f); /* flags=1: pure SiLU (no multiply by U) */
    sc_vk_cmd_barrier_compute(cmd);
    for (uint32_t s = 0; s < 6U; ++s) {
        sc_ds2_mat_t su = { ds->si_up.bda + (uint64_t)s * H * 512ULL * 2ULL, SC_TYPE_F16, H, 512U };
        ds2_mv(ds, cmd, &su, ds->bda_si_lat + (uint64_t)s * 512ULL * 4ULL, 0,
               ds->bda_tail_delta + (uint64_t)s * H * 4ULL, 1U, 0U, 1.0f);
    }

    /* taps6 = [aux_prev * vp; h_prev * vp] */
    sc_vk_cmd_barrier_compute_to_transfer(cmd);
    VkBufferCopy tc6[2] = {
        { ds->bda_aux_in - ds->scratch_slab.bda, ds->bda_taps6 - ds->scratch_slab.bda, 5ULL * H * 4ULL },
        { ds->bda_h_prev - ds->scratch_slab.bda, ds->bda_taps6 - ds->scratch_slab.bda + 5ULL * H * 4ULL, H * 4ULL }
    };
    vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, 2U, tc6);
    sc_vk_cmd_barrier_transfer_to_compute(cmd);
    ds2_mv(ds, cmd, &ds->ctx_proj, ds->bda_taps6, 0, ds->bda_base_ctx, 1U, 0U, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    ds2_prep(ds, cmd, 3U, ds->bda_base_ctx, ds->bda_taps6, ds->layer_fusion_probs, ds->ctx_norm,
             ds->bda_ctx5_n, 0, 0, 0, 5U, 5U, H, vp, eps, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);
    for (uint32_t li = 0; li < SC_DS2_N_LAYERS; ++li) {
        ds2_mv(ds, cmd, &ds->layers[li].ctx_inject,
               ds->bda_ctx5_n + (uint64_t)li * H * 4ULL, 0,
               ds->bda_all_ctx_d + (uint64_t)li * H * 4ULL, 1U, 0U, 1.0f);
    }
    sc_vk_cmd_barrier_compute(cmd);

    ds2_prep(ds, cmd, 2U, ds->bda_ea, ds->bda_mtp_delta, ds->bda_tail_delta, ds->si_slot_embed,
             ds->bda_mtp_cat, ds->bda_all_ctx_d, ds->layers[0].in_norm, ds->bda_h,
             B_eff, B_eff, H, vp, eps, 1.0f);
    sc_vk_cmd_barrier_compute(cmd);

    if (dbg && dbg->h_fused) {
        VkBufferCopy dc0[2] = {
            { ds->off_h_fused, 0ULL, H * 4ULL },
            { ds->off_h, H * 4ULL, (uint64_t)B * H * 4ULL }
        };
        sc_vk_cmd_barrier_compute_to_transfer(cmd);
        vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, 2U, dc0);
        DS2_SUBMIT_AND_BEGIN();
        memcpy(dbg->h_fused, ds->io_ptr, H * 4U);
        if (dbg->h_init) memcpy(dbg->h_init, ds->io_ptr + H * 4U, (size_t)B * H * 4U);
    }

    /* Pre-project GDN boundary inputs for target layers 34 & 38 */
    VkDeviceAddress bnd_q34 = ds->bda_gdn_bnd_qkv;
    VkDeviceAddress bnd_qkv34 = ds->bda_gdn_bnd_qkv;
    VkDeviceAddress bnd_qkv38 = ds->bda_gdn_bnd_qkv; /* computed on demand per layer below */
    (void)bnd_q34; (void)bnd_qkv34; (void)bnd_qkv38;

    bool has_steer = false;
    bool has_uprev = false;
    const uint32_t kv_mode = (tv->qsa_kv_mode != 0U) ? 1U : 0U;

    /* 2. Five-layer backbone */
    for (uint32_t li = 0; li < SC_DS2_N_LAYERS; ++li) {
        const sc_ds2_vk_layer_t *L = &ds->layers[li];
        VkBufferCopy r_cp = { ds->off_h, ds->bda_res - ds->scratch_slab.bda, (uint64_t)B_eff * H * 4ULL };
        sc_vk_cmd_barrier_compute_to_transfer(cmd);
        vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, 1U, &r_cp);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);

        ds2_mv(ds, cmd, &L->attn_conv_proj, ds->bda_hn, 0, ds->bda_conv_k, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_prep(ds, cmd, 4U, ds->bda_hn, ds->bda_conv_k, L->attn_conv_base, ds->bda_q_steer,
                 ds->bda_hn_conv, ds->bda_hq, ds->bda_hkv, 0,
                 B_eff, B_eff, H, has_steer ? 2U : 0U, eps, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        VkDeviceAddress xq_in  = has_steer ? ds->bda_hq  : ds->bda_hn_conv;
        VkDeviceAddress xkv_in = has_steer ? ds->bda_hkv : ds->bda_hn_conv;
        ds2_quant_q8(ds, cmd, xq_in, ds->bda_q8_a, H, B_eff);
        if (has_steer) ds2_quant_q8(ds, cmd, xkv_in, ds->bda_q8_b, H, B_eff);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_mv(ds, cmd, &L->qsa_q, xq_in, ds->bda_q8_a, ds->bda_q_raw, B_eff, 0U, 1.0f);
        ds2_mv(ds, cmd, &L->qsa_k, xkv_in, has_steer ? ds->bda_q8_b : ds->bda_q8_a, ds->bda_k_raw, B_eff, 0U, 1.0f);
        ds2_mv(ds, cmd, &L->qsa_v, xkv_in, has_steer ? ds->bda_q8_b : ds->bda_q8_a, ds->bda_v_raw, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_pc_qsa_t qpc = {
            .q_raw = ds->bda_q_raw, .k_raw = ds->bda_k_raw, .v_raw = ds->bda_v_raw,
            .q_norm = L->qsa_q_norm, .k_norm = L->qsa_k_norm, .q_scale = L->qsa_q_scale,
            .inv_freq = ds->bda_rope_inv, .q_grp = ds->bda_q_grp, .k_blk = ds->bda_k_blk, .v_blk = ds->bda_v_blk,
            .k_tbl = tv->qsa_k_tbl_bda[li], .v_tbl = tv->qsa_v_tbl_bda[li],
            .sel_cells = tv->qsa_sel_cells_bda[li], .sel_cnts = tv->qsa_sel_cnts_bda[li],
            .sink = L->qsa_sink, .ao_out = ds->bda_ao, .stats_out = ds->bda_qsa_stats,
            .mode = 0U, .anc_pos = tv->anc_pos, .n_hq = ds->hdr.n_heads_q, .n_hkv = ds->hdr.n_heads_kv, .eps = eps
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsa[kv_mode], &qpc, B_eff * (ds->hdr.n_heads_q + ds->hdr.n_heads_kv), 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        qpc.mode = 1U;
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsa[kv_mode], &qpc, ds->hdr.n_heads_q, B_eff, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_mv(ds, cmd, &L->qsa_o, ds->bda_ao, 0, ds->bda_ao_h, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        /* o_adapt residual */
        ds2_mv(ds, cmd, &L->qsa_oadapt_down, ds->bda_ao_h, 0, ds->bda_oa_lat, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_prep(ds, cmd, 6U, ds->bda_oa_lat, ds->bda_oa_lat, ds->bda_oa_lat, 0, 0, 0, 0, 0,
                 B_eff, B_eff, 256U, 1U, eps, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_mv(ds, cmd, &L->qsa_oadapt_up, ds->bda_oa_lat, 0, ds->bda_oa_up, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        /* Optional CLSM GDN reader (L2 readonly, L3/L4 inblock_wy) */
        if (L->gdn_mode != SC_DS2_GDN_NONE) {
            uint32_t s_idx = (L->gdn_target_lid == 38) ? 1U : 0U;
            VkDeviceAddress bnd_x = ds->bda_gdn_bnd + (uint64_t)s_idx * 3ULL * H * 4ULL;
            bool is_wy = (L->gdn_mode == SC_DS2_GDN_INBLOCK_WY);
            if (is_wy) {
                ds2_mv(ds, cmd, &L->gdn_q, xq_in, 0, ds->bda_gdn_q, B_eff, 0U, 1.0f);
                ds2_quant_q8(ds, cmd, ds->bda_hn_conv, ds->bda_q8_b, H, B_eff);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &L->gdn_kv, ds->bda_hn_conv, ds->bda_q8_b, ds->bda_gdn_kv, B_eff, 0U, 1.0f);
                ds2_mv(ds, cmd, &L->gdn_z,  ds->bda_hn_conv, ds->bda_q8_b, ds->bda_gdn_z,  B_eff, 0U, 1.0f);
                ds2_mv(ds, cmd, &L->gdn_a,  ds->bda_hn_conv, 0, ds->bda_gdn_ab, B_eff, 0U, 1.0f);
                ds2_mv(ds, cmd, &L->gdn_b,  ds->bda_hn_conv, 0, ds->bda_gdn_ab + 7ULL * 32ULL * 4ULL, B_eff, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_quant_q8(ds, cmd, bnd_x, ds->bda_q8_b, H, 3U);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &L->gdn_q,  bnd_x, ds->bda_q8_b, ds->bda_gdn_bnd_qkv, 3U, 0U, 1.0f);
                ds2_mv(ds, cmd, &L->gdn_kv, bnd_x, ds->bda_q8_b, ds->bda_gdn_bnd_qkv + 3ULL * 2048ULL * 4ULL, 3U, 0U, 1.0f);
            } else {
                ds2_mv(ds, cmd, &L->gdn_q, xq_in, 0, ds->bda_gdn_q, B_eff, 0U, 1.0f);
                ds2_quant_q8(ds, cmd, ds->bda_hn_conv, ds->bda_q8_b, H, B_eff);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &L->gdn_z, ds->bda_hn_conv, ds->bda_q8_b, ds->bda_gdn_z, B_eff, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_quant_q8(ds, cmd, bnd_x, ds->bda_q8_b, H, 3U);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &L->gdn_q, bnd_x, ds->bda_q8_b, ds->bda_gdn_bnd_qkv, 3U, 0U, 1.0f);
            }
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_gdn_t gpc = {
                .q_draft = ds->bda_gdn_q, .kv_draft = ds->bda_gdn_kv,
                .z_draft = ds->bda_gdn_z, .ab_draft = ds->bda_gdn_ab,
                .bnd_qkv = ds->bda_gdn_bnd_qkv, .bnd_valid = ds->bda_gdn_bnd_v,
                .conv_q = L->gdn_conv_q, .conv_kv = L->gdn_conv_kv,
                .a_log = L->gdn_a_log, .dt_bias = L->gdn_dt_bias,
                .ssm = tv->gdn_ssm_bda[s_idx], .norm_w = L->gdn_norm,
                .out = ds->bda_gdn_og, .is_wy = is_wy ? 1U : 0U,
                .valid_prev = vp, .eps = eps
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gdn, &gpc, 32U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_mv(ds, cmd, &L->gdn_out, ds->bda_gdn_og, 0, ds->bda_go, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &L->clsm_h_down, ds->bda_hn_conv, 0, ds->bda_g_lat, B_eff, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            sc_ds2_mat_t sm = { L->clsm_s_down_w, SC_TYPE_F32, 128U, 32U };
            ds2_mv(ds, cmd, &sm, ds->bda_qsa_stats, 0, ds->bda_g_lat, B_eff, 1U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            /* Add bias + SiLU -> gate_up -> clsm_gate_apply_add onto ao_h */
            ds2_prep(ds, cmd, 11U, ds->bda_g_lat, L->clsm_s_down_b, 0, 0, 0, 0, 0, 0,
                     B_eff, B_eff, 128U, 0U, eps, 1.0f); /* mode 11: add bias + SiLU */
            sc_vk_cmd_barrier_compute(cmd);
            ds2_mv(ds, cmd, &L->clsm_gate_up, ds->bda_g_lat, 0, ds->bda_g_dyn, B_eff, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            /* Note: reference computes o_adapt on ao before adding gated go */
            ds2_prep(ds, cmd, 10U, ds->bda_ao_h, ds->bda_oa_up, 0, 0, 0, 0, 0, 0,
                     B_eff, B_eff, H, 0U, eps, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_prep(ds, cmd, 8U, ds->bda_ao_h, ds->bda_go, ds->bda_g_dyn, L->clsm_base_scale,
                     0, 0, 0, 0, B_eff, B_eff, H, 0U, eps, 1.0f);
        } else {
            ds2_prep(ds, cmd, 10U, ds->bda_ao_h, ds->bda_oa_up, 0, 0, 0, 0, 0, 0,
                     B_eff, B_eff, H, 0U, eps, 1.0f);
        }
        sc_vk_cmd_barrier_compute(cmd);

        /* Attn conv finish + residual + post_norm -> h, hn */
        ds2_prep(ds, cmd, 5U, ds->bda_ao_h, ds->bda_conv_k, L->attn_conv_base, ds->bda_res,
                 0, L->post_norm, ds->bda_h, ds->bda_hn, B_eff, B_eff, H, 4U, eps, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        /* MLP conv + SwiGLU */
        VkBufferCopy r_cp2 = { ds->off_h, ds->bda_res - ds->scratch_slab.bda, (uint64_t)B_eff * H * 4ULL };
        sc_vk_cmd_barrier_compute_to_transfer(cmd);
        vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, 1U, &r_cp2);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);
        ds2_mv(ds, cmd, &L->mlp_conv_proj, ds->bda_hn, 0, ds->bda_conv_k, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_prep(ds, cmd, 4U, ds->bda_hn, ds->bda_conv_k, L->mlp_conv_base, 0,
                 ds->bda_hn_conv, 0, 0, 0, B_eff, B_eff, H, 0U, eps, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_quant_q8(ds, cmd, ds->bda_hn_conv, ds->bda_q8_a, H, B_eff);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_mv(ds, cmd, &L->mlp_gate, ds->bda_hn_conv, ds->bda_q8_a, ds->bda_mlp_g, B_eff, 0U, 1.0f);
        ds2_mv(ds, cmd, &L->mlp_up,   ds->bda_hn_conv, ds->bda_q8_a, ds->bda_mlp_u, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_prep(ds, cmd, 6U, ds->bda_mlp_g, ds->bda_mlp_u, ds->bda_mlp_act, 0, 0, 0, 0, 0,
                 B_eff, B_eff, ds->hdr.intermediate_size, 0U, eps, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_quant_q8(ds, cmd, ds->bda_mlp_act, ds->bda_q8_b, ds->hdr.intermediate_size, B_eff);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_mv(ds, cmd, &L->mlp_down, ds->bda_mlp_act, ds->bda_q8_b, ds->bda_sub_out, B_eff, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        if (li < SC_DS2_N_LAYERS - 1U) {
            ds2_prep(ds, cmd, 5U, ds->bda_sub_out, ds->bda_conv_k, L->mlp_conv_base, ds->bda_res,
                     0, 0, ds->bda_h, ds->bda_hn, B_eff, B_eff, H, 0U, eps, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);

            /* 2D. QSP-Bridge Hop */
            const sc_ds2_vk_hop_t *hv = &ds->hops[li];
            if (S_eff > 0U) {
                ds2_prep(ds, cmd, 7U, ds->bda_h, hv->read_norm, ds->bda_hq_n, 0, 0, 0, 0, 0,
                         S_eff, S_eff, H, 0U, eps, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &hv->read_gate, ds->bda_hq_n, 0, ds->bda_qsp_rg, S_eff, 0U, 1.0f);
                ds2_mv(ds, cmd, &hv->read_down, ds->bda_hq_n, 0, ds->bda_qsp_rd, S_eff, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_prep(ds, cmd, 6U, ds->bda_qsp_rg, ds->bda_qsp_rd, ds->bda_qsp_rg, 0, 0, 0, 0, 0,
                         S_eff, S_eff, 384U, 0U, eps, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &hv->read_up, ds->bda_qsp_rg, 0, ds->bda_qsp_ru, S_eff, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                VkBufferCopy hqc = { ds->bda_hq_n - ds->scratch_slab.bda, ds->bda_h_q - ds->scratch_slab.bda, (uint64_t)S_eff * H * 4ULL };
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, 1U, &hqc);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                ds2_prep(ds, cmd, 10U, ds->bda_h_q, ds->bda_qsp_ru, 0, 0, 0, 0, 0, 0, S_eff, S_eff, H, 0U, eps, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);

                ds2_pc_gd_t gd_core = {
                    .w_bda = tv->lm_w_bda, .x_bda = ds->bda_h_q, .x2_bda = 0ULL,
                    .ids_bda = ds->core_ids_bda, .mask_bda = 0ULL, .out_bda = ds->bda_logits_core,
                    .mode = 2U, .D = H, .K_cnt = K_core, .lm_vocab = tv->lm_vocab, .flags = S_eff, .neg_fill = -1.0e9f
                };
                sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_core, (K_core + 3U) / 4U, 1U, 1U);
                ds2_mv(ds, cmd, &hv->router, ds->bda_h_q, 0, ds->bda_c_logits, S_eff, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                if (native_p1 && li == 3U) {
                    VkDeviceAddress p1_cl = ds->bda_p1_vtrim_ids;
                    uint64_t off_p1cl = p1_cl - ds->scratch_slab.bda;
                    sc_vk_cmd_barrier_compute_to_transfer(cmd);
                    VkBufferCopy clc = { ds->bda_c_logits - ds->scratch_slab.bda, off_p1cl + 1024ULL * 4ULL, (uint64_t)S_eff * 1024ULL * 4ULL };
                    vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, 1U, &clc);
                    sc_vk_cmd_barrier_transfer_to_compute(cmd);
                }

                ds2_pc_qsp_t qsp_t2 = {
                    ds->bda_c_logits, ds->cluster_ids_bda, ds->cluster_novel_bda,
                    ds->bda_dyn_ids, ds->bda_dyn_nov, 0, 0, 0,
                    2U, ds->hdr.qsp_num_clusters, ds->hdr.qsp_cluster_cap, 0U, hv->beta, H
                };
                sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsp, &qsp_t2, S_eff, 1U, 1U);
                sc_vk_cmd_barrier_compute(cmd);

                ds2_pc_gd_t gd_dyn = {
                    .w_bda = tv->lm_w_bda, .x_bda = ds->bda_h_q, .x2_bda = 0ULL,
                    .ids_bda = ds->bda_dyn_ids, .mask_bda = ds->bda_dyn_nov, .out_bda = ds->bda_logits_dyn,
                    .mode = 0U, .D = H, .K_cnt = K_dyn, .lm_vocab = tv->lm_vocab, .flags = 0U, .neg_fill = -1.0e9f
                };
                sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_dyn, (K_dyn + 3U) / 4U, S_eff, 1U);
                sc_vk_cmd_barrier_compute(cmd);
            }
            if (native_p1 && li == 3U) {
                /* Safe: gd_dyn finished reading bda_h_q; compute exact trained-subspace L3 router logits for row 0 (h[0]) */
                VkDeviceAddress p1_cl = ds->bda_p1_vtrim_ids;
                ds2_prep(ds, cmd, 7U, ds->bda_h, hv->read_norm, ds->bda_hq_n, 0, 0, 0, 0, 0, 1U, 1U, H, 0U, eps, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &hv->read_gate, ds->bda_hq_n, 0, ds->bda_qsp_rg, 1U, 0U, 1.0f);
                ds2_mv(ds, cmd, &hv->read_down, ds->bda_hq_n, 0, ds->bda_qsp_rd, 1U, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_prep(ds, cmd, 6U, ds->bda_qsp_rg, ds->bda_qsp_rd, ds->bda_qsp_rg, 0, 0, 0, 0, 0, 1U, 1U, 384U, 0U, eps, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &hv->read_up, ds->bda_qsp_rg, 0, ds->bda_qsp_ru, 1U, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                VkBufferCopy hq0 = { ds->bda_hq_n - ds->scratch_slab.bda, ds->bda_h_q - ds->scratch_slab.bda, (uint64_t)H * 4ULL };
                vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, 1U, &hq0);
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                ds2_prep(ds, cmd, 10U, ds->bda_h_q, ds->bda_qsp_ru, 0, 0, 0, 0, 0, 0, 1U, 1U, H, 0U, eps, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
                ds2_mv(ds, cmd, &hv->router, ds->bda_h_q, 0, p1_cl, 1U, 0U, 1.0f);
                sc_vk_cmd_barrier_compute(cmd);
            }

            if (S_eff > 0U) {
                ds2_pc_qsp_t qsp_sm = {
                    ds->bda_logits_core, ds->bda_logits_dyn, ds->bda_p_core, ds->bda_p_dyn,
                    0, 0, 0, 0, 0U, K_core, K_dyn, 0U, hv->beta, H
                };
                sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsp, &qsp_sm, S_eff, 1U, 1U);
                sc_vk_cmd_barrier_compute(cmd);

                ds2_pc_qsp_t qsp_ec = {
                    ds->bda_p_core, ds->emb_core_slab.bda, ds->bda_e_in7, 0, 0, 0, 0, 0,
                    3U, K_core, K_dyn, S_eff, hv->beta, H
                };
                sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsp, &qsp_ec, 1U, H / 32U, 1U);
            }
            VkBufferCopy ea_cp = { ds->bda_ea - ds->scratch_slab.bda, ds->off_e_in7, H * 4ULL };
            sc_vk_cmd_barrier_compute_to_transfer(cmd);
            vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, 1U, &ea_cp);

            if (S_eff == 0U) {
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
            } else if (fast_qsp) {
                sc_vk_cmd_barrier_transfer_to_compute(cmd);
                ds2_pc_qsp_t qsp_dl = {
                    ds->bda_p_dyn, ds->bda_dyn_ids, ds->bda_emb_lru_id, ds->bda_emb_lru_q8,
                    ds->bda_e_in7, ds->bda_qsp_miss, 0, 0,
                    4U, K_core, K_dyn, 0U, hv->beta, H
                };
                sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsp, &qsp_dl, S_eff, H / 128U, 1U);
                sc_vk_cmd_barrier_compute(cmd);
            } else {
                /* Read back p_dyn + dyn_ids to accumulate rare dynamic tokens (p > 1e-3) */
                VkBufferCopy dy_rb[2] = {
                    { ds->off_p_dyn,   0ULL, (uint64_t)S_eff * K_dyn * 4ULL },
                    { ds->off_dyn_ids, (uint64_t)S_eff * K_dyn * 4ULL, (uint64_t)S_eff * K_dyn * 4ULL }
                };
                vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, 2U, dy_rb);
                double _qs0 = do_prof ? ds2_now_ms() : 0.0;
                DS2_SUBMIT_AND_BEGIN();
                if (do_prof) pt_qsp_sync += ds2_now_ms() - _qs0;

                const float *pd_h = (const float *)ds->io_ptr;
                const int32_t *id_h = (const int32_t *)(ds->io_ptr + S_eff * K_dyn * 4U);
                int32_t u_ids[256];
                uint32_t n_u = 0U;
                float *e_add = (float *)(ds->io_ptr + 65536U);
                memset(e_add, 0, (size_t)S_eff * H * sizeof(float));
                for (uint32_t r = 0; r < S_eff; ++r) {
                    for (uint32_t c = 0; c < K_dyn; ++c) {
                        if (pd_h[r * K_dyn + c] > 1.0e-3f && n_u < 256U) {
                            int32_t tid = id_h[r * K_dyn + c];
                            bool seen = false;
                            for (uint32_t q = 0; q < n_u; ++q) if (u_ids[q] == tid) { seen = true; break; }
                            if (!seen) u_ids[n_u++] = tid;
                        }
                    }
                }
                if (n_u > 0U) {
                    float *embs = (float *)(ds->io_ptr + 131072U);
                    double _teq = do_prof ? ds2_now_ms() : 0.0;
                    bool fe_ok = ds2_fetch_emb_cached(ds, tv, u_ids, n_u, embs);
                    if (do_prof) pt_emb += ds2_now_ms() - _teq;
                    if (fe_ok) {
                        for (uint32_t r = 0; r < S_eff; ++r) {
                            for (uint32_t c = 0; c < K_dyn; ++c) {
                                float p = pd_h[r * K_dyn + c];
                                if (p > 1.0e-3f) {
                                    int32_t tid = id_h[r * K_dyn + c];
                                    for (uint32_t q = 0; q < n_u; ++q) {
                                        if (u_ids[q] == tid) {
                                            float *dst = e_add + r * H;
                                            const float *src = embs + q * H;
                                            for (uint32_t d = 0; d < H; ++d) dst[d] += p * src[d];
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        VkBufferCopy ec_up = { 65536ULL, ds->bda_h_q - ds->scratch_slab.bda, (uint64_t)S_eff * H * 4ULL };
                        vkCmdCopyBuffer(cmd, ds->io_slab.buffer, ds->scratch_slab.buffer, 1U, &ec_up);
                        sc_vk_cmd_barrier_transfer_to_compute(cmd);
                        ds2_prep(ds, cmd, 10U, ds->bda_e_in7 + (uint64_t)H * 4ULL, ds->bda_h_q, 0, 0, 0, 0, 0, 0,
                                 S_eff, S_eff, H, 0U, eps, 1.0f);
                        sc_vk_cmd_barrier_compute(cmd);
                    }
                }
            }

            /* Norm en7/hn7 -> projections -> spine7_fused -> rms_writeback -> q_steer */
            ds2_prep(ds, cmd, 7U, ds->bda_e_in7, hv->emb_norm, ds->bda_en7, 0, 0, 0, 0, 0, B_eff, B_eff, H, 0U, eps, 1.0f);
            ds2_prep(ds, cmd, 7U, ds->bda_h, hv->state_norm, ds->bda_hn7, 0, 0, 0, 0, 0, B_eff, B_eff, H, 0U, eps, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            /* Pack hn_all[7, 1536] and en_all[7, 2560] via planar slices in bda_mlp_g (stride B*512) */
            VkDeviceAddress tmp5 = ds->bda_mlp_g;
            ds2_mv(ds, cmd, &ds->pfx_q,     ds->bda_hn7, 0, tmp5 + 0ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->gate_q,    ds->bda_hn7, 0, tmp5 + 1ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &hv->ctx_mod,   ds->bda_hn7, 0, tmp5 + 2ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->pfx_k,     ds->bda_en7, 0, tmp5 + 3ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->pfx_v,     ds->bda_en7, 0, tmp5 + 4ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->adj_v,     ds->bda_en7, 0, tmp5 + 5ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->gate_e,    ds->bda_en7, 0, tmp5 + 6ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            ds2_mv(ds, cmd, &hv->steer_e,   ds->bda_en7, 0, tmp5 + 7ULL * B * 512ULL * 4ULL, B_eff, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);

            VkDeviceAddress gb_i = ds->gate_biases + (uint64_t)li * 512ULL * 4ULL;
            VkDeviceAddress rb_i = ds->rec_gate_biases + (uint64_t)(li > 0U ? li - 1U : 0U) * 512ULL * 4ULL;
            ds2_pc_qsp_t qsp_sp = {
                tmp5, tmp5 + 3ULL * B * 512ULL * 4ULL, ds->bda_u_spine, ds->bda_qsp_alibi,
                gb_i, rb_i, ds->bda_u_mod, ds->bda_steer_in,
                1U, 0U, 0U, (has_uprev ? 1U : 0U) | 2U, 0.0f, H
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsp, &qsp_sp, 1U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            has_uprev = true;

            ds2_mv(ds, cmd, &hv->write_proj, ds->bda_u_mod, 0, ds->bda_wproj_out, B_eff, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_mv(ds, cmd, &hv->steer_out,  ds->bda_steer_in, 0, ds->bda_q_steer, B_eff, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            has_steer = true;

            const float w_scale = ds->write_scales_host[li];
            ds2_prep(ds, cmd, 9U, ds->bda_h, ds->bda_wproj_out,
                     ds->bda_all_ctx_d + (uint64_t)(li + 1U) * H * 4ULL,
                     ds->layers[li + 1U].in_norm, ds->bda_h, ds->bda_hn, 0, 0,
                     B_eff, B_eff, H, vp, eps, w_scale);
            sc_vk_cmd_barrier_compute(cmd);

            if (li == 0U && dbg && dbg->h_after_l0) {
                VkBufferCopy dc1 = { ds->off_h, 0ULL, (uint64_t)B * H * 4ULL };
                sc_vk_cmd_barrier_compute_to_transfer(cmd);
                vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, 1U, &dc1);
                DS2_SUBMIT_AND_BEGIN();
                memcpy(dbg->h_after_l0, ds->io_ptr, (size_t)B * H * 4U);
            }
        } else {
            ds2_prep(ds, cmd, 5U, ds->bda_sub_out, ds->bda_conv_k, L->mlp_conv_base, ds->bda_res,
                     0, ds->final_norm, ds->bda_h, ds->bda_hn, B_eff, B_eff, H, 4U, eps, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
        }
    }

    if (dbg && dbg->h_after_l4) {
        VkBufferCopy dc4 = { ds->bda_hn - ds->scratch_slab.bda, 0ULL, (uint64_t)B * H * 4ULL };
        sc_vk_cmd_barrier_compute_to_transfer(cmd);
        vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, 1U, &dc4);
        DS2_SUBMIT_AND_BEGIN();
        memcpy(dbg->h_after_l4, ds->io_ptr, (size_t)B * H * 4U);
    }

    const uint32_t eff_k_cand = (native_p1 && ds->k_cand > 512U) ? 512U : ds->k_cand;
    /* 3. Pass-1 LM-head shortlist */
    if (do_prof) pt_b = ds2_now_ms();
    if (native_p1) {
        /* Native DSpine2 Pass-1: core_ids (8192) + saved L3 h_q router top-4 clusters (1024) = 9216 rows (10.6 MiB vs 56.6 MiB vtrim) */
        if (do_prof) pt_p1 = ds2_now_ms();
        uint32_t p1_kc = eff_k_cand;
        const uint32_t K_dyn_p1 = 1024U;
        VkDeviceAddress p1_cl   = ds->bda_p1_vtrim_ids;
        VkDeviceAddress p1_dids = p1_cl   + 7ULL * 1024ULL * 4ULL;
        VkDeviceAddress p1_dnov = p1_dids + 7ULL * (uint64_t)K_dyn_p1 * 4ULL;
        VkDeviceAddress p1_dlog = p1_dnov + 7ULL * (uint64_t)K_dyn_p1 * 4ULL;
        VkDeviceAddress p1_cd   = p1_dlog + 7ULL * (uint64_t)K_dyn_p1 * 4ULL;
        ds2_pc_gd_t gd_p1c = {
            .w_bda = tv->lm_w_bda, .x_bda = ds->bda_hn, .x2_bda = 0ULL,
            .ids_bda = ds->core_ids_bda, .mask_bda = 0ULL, .out_bda = ds->bda_p1_logits,
            .mode = 2U, .D = H, .K_cnt = K_core, .lm_vocab = tv->lm_vocab, .flags = max_k, .neg_fill = -1.0e9f
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_p1c, (K_core + 3U) / 4U, 1U, 1U);
        ds2_pc_qsp_t p1_t2 = {
            p1_cl, ds->cluster_ids_bda, ds->cluster_novel_bda,
            p1_dids, p1_dnov, 0, 0, 0,
            2U, ds->hdr.qsp_num_clusters, ds->hdr.qsp_cluster_cap, 4U, 1.0f, H
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_qsp, &p1_t2, max_k, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_pc_gd_t gd_p1d = {
            .w_bda = tv->lm_w_bda, .x_bda = ds->bda_hn, .x2_bda = 0ULL,
            .ids_bda = p1_dids, .mask_bda = p1_dnov, .out_bda = p1_dlog,
            .mode = 0U, .D = H, .K_cnt = K_dyn_p1, .lm_vocab = tv->lm_vocab, .flags = 0U, .neg_fill = -1.0e9f
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_p1d, (K_dyn_p1 + 3U) / 4U, max_k, 1U);
        sc_vk_cmd_barrier_compute_to_transfer(cmd);

        VkBufferCopy pck_cd[14];
        uint32_t npc = 0U;
        uint64_t off_p1l = ds->bda_p1_logits - ds->scratch_slab.bda;
        uint64_t off_dlo = p1_dlog - ds->scratch_slab.bda;
        uint64_t off_cd  = p1_cd   - ds->scratch_slab.bda;
        uint64_t stride_b = (uint64_t)(K_core + K_dyn_p1) * 4ULL;
        for (uint32_t r = 0; r < max_k; ++r) {
            pck_cd[npc++] = (VkBufferCopy){ off_p1l + (uint64_t)r * K_core * 4ULL, off_cd + (uint64_t)r * stride_b, (uint64_t)K_core * 4ULL };
            pck_cd[npc++] = (VkBufferCopy){ off_dlo + (uint64_t)r * K_dyn_p1 * 4ULL, off_cd + (uint64_t)r * stride_b + (uint64_t)K_core * 4ULL, (uint64_t)K_dyn_p1 * 4ULL };
        }
        vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->scratch_slab.buffer, npc, pck_cd);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);

        ds2_pc_topk_t tk2 = {
            p1_cd, ds->bda_s1_vals, ds->bda_s1_ids,
            ds->core_ids_bda, p1_dids,
            2U, K_core, 64U, 8U, p1_kc
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_topk, &tk2, 72U, max_k, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        tk2.mode = 1U;
        tk2.n_tiles = 72U;
        tk2.vtrim_ids = 0ULL;
        tk2.out_ids = ds->bda_cand_ids;
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_topk, &tk2, max_k, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
    } else {
        const bool use_vt = (tv->vtrim_w_bda != 0ULL && tv->vtrim_n >= 256U && tv->vtrim_ids != NULL);
        const uint32_t V_p1 = use_vt ? tv->vtrim_n : tv->lm_vocab;
        sc_ds2_mat_t lm_mat = {
            use_vt ? tv->vtrim_w_bda : tv->lm_w_bda,
            use_vt ? tv->vtrim_w_type : tv->lm_w_type,
            V_p1, H
        };
        ds2_quant_q8(ds, cmd, ds->bda_hn, ds->bda_q8_a, H, max_k);
        sc_vk_cmd_barrier_compute(cmd);
        {
            uint32_t flags = use_vt ? tv->vtrim_w_flags : tv->lm_w_flags;
            if (lm_mat.ggml_type == (uint32_t)SC_TYPE_Q5_K) {
                uint64_t xq_step = (uint64_t)(H >> 5U) * 36ULL;
                for (uint32_t m0 = 0U; m0 < max_k; m0 += 4U) {
                    uint32_t sm = max_k - m0;
                    if (sm > 4U) sm = 4U;
                    ds2_pc_mv_t pc = {
                        lm_mat.bda,
                        ds->bda_q8_a + (uint64_t)m0 * xq_step,
                        ds->bda_p1_logits + (uint64_t)m0 * V_p1 * 4ULL,
                        V_p1, H, sm, 0U, 1.0f, 0U
                    };
                    sc_vk_cmd_dispatch(cmd, &ds->p_mv_q5_k, &pc, (V_p1 + 3U) / 4U, 1U, 1U);
                }
            } else {
                bool is_q4_soa = (lm_mat.ggml_type == (uint32_t)SC_TYPE_Q4_K && (flags & 1U));
                bool is_q8_soa = (lm_mat.ggml_type == (uint32_t)SC_TYPE_Q8_0 && (flags & 2U));
                uint32_t pad = is_q4_soa ? (V_p1 * 8U) : (is_q8_soa ? (V_p1 * 16U) : 0U);
                ds2_pc_mv_t pc = { lm_mat.bda, ds->bda_q8_a, ds->bda_p1_logits, V_p1, H, max_k, 0U, 1.0f, pad };
                const sc_vk_pipeline_t *pipe = (lm_mat.ggml_type == (uint32_t)SC_TYPE_Q4_K)
                    ? (is_q4_soa ? &ds->p_gemm_q4_k_soa : &ds->p_gemm_q4_k)
                    : &ds->p_gemm_q8_0;
                sc_vk_cmd_dispatch(cmd, pipe, &pc, (V_p1 + 3U) / 4U, 1U, 1U);
            }
        }
        sc_vk_cmd_barrier_compute(cmd);
        if (use_vt && (ds->vtrim_ids_uploaded != tv->vtrim_ids || ds->vtrim_n_uploaded != V_p1)) {
            if (do_prof) pt_p1 = ds2_now_ms();
            memcpy(ds->io_ptr, tv->vtrim_ids, (size_t)V_p1 * sizeof(uint32_t));
            VkBufferCopy vcp = { 0ULL, ds->bda_p1_vtrim_ids - ds->scratch_slab.bda, (uint64_t)V_p1 * 4ULL };
            vkCmdCopyBuffer(cmd, ds->io_slab.buffer, ds->scratch_slab.buffer, 1U, &vcp);
            DS2_SUBMIT_AND_BEGIN();
            ds->vtrim_ids_uploaded = tv->vtrim_ids;
            ds->vtrim_n_uploaded   = V_p1;
        } else if (do_prof) {
            pt_p1 = ds2_now_ms();
        }
        uint32_t n_tiles = 256U;
        uint32_t T_tile = (ds->k_cand <= 512U) ? 4U : 8U;
        ds2_pc_topk_t tk0 = {
            ds->bda_p1_logits, ds->bda_s1_vals, ds->bda_s1_ids,
            use_vt ? ds->bda_p1_vtrim_ids : 0ULL, ds->bda_cand_ids,
            0U, V_p1, n_tiles, T_tile, ds->k_cand
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_topk, &tk0, n_tiles, max_k, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        tk0.mode = 1U;
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_topk, &tk0, max_k, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
    }

    /* 4. CausalTailCorrector walk */
    if (do_prof) pt_tk = ds2_now_ms();
    uint32_t s_start = 0U;
    int32_t cur_tok = anc_tok;
    float cum_p = 1.0f;
    uint32_t produced = 0U;

    if (fast_tail) {
        for (uint32_t s = 0; s < max_k; ++s) {
            ds2_pc_tail_t tp5 = {
                ds->bda_cur_tok, ds->bda_emb_core_ht_id, ds->bda_emb_core_ht_row,
                ds->emb_core_slab.bda, ds->bda_emb_lru_id, ds->bda_emb_lru_q8,
                ds->bda_cur_emb, ds->bda_out_toks, 5U, s, H, 0U, eps, 0U
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp5, 1U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_gd_t gd_row = {
                tv->lm_w_bda, 0, 0, ds->bda_cur_tok, 0, ds->bda_tail_lm_row,
                1U, H, 1U, tv->lm_vocab, 0U, 0.0f
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_row, 1U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_tail_t tp0 = {
                ds->bda_cur_emb, ds->bda_tail_lm_row,
                ds->bda_e_in7 + (uint64_t)s * H * 4ULL,
                ds->bda_u_spine + (uint64_t)s * 512ULL * 4ULL,
                ds->bda_tail_norm_pk, ds->bda_tail_cat, ds->bda_tail_innov, 0,
                0U, s, H, 512U, eps, 0U
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp0, 1U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_mv(ds, cmd, &ds->innov_down, ds->bda_tail_innov, 0, ds->bda_tail_in_lat, 1U, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_prep(ds, cmd, 6U, ds->bda_tail_in_lat, ds->bda_tail_in_lat, ds->bda_tail_in_lat, 0, 0, 0, 0, 0,
                     1U, 1U, 384U, 1U, eps, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_mv(ds, cmd, &ds->innov_up, ds->bda_tail_in_lat, 0, ds->bda_tail_in_d, 1U, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_tail_t tp1 = {
                ds->bda_hn + (uint64_t)s * H * 4ULL, ds->bda_tail_in_d, ds->tail_hn,
                ds->bda_tail_m, ds->bda_tail_cat, 0, 0, 0, 1U, s, H, 0U, eps, 0U
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp1, 1U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_quant_q8(ds, cmd, ds->bda_tail_cat, ds->bda_q8_a, 6144U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_mv(ds, cmd, &ds->tail_gate, ds->bda_tail_cat, ds->bda_q8_a, ds->bda_tail_g, 1U, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->tail_up,   ds->bda_tail_cat, ds->bda_q8_a, ds->bda_tail_u, 1U, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_prep(ds, cmd, 6U, ds->bda_tail_g, ds->bda_tail_u, ds->bda_tail_sw, 0, 0, 0, 0, 0,
                     1U, 1U, ds->hdr.tail_inter_size, 0U, eps, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_mv(ds, cmd, &ds->tail_down, ds->bda_tail_sw, 0, ds->bda_tail_swd, 1U, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_tail_t tp2 = {
                ds->bda_tail_m, ds->bda_tail_swd, ds->tail_pfx_norm, ds->bda_tail_m, ds->bda_tail_mn,
                0, 0, 0, 2U, s, H, 0U, eps, 0U
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp2, 1U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_quant_q8(ds, cmd, ds->bda_tail_mn, ds->bda_q8_a, H, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            ds2_mv(ds, cmd, &ds->tail_q, ds->bda_tail_mn, ds->bda_q8_a, ds->bda_tail_qkv, 1U, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->tail_k, ds->bda_tail_mn, ds->bda_q8_a, ds->bda_tail_qkv + H * 4ULL, 1U, 0U, 1.0f);
            ds2_mv(ds, cmd, &ds->tail_v, ds->bda_tail_mn, ds->bda_q8_a, ds->bda_tail_qkv + 2ULL * H * 4ULL, 1U, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_tail_t tp3 = {
                ds->bda_tail_qkv, ds->bda_tail_qkv + H * 4ULL, ds->bda_tail_qkv + 2ULL * H * 4ULL,
                ds->bda_tail_k, ds->bda_tail_v, ds->bda_tail_alibi, ds->bda_tail_ao, 0,
                3U, s, H, 0U, eps, 0U
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp3, ds->hdr.tail_num_heads, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_mv(ds, cmd, &ds->tail_o, ds->bda_tail_ao, 0, ds->bda_tail_pfxd, 1U, 0U, 1.0f);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_gd_t gd_res = {
                tv->lm_w_bda, ds->bda_tail_m, ds->bda_tail_pfxd,
                ds->bda_cand_ids + (uint64_t)s * eff_k_cand * 4ULL, 0ULL, ds->bda_cand_sc,
                0U, H, eff_k_cand, tv->lm_vocab, 0U, -1.0e30f
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_res, (eff_k_cand + 3U) / 4U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);

            ds2_pc_tail_t tp4 = {
                ds->bda_cand_sc, ds->bda_cand_ids + (uint64_t)s * eff_k_cand * 4ULL,
                ds->bda_out_toks, ds->bda_cur_tok, 0, 0, 0, 0,
                4U, s, H, eff_k_cand, conf_thresh, 1U
            };
            sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp4, 1U, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
        }
        sc_vk_cmd_barrier_compute_to_transfer(cmd);
        VkBufferCopy fin_rb[2] = {
            { ds->off_out_toks, 0ULL, 72ULL },
            { ds->off_qsp_miss, 128ULL, 128ULL }
        };
        vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, 2U, fin_rb);
        DS2_SUBMIT_AND_BEGIN();

        int32_t ot_h[18];
        memcpy(ot_h, ds->io_ptr, sizeof(ot_h));
        produced = (uint32_t)((ot_h[17] >= 0 && ot_h[17] <= (int32_t)max_k) ? ot_h[17] : 0);
        for (uint32_t j = 0; j < produced; ++j) {
            out_toks[j] = ot_h[j];
            if (out_confs) {
                float pj = 0.0f;
                memcpy(&pj, &ot_h[7U + j], 4U);
                out_confs[j] = pj;
            }
        }
        memcpy(&cum_p, &ot_h[14], 4U);
        if (fast_qsp) {
            uint32_t ms_h[32];
            memcpy(ms_h, ds->io_ptr + 128U, sizeof(ms_h));
            uint32_t nm = ms_h[0] < 31U ? ms_h[0] : 31U;
            if (nm > 0U) {
                int32_t u_ids[32]; uint32_t nu = 0U;
                for (uint32_t i = 0; i < nm; ++i) {
                    int32_t tk = (int32_t)ms_h[1U + i];
                    bool seen = false;
                    for (uint32_t q = 0; q < nu; ++q) if (u_ids[q] == tk) { seen = true; break; }
                    if (!seen) u_ids[nu++] = tk;
                }
                float *tmp_e = (float *)(ds->io_ptr + 65536U);
                (void)ds2_fetch_emb_cached(ds, tv, u_ids, nu, tmp_e);
            }
        }
        if (ot_h[15] == 2 && produced < max_k) {
            s_start = produced;
            cur_tok = ot_h[16];
        } else {
            s_start = max_k;
        }
    }

    for (uint32_t s = s_start; s < max_k; ++s) {
        double _tet = do_prof ? ds2_now_ms() : 0.0;
        if (!ds2_fetch_emb_cached(ds, tv, &cur_tok, 1U, (float *)ds->io_ptr)) {
            sc_vk_cmd_free_one(ds->vk, false, cmd);
            ds2_vk_err(err_buf, err_cap, "tail fetch_emb failed step %u tok=%d", s, cur_tok);
            return -6;
        }
        if (do_prof) pt_emb += ds2_now_ms() - _tet;
        memcpy(ds->io_ptr + H * 4U, &cur_tok, 4U);
        VkBufferCopy t_in[2] = {
            { 0ULL, ds->bda_cur_emb - ds->scratch_slab.bda, H * 4ULL },
            { H * 4ULL, ds->bda_cur_tok - ds->scratch_slab.bda, 4ULL }
        };
        sc_vk_cmd_barrier_compute_to_transfer(cmd);
        vkCmdCopyBuffer(cmd, ds->io_slab.buffer, ds->scratch_slab.buffer, 2U, t_in);
        sc_vk_cmd_barrier_transfer_to_compute(cmd);

        ds2_pc_gd_t gd_row = {
            tv->lm_w_bda, 0, 0, ds->bda_cur_tok, 0, ds->bda_tail_lm_row,
            1U, H, 1U, tv->lm_vocab, 0U, 0.0f
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_row, 1U, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_pc_tail_t tp0 = {
            ds->bda_cur_emb, ds->bda_tail_lm_row,
            ds->bda_e_in7 + (uint64_t)s * H * 4ULL,
            ds->bda_u_spine + (uint64_t)s * 512ULL * 4ULL,
            ds->bda_tail_norm_pk, ds->bda_tail_cat, ds->bda_tail_innov, 0,
            0U, s, H, 512U, eps, 0U
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp0, 1U, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_mv(ds, cmd, &ds->innov_down, ds->bda_tail_innov, 0, ds->bda_tail_in_lat, 1U, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_prep(ds, cmd, 6U, ds->bda_tail_in_lat, ds->bda_tail_in_lat, ds->bda_tail_in_lat, 0, 0, 0, 0, 0,
                 1U, 1U, 384U, 1U, eps, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_mv(ds, cmd, &ds->innov_up, ds->bda_tail_in_lat, 0, ds->bda_tail_in_d, 1U, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_pc_tail_t tp1 = {
            ds->bda_hn + (uint64_t)s * H * 4ULL, ds->bda_tail_in_d, ds->tail_hn,
            ds->bda_tail_m, ds->bda_tail_cat, 0, 0, 0, 1U, s, H, 0U, eps, 0U
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp1, 1U, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_quant_q8(ds, cmd, ds->bda_tail_cat, ds->bda_q8_a, 6144U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_mv(ds, cmd, &ds->tail_gate, ds->bda_tail_cat, ds->bda_q8_a, ds->bda_tail_g, 1U, 0U, 1.0f);
        ds2_mv(ds, cmd, &ds->tail_up,   ds->bda_tail_cat, ds->bda_q8_a, ds->bda_tail_u, 1U, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_prep(ds, cmd, 6U, ds->bda_tail_g, ds->bda_tail_u, ds->bda_tail_sw, 0, 0, 0, 0, 0,
                 1U, 1U, ds->hdr.tail_inter_size, 0U, eps, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_mv(ds, cmd, &ds->tail_down, ds->bda_tail_sw, 0, ds->bda_tail_swd, 1U, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_pc_tail_t tp2 = {
            ds->bda_tail_m, ds->bda_tail_swd, ds->tail_pfx_norm, ds->bda_tail_m, ds->bda_tail_mn,
            0, 0, 0, 2U, s, H, 0U, eps, 0U
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp2, 1U, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_quant_q8(ds, cmd, ds->bda_tail_mn, ds->bda_q8_a, H, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        ds2_mv(ds, cmd, &ds->tail_q, ds->bda_tail_mn, ds->bda_q8_a, ds->bda_tail_qkv, 1U, 0U, 1.0f);
        ds2_mv(ds, cmd, &ds->tail_k, ds->bda_tail_mn, ds->bda_q8_a, ds->bda_tail_qkv + H * 4ULL, 1U, 0U, 1.0f);
        ds2_mv(ds, cmd, &ds->tail_v, ds->bda_tail_mn, ds->bda_q8_a, ds->bda_tail_qkv + 2ULL * H * 4ULL, 1U, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_pc_tail_t tp3 = {
            ds->bda_tail_qkv, ds->bda_tail_qkv + H * 4ULL, ds->bda_tail_qkv + 2ULL * H * 4ULL,
            ds->bda_tail_k, ds->bda_tail_v, ds->bda_tail_alibi, ds->bda_tail_ao, 0,
            3U, s, H, 0U, eps, 0U
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp3, ds->hdr.tail_num_heads, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_mv(ds, cmd, &ds->tail_o, ds->bda_tail_ao, 0, ds->bda_tail_pfxd, 1U, 0U, 1.0f);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_pc_gd_t gd_res = {
            tv->lm_w_bda, ds->bda_tail_m, ds->bda_tail_pfxd,
            ds->bda_cand_ids + (uint64_t)s * eff_k_cand * 4ULL, 0ULL, ds->bda_cand_sc,
            0U, H, eff_k_cand, tv->lm_vocab, 0U, -1.0e30f
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_gather_dot[lm_idx], &gd_res, (eff_k_cand + 3U) / 4U, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);

        ds2_pc_tail_t tp4 = {
            ds->bda_cand_sc, ds->bda_cand_ids + (uint64_t)s * eff_k_cand * 4ULL,
            ds->bda_out_toks, ds->bda_cur_tok, stoch ? ds->bda_tail_top32 : 0ULL, 0, 0, 0,
            4U, s, H, eff_k_cand, eps, stoch ? 2U : 0U
        };
        sc_vk_cmd_dispatch(cmd, &ds->p_ds2_tail, &tp4, 1U, 1U, 1U);
        sc_vk_cmd_barrier_compute_to_transfer(cmd);

        VkBufferCopy ot_rb[4] = {
            { ds->off_out_toks + (uint64_t)s * 4ULL, 0ULL, 4ULL },
            { ds->off_out_toks + (uint64_t)(7U + s) * 4ULL, 4ULL, 4ULL },
            { ds->off_tail_top32, 256ULL, 256ULL },
            { ds->off_qsp_miss, 512ULL, 128ULL }
        };
        vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, stoch ? 3U : 2U, ot_rb);
        if (s == s_start && fast_qsp && !fast_tail) {
            VkBufferCopy mrb = { ds->off_qsp_miss, 512ULL, 128ULL };
            vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, 1U, &mrb);
        }
        if (s == 0U && dbg && dbg->cand_sc_s0) {
            VkBufferCopy cs_rb = { ds->off_cand_sc, 64ULL, (uint64_t)eff_k_cand * 4ULL };
            vkCmdCopyBuffer(cmd, ds->scratch_slab.buffer, ds->io_slab.buffer, 1U, &cs_rb);
        }
        DS2_SUBMIT_AND_BEGIN();
        if (s == s_start && fast_qsp && !fast_tail) {
            uint32_t ms_h[32];
            memcpy(ms_h, ds->io_ptr + 512U, sizeof(ms_h));
            uint32_t nm = ms_h[0] < 31U ? ms_h[0] : 31U;
            if (nm > 0U) {
                int32_t u_ids[32]; uint32_t nu = 0U;
                for (uint32_t i = 0; i < nm; ++i) {
                    int32_t tk = (int32_t)ms_h[1U + i];
                    bool seen = false;
                    for (uint32_t q = 0; q < nu; ++q) if (u_ids[q] == tk) { seen = true; break; }
                    if (!seen) u_ids[nu++] = tk;
                }
                float *tmp_e = (float *)(ds->io_ptr + 65536U);
                (void)ds2_fetch_emb_cached(ds, tv, u_ids, nu, tmp_e);
            }
        }
        float p1 = 0.0f;
        if (stoch) {
            int32_t t32_ids[32]; float t32_sc[32];
            memcpy(t32_ids, ds->io_ptr + 256U, 128U);
            memcpy(t32_sc, ds->io_ptr + 384U, 128U);
            uint32_t qn_s = 0U;
            ds2_sample_top32(t32_ids, t32_sc, 32U, s, out_toks, sample_opts,
                             &cur_tok, &p1,
                             out_q_ids ? (out_q_ids + (size_t)s * 32U) : NULL,
                             out_q_probs ? (out_q_probs + (size_t)s * 32U) : NULL,
                             out_q_n ? &qn_s : NULL);
            if (out_q_n) out_q_n[s] = qn_s;
        } else {
            memcpy(&cur_tok, ds->io_ptr, 4U);
            memcpy(&p1, ds->io_ptr + 4U, 4U);
            if (out_q_n) out_q_n[s] = 0U;
        }
        out_toks[s] = cur_tok;
        if (out_confs) out_confs[s] = p1;
        produced = s + 1U;
        if (s == 0U && dbg && dbg->cand_sc_s0) {
            memcpy(dbg->cand_sc_s0, ds->io_ptr + 64U, (size_t)eff_k_cand * sizeof(float));
        }
        cum_p *= (p1 > 0.0f) ? p1 : 0.05f;
        if (conf_thresh > 0.0f && produced >= 1U && cum_p < conf_thresh) break;
    }
    if (out_k) *out_k = produced;

    sc_vk_cmd_free_one(ds->vk, false, cmd);
    if (do_prof) {
        pt_tl = ds2_now_ms();
        fprintf(stderr, "[ds2_prof] total=%.2fms | 5L=%.2f | p1=%.2f | tail=%.2f | emb_io=%.2f\n",
                pt_tl - pt0, pt_b - pt0, pt_tk - pt_b, pt_tl - pt_tk, pt_emb);
        (void)pt_qsp_sync; (void)pt_p1; (void)pt_a;
    }
    return 0;
#undef DS2_SUBMIT_AND_BEGIN
}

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
) {
    return sc_ds2_vk_draft_block_ex(ds, tv, anc_tok, max_k, conf_thresh, NULL,
                                    out_toks, out_confs, NULL, NULL, NULL, out_k,
                                    dbg, err_buf, err_cap);
}
