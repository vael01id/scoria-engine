#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "scoria_types.h"
#include "scoria_vk.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Exact C11 Reference Helpers ---------------- */

static const int8_t REF_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static uint32_t g_rng = 0x2468ACE1u;
static float rand_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    float u = (float)(x & 0x00FFFFFFu) / (float)0x01000000u;
    return lo + u * (hi - lo);
}

static uint32_t rand_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        return (uint16_t)(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rounded = ((uint32_t)exp << 10) + ((mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13);
    if (rounded >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | rounded);
}

static float ref_sigmoid(float x)  { return 1.0f / (1.0f + expf(-x)); }
static float ref_silu(float x)     { return x / (1.0f + expf(-x)); }
static float ref_softplus(float x) { return (x > 20.0f) ? x : logf(1.0f + expf(x)); }

static void ref_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static void ref_dequant_q4_1(const sc_block_q4_1_t *x, float *y, uint32_t k) {
    uint32_t nb = k / 32u;
    for (uint32_t i = 0; i < nb; ++i) {
        float d = fp16_to_f32(x[i].d);
        float m = fp16_to_f32(x[i].m);
        for (uint32_t j = 0; j < 16u; ++j) {
            y[i * 32u + j]       = (float)(x[i].qs[j] & 0xFu) * d + m;
            y[i * 32u + j + 16u] = (float)(x[i].qs[j] >> 4)   * d + m;
        }
    }
}

static void ref_dequant_q8_0(const sc_block_q8_0_t *x, float *y, uint32_t k) {
    uint32_t nb = k / 32u;
    for (uint32_t i = 0; i < nb; ++i) {
        float d = fp16_to_f32(x[i].d);
        for (uint32_t j = 0; j < 32u; ++j) y[i * 32u + j] = (float)x[i].qs[j] * d;
    }
}

static void ref_dequant_q4_k(const sc_block_q4_k_t *x, float *y, uint32_t k) {
    uint32_t nb = k / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        float d = fp16_to_f32(x[i].d);
        float min = fp16_to_f32(x[i].dmin);
        const uint8_t *q = x[i].qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            ref_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            ref_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xFu) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)   - m2;
            q += 32; is += 2;
        }
    }
}

static void ref_dequant_q5_k(const sc_block_q5_k_t *x, float *y, uint32_t k) {
    uint32_t nb = k / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        float d = fp16_to_f32(x[i].d);
        float min = fp16_to_f32(x[i].dmin);
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            ref_get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            ref_get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((ql[l] & 0xFu) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

static void ref_dequant_iq4_xs(const sc_block_iq4_xs_t *x, float *y, uint32_t k) {
    uint32_t nb = k / 256u;
    for (uint32_t i = 0; i < nb; ++i) {
        float d = fp16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF)
                   | (((x[i].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j +  0] = dl * (float)REF_IQ4NL[qs[j] & 0xFu];
                y[j + 16] = dl * (float)REF_IQ4NL[qs[j] >> 4];
            }
            y += 32; qs += 16;
        }
    }
}

#pragma pack(push, 1)
typedef struct {
    uint16_t d;
    uint16_t s;
    int8_t   qs[32];
} sc_block_q8_1_t;
#pragma pack(pop)
_Static_assert(sizeof(sc_block_q8_1_t) == 36, "Q8_1 block size");

static void ref_quant_q8_0(const float *x, sc_block_q8_0_t *y, uint32_t k) {
    uint32_t nb = k / 32u;
    for (uint32_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            float a = fabsf(x[i * 32u + j]);
            if (a > amax) amax = a;
        }
        float d  = amax / 127.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        y[i].d = f32_to_fp16(d);
        for (uint32_t j = 0; j < 32u; ++j) {
            int q = (int)lrintf(x[i * 32u + j] * id);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            y[i].qs[j] = (int8_t)q;
        }
    }
}

static void ref_quant_q8_1(const float *x, sc_block_q8_1_t *y, uint32_t k) {
    uint32_t nb = k / 32u;
    for (uint32_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            float a = fabsf(x[i * 32u + j]);
            if (a > amax) amax = a;
        }
        float d  = amax / 127.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        y[i].d = f32_to_fp16(d);
        int sum = 0;
        for (uint32_t j = 0; j < 32u; ++j) {
            int q = (int)lrintf(x[i * 32u + j] * id);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            y[i].qs[j] = (int8_t)q;
            sum += q;
        }
        y[i].s = f32_to_fp16((float)sum * d);
    }
}

/* Deterministic realistic quantized block generators (std ~ 1/sqrt(2048) ~ 0.022) */
static void gen_q8_0(sc_block_q8_0_t *dst, uint32_t n_blocks, float d_max) {
    for (uint32_t i = 0; i < n_blocks; ++i) {
        dst[i].d = f32_to_fp16(rand_f32(d_max * 0.25f, d_max));
        for (int j = 0; j < 32; ++j) dst[i].qs[j] = (int8_t)((int)(rand_u32() % 255u) - 127);
    }
}

static void gen_q4_1(sc_block_q4_1_t *dst, uint32_t n_blocks, float d_max) {
    for (uint32_t i = 0; i < n_blocks; ++i) {
        dst[i].d = f32_to_fp16(rand_f32(d_max * 0.2f, d_max));
        dst[i].m = f32_to_fp16(rand_f32(-d_max * 8.0f, d_max * 2.0f));
        for (int j = 0; j < 16; ++j) dst[i].qs[j] = (uint8_t)(rand_u32() & 0xFFu);
    }
}

static void gen_q4_k(sc_block_q4_k_t *dst, uint32_t n_blocks, float d_max) {
    for (uint32_t i = 0; i < n_blocks; ++i) {
        dst[i].d    = f32_to_fp16(rand_f32(d_max * 0.2f, d_max));
        dst[i].dmin = f32_to_fp16(rand_f32(d_max * 0.1f, d_max * 0.8f));
        for (int j = 0; j < 12; ++j)  dst[i].scales[j] = (uint8_t)(rand_u32() & 0xFFu);
        for (int j = 0; j < 128; ++j) dst[i].qs[j]     = (uint8_t)(rand_u32() & 0xFFu);
    }
}

static void gen_q5_k(sc_block_q5_k_t *dst, uint32_t n_blocks, float d_max) {
    for (uint32_t i = 0; i < n_blocks; ++i) {
        dst[i].d    = f32_to_fp16(rand_f32(d_max * 0.2f, d_max));
        dst[i].dmin = f32_to_fp16(rand_f32(d_max * 0.1f, d_max * 0.8f));
        for (int j = 0; j < 12; ++j)  dst[i].scales[j] = (uint8_t)(rand_u32() & 0xFFu);
        for (int j = 0; j < 32; ++j)  dst[i].qh[j]     = (uint8_t)(rand_u32() & 0xFFu);
        for (int j = 0; j < 128; ++j) dst[i].qs[j]     = (uint8_t)(rand_u32() & 0xFFu);
    }
}

static void gen_iq4_xs(sc_block_iq4_xs_t *dst, uint32_t n_blocks, float d_max) {
    for (uint32_t i = 0; i < n_blocks; ++i) {
        dst[i].d        = f32_to_fp16(rand_f32(d_max * 0.2f, d_max));
        dst[i].scales_h = (uint16_t)(rand_u32() & 0xFFFFu);
        for (int j = 0; j < 4; ++j)   dst[i].scales_l[j] = (uint8_t)(rand_u32() & 0xFFu);
        for (int j = 0; j < 128; ++j) dst[i].qs[j]       = (uint8_t)(rand_u32() & 0xFFu);
    }
}

static float ref_imrope_angle(uint32_t ic, uint32_t rope_dim, float theta_base, int pos, uint32_t s0, uint32_t s1, uint32_t s2) {
    (void)s0; (void)s1; (void)s2; /* for 1D text pos_t == pos_h == pos_w == pos */
    float freq = powf(theta_base, -2.0f * (float)ic / (float)rope_dim);
    return (float)pos * freq;
}

static void ref_apply_imrope(float *v, uint32_t rope_dim, float theta_base, int pos) {
    uint32_t half_r = rope_dim / 2u;
    for (uint32_t ic = 0; ic < half_r; ++ic) {
        float ang = ref_imrope_angle(ic, rope_dim, theta_base, pos, 11, 11, 10);
        float c = cosf(ang), s = sinf(ang);
        float x0 = v[ic], x1 = v[ic + half_r];
        v[ic]          = x0 * c - x1 * s;
        v[ic + half_r] = x0 * s + x1 * c;
    }
}

static void ref_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static float max_abs_diff(const float *a, const float *b, uint32_t n) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || isinf(d)) return 9999.0f;
        if (d > mx) mx = d;
    }
    return mx;
}

/* ---------------- Push Constant Structs (matching shaders/*.glsl 1:1) ---------------- */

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
    float    rweight[4];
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
} pc_deltanet_ckpt_t;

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

/* ---------------- Harness State & Utilities ---------------- */

typedef struct {
    sc_vk_ctx_t   ctx;
    sc_vk_slab_t  arena; /* 128 MiB HOST_CACHED arena for zero-copy test I/O */
    VkCommandBuffer cmd;
    const char   *spv_dir;
    int           n_pass;
    int           n_fail;
} harness_t;

static bool file_exists_a(const char *path) {
    DWORD a = GetFileAttributesA(path);
    return (a != INVALID_FILE_ATTRIBUTES) && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

static bool resolve_spv(const char *override_dir, const char *name, char *out, size_t out_sz) {
    const char *dirs[5] = { override_dir, "build\\spv", "spv", "build\\vk_dev", "." };
    for (int i = 0; i < 5; ++i) {
        if (!dirs[i] || !dirs[i][0]) continue;
        snprintf(out, out_sz, "%s\\%s", dirs[i], name);
        if (file_exists_a(out)) return true;
    }
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        char *slash = strrchr(exe, '\\');
        if (slash) {
            *slash = '\0';
            snprintf(out, out_sz, "%s\\spv\\%s", exe, name);
            if (file_exists_a(out)) return true;
            snprintf(out, out_sz, "%s\\%s", exe, name);
            if (file_exists_a(out)) return true;
        }
    }
    return false;
}

static bool load_pipe(
    harness_t                  *h,
    const char                 *spv_name,
    uint32_t                    push_sz,
    uint32_t                    sg_sz,
    const VkSpecializationInfo *spec,
    sc_vk_pipeline_t           *out
) {
    char path[512];
    if (!resolve_spv(h->spv_dir, spv_name, path, sizeof(path))) {
        fprintf(stderr, "FAIL: cannot locate %s\n", spv_name);
        return false;
    }
    return sc_vk_pipeline_create_file(&h->ctx, path, push_sz, sg_sz, spec, out);
}

static bool dispatch_one(harness_t *h, const sc_vk_pipeline_t *p, const void *pc, uint32_t gx, uint32_t gy, uint32_t gz) {
    vkResetCommandBuffer(h->cmd, 0);
    if (!sc_vk_cmd_begin_one_time(h->cmd)) return false;
    sc_vk_cmd_dispatch(h->cmd, p, pc, gx, gy, gz);
    vkEndCommandBuffer(h->cmd);
    return sc_vk_submit_sync(&h->ctx, false, h->cmd);
}

static void record_case(harness_t *h, const char *name, bool ok, float err, float tol) {
    if (ok) {
        h->n_pass++;
        printf("  [PASS] %-44s max_err=%.3e (tol %.1e)\n", name, err, tol);
    } else {
        h->n_fail++;
        printf("  [FAIL] %-44s max_err=%.3e (tol %.1e)\n", name, err, tol);
    }
}

/* ---------------- Individual Kernel Tests ---------------- */

static void test_quantize_and_matvecs(harness_t *h) {
    printf("\n[1] quantize_q8_1 + matvec_{f32,f16,q8_0,q4_k,q5_k,iq4_xs} (M=1 & M=4)\n");
    sc_vk_pipeline_t p_q81, p_f32, p_f16, p_q80_32, p_q80_64, p_q4k, p_q5k, p_iq4;
    if (!load_pipe(h, "quantize_q8_1.spv", sizeof(pc_quant_q8_1_t), 32, NULL, &p_q81) ||
        !load_pipe(h, "matvec_f32.spv",    sizeof(pc_matvec_t),     32, NULL, &p_f32) ||
        !load_pipe(h, "matvec_f16.spv",    sizeof(pc_matvec_t),     32, NULL, &p_f16) ||
        !load_pipe(h, "matvec_q8_0.spv",   sizeof(pc_matvec_t),     32, NULL, &p_q80_32) ||
        !load_pipe(h, "matvec_q8_0.spv",   sizeof(pc_matvec_t),     64, NULL, &p_q80_64) ||
        !load_pipe(h, "matvec_q4_k.spv",   sizeof(pc_matvec_t),     32, NULL, &p_q4k) ||
        !load_pipe(h, "matvec_q5_k.spv",   sizeof(pc_matvec_t),     32, NULL, &p_q5k) ||
        !load_pipe(h, "matvec_iq4_xs.spv", sizeof(pc_matvec_t),     32, NULL, &p_iq4)) {
        h->n_fail++;
        return;
    }

    const uint32_t N = 256, K = 2048;
    const uint32_t ms[2] = { 1, 4 };
    float *w_deq = (float *)malloc((size_t)N * K * sizeof(float));
    float *y_ref = (float *)malloc(4u * N * sizeof(float));

    for (int mi = 0; mi < 2; ++mi) {
        uint32_t M = ms[mi];
        sc_vk_slab_reset_bump(&h->arena);

        VkDeviceAddress x_bda, xq_bda, y_bda;
        float *x_ptr = NULL, *y_ptr = NULL;
        sc_block_q8_1_t *xq_ptr = NULL;
        sc_vk_slab_suballoc(&h->arena, M * K * sizeof(float), 64, NULL, &x_bda, (void **)&x_ptr);
        sc_vk_slab_suballoc(&h->arena, M * (K / 32u) * sizeof(sc_block_q8_1_t), 64, NULL, &xq_bda, (void **)&xq_ptr);
        sc_vk_slab_suballoc(&h->arena, M * N * sizeof(float), 64, NULL, &y_bda, (void **)&y_ptr);

        for (uint32_t i = 0; i < M * K; ++i) x_ptr[i] = rand_f32(-1.0f, 1.0f);

        /* Test quantize_q8_1 */
        pc_quant_q8_1_t qpc = { x_bda, xq_bda, K, M };
        bool ok = dispatch_one(h, &p_q81, &qpc, K / 32u, M, 1);
        sc_block_q8_1_t *xq_ref = (sc_block_q8_1_t *)malloc(M * (K / 32u) * sizeof(sc_block_q8_1_t));
        for (uint32_t m = 0; m < M; ++m) ref_quant_q8_1(x_ptr + m * K, xq_ref + m * (K / 32u), K);

        float q_err = 0.0f;
        for (uint32_t b = 0; b < M * (K / 32u); ++b) {
            float dg = fp16_to_f32(xq_ptr[b].d), dr = fp16_to_f32(xq_ref[b].d);
            float sg = fp16_to_f32(xq_ptr[b].s), sr = fp16_to_f32(xq_ref[b].s);
            if (fabsf(dg - dr) > q_err) q_err = fabsf(dg - dr);
            if (fabsf(sg - sr) > q_err) q_err = fabsf(sg - sr);
            for (int j = 0; j < 32; ++j) {
                float vg = (float)xq_ptr[b].qs[j] * dg;
                float vr = (float)xq_ref[b].qs[j] * dr;
                if (fabsf(vg - vr) > q_err) q_err = fabsf(vg - vr);
            }
        }
        char label[96];
        snprintf(label, sizeof(label), "quantize_q8_1 (M=%u, K=%u)", M, K);
        record_case(h, label, ok && q_err < 1e-2f, q_err, 1e-2f);
        free(xq_ref);

        /* Test matvec_f32 (scale=0.5, accum=0 then accum=1) */
        {
            VkDeviceAddress w_bda;
            float *w_ptr = NULL;
            sc_vk_slab_suballoc(&h->arena, (uint64_t)N * K * sizeof(float), 64, NULL, &w_bda, (void **)&w_ptr);
            for (uint32_t i = 0; i < N * K; ++i) w_ptr[i] = rand_f32(-0.05f, 0.05f);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)w_ptr[r * K + k] * (double)x_ptr[m * K + k];
                    y_ref[m * N + r] = (float)(acc * 0.75);
                }
            }
            pc_matvec_t mpc = { w_bda, x_bda, y_bda, N, K, M, 0, 0.5f, 0 };
            bool r1 = dispatch_one(h, &p_f32, &mpc, (N + 3u) / 4u, 1, 1);
            mpc.accum = 1; mpc.scale = 0.25f;
            bool r2 = dispatch_one(h, &p_f32, &mpc, (N + 3u) / 4u, 1, 1);
            float err = max_abs_diff(y_ptr, y_ref, M * N);
            snprintf(label, sizeof(label), "matvec_f32 (M=%u, accum+scale)", M);
            record_case(h, label, r1 && r2 && err < 1e-3f, err, 1e-3f);
        }

        /* Test matvec_f16 */
        {
            VkDeviceAddress w_bda;
            uint16_t *w_ptr = NULL;
            sc_vk_slab_suballoc(&h->arena, (uint64_t)N * K * sizeof(uint16_t), 64, NULL, &w_bda, (void **)&w_ptr);
            for (uint32_t i = 0; i < N * K; ++i) {
                w_ptr[i] = f32_to_fp16(rand_f32(-0.05f, 0.05f));
                w_deq[i] = fp16_to_f32(w_ptr[i]);
            }
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)w_deq[r * K + k] * (double)x_ptr[m * K + k];
                    y_ref[m * N + r] = (float)acc;
                }
            }
            pc_matvec_t mpc = { w_bda, x_bda, y_bda, N, K, M, 0, 1.0f, 0 };
            bool r = dispatch_one(h, &p_f16, &mpc, (N + 3u) / 4u, 1, 1);
            float err = max_abs_diff(y_ptr, y_ref, M * N);
            snprintf(label, sizeof(label), "matvec_f16 (M=%u)", M);
            record_case(h, label, r && err < 1e-3f, err, 1e-3f);
        }

        /* Test matvec_q8_0 (Wave32 & Wave64) */
        {
            VkDeviceAddress w_bda;
            sc_block_q8_0_t *w_ptr = NULL;
            uint32_t nb = K / 32u;
            sc_vk_slab_suballoc(&h->arena, (uint64_t)N * nb * sizeof(sc_block_q8_0_t), 64, NULL, &w_bda, (void **)&w_ptr);
            gen_q8_0(w_ptr, N * nb, 0.00025f);
            for (uint32_t r = 0; r < N; ++r) ref_dequant_q8_0(w_ptr + r * nb, w_deq + r * K, K);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)w_deq[r * K + k] * (double)x_ptr[m * K + k];
                    y_ref[m * N + r] = (float)acc;
                }
            }
            pc_matvec_t mpc = { w_bda, xq_bda, y_bda, N, K, M, 0, 1.0f, 0 };
            bool r32 = dispatch_one(h, &p_q80_32, &mpc, (N + 3u) / 4u, 1, 1);
            float e32 = max_abs_diff(y_ptr, y_ref, M * N);
            snprintf(label, sizeof(label), "matvec_q8_0 Wave32 (M=%u)", M);
            record_case(h, label, r32 && e32 < 5e-3f, e32, 5e-3f);

            bool r64 = dispatch_one(h, &p_q80_64, &mpc, (N + 1u) / 2u, 1, 1);
            float e64 = max_abs_diff(y_ptr, y_ref, M * N);
            snprintf(label, sizeof(label), "matvec_q8_0 Wave64 (M=%u)", M);
            record_case(h, label, r64 && e64 < 5e-3f, e64, 5e-3f);
        }

        /* Test matvec_q4_k */
        {
            VkDeviceAddress w_bda;
            sc_block_q4_k_t *w_ptr = NULL;
            uint32_t nb = K / 256u;
            sc_vk_slab_suballoc(&h->arena, (uint64_t)N * nb * sizeof(sc_block_q4_k_t), 64, NULL, &w_bda, (void **)&w_ptr);
            gen_q4_k(w_ptr, N * nb, 0.00006f);
            for (uint32_t r = 0; r < N; ++r) ref_dequant_q4_k(w_ptr + r * nb, w_deq + r * K, K);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)w_deq[r * K + k] * (double)x_ptr[m * K + k];
                    y_ref[m * N + r] = (float)acc;
                }
            }
            pc_matvec_t mpc = { w_bda, xq_bda, y_bda, N, K, M, 0, 1.0f, 0 };
            bool r = dispatch_one(h, &p_q4k, &mpc, (N + 3u) / 4u, 1, 1);
            float err = max_abs_diff(y_ptr, y_ref, M * N);
            snprintf(label, sizeof(label), "matvec_q4_k (M=%u)", M);
            record_case(h, label, r && err < 5e-3f, err, 5e-3f);
        }

        /* Test matvec_q5_k */
        {
            VkDeviceAddress w_bda;
            sc_block_q5_k_t *w_ptr = NULL;
            uint32_t nb = K / 256u;
            sc_vk_slab_suballoc(&h->arena, (uint64_t)N * nb * sizeof(sc_block_q5_k_t), 64, NULL, &w_bda, (void **)&w_ptr);
            gen_q5_k(w_ptr, N * nb, 0.00003f);
            for (uint32_t r = 0; r < N; ++r) ref_dequant_q5_k(w_ptr + r * nb, w_deq + r * K, K);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)w_deq[r * K + k] * (double)x_ptr[m * K + k];
                    y_ref[m * N + r] = (float)acc;
                }
            }
            pc_matvec_t mpc = { w_bda, xq_bda, y_bda, N, K, M, 0, 1.0f, 0 };
            bool r = dispatch_one(h, &p_q5k, &mpc, (N + 3u) / 4u, 1, 1);
            float err = max_abs_diff(y_ptr, y_ref, M * N);
            snprintf(label, sizeof(label), "matvec_q5_k (M=%u)", M);
            record_case(h, label, r && err < 5e-3f, err, 5e-3f);
        }

        /* Test matvec_iq4_xs */
        {
            VkDeviceAddress w_bda;
            sc_block_iq4_xs_t *w_ptr = NULL;
            uint32_t nb = K / 256u;
            sc_vk_slab_suballoc(&h->arena, (uint64_t)N * nb * sizeof(sc_block_iq4_xs_t), 64, NULL, &w_bda, (void **)&w_ptr);
            gen_iq4_xs(w_ptr, N * nb, 0.000015f);
            for (uint32_t r = 0; r < N; ++r) ref_dequant_iq4_xs(w_ptr + r * nb, w_deq + r * K, K);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)w_deq[r * K + k] * (double)x_ptr[m * K + k];
                    y_ref[m * N + r] = (float)acc;
                }
            }
            pc_matvec_t mpc = { w_bda, xq_bda, y_bda, N, K, M, 0, 1.0f, 0 };
            bool r = dispatch_one(h, &p_iq4, &mpc, (N + 3u) / 4u, 1, 1);
            float err = max_abs_diff(y_ptr, y_ref, M * N);
            snprintf(label, sizeof(label), "matvec_iq4_xs (M=%u)", M);
            record_case(h, label, r && err < 5e-3f, err, 5e-3f);
        }
    }

    free(w_deq);
    free(y_ref);
    sc_vk_pipeline_destroy(&h->ctx, &p_q81);
    sc_vk_pipeline_destroy(&h->ctx, &p_f32);
    sc_vk_pipeline_destroy(&h->ctx, &p_f16);
    sc_vk_pipeline_destroy(&h->ctx, &p_q80_32);
    sc_vk_pipeline_destroy(&h->ctx, &p_q80_64);
    sc_vk_pipeline_destroy(&h->ctx, &p_q4k);
    sc_vk_pipeline_destroy(&h->ctx, &p_q5k);
    sc_vk_pipeline_destroy(&h->ctx, &p_iq4);
}

static void test_moe_swiglu(harness_t *h) {
    printf("\n[2] moe_expert_swiglu (Classes A/B/C, Stage 0+1 & Fused Stage 2, M=1 & M=4)\n");
    sc_vk_pipeline_t p_q81;
    if (!load_pipe(h, "quantize_q8_1.spv", sizeof(pc_quant_q8_1_t), 32, NULL, &p_q81)) {
        h->n_fail++;
        return;
    }

    const uint32_t HID = 2048, FF = 512;
    float *wg_f = (float *)malloc((size_t)FF * HID * sizeof(float));
    float *wu_f = (float *)malloc((size_t)FF * HID * sizeof(float));
    float *wd_f = (float *)malloc((size_t)HID * FF * sizeof(float));
    float *inter_ref = (float *)malloc(4u * FF * sizeof(float));
    float *out_ref   = (float *)malloc(4u * HID * sizeof(float));

    const char *cls_names[3] = { "ClassA(IQ4_XS+Q4_K)", "ClassB(Q5_K*3)", "ClassC(Q8_0*3)" };
    const uint32_t ms[2] = { 1, 4 };

    for (uint32_t cls = 0; cls < 3; ++cls) {
        sc_vk_pipeline_t p_s0, p_s1, p_s2;
        uint32_t spec_vals[2] = { cls, 0 };
        VkSpecializationMapEntry entries[2] = {
            { 0, 0, sizeof(uint32_t) },
            { 1, sizeof(uint32_t), sizeof(uint32_t) }
        };
        VkSpecializationInfo spec = { 2, entries, sizeof(spec_vals), spec_vals };

        spec_vals[1] = 0; bool ok0 = load_pipe(h, "moe_expert_swiglu.spv", sizeof(pc_moe_swiglu_t), 32, &spec, &p_s0);
        spec_vals[1] = 1; bool ok1 = load_pipe(h, "moe_expert_swiglu.spv", sizeof(pc_moe_swiglu_t), 32, &spec, &p_s1);
        spec_vals[1] = 2; bool ok2 = load_pipe(h, "moe_expert_swiglu.spv", sizeof(pc_moe_swiglu_t), 32, &spec, &p_s2);
        if (!ok0 || !ok1 || !ok2) { h->n_fail++; continue; }

        for (int mi = 0; mi < 2; ++mi) {
            uint32_t M = ms[mi];
            sc_vk_slab_reset_bump(&h->arena);

            VkDeviceAddress x_bda, xq_bda, inter_bda, inter_q_bda, out_bda, g_bda, u_bda, d_bda;
            float *x_ptr, *inter_ptr, *out_ptr;
            void *g_ptr, *u_ptr, *d_ptr;
            sc_vk_slab_suballoc(&h->arena, M * HID * sizeof(float), 64, NULL, &x_bda, (void **)&x_ptr);
            sc_vk_slab_suballoc(&h->arena, M * (HID / 32u) * sizeof(sc_block_q8_1_t), 64, NULL, &xq_bda, NULL);
            sc_vk_slab_suballoc(&h->arena, M * FF * sizeof(float), 64, NULL, &inter_bda, (void **)&inter_ptr);
            sc_vk_slab_suballoc(&h->arena, M * (FF / 32u) * sizeof(sc_block_q8_1_t), 64, NULL, &inter_q_bda, NULL);
            sc_vk_slab_suballoc(&h->arena, M * HID * sizeof(float), 64, NULL, &out_bda, (void **)&out_ptr);

            for (uint32_t i = 0; i < M * HID; ++i) x_ptr[i] = rand_f32(-0.8f, 0.8f);

            if (cls == 0) {
                uint64_t gu_sz = (uint64_t)FF * (HID / 256u) * sizeof(sc_block_iq4_xs_t);
                uint64_t dn_sz = (uint64_t)HID * (FF / 256u) * sizeof(sc_block_q4_k_t);
                sc_vk_slab_suballoc(&h->arena, gu_sz, 64, NULL, &g_bda, &g_ptr);
                sc_vk_slab_suballoc(&h->arena, gu_sz, 64, NULL, &u_bda, &u_ptr);
                sc_vk_slab_suballoc(&h->arena, dn_sz, 64, NULL, &d_bda, &d_ptr);
                gen_iq4_xs((sc_block_iq4_xs_t *)g_ptr, FF * (HID / 256u), 0.000015f);
                gen_iq4_xs((sc_block_iq4_xs_t *)u_ptr, FF * (HID / 256u), 0.000015f);
                gen_q4_k((sc_block_q4_k_t *)d_ptr, HID * (FF / 256u), 0.00006f);
                for (uint32_t r = 0; r < FF; ++r) {
                    ref_dequant_iq4_xs((sc_block_iq4_xs_t *)g_ptr + r * (HID / 256u), wg_f + r * HID, HID);
                    ref_dequant_iq4_xs((sc_block_iq4_xs_t *)u_ptr + r * (HID / 256u), wu_f + r * HID, HID);
                }
                for (uint32_t r = 0; r < HID; ++r) {
                    ref_dequant_q4_k((sc_block_q4_k_t *)d_ptr + r * (FF / 256u), wd_f + r * FF, FF);
                }
            } else if (cls == 1) {
                uint64_t gu_sz = (uint64_t)FF * (HID / 256u) * sizeof(sc_block_q5_k_t);
                uint64_t dn_sz = (uint64_t)HID * (FF / 256u) * sizeof(sc_block_q5_k_t);
                sc_vk_slab_suballoc(&h->arena, gu_sz, 64, NULL, &g_bda, &g_ptr);
                sc_vk_slab_suballoc(&h->arena, gu_sz, 64, NULL, &u_bda, &u_ptr);
                sc_vk_slab_suballoc(&h->arena, dn_sz, 64, NULL, &d_bda, &d_ptr);
                gen_q5_k((sc_block_q5_k_t *)g_ptr, FF * (HID / 256u), 0.00003f);
                gen_q5_k((sc_block_q5_k_t *)u_ptr, FF * (HID / 256u), 0.00003f);
                gen_q5_k((sc_block_q5_k_t *)d_ptr, HID * (FF / 256u), 0.00003f);
                for (uint32_t r = 0; r < FF; ++r) {
                    ref_dequant_q5_k((sc_block_q5_k_t *)g_ptr + r * (HID / 256u), wg_f + r * HID, HID);
                    ref_dequant_q5_k((sc_block_q5_k_t *)u_ptr + r * (HID / 256u), wu_f + r * HID, HID);
                }
                for (uint32_t r = 0; r < HID; ++r) {
                    ref_dequant_q5_k((sc_block_q5_k_t *)d_ptr + r * (FF / 256u), wd_f + r * FF, FF);
                }
            } else {
                uint64_t gu_sz = (uint64_t)FF * (HID / 32u) * sizeof(sc_block_q8_0_t);
                uint64_t dn_sz = (uint64_t)HID * (FF / 32u) * sizeof(sc_block_q8_0_t);
                sc_vk_slab_suballoc(&h->arena, gu_sz, 64, NULL, &g_bda, &g_ptr);
                sc_vk_slab_suballoc(&h->arena, gu_sz, 64, NULL, &u_bda, &u_ptr);
                sc_vk_slab_suballoc(&h->arena, dn_sz, 64, NULL, &d_bda, &d_ptr);
                gen_q8_0((sc_block_q8_0_t *)g_ptr, FF * (HID / 32u), 0.0002f);
                gen_q8_0((sc_block_q8_0_t *)u_ptr, FF * (HID / 32u), 0.0002f);
                gen_q8_0((sc_block_q8_0_t *)d_ptr, HID * (FF / 32u), 0.0002f);
                for (uint32_t r = 0; r < FF; ++r) {
                    ref_dequant_q8_0((sc_block_q8_0_t *)g_ptr + r * (HID / 32u), wg_f + r * HID, HID);
                    ref_dequant_q8_0((sc_block_q8_0_t *)u_ptr + r * (HID / 32u), wu_f + r * HID, HID);
                }
                for (uint32_t r = 0; r < HID; ++r) {
                    ref_dequant_q8_0((sc_block_q8_0_t *)d_ptr + r * (FF / 32u), wd_f + r * FF, FF);
                }
            }

            float rw[4] = { 0.35f, 0.22f, 0.41f, 0.18f };
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < FF; ++r) {
                    double dg = 0.0, du = 0.0;
                    for (uint32_t k = 0; k < HID; ++k) {
                        dg += (double)wg_f[r * HID + k] * (double)x_ptr[m * HID + k];
                        du += (double)wu_f[r * HID + k] * (double)x_ptr[m * HID + k];
                    }
                    inter_ref[m * FF + r] = ref_silu((float)dg) * (float)du;
                }
                for (uint32_t r = 0; r < HID; ++r) {
                    double dd = 0.0;
                    for (uint32_t k = 0; k < FF; ++k) dd += (double)wd_f[r * FF + k] * (double)inter_ref[m * FF + k];
                    out_ref[m * HID + r] = (float)dd * rw[m];
                }
            }

            pc_quant_q8_1_t q1 = { x_bda, xq_bda, HID, M };
            bool r = dispatch_one(h, &p_q81, &q1, HID / 32u, M, 1);

            /* 2-stage path */
            pc_moe_swiglu_t pc0 = { g_bda, u_bda, d_bda, xq_bda, inter_bda, HID, FF, M, 0, { rw[0], rw[1], rw[2], rw[3] } };
            r = r && dispatch_one(h, &p_s0, &pc0, (FF + 3u) / 4u, 1, 1);
            pc_quant_q8_1_t q2 = { inter_bda, inter_q_bda, FF, M };
            r = r && dispatch_one(h, &p_q81, &q2, FF / 32u, M, 1);
            pc_moe_swiglu_t pc1 = { g_bda, u_bda, d_bda, inter_q_bda, out_bda, HID, FF, M, 0, { rw[0], rw[1], rw[2], rw[3] } };
            r = r && dispatch_one(h, &p_s1, &pc1, (HID + 3u) / 4u, 1, 1);
            float e_2s = max_abs_diff(out_ptr, out_ref, M * HID);
            char label[96];
            snprintf(label, sizeof(label), "moe_swiglu %s 2-stage (M=%u)", cls_names[cls], M);
            record_case(h, label, r && e_2s < 5e-3f, e_2s, 5e-3f);

            /* Single-pass fused Stage 2 path (with accum=0 then accum=1 doubling output!) */
            pc_moe_swiglu_t pc2 = { g_bda, u_bda, d_bda, xq_bda, out_bda, HID, FF, M, 0, { rw[0] * 0.5f, rw[1] * 0.5f, rw[2] * 0.5f, rw[3] * 0.5f } };
            bool rf = dispatch_one(h, &p_s2, &pc2, 1, 1, 1);
            pc2.accum = 1;
            rf = rf && dispatch_one(h, &p_s2, &pc2, 1, 1, 1);
            float e_fused = max_abs_diff(out_ptr, out_ref, M * HID);
            snprintf(label, sizeof(label), "moe_swiglu %s fused (M=%u)", cls_names[cls], M);
            record_case(h, label, rf && e_fused < 5e-3f, e_fused, 5e-3f);
        }
        sc_vk_pipeline_destroy(&h->ctx, &p_s0);
        sc_vk_pipeline_destroy(&h->ctx, &p_s1);
        sc_vk_pipeline_destroy(&h->ctx, &p_s2);
    }

    free(wg_f); free(wu_f); free(wd_f); free(inter_ref); free(out_ref);
    sc_vk_pipeline_destroy(&h->ctx, &p_q81);
}

static void test_hc_mix_combine(harness_t *h) {
    printf("\n[3] hc_mix_combine (grouped RMSNorm, pre-gated mean, post-combine, M=1 & M=4)\n");
    sc_vk_pipeline_t pipe;
    if (!load_pipe(h, "hc_mix_combine.spv", sizeof(pc_hc_t), 32, NULL, &pipe)) { h->n_fail++; return; }

    const uint32_t D = 2048, HC = 4;
    const uint32_t ms[2] = { 1, 4 };
    float *ref_xn    = (float *)malloc(4u * HC * D * sizeof(float));
    float *ref_mixed = (float *)malloc(4u * D * sizeof(float));
    float *ref_comb  = (float *)malloc(4u * HC * D * sizeof(float));

    for (int mi = 0; mi < 2; ++mi) {
        uint32_t M = ms[mi];
        sc_vk_slab_reset_bump(&h->arena);
        VkDeviceAddress x_bda, wn_bda, xn_bda, g_bda, mix_bda, blk_bda, inj_bda, out_bda;
        float *x, *wn, *xn, *g, *mix, *blk, *inj, *out;
        sc_vk_slab_suballoc(&h->arena, M * HC * D * 4u, 64, NULL, &x_bda,   (void **)&x);
        sc_vk_slab_suballoc(&h->arena, HC * D * 4u,     64, NULL, &wn_bda,  (void **)&wn);
        sc_vk_slab_suballoc(&h->arena, M * HC * D * 4u, 64, NULL, &xn_bda,  (void **)&xn);
        sc_vk_slab_suballoc(&h->arena, M * HC * D * 4u, 64, NULL, &g_bda,   (void **)&g);
        sc_vk_slab_suballoc(&h->arena, M * D * 4u,      64, NULL, &mix_bda, (void **)&mix);
        sc_vk_slab_suballoc(&h->arena, M * D * 4u,      64, NULL, &blk_bda, (void **)&blk);
        sc_vk_slab_suballoc(&h->arena, M * HC * 4u,     64, NULL, &inj_bda, (void **)&inj);
        sc_vk_slab_suballoc(&h->arena, M * HC * D * 4u, 64, NULL, &out_bda, (void **)&out);

        for (uint32_t i = 0; i < M * HC * D; ++i) { x[i] = rand_f32(-2.0f, 2.0f); g[i] = rand_f32(-2.0f, 2.0f); }
        for (uint32_t i = 0; i < HC * D; ++i) wn[i] = rand_f32(0.5f, 1.5f);
        for (uint32_t i = 0; i < M * D; ++i)  blk[i] = rand_f32(-1.5f, 1.5f);
        for (uint32_t i = 0; i < M * HC; ++i) inj[i] = rand_f32(-2.0f, 2.0f);

        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < HC; ++s) {
                ref_rmsnorm(x + (m * HC + s) * D, wn + s * D, ref_xn + (m * HC + s) * D, D, 1e-6f);
            }
            for (uint32_t i = 0; i < D; ++i) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < HC; ++s) {
                    uint32_t idx = (m * HC + s) * D + i;
                    acc += ref_xn[idx] * ref_sigmoid(g[idx]);
                }
                ref_mixed[m * D + i] = acc / (float)HC;
            }
            for (uint32_t s = 0; s < HC; ++s) {
                float w = 2.0f * ref_sigmoid(inj[m * HC + s]);
                for (uint32_t i = 0; i < D; ++i) {
                    uint32_t idx = (m * HC + s) * D + i;
                    ref_comb[idx] = x[idx] + w * blk[m * D + i];
                }
            }
        }

        char label[96];
        pc_hc_t pc0 = { x_bda, wn_bda, 0, xn_bda, D, HC, M, 0, 1e-6f, 0 };
        bool r0 = dispatch_one(h, &pipe, &pc0, M * HC, 1, 1);
        float e0 = max_abs_diff(xn, ref_xn, M * HC * D);
        snprintf(label, sizeof(label), "hc_grouped_rmsnorm (M=%u)", M);
        record_case(h, label, r0 && e0 < 1e-3f, e0, 1e-3f);

        pc_hc_t pc1 = { xn_bda, g_bda, 0, mix_bda, D, HC, M, 1, 1e-6f, 0 };
        bool r1 = dispatch_one(h, &pipe, &pc1, (D + 127u) / 128u, M, 1);
        float e1 = max_abs_diff(mix, ref_mixed, M * D);
        snprintf(label, sizeof(label), "hc_pre_gated_mean (M=%u)", M);
        record_case(h, label, r1 && e1 < 1e-3f, e1, 1e-3f);

        pc_hc_t pc2 = { x_bda, blk_bda, inj_bda, out_bda, D, HC, M, 2, 1e-6f, 0 };
        bool r2 = dispatch_one(h, &pipe, &pc2, (D + 127u) / 128u, M, 1);
        float e2 = max_abs_diff(out, ref_comb, M * HC * D);
        snprintf(label, sizeof(label), "hc_post_combine (M=%u)", M);
        record_case(h, label, r2 && e2 < 1e-3f, e2, 1e-3f);
    }

    free(ref_xn); free(ref_mixed); free(ref_comb);
    sc_vk_pipeline_destroy(&h->ctx, &pipe);
}

static void test_deltanet_step(harness_t *h) {
    printf("\n[4] deltanet_step (Conv1D k=4 + SiLU + L2-norm + [32][128][128] + RMSNorm*sigmoid(z), M=1 & M=4)\n");
    sc_vk_pipeline_t pipe;
    if (!load_pipe(h, "deltanet_step.spv", sizeof(pc_deltanet_t), 32, NULL, &pipe)) { h->n_fail++; return; }

    const uint32_t CH = 8192, D_IN = 4096, H_V = 32, H_K = 16, SD = 128;
    const uint32_t ms[2] = { 1, 4 };
    float *ref_cstate = (float *)malloc(3u * CH * sizeof(float));
    float *ref_qkv    = (float *)malloc(4u * CH * sizeof(float));
    float *ref_state  = (float *)malloc((size_t)H_V * SD * SD * sizeof(float));
    float *ref_out    = (float *)malloc(4u * D_IN * sizeof(float));

    for (int mi = 0; mi < 2; ++mi) {
        uint32_t M = ms[mi];
        sc_vk_slab_reset_bump(&h->arena);
        VkDeviceAddress qin_bda, qout_bda, cst_bda, cw_bda, st_bda, z_bda, ba_bda, dt_bda, a_bda, norm_bda, out_bda;
        float *qin, *qout, *cst, *cw, *st, *z, *ba, *dt, *a, *norm, *out;
        sc_vk_slab_suballoc(&h->arena, M * CH * 4u,      64, NULL, &qin_bda,  (void **)&qin);
        sc_vk_slab_suballoc(&h->arena, M * CH * 4u,      64, NULL, &qout_bda, (void **)&qout);
        sc_vk_slab_suballoc(&h->arena, 3u * CH * 4u,     64, NULL, &cst_bda,  (void **)&cst);
        sc_vk_slab_suballoc(&h->arena, CH * 4u * 4u,     64, NULL, &cw_bda,   (void **)&cw);
        sc_vk_slab_suballoc(&h->arena, (uint64_t)H_V * SD * SD * 4u, 64, NULL, &st_bda, (void **)&st);
        sc_vk_slab_suballoc(&h->arena, M * D_IN * 4u,    64, NULL, &z_bda,    (void **)&z);
        sc_vk_slab_suballoc(&h->arena, M * 64u * 4u,     64, NULL, &ba_bda,   (void **)&ba);
        sc_vk_slab_suballoc(&h->arena, H_V * 4u,         64, NULL, &dt_bda,   (void **)&dt);
        sc_vk_slab_suballoc(&h->arena, H_V * 4u,         64, NULL, &a_bda,    (void **)&a);
        sc_vk_slab_suballoc(&h->arena, SD * 4u,          64, NULL, &norm_bda, (void **)&norm);
        sc_vk_slab_suballoc(&h->arena, M * D_IN * 4u,    64, NULL, &out_bda,  (void **)&out);

        for (uint32_t i = 0; i < M * CH; ++i)   qin[i] = rand_f32(-1.0f, 1.0f);
        for (uint32_t i = 0; i < 3u * CH; ++i)  cst[i] = rand_f32(-1.0f, 1.0f);
        for (uint32_t i = 0; i < CH * 4u; ++i)  cw[i]  = rand_f32(-0.5f, 0.5f);
        for (uint32_t i = 0; i < H_V * SD * SD; ++i) st[i] = rand_f32(-0.1f, 0.1f);
        for (uint32_t i = 0; i < M * D_IN; ++i) z[i]   = rand_f32(-2.0f, 2.0f);
        for (uint32_t i = 0; i < M * 64u; ++i)  ba[i]  = rand_f32(-1.5f, 1.5f);
        for (uint32_t i = 0; i < H_V; ++i) { dt[i] = rand_f32(-0.5f, 0.5f); a[i] = -rand_f32(0.05f, 0.5f); }
        for (uint32_t i = 0; i < SD; ++i)       norm[i] = rand_f32(0.5f, 1.5f);

        memcpy(ref_cstate, cst, 3u * CH * sizeof(float));
        memcpy(ref_state,  st,  (size_t)H_V * SD * SD * sizeof(float));

        /* Exact C11 reference */
        for (uint32_t c = 0; c < CH; ++c) {
            float seq[7];
            for (int t = 0; t < 3; ++t) seq[t] = ref_cstate[t * CH + c];
            for (uint32_t m = 0; m < M; ++m) seq[3 + m] = qin[m * CH + c];
            for (uint32_t m = 0; m < M; ++m) {
                float s = cw[c * 4 + 0] * seq[m] + cw[c * 4 + 1] * seq[m + 1]
                        + cw[c * 4 + 2] * seq[m + 2] + cw[c * 4 + 3] * seq[m + 3];
                ref_qkv[m * CH + c] = ref_silu(s);
            }
            for (int t = 0; t < 3; ++t) ref_cstate[t * CH + c] = seq[M + t];
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t head = 0; head < 2u * H_K; ++head) {
                float *p = ref_qkv + m * CH + head * SD;
                double ss = 0.0;
                for (uint32_t i = 0; i < SD; ++i) ss += (double)p[i] * (double)p[i];
                float inv = 1.0f / sqrtf((float)ss + 1e-6f);
                for (uint32_t i = 0; i < SD; ++i) p[i] *= inv;
            }
        }
        for (uint32_t hh = 0; hh < H_V; ++hh) {
            uint32_t kh = hh % H_K;
            float *S = ref_state + (size_t)hh * SD * SD;
            for (uint32_t m = 0; m < M; ++m) {
                const float *qv = ref_qkv + m * CH + kh * SD;
                const float *kv = ref_qkv + m * CH + 2048u + kh * SD;
                const float *vv = ref_qkv + m * CH + 4096u + hh * SD;
                float beta  = ref_sigmoid(ba[m * 64u + hh]);
                float g     = ref_softplus(ba[m * 64u + 32u + hh] + dt[hh]) * a[hh];
                float decay = expf(g);
                float out_h[128];
                for (uint32_t j = 0; j < SD; ++j) {
                    float kv_mem = 0.0f;
                    for (uint32_t i = 0; i < SD; ++i) {
                        S[j * SD + i] *= decay;
                        kv_mem += S[j * SD + i] * kv[i];
                    }
                    float delta = (vv[j] - kv_mem) * beta;
                    float oj = 0.0f;
                    for (uint32_t i = 0; i < SD; ++i) {
                        S[j * SD + i] += delta * kv[i];
                        oj += S[j * SD + i] * qv[i];
                    }
                    out_h[j] = oj / sqrtf((float)SD);
                }
                float normed[128];
                ref_rmsnorm(out_h, norm, normed, SD, 1e-6f);
                for (uint32_t j = 0; j < SD; ++j) {
                    uint32_t idx = m * D_IN + hh * SD + j;
                    ref_out[idx] = normed[j] * ref_sigmoid(z[idx]);
                }
            }
        }

        /* GPU dispatch: Mode 0 then Mode 1 */
        pc_deltanet_t pc0 = { qin_bda, qout_bda, cst_bda, cw_bda, 0, 0, 0, 0, M, 0, 1e-6f, H_K };
        bool r0 = dispatch_one(h, &pipe, &pc0, 64, 1, 1);
        pc_deltanet_t pc1 = { qout_bda, out_bda, st_bda, z_bda, ba_bda, dt_bda, a_bda, norm_bda, M, 1, 1e-6f, H_K };
        bool r1 = dispatch_one(h, &pipe, &pc1, H_V, 1, 1);

        float e_out = max_abs_diff(out, ref_out, M * D_IN);
        float e_st  = max_abs_diff(st,  ref_state, H_V * SD * SD);
        float e_cs  = max_abs_diff(cst, ref_cstate, 3u * CH);
        float emax  = fmaxf(e_out, fmaxf(e_st, e_cs));
        char label[96];
        snprintf(label, sizeof(label), "deltanet_step full+state (M=%u)", M);
        record_case(h, label, r0 && r1 && emax < 1e-3f, emax, 1e-3f);
    }

    free(ref_cstate); free(ref_qkv); free(ref_state); free(ref_out);
    sc_vk_pipeline_destroy(&h->ctx, &pipe);
}

static void test_qsa_indexer_and_attn(harness_t *h) {
    printf("\n[5] qsa_indexer (pool+norm+IMRoPE+ReLU+Top512) & qsa_attn (F16 + Q8_0 KV, M=1 & M=4)\n");
    sc_vk_pipeline_t p_idx, p_kv_store, p_attn_f16, p_attn_q8, p_attn_q8_sp, p_attn_comb;
    uint32_t spec_f16[2]  = { 0u, 0u };
    uint32_t spec_q8[2]   = { 1u, 0u };
    uint32_t spec_q8sp[2] = { 1u, 1u };
    uint32_t spec_comb[2] = { 0u, 2u };
    VkSpecializationMapEntry ents[2] = {
        { 0, 0, sizeof(uint32_t) },
        { 1, sizeof(uint32_t), sizeof(uint32_t) }
    };
    VkSpecializationInfo sp_f16  = { 2, ents, sizeof(spec_f16),  spec_f16  };
    VkSpecializationInfo sp_q8   = { 2, ents, sizeof(spec_q8),   spec_q8   };
    VkSpecializationInfo sp_q8sp = { 2, ents, sizeof(spec_q8sp), spec_q8sp };
    VkSpecializationInfo sp_comb = { 2, ents, sizeof(spec_comb), spec_comb };

    if (!load_pipe(h, "qsa_indexer.spv",    sizeof(pc_qsa_idx_t),  32, NULL,     &p_idx) ||
        !load_pipe(h, "kv_quant_store.spv", sizeof(pc_kv_store_t), 32, NULL,     &p_kv_store) ||
        !load_pipe(h, "qsa_attn.spv",       sizeof(pc_qsa_attn_t), 32, &sp_f16,  &p_attn_f16) ||
        !load_pipe(h, "qsa_attn.spv",       sizeof(pc_qsa_attn_t), 32, &sp_q8,   &p_attn_q8) ||
        !load_pipe(h, "qsa_attn.spv",       sizeof(pc_qsa_attn_t), 32, &sp_q8sp, &p_attn_q8_sp) ||
        !load_pipe(h, "qsa_attn.spv",       sizeof(pc_qsa_attn_t), 32, &sp_comb, &p_attn_comb)) {
        h->n_fail++;
        return;
    }

    /* Test QSA Indexer with 600 pools = 2400+ tokens (triggers real top-512 selection + tail!) */
    const uint32_t N_POOL = 600, N_RAW = N_POOL * 4u, IDX_D = 128, MAX_SEL = 2051, M = 4;
    sc_vk_slab_reset_bump(&h->arena);

    VkDeviceAddress kraw_bda, kpool_bda, wk_bda, wq_bda, ppos_bda, q_bda, qpos_bda, maxp_bda, sc_bda, sel_bda, cnt_bda;
    float *kraw, *wk, *wq, *q_idx, *scores;
    uint16_t *kpool;
    int32_t *ppos, *qpos, *maxp;
    uint32_t *sel, *cnt;
    sc_vk_slab_suballoc(&h->arena, (uint64_t)N_RAW * IDX_D * 4u,  64, NULL, &kraw_bda,  (void **)&kraw);
    sc_vk_slab_suballoc(&h->arena, (uint64_t)N_POOL * IDX_D * 2u, 64, NULL, &kpool_bda, (void **)&kpool);
    sc_vk_slab_suballoc(&h->arena, IDX_D * 4u,                    64, NULL, &wk_bda,    (void **)&wk);
    sc_vk_slab_suballoc(&h->arena, IDX_D * 4u,                    64, NULL, &wq_bda,    (void **)&wq);
    sc_vk_slab_suballoc(&h->arena, N_POOL * 4u,                   64, NULL, &ppos_bda,  (void **)&ppos);
    sc_vk_slab_suballoc(&h->arena, M * 4u * IDX_D * 4u,           64, NULL, &q_bda,     (void **)&q_idx);
    sc_vk_slab_suballoc(&h->arena, M * 4u,                        64, NULL, &qpos_bda,  (void **)&qpos);
    sc_vk_slab_suballoc(&h->arena, M * 4u,                        64, NULL, &maxp_bda,  (void **)&maxp);
    sc_vk_slab_suballoc(&h->arena, M * N_POOL * 4u,               64, NULL, &sc_bda,    (void **)&scores);
    sc_vk_slab_suballoc(&h->arena, M * MAX_SEL * 4u,              64, NULL, &sel_bda,   (void **)&sel);
    sc_vk_slab_suballoc(&h->arena, M * 4u,                        64, NULL, &cnt_bda,   (void **)&cnt);

    for (uint32_t i = 0; i < N_RAW * IDX_D; ++i)  kraw[i]  = rand_f32(-1.0f, 1.0f);
    for (uint32_t i = 0; i < IDX_D; ++i)          { wk[i] = rand_f32(0.7f, 1.3f); wq[i] = rand_f32(0.7f, 1.3f); }
    for (uint32_t p = 0; p < N_POOL; ++p)         ppos[p]  = (int32_t)(p * 4u);
    for (uint32_t i = 0; i < M * 4u * IDX_D; ++i) q_idx[i] = rand_f32(-1.0f, 1.0f);
    /* Token 0..3 at positions 2399, 2400, 2401, 2402 -> tails 0, 1, 2, 3! */
    qpos[0] = 2399; maxp[0] = 599;
    qpos[1] = 2400; maxp[1] = 599;
    qpos[2] = 2401; maxp[2] = 599;
    qpos[3] = 2402; maxp[3] = 599;

    /* Reference K pool + Q norm/rope + scores */
    float *ref_kp = (float *)malloc((size_t)N_POOL * IDX_D * sizeof(float));
    float *ref_q  = (float *)malloc(M * 4u * IDX_D * sizeof(float));
    float *ref_sc = (float *)malloc(M * N_POOL * sizeof(float));
    for (uint32_t p = 0; p < N_POOL; ++p) {
        float avg[128];
        for (uint32_t d = 0; d < IDX_D; ++d) {
            avg[d] = 0.25f * (kraw[(p*4+0)*IDX_D + d] + kraw[(p*4+1)*IDX_D + d] + kraw[(p*4+2)*IDX_D + d] + kraw[(p*4+3)*IDX_D + d]);
        }
        ref_rmsnorm(avg, wk, ref_kp + p * IDX_D, IDX_D, 1e-6f);
        ref_apply_imrope(ref_kp + p * IDX_D, 64, 1e7f, ppos[p]);
        for (uint32_t d = 0; d < IDX_D; ++d) ref_kp[p * IDX_D + d] = fp16_to_f32(f32_to_fp16(ref_kp[p * IDX_D + d]));
    }
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t hh = 0; hh < 4u; ++hh) {
            float *dst = ref_q + (m * 4u + hh) * IDX_D;
            ref_rmsnorm(q_idx + (m * 4u + hh) * IDX_D, wq, dst, IDX_D, 1e-6f);
            ref_apply_imrope(dst, 64, 1e7f, qpos[m]);
        }
        for (uint32_t p = 0; p < N_POOL; ++p) {
            float tot = 0.0f;
            for (uint32_t hh = 0; hh < 4u; ++hh) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < IDX_D; ++d) dot += ref_q[(m * 4u + hh) * IDX_D + d] * ref_kp[p * IDX_D + d];
                if (dot > 0.0f) tot += dot;
            }
            ref_sc[m * N_POOL + p] = tot / sqrtf(128.0f);
        }
    }

    pc_qsa_idx_t p0 = { kraw_bda, kpool_bda, wk_bda, 0, ppos_bda, N_POOL, 512, MAX_SEL, M, 0, 1e-6f, 1e7f, 64, 11, 11, 10 };
    pc_qsa_idx_t p1 = { q_bda, wq_bda, qpos_bda, 0, 0, N_POOL, 512, MAX_SEL, M, 1, 1e-6f, 1e7f, 64, 11, 11, 10 };
    pc_qsa_idx_t p2 = { q_bda, kpool_bda, sc_bda, maxp_bda, 0, N_POOL, 512, MAX_SEL, M, 2, 1e-6f, 1e7f, 64, 11, 11, 10 };
    pc_qsa_idx_t p3 = { sc_bda, sel_bda, cnt_bda, qpos_bda, 0, N_POOL, 512, MAX_SEL, M, 3, 1e-6f, 1e7f, 64, 11, 11, 10 };

    bool ri = dispatch_one(h, &p_idx, &p0, N_POOL, 1, 1)
           && dispatch_one(h, &p_idx, &p1, 4, M, 1)
           && dispatch_one(h, &p_idx, &p2, N_POOL, M, 1)
           && dispatch_one(h, &p_idx, &p3, 1, M, 1);

    float e_kp = 0.0f;
    for (uint32_t i = 0; i < N_POOL * IDX_D; ++i) {
        float d = fabsf(fp16_to_f32(kpool[i]) - ref_kp[i]);
        if (d > e_kp) e_kp = d;
    }
    float e_q  = max_abs_diff(q_idx, ref_q, M * 4u * IDX_D);
    float e_sc = max_abs_diff(scores, ref_sc, M * N_POOL);
    if (e_sc >= 1e-3f) {
        printf("    [diag qsa_indexer] e_kp=%.3e e_q=%.3e e_sc=%.3e\n", e_kp, e_q, e_sc);
    }
    /* Verify exact top-512 property & tail counts: every selected pool score >= every unselected pool score */
    bool topk_ok = ri;
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t exp_cnt = 512u * 4u + m; /* 2048, 2049, 2050, 2051 */
        if (cnt[m] != exp_cnt) { topk_ok = false; break; }
        uint8_t picked[600];
        memset(picked, 0, sizeof(picked));
        for (uint32_t i = 0; i < 512u; ++i) {
            uint32_t c0 = sel[m * MAX_SEL + i * 4u];
            if ((c0 & 3u) != 0 || (c0 >> 2u) >= N_POOL) { topk_ok = false; break; }
            picked[c0 >> 2u] = 1;
        }
        float min_picked = 1e30f, max_unpicked = -1e30f;
        uint32_t n_picked = 0;
        for (uint32_t p = 0; p < N_POOL; ++p) {
            float sc = scores[m * N_POOL + p];
            if (picked[p]) { n_picked++; if (sc < min_picked) min_picked = sc; }
            else           { if (sc > max_unpicked) max_unpicked = sc; }
        }
        if (n_picked != 512u || min_picked < max_unpicked) topk_ok = false;
        for (uint32_t t = 0; t < m; ++t) {
            if (sel[m * MAX_SEL + 2048u + t] != 2400u + t) topk_ok = false;
        }
    }
    record_case(h, "qsa_indexer (pool+IMRoPE+score+Top512, M=4)", topk_ok && e_sc < 1e-3f, e_sc, 1e-3f);
    free(ref_kp); free(ref_q); free(ref_sc);

    /* Test QSA Sparse Attention (F16 KV and Q8_0 KV, M=1 & M=4, interleaved Q|gate stride=512) */
    const uint32_t HQ = 16, HKV = 2, HD = 256, N_KV = 512, N_SEL = 128;
    const uint32_t ms[2] = { 1, 4 };
    float *kf_ref = (float *)malloc((size_t)N_KV * HKV * HD * sizeof(float));
    float *vf_ref = (float *)malloc((size_t)N_KV * HKV * HD * sizeof(float));
    float *o_ref  = (float *)malloc(4u * HQ * HD * sizeof(float));

    for (int mi = 0; mi < 2; ++mi) {
        uint32_t M_cur = ms[mi];
        sc_vk_slab_reset_bump(&h->arena);
        VkDeviceAddress qg_bda, kf16_bda, vf16_bda, kq8_bda, vq8_bda, ksrc_bda, vsrc_bda, scells_bda, scnt_bda, out_bda, split_bda;
        float *qg, *out, *ksrc, *vsrc;
        uint16_t *kf16, *vf16;
        uint8_t *kq8, *vq8;
        uint32_t *scells, *scnt;
        sc_vk_slab_suballoc(&h->arena, M_cur * HQ * 512u * 4u, 64, NULL, &qg_bda, (void **)&qg);
        sc_vk_slab_suballoc(&h->arena, (uint64_t)N_KV * HKV * HD * 2u, 64, NULL, &kf16_bda, (void **)&kf16);
        sc_vk_slab_suballoc(&h->arena, (uint64_t)N_KV * HKV * HD * 2u, 64, NULL, &vf16_bda, (void **)&vf16);
        sc_vk_slab_suballoc(&h->arena, (uint64_t)N_KV * HKV * 8u * sizeof(sc_block_q8_0_t), 64, NULL, &kq8_bda, (void **)&kq8);
        sc_vk_slab_suballoc(&h->arena, (uint64_t)N_KV * HKV * 8u * sizeof(sc_block_q8_0_t), 64, NULL, &vq8_bda, (void **)&vq8);
        sc_vk_slab_suballoc(&h->arena, (uint64_t)N_KV * HKV * HD * 4u, 64, NULL, &ksrc_bda, (void **)&ksrc);
        sc_vk_slab_suballoc(&h->arena, (uint64_t)N_KV * HKV * HD * 4u, 64, NULL, &vsrc_bda, (void **)&vsrc);
        sc_vk_slab_suballoc(&h->arena, M_cur * N_SEL * 4u, 64, NULL, &scells_bda, (void **)&scells);
        sc_vk_slab_suballoc(&h->arena, M_cur * 4u, 64, NULL, &scnt_bda, (void **)&scnt);
        sc_vk_slab_suballoc(&h->arena, M_cur * HQ * HD * 4u, 64, NULL, &out_bda, (void **)&out);
        sc_vk_slab_suballoc(&h->arena, 2u * 1024u * 1024u, 64, NULL, &split_bda, NULL);

        for (uint32_t i = 0; i < M_cur * HQ * 512u; ++i) qg[i] = rand_f32(-1.0f, 1.0f);
        for (uint32_t i = 0; i < N_KV * HKV * HD; ++i) {
            float kv = rand_f32(-1.0f, 1.0f), vv = rand_f32(-1.0f, 1.0f);
            kf16[i] = f32_to_fp16(kv); vf16[i] = f32_to_fp16(vv);
            kf_ref[i] = fp16_to_f32(kf16[i]); vf_ref[i] = fp16_to_f32(vf16[i]);
            ksrc[i] = kf_ref[i]; vsrc[i] = vf_ref[i];
        }
        /* Quantize K/V directly via kv_quant_store.spv (16B-aligned SoA Q8_0) & verify vs ref_quant_q8_0 */
        pc_kv_store_t kpc = { ksrc_bda, vsrc_bda, kq8_bda, vq8_bda, HD, HKV, 0u, N_KV, 0u, 0u };
        bool r_kvs = dispatch_one(h, &p_kv_store, &kpc, HD / 32u, N_KV * HKV, 2u);
        sc_block_q8_0_t *kq8_ref = (sc_block_q8_0_t *)malloc((size_t)N_KV * HKV * 8u * sizeof(sc_block_q8_0_t));
        sc_block_q8_0_t *vq8_ref = (sc_block_q8_0_t *)malloc((size_t)N_KV * HKV * 8u * sizeof(sc_block_q8_0_t));
        ref_quant_q8_0(kf_ref, kq8_ref, N_KV * HKV * HD);
        ref_quant_q8_0(vf_ref, vq8_ref, N_KV * HKV * HD);
        if (mi == 0) {
            float kv_store_err = 0.0f;
            for (uint32_t r = 0; r < N_KV * HKV; ++r) {
                const uint16_t *ds = (const uint16_t *)(kq8 + (size_t)r * 272u);
                const int8_t   *qs = (const int8_t   *)(kq8 + (size_t)r * 272u + 16u);
                for (uint32_t b = 0; b < 8u; ++b) {
                    const sc_block_q8_0_t *rb = &kq8_ref[r * 8u + b];
                    float dr = fp16_to_f32(rb->d), dg = fp16_to_f32(ds[b]);
                    for (uint32_t j = 0; j < 32u; ++j) {
                        float diff = fabsf((float)qs[b * 32u + j] * dg - (float)rb->qs[j] * dr);
                        if (diff > kv_store_err) kv_store_err = diff;
                    }
                }
            }
            record_case(h, "kv_quant_store SoA Q8_0 vs CPU", r_kvs && kv_store_err < 1.0e-2f, kv_store_err, 1.0e-2f);
        }

        for (uint32_t m = 0; m < M_cur; ++m) {
            scnt[m] = N_SEL - m * 5u;
            for (uint32_t i = 0; i < scnt[m]; ++i) scells[m * N_SEL + i] = (i * 3u + m * 7u) % N_KV;
        }

        /* Mode 0: F16 KV */
        for (uint32_t m = 0; m < M_cur; ++m) {
            for (uint32_t qh = 0; qh < HQ; ++qh) {
                uint32_t kvh = qh / (HQ / HKV);
                const float *q = qg + (m * HQ + qh) * 512u;
                const float *g = q + 256u;
                double mx = -1e30;
                double sc_arr[128];
                for (uint32_t i = 0; i < scnt[m]; ++i) {
                    uint32_t cell = scells[m * N_SEL + i];
                    const float *k = kf_ref + (cell * HKV + kvh) * HD;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) dot += (double)q[d] * (double)k[d];
                    sc_arr[i] = dot / 16.0;
                    if (sc_arr[i] > mx) mx = sc_arr[i];
                }
                double lsum = 0.0;
                double acc[256] = { 0 };
                for (uint32_t i = 0; i < scnt[m]; ++i) {
                    double p = exp(sc_arr[i] - mx);
                    lsum += p;
                    uint32_t cell = scells[m * N_SEL + i];
                    const float *v = vf_ref + (cell * HKV + kvh) * HD;
                    for (uint32_t d = 0; d < HD; ++d) acc[d] += p * (double)v[d];
                }
                for (uint32_t d = 0; d < HD; ++d) {
                    o_ref[(m * HQ + qh) * HD + d] = (float)(acc[d] / lsum) * ref_sigmoid(g[d]);
                }
            }
        }
        pc_qsa_attn_t apc = { qg_bda, qg_bda + 256u * 4u, kf16_bda, vf16_bda, scells_bda, scnt_bda, out_bda,
                              HQ, HKV, N_SEL, 0, 512u, 512u, 1.0f / 16.0f };
        bool r_f16 = dispatch_one(h, &p_attn_f16, &apc, HQ, M_cur, 1);
        float e_f16 = max_abs_diff(out, o_ref, M_cur * HQ * HD);
        char label[96];
        snprintf(label, sizeof(label), "qsa_attn F16 KV + sigmoid gate (M=%u)", M_cur);
        record_case(h, label, r_f16 && e_f16 < 1e-3f, e_f16, 1e-3f);

        /* Mode 1: Q8_0 SoA KV (compare vs dequantized Q8_0 K/V exact attention) */
        ref_dequant_q8_0(kq8_ref, kf_ref, N_KV * HKV * HD);
        ref_dequant_q8_0(vq8_ref, vf_ref, N_KV * HKV * HD);
        free(kq8_ref); free(vq8_ref);
        for (uint32_t m = 0; m < M_cur; ++m) {
            for (uint32_t qh = 0; qh < HQ; ++qh) {
                uint32_t kvh = qh / (HQ / HKV);
                const float *q = qg + (m * HQ + qh) * 512u;
                const float *g = q + 256u;
                double mx = -1e30, sc_arr[128];
                for (uint32_t i = 0; i < scnt[m]; ++i) {
                    uint32_t cell = scells[m * N_SEL + i];
                    const float *k = kf_ref + (cell * HKV + kvh) * HD;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) dot += (double)q[d] * (double)k[d];
                    sc_arr[i] = dot / 16.0;
                    if (sc_arr[i] > mx) mx = sc_arr[i];
                }
                double lsum = 0.0, acc[256] = { 0 };
                for (uint32_t i = 0; i < scnt[m]; ++i) {
                    double p = exp(sc_arr[i] - mx);
                    lsum += p;
                    uint32_t cell = scells[m * N_SEL + i];
                    const float *v = vf_ref + (cell * HKV + kvh) * HD;
                    for (uint32_t d = 0; d < HD; ++d) acc[d] += p * (double)v[d];
                }
                for (uint32_t d = 0; d < HD; ++d) {
                    o_ref[(m * HQ + qh) * HD + d] = (float)(acc[d] / lsum) * ref_sigmoid(g[d]);
                }
            }
        }
        apc.k_cache_bda = kq8_bda;
        apc.v_cache_bda = vq8_bda;
        bool r_q8 = dispatch_one(h, &p_attn_q8, &apc, HQ, M_cur, 1);
        float e_q8 = max_abs_diff(out, o_ref, M_cur * HQ * HD);
        snprintf(label, sizeof(label), "qsa_attn Q8_0 SoA KV + sigmoid gate (M=%u)", M_cur);
        record_case(h, label, r_q8 && e_q8 < 1e-3f, e_q8, 1e-3f);

        /* Also verify Split-K QSA_MODE=1 + QSA_MODE=2 combine on Q8_0 SoA KV */
        pc_qsa_attn_t spc = apc;
        spc.out_bda = split_bda;
        bool r_sp = dispatch_one(h, &p_attn_q8_sp, &spc, HKV, M_cur, 8u);
        pc_qsa_attn_t cpc = apc;
        cpc.k_cache_bda = split_bda;
        cpc.dense_len   = 8u;
        bool r_cb = r_sp && dispatch_one(h, &p_attn_comb, &cpc, HQ, M_cur, 1u);
        float e_sp = max_abs_diff(out, o_ref, M_cur * HQ * HD);
        snprintf(label, sizeof(label), "qsa_attn Q8_0 SoA Split-K (M=%u)", M_cur);
        record_case(h, label, r_cb && e_sp < 1e-3f, e_sp, 1e-3f);
    }

    free(kf_ref); free(vf_ref); free(o_ref);
    sc_vk_pipeline_destroy(&h->ctx, &p_idx);
    sc_vk_pipeline_destroy(&h->ctx, &p_kv_store);
    sc_vk_pipeline_destroy(&h->ctx, &p_attn_f16);
    sc_vk_pipeline_destroy(&h->ctx, &p_attn_q8);
    sc_vk_pipeline_destroy(&h->ctx, &p_attn_q8_sp);
    sc_vk_pipeline_destroy(&h->ctx, &p_attn_comb);
}

static void test_ple_engram(harness_t *h) {
    printf("\n[6] ple_engram (Q4_1 16-row dequant + signed-sqrt gate + dilated conv k=4 d=3, M=1 & M=4)\n");
    sc_vk_pipeline_t pipe;
    if (!load_pipe(h, "ple_engram.spv", sizeof(pc_ple_t), 32, NULL, &pipe)) { h->n_fail++; return; }

    const uint32_t D = 2048, HC = 4, HCD = 8192;
    const uint32_t ms[2] = { 1, 4 };
    float *ref_emb  = (float *)malloc(4u * D * sizeof(float));
    float *ref_gat  = (float *)malloc(4u * HCD * sizeof(float));
    float *ref_nc   = (float *)malloc(4u * HCD * sizeof(float));
    float *ref_hist = (float *)malloc(9u * HCD * sizeof(float));
    float *ref_out  = (float *)malloc(4u * HCD * sizeof(float));

    for (int mi = 0; mi < 2; ++mi) {
        uint32_t M = ms[mi];
        sc_vk_slab_reset_bump(&h->arena);
        VkDeviceAddress q4_bda, emb_bda, offs_bda, key_bda, val_bda, hid_bda, wk_bda, wq_bda, wc_bda, gat_bda, nc_bda, hist_bda, cw_bda, out_bda;
        sc_block_q4_1_t *q4;
        uint32_t *offs;
        float *emb, *key, *val, *hid, *wk, *wq, *wc, *gat, *nc, *hist, *cw, *out;

        /* Strided 4KB-padded Q4_1 rows (head_pad test!) */
        sc_vk_slab_suballoc(&h->arena, M * 16u * 128u, 64, NULL, &q4_bda,   (void **)&q4);
        sc_vk_slab_suballoc(&h->arena, M * 16u * 4u,   64, NULL, &offs_bda, (void **)&offs);
        sc_vk_slab_suballoc(&h->arena, M * D * 4u,     64, NULL, &emb_bda,  (void **)&emb);
        sc_vk_slab_suballoc(&h->arena, M * HCD * 4u,   64, NULL, &key_bda,  (void **)&key);
        sc_vk_slab_suballoc(&h->arena, M * D * 4u,     64, NULL, &val_bda,  (void **)&val);
        sc_vk_slab_suballoc(&h->arena, M * HCD * 4u,   64, NULL, &hid_bda,  (void **)&hid);
        sc_vk_slab_suballoc(&h->arena, HCD * 4u,       64, NULL, &wk_bda,   (void **)&wk);
        sc_vk_slab_suballoc(&h->arena, HCD * 4u,       64, NULL, &wq_bda,   (void **)&wq);
        sc_vk_slab_suballoc(&h->arena, HCD * 4u,       64, NULL, &wc_bda,   (void **)&wc);
        sc_vk_slab_suballoc(&h->arena, M * HCD * 4u,   64, NULL, &gat_bda,  (void **)&gat);
        sc_vk_slab_suballoc(&h->arena, M * HCD * 4u,   64, NULL, &nc_bda,   (void **)&nc);
        sc_vk_slab_suballoc(&h->arena, 9u * HCD * 4u,  64, NULL, &hist_bda, (void **)&hist);
        sc_vk_slab_suballoc(&h->arena, HCD * 4u * 4u,  64, NULL, &cw_bda,   (void **)&cw);
        sc_vk_slab_suballoc(&h->arena, M * HCD * 4u,   64, NULL, &out_bda,  (void **)&out);

        for (uint32_t r = 0; r < M * 16u; ++r) {
            uint32_t pad = ((r % 3u) * 16u); /* 0, 16, 32 B non-zero offsets */
            offs[r] = r * 128u + pad;
            sc_block_q4_1_t *rb = (sc_block_q4_1_t *)((uint8_t *)q4 + offs[r]);
            gen_q4_1(rb, 4u, 0.05f);
            ref_dequant_q4_1(rb, ref_emb + r * 128u, 128u);
        }
        for (uint32_t i = 0; i < M * HCD; ++i) { key[i] = rand_f32(-1.5f, 1.5f); hid[i] = rand_f32(-1.5f, 1.5f); }
        for (uint32_t i = 0; i < M * D; ++i)   val[i] = rand_f32(-1.0f, 1.0f);
        for (uint32_t i = 0; i < HCD; ++i)     { wk[i] = rand_f32(0.5f, 1.5f); wq[i] = rand_f32(0.5f, 1.5f); wc[i] = rand_f32(0.5f, 1.5f); }
        for (uint32_t i = 0; i < 9u * HCD; ++i) hist[i] = rand_f32(-1.0f, 1.0f);
        for (uint32_t i = 0; i < HCD * 4u; ++i) cw[i]   = rand_f32(-0.5f, 0.5f);
        memcpy(ref_hist, hist, 9u * HCD * sizeof(float));

        /* Reference Mode 1 + Mode 2 */
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < HC; ++s) {
                float kn[2048], qn[2048];
                ref_rmsnorm(key + (m * HC + s) * D, wk + s * D, kn, D, 1e-6f);
                ref_rmsnorm(hid + (m * HC + s) * D, wq + s * D, qn, D, 1e-6f);
                double dot = 0.0;
                for (uint32_t i = 0; i < D; ++i) dot += (double)kn[i] * (double)qn[i];
                float sv = (float)(dot / sqrt((double)D));
                float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
                float sgn = (sv > 0.0f) ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
                float gate = ref_sigmoid(sgn * mag);
                float *gp = ref_gat + (m * HC + s) * D;
                for (uint32_t i = 0; i < D; ++i) gp[i] = val[m * D + i] * gate;
                ref_rmsnorm(gp, wc + s * D, ref_nc + (m * HC + s) * D, D, 1e-6f);
            }
        }
        for (uint32_t c = 0; c < HCD; ++c) {
            float seq[13];
            for (int t = 0; t < 9; ++t) seq[t] = ref_hist[t * HCD + c];
            for (uint32_t m = 0; m < M; ++m) seq[9 + m] = ref_nc[m * HCD + c];
            for (uint32_t m = 0; m < M; ++m) {
                float y = cw[c*4+0]*seq[m] + cw[c*4+1]*seq[m+3] + cw[c*4+2]*seq[m+6] + cw[c*4+3]*seq[m+9];
                uint32_t idx = m * HCD + c;
                ref_out[idx] = hid[idx] + ref_gat[idx] + ref_silu(y);
            }
            for (int t = 0; t < 9; ++t) ref_hist[t * HCD + c] = seq[M + t];
        }

        pc_ple_t p0 = { q4_bda, emb_bda, offs_bda, 0, 0, 0, 0, 0, M, 0, 1e-6f, D };
        pc_ple_t p1 = { key_bda, val_bda, hid_bda, wk_bda, wq_bda, wc_bda, gat_bda, nc_bda, M, 1, 1e-6f, D };
        pc_ple_t p2 = { nc_bda, hist_bda, cw_bda, hid_bda, gat_bda, out_bda, 0, 0, M, 2, 1e-6f, D };

        bool r = dispatch_one(h, &pipe, &p0, 16, M, 1)
              && dispatch_one(h, &pipe, &p1, 4, M, 1)
              && dispatch_one(h, &pipe, &p2, HCD / 128u, 1, 1);

        float e0 = max_abs_diff(emb,  ref_emb,  M * D);
        float e1 = max_abs_diff(out,  ref_out,  M * HCD);
        float e2 = max_abs_diff(hist, ref_hist, 9u * HCD);
        float emax = fmaxf(e0, fmaxf(e1, e2));
        char label[96];
        snprintf(label, sizeof(label), "ple_engram Q4_1+gate+dilated_conv (M=%u)", M);
        record_case(h, label, r && emax < 1e-3f, emax, 1e-3f);
    }

    free(ref_emb); free(ref_gat); free(ref_nc); free(ref_hist); free(ref_out);
    sc_vk_pipeline_destroy(&h->ctx, &pipe);
}

static void test_moe_router_and_rmsnorm_rope(harness_t *h) {
    printf("\n[7] moe_router (2048->256 Top-8 + shexp gate) & rmsnorm_rope (M=1 & M=4)\n");
    sc_vk_pipeline_t p_rt, p_rr;
    if (!load_pipe(h, "moe_router.spv",   sizeof(pc_router_t),       32, NULL, &p_rt) ||
        !load_pipe(h, "rmsnorm_rope.spv", sizeof(pc_rmsnorm_rope_t), 32, NULL, &p_rr)) {
        h->n_fail++;
        return;
    }

    const uint32_t ms[2] = { 1, 4 };
    for (int mi = 0; mi < 2; ++mi) {
        uint32_t M = ms[mi];
        sc_vk_slab_reset_bump(&h->arena);

        /* Router test */
        VkDeviceAddress x_bda, wr_bda, ws_bda, ids_bda, w_bda, sh_bda;
        float *x, *wr, *ws, *ow, *osh;
        uint32_t *oids;
        sc_vk_slab_suballoc(&h->arena, M * 2048u * 4u,    64, NULL, &x_bda,   (void **)&x);
        sc_vk_slab_suballoc(&h->arena, 256u * 2048u * 4u, 64, NULL, &wr_bda,  (void **)&wr);
        sc_vk_slab_suballoc(&h->arena, 2048u * 4u,        64, NULL, &ws_bda,  (void **)&ws);
        sc_vk_slab_suballoc(&h->arena, M * 8u * 4u,       64, NULL, &ids_bda, (void **)&oids);
        sc_vk_slab_suballoc(&h->arena, M * 8u * 4u,       64, NULL, &w_bda,   (void **)&ow);
        sc_vk_slab_suballoc(&h->arena, M * 4u,            64, NULL, &sh_bda,  (void **)&osh);

        for (uint32_t i = 0; i < M * 2048u; ++i)    x[i]  = rand_f32(-1.0f, 1.0f);
        for (uint32_t i = 0; i < 256u * 2048u; ++i) wr[i] = rand_f32(-0.04f, 0.04f);
        for (uint32_t i = 0; i < 2048u; ++i)        ws[i] = rand_f32(-0.04f, 0.04f);

        pc_router_t rpc = { x_bda, wr_bda, ws_bda, ids_bda, w_bda, sh_bda, 2048u, 256u, 8u, M, 1.0f, 0, 0ULL, 0ULL, 0ULL };
        bool rr = dispatch_one(h, &p_rt, &rpc, M, 1, 1);

        bool ids_ok = rr;
        float err_rt = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            float logits[256], probs[256], mx = -1e30f;
            for (uint32_t e = 0; e < 256u; ++e) {
                double acc = 0.0;
                for (uint32_t k = 0; k < 2048u; ++k) acc += (double)wr[e * 2048u + k] * (double)x[m * 2048u + k];
                logits[e] = (float)acc;
                if (logits[e] > mx) mx = logits[e];
            }
            double se = 0.0;
            for (uint32_t e = 0; e < 256u; ++e) { probs[e] = expf(logits[e] - mx); se += probs[e]; }
            for (uint32_t e = 0; e < 256u; ++e) probs[e] /= (float)se;

            uint32_t ref_ids[8];
            float ref_w[8], wsum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                uint32_t best = 0; float bp = -1.0f;
                for (uint32_t e = 0; e < 256u; ++e) {
                    if (probs[e] > bp) { bp = probs[e]; best = e; }
                }
                ref_ids[k] = best; ref_w[k] = bp; wsum += bp; probs[best] = -1.0f;
            }
            for (int k = 0; k < 8; ++k) {
                ref_w[k] /= wsum;
                if (oids[m * 8u + k] != ref_ids[k]) ids_ok = false;
                float d = fabsf(ow[m * 8u + k] - ref_w[k]);
                if (d > err_rt) err_rt = d;
            }
            double gs = 0.0;
            for (uint32_t k = 0; k < 2048u; ++k) gs += (double)ws[k] * (double)x[m * 2048u + k];
            float sh_ref = ref_sigmoid((float)gs);
            float ds = fabsf(osh[m] - sh_ref);
            if (ds > err_rt) err_rt = ds;
        }
        char label[96];
        snprintf(label, sizeof(label), "moe_router Top-8 + shexp_gate (M=%u)", M);
        record_case(h, label, ids_ok && err_rt < 1e-3f, err_rt, 1e-3f);

        /* rmsnorm_rope test (interleaved stride 512 -> 256, RMSNorm + IMRoPE, plus in-place IMRoPE) */
        VkDeviceAddress in_bda, wn_bda, out_bda, pos_bda;
        float *in_p, *wn_p, *out_p;
        int32_t *pos_p;
        sc_vk_slab_suballoc(&h->arena, M * 16u * 512u * 4u, 64, NULL, &in_bda,  (void **)&in_p);
        sc_vk_slab_suballoc(&h->arena, 256u * 4u,           64, NULL, &wn_bda,  (void **)&wn_p);
        sc_vk_slab_suballoc(&h->arena, M * 16u * 256u * 4u, 64, NULL, &out_bda, (void **)&out_p);
        sc_vk_slab_suballoc(&h->arena, M * 4u,              64, NULL, &pos_bda, (void **)&pos_p);

        for (uint32_t i = 0; i < M * 16u * 512u; ++i) in_p[i] = rand_f32(-2.0f, 2.0f);
        for (uint32_t i = 0; i < 256u; ++i)           wn_p[i] = rand_f32(0.5f, 1.5f);
        for (uint32_t m = 0; m < M; ++m)              pos_p[m] = (int32_t)(1234 + m);

        float *ref_o = (float *)malloc(M * 16u * 256u * sizeof(float));
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t hh = 0; hh < 16u; ++hh) {
                float *dst = ref_o + (m * 16u + hh) * 256u;
                ref_rmsnorm(in_p + (m * 16u + hh) * 512u, wn_p, dst, 256u, 1e-6f);
                ref_apply_imrope(dst, 64u, 1e7f, pos_p[m]);
            }
        }
        pc_rmsnorm_rope_t prr = { in_bda, wn_bda, out_bda, pos_bda, 16u, 256u, 512u, 256u, M, 3u, 1e-6f, 1e7f, 64u, 0, 11, 11, 10, 0 };
        bool rk = dispatch_one(h, &p_rr, &prr, 16u, M, 1);
        float e_rr = max_abs_diff(out_p, ref_o, M * 16u * 256u);
        snprintf(label, sizeof(label), "rmsnorm_rope fused+strided (M=%u)", M);
        record_case(h, label, rk && e_rr < 1e-3f, e_rr, 1e-3f);
        free(ref_o);
    }

    sc_vk_pipeline_destroy(&h->ctx, &p_rt);
    sc_vk_pipeline_destroy(&h->ctx, &p_rr);
}

static void gen_q2_k(sc_block_q2_k_t *dst, uint32_t n_blocks, float scale) {
    for (uint32_t b = 0; b < n_blocks; ++b) {
        dst[b].d    = f32_to_fp16(scale);
        dst[b].dmin = f32_to_fp16(scale * 0.5f);
        for (int i = 0; i < 16; ++i) {
            uint8_t sc = (uint8_t)(1u + (rand_u32() % 15u));
            uint8_t mn = (uint8_t)(rand_u32() % 8u);
            dst[b].scales[i] = (uint8_t)((sc & 0xFu) | ((mn & 0xFu) << 4u));
        }
        for (int i = 0; i < 64; ++i) dst[b].qs[i] = (uint8_t)(rand_u32() & 0xFFu);
    }
}

static void ref_dequant_q2_k(const sc_block_q2_k_t *src, float *out, uint32_t K) {
    uint32_t nb = K / 256u;
    for (uint32_t b = 0; b < nb; ++b) {
        float d    = fp16_to_f32(src[b].d);
        float dmin = fp16_to_f32(src[b].dmin);
        const uint8_t *q = src[b].qs;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = src[b].scales[is++];
                float dl = d * (float)(sc & 0xFu);
                float ml = dmin * (float)(sc >> 4u);
                for (int l = 0; l < 16; ++l) {
                    out[b * 256u + (uint32_t)(n + j * 32 + l)] = dl * (float)((q[l] >> shift) & 3u) - ml;
                }
                sc = src[b].scales[is++];
                dl = d * (float)(sc & 0xFu);
                ml = dmin * (float)(sc >> 4u);
                for (int l = 0; l < 16; ++l) {
                    out[b * 256u + (uint32_t)(n + j * 32 + 16 + l)] = dl * (float)((q[16 + l] >> shift) & 3u) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

static void test_p6_fast_kernels(harness_t *h) {
    printf("\n[8] P6-1 fast kernels: moe_swiglu_fast (ClassA/Q2_K), qsa_attn Split-K, deltanet_ckpt\n");
    sc_vk_pipeline_t p_q81;
    if (!load_pipe(h, "quantize_q8_1.spv", sizeof(pc_quant_q8_1_t), 32, NULL, &p_q81)) {
        h->n_fail++;
        return;
    }

    /* 8a. moe_expert_swiglu_fast EXP_CLASS 0 (IQ4_XS+Q4_K) and EXP_CLASS 4 (Q2_K) */
    const uint32_t HID = 2048u, FF = 512u;
    float *wg_f = (float *)malloc((size_t)FF * HID * sizeof(float));
    float *wu_f = (float *)malloc((size_t)FF * HID * sizeof(float));
    float *wd_f = (float *)malloc((size_t)HID * FF * sizeof(float));
    float *inter_ref = (float *)malloc(4u * FF * sizeof(float));
    float *out_ref   = (float *)malloc(4u * HID * sizeof(float));
    const uint32_t ecs[2] = { 0u, 4u };
    const char *ec_names[2] = { "ClassA(IQ4_XS+Q4_K)", "ClassQ2K(Q2_K*3)" };
    const uint32_t ms[2] = { 1u, 4u };
    for (int ci = 0; ci < 2; ++ci) {
        uint32_t ec = ecs[ci];
        sc_vk_pipeline_t p0, p1;
        uint32_t sv0[3] = { ec, 0u, 4u };
        uint32_t sv1[3] = { ec, 1u, 4u };
        VkSpecializationMapEntry se[3] = {
            { 0, 0, sizeof(uint32_t) },
            { 1, sizeof(uint32_t), sizeof(uint32_t) },
            { 2, 2u * sizeof(uint32_t), sizeof(uint32_t) }
        };
        VkSpecializationInfo si0 = { 3, se, sizeof(sv0), sv0 };
        VkSpecializationInfo si1 = { 3, se, sizeof(sv1), sv1 };
        if (!load_pipe(h, "moe_expert_swiglu_fast.spv", sizeof(pc_moe_swiglu_t), 32, &si0, &p0) ||
            !load_pipe(h, "moe_expert_swiglu_fast.spv", sizeof(pc_moe_swiglu_t), 32, &si1, &p1)) {
            h->n_fail++; continue;
        }
        for (int mi = 0; mi < 2; ++mi) {
            uint32_t M = ms[mi];
            sc_vk_slab_reset_bump(&h->arena);
            VkDeviceAddress x_bda, xq_bda, inter_bda, inter_q_bda, out_bda, g_bda, u_bda, d_bda;
            float *x_ptr, *out_ptr;
            void *g_ptr, *u_ptr, *d_ptr;
            sc_vk_slab_suballoc(&h->arena, M * HID * 4u, 64, NULL, &x_bda, (void **)&x_ptr);
            sc_vk_slab_suballoc(&h->arena, M * (HID / 32u) * sizeof(sc_block_q8_1_t), 64, NULL, &xq_bda, NULL);
            sc_vk_slab_suballoc(&h->arena, M * FF * 4u, 64, NULL, &inter_bda, NULL);
            sc_vk_slab_suballoc(&h->arena, M * (FF / 32u) * sizeof(sc_block_q8_1_t), 64, NULL, &inter_q_bda, NULL);
            sc_vk_slab_suballoc(&h->arena, M * HID * 4u, 64, NULL, &out_bda, (void **)&out_ptr);
            for (uint32_t i = 0; i < M * HID; ++i) x_ptr[i] = rand_f32(-0.8f, 0.8f);
            if (ec == 0u) {
                sc_vk_slab_suballoc(&h->arena, (uint64_t)FF * (HID / 256u) * sizeof(sc_block_iq4_xs_t), 64, NULL, &g_bda, &g_ptr);
                sc_vk_slab_suballoc(&h->arena, (uint64_t)FF * (HID / 256u) * sizeof(sc_block_iq4_xs_t), 64, NULL, &u_bda, &u_ptr);
                sc_vk_slab_suballoc(&h->arena, (uint64_t)HID * (FF / 256u) * sizeof(sc_block_q4_k_t), 64, NULL, &d_bda, &d_ptr);
                gen_iq4_xs((sc_block_iq4_xs_t *)g_ptr, FF * (HID / 256u), 0.000015f);
                gen_iq4_xs((sc_block_iq4_xs_t *)u_ptr, FF * (HID / 256u), 0.000015f);
                gen_q4_k((sc_block_q4_k_t *)d_ptr, HID * (FF / 256u), 0.00006f);
                for (uint32_t r = 0; r < FF; ++r) {
                    ref_dequant_iq4_xs((sc_block_iq4_xs_t *)g_ptr + r * (HID / 256u), wg_f + r * HID, HID);
                    ref_dequant_iq4_xs((sc_block_iq4_xs_t *)u_ptr + r * (HID / 256u), wu_f + r * HID, HID);
                }
                for (uint32_t r = 0; r < HID; ++r) ref_dequant_q4_k((sc_block_q4_k_t *)d_ptr + r * (FF / 256u), wd_f + r * FF, FF);
            } else {
                sc_vk_slab_suballoc(&h->arena, (uint64_t)FF * (HID / 256u) * sizeof(sc_block_q2_k_t), 64, NULL, &g_bda, &g_ptr);
                sc_vk_slab_suballoc(&h->arena, (uint64_t)FF * (HID / 256u) * sizeof(sc_block_q2_k_t), 64, NULL, &u_bda, &u_ptr);
                sc_vk_slab_suballoc(&h->arena, (uint64_t)HID * (FF / 256u) * sizeof(sc_block_q2_k_t), 64, NULL, &d_bda, &d_ptr);
                gen_q2_k((sc_block_q2_k_t *)g_ptr, FF * (HID / 256u), 0.0006f);
                gen_q2_k((sc_block_q2_k_t *)u_ptr, FF * (HID / 256u), 0.0006f);
                gen_q2_k((sc_block_q2_k_t *)d_ptr, HID * (FF / 256u), 0.0006f);
                for (uint32_t r = 0; r < FF; ++r) {
                    ref_dequant_q2_k((sc_block_q2_k_t *)g_ptr + r * (HID / 256u), wg_f + r * HID, HID);
                    ref_dequant_q2_k((sc_block_q2_k_t *)u_ptr + r * (HID / 256u), wu_f + r * HID, HID);
                }
                for (uint32_t r = 0; r < HID; ++r) ref_dequant_q2_k((sc_block_q2_k_t *)d_ptr + r * (FF / 256u), wd_f + r * FF, FF);
            }
            float rw[4] = { 0.35f, 0.25f, 0.20f, 0.20f };
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < FF; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t k = 0; k < HID; ++k) {
                        ag += (double)wg_f[r * HID + k] * (double)x_ptr[m * HID + k];
                        au += (double)wu_f[r * HID + k] * (double)x_ptr[m * HID + k];
                    }
                    inter_ref[m * FF + r] = ref_silu((float)ag) * (float)au;
                }
                for (uint32_t r = 0; r < HID; ++r) {
                    double ad = 0.0;
                    for (uint32_t k = 0; k < FF; ++k) ad += (double)wd_f[r * FF + k] * (double)inter_ref[m * FF + k];
                    out_ref[m * HID + r] = (float)ad * rw[m];
                }
            }
            pc_quant_q8_1_t qpc0 = { x_bda, xq_bda, HID, M };
            pc_quant_q8_1_t qpc1 = { inter_bda, inter_q_bda, FF, M };
            pc_moe_swiglu_t pc0  = { g_bda, u_bda, d_bda, xq_bda, inter_bda, HID, FF, M, 0u, { rw[0], rw[1], rw[2], rw[3] } };
            pc_moe_swiglu_t pc1  = { g_bda, u_bda, d_bda, inter_q_bda, out_bda, HID, FF, M, 0u, { rw[0], rw[1], rw[2], rw[3] } };
            uint32_t rpw0 = 64u / (p0.subgroup_size ? p0.subgroup_size : 32u);
            uint32_t sg1  = p1.subgroup_size ? p1.subgroup_size : 32u;
            uint32_t rpw1 = ((FF >> 5u) == 16u && sg1 == 32u && (ecs[ci] == 0u || ecs[ci] == 1u || ecs[ci] == 3u))
                          ? 8u : (((FF >> 5u) <= 16u && sg1 == 32u) ? (128u / sg1) : (64u / sg1));
            bool ok = dispatch_one(h, &p_q81, &qpc0, HID / 32u, M, 1u)
                   && dispatch_one(h, &p0,    &pc0,  (FF + rpw0 - 1u) / rpw0, 1u, 1u)
                   && dispatch_one(h, &p_q81, &qpc1, FF / 32u,  M, 1u)
                   && dispatch_one(h, &p1,    &pc1,  (HID + rpw1 - 1u) / rpw1, 1u, 1u);
            float err = max_abs_diff(out_ptr, out_ref, M * HID);
            char label[96];
            snprintf(label, sizeof(label), "moe_fast %s (M=%u)", ec_names[ci], M);
            record_case(h, label, ok && err < 5e-3f, err, 5e-3f);
        }
        sc_vk_pipeline_destroy(&h->ctx, &p0);
        sc_vk_pipeline_destroy(&h->ctx, &p1);
    }
    free(wg_f); free(wu_f); free(wd_f); free(inter_ref); free(out_ref);

    /* 8b. qsa_attn Split-K (QSA_MODE=1 + QSA_MODE=2) vs QSA_MODE=0 reference (Q8_0 & F16, M=1 & M=4) */
    {
        sc_vk_pipeline_t p_m0[2], p_m1[2], p_m2;
        uint32_t qv2[2] = { 0u, 2u };
        VkSpecializationMapEntry qe[2] = { { 0, 0, sizeof(uint32_t) }, { 1, sizeof(uint32_t), sizeof(uint32_t) } };
        VkSpecializationInfo si2 = { 2, qe, sizeof(qv2), qv2 };
        bool okp = load_pipe(h, "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32, &si2, &p_m2);
        for (uint32_t km = 0; km < 2u; ++km) {
            uint32_t v0[2] = { km, 0u }, v1[2] = { km, 1u };
            VkSpecializationInfo s0 = { 2, qe, sizeof(v0), v0 };
            VkSpecializationInfo s1 = { 2, qe, sizeof(v1), v1 };
            okp = okp && load_pipe(h, "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32, &s0, &p_m0[km])
                      && load_pipe(h, "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32, &s1, &p_m1[km]);
        }
        if (okp) {
            const uint32_t N_CELLS = 256u, HQ = 16u, HKV = 2u, D = 256u, NSPLIT = 8u;
            for (uint32_t km = 0; km < 2u; ++km) {
                for (int mi = 0; mi < 2; ++mi) {
                    uint32_t M = ms[mi];
                    sc_vk_slab_reset_bump(&h->arena);
                    VkDeviceAddress qg_bda, k_bda, v_bda, sp_bda, o0_bda, o1_bda;
                    float *qg_p, *o0_p, *o1_p;
                    void *k_p, *v_p;
                    sc_vk_slab_suballoc(&h->arena, M * HQ * 512u * 4u, 64, NULL, &qg_bda, (void **)&qg_p);
                    uint64_t kv_sz = (km == 0u) ? ((uint64_t)N_CELLS * HKV * D * 2u)
                                                : ((uint64_t)N_CELLS * HKV * (D / 32u) * sizeof(sc_block_q8_0_t));
                    sc_vk_slab_suballoc(&h->arena, kv_sz, 64, NULL, &k_bda, &k_p);
                    sc_vk_slab_suballoc(&h->arena, kv_sz, 64, NULL, &v_bda, &v_p);
                    sc_vk_slab_suballoc(&h->arena, 2u * 1024u * 1024u, 64, NULL, &sp_bda, NULL);
                    sc_vk_slab_suballoc(&h->arena, M * HQ * D * 4u, 64, NULL, &o0_bda, (void **)&o0_p);
                    sc_vk_slab_suballoc(&h->arena, M * HQ * D * 4u, 64, NULL, &o1_bda, (void **)&o1_p);
                    for (uint32_t i = 0; i < M * HQ * 512u; ++i) qg_p[i] = rand_f32(-0.5f, 0.5f);
                    if (km == 0u) {
                        uint16_t *kf = (uint16_t *)k_p, *vf = (uint16_t *)v_p;
                        for (uint32_t i = 0; i < N_CELLS * HKV * D; ++i) {
                            kf[i] = f32_to_fp16(rand_f32(-0.5f, 0.5f));
                            vf[i] = f32_to_fp16(rand_f32(-0.5f, 0.5f));
                        }
                    } else {
                        /* Pack 16B-aligned SoA KvHeadQ8SoA: [f16 d[8] | int8 qs[256]] per head */
                        for (uint32_t r = 0; r < N_CELLS * HKV; ++r) {
                            uint8_t *kp = (uint8_t *)k_p + (size_t)r * 272u;
                            uint8_t *vp = (uint8_t *)v_p + (size_t)r * 272u;
                            uint16_t *kd = (uint16_t *)kp, *vd = (uint16_t *)vp;
                            int8_t   *kq = (int8_t *)(kp + 16u), *vq = (int8_t *)(vp + 16u);
                            for (uint32_t b = 0; b < 8u; ++b) {
                                kd[b] = f32_to_fp16(rand_f32(0.0005f, 0.004f));
                                vd[b] = f32_to_fp16(rand_f32(0.0005f, 0.004f));
                            }
                            for (uint32_t j = 0; j < 256u; ++j) {
                                kq[j] = (int8_t)(int32_t)rand_f32(-127.0f, 127.0f);
                                vq[j] = (int8_t)(int32_t)rand_f32(-127.0f, 127.0f);
                            }
                        }
                    }
                    pc_qsa_attn_t pa0 = { qg_bda, qg_bda + 256u * 4u, k_bda, v_bda, 0, 0, o0_bda,
                                          HQ, HKV, 2051u, N_CELLS, 512u, 512u, 1.0f / 16.0f };
                    pc_qsa_attn_t pa1 = { qg_bda, qg_bda + 256u * 4u, k_bda, v_bda, 0, 0, sp_bda,
                                          HQ, HKV, 2051u, N_CELLS, 512u, 512u, 1.0f / 16.0f };
                    pc_qsa_attn_t pa2 = { qg_bda, qg_bda + 256u * 4u, sp_bda, v_bda, 0, 0, o1_bda,
                                          HQ, HKV, 2051u, NSPLIT, 512u, 512u, 1.0f / 16.0f };
                    bool ok = dispatch_one(h, &p_m0[km], &pa0, HQ, M, 1u)
                           && dispatch_one(h, &p_m1[km], &pa1, HKV, M, NSPLIT)
                           && dispatch_one(h, &p_m2,     &pa2, HQ, M, 1u);
                    float err = max_abs_diff(o0_p, o1_p, M * HQ * D);
                    char label[96];
                    snprintf(label, sizeof(label), "qsa_attn Split-K vs M0 %s (M=%u)", km ? "Q8_0" : "F16", M);
                    record_case(h, label, ok && err < 1e-5f, err, 1e-5f);
                }
            }
            for (uint32_t km = 0; km < 2u; ++km) {
                sc_vk_pipeline_destroy(&h->ctx, &p_m0[km]);
                sc_vk_pipeline_destroy(&h->ctx, &p_m1[km]);
            }
            sc_vk_pipeline_destroy(&h->ctx, &p_m2);
        } else {
            h->n_fail++;
        }
    }

    /* 8c. deltanet_ckpt mode 0+1 (F32 & Q8_1) vs deltanet_step reference */
    {
        sc_vk_pipeline_t p_step, p_ckpt;
        if (load_pipe(h, "deltanet_step.spv", sizeof(pc_deltanet_t),      32, NULL, &p_step) &&
            load_pipe(h, "deltanet_ckpt.spv", sizeof(pc_deltanet_ckpt_t), 32, NULL, &p_ckpt)) {
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t M = ms[mi];
                sc_vk_slab_reset_bump(&h->arena);
                VkDeviceAddress in_bda, qin_s_bda, zin_s_bda, q0_bda, q1_bda, cs0_bda, cs1_bda, s0_bda, s1_bda, cw_bda, ba_bda, dt_bda, a_bda, nm_bda, o0_bda, o1_bda, oq_bda;
                float *in_p, *qin_s, *zin_s, *cs0_p, *cs1_p, *s0_p, *s1_p, *cw_p, *ba_p, *dt_p, *a_p, *nm_p, *o0_p, *o1_p;
                sc_block_q8_1_t *oq_p;
                sc_vk_slab_suballoc(&h->arena, M * 12288u * 4u, 64, NULL, &in_bda,    (void **)&in_p);
                sc_vk_slab_suballoc(&h->arena, M * 8192u * 4u,  64, NULL, &qin_s_bda, (void **)&qin_s);
                sc_vk_slab_suballoc(&h->arena, M * 4096u * 4u,  64, NULL, &zin_s_bda, (void **)&zin_s);
                sc_vk_slab_suballoc(&h->arena, M * 8192u * 4u,  64, NULL, &q0_bda, NULL);
                sc_vk_slab_suballoc(&h->arena, M * 8192u * 4u,  64, NULL, &q1_bda, NULL);
                sc_vk_slab_suballoc(&h->arena, 3u * 8192u * 4u, 64, NULL, &cs0_bda, (void **)&cs0_p);
                sc_vk_slab_suballoc(&h->arena, 3u * 8192u * 4u, 64, NULL, &cs1_bda, (void **)&cs1_p);
                sc_vk_slab_suballoc(&h->arena, 32u * 128u * 128u * 4u, 64, NULL, &s0_bda, (void **)&s0_p);
                sc_vk_slab_suballoc(&h->arena, 32u * 128u * 128u * 4u, 64, NULL, &s1_bda, (void **)&s1_p);
                sc_vk_slab_suballoc(&h->arena, 8192u * 4u * 4u, 64, NULL, &cw_bda, (void **)&cw_p);
                sc_vk_slab_suballoc(&h->arena, M * 64u * 4u,    64, NULL, &ba_bda, (void **)&ba_p);
                sc_vk_slab_suballoc(&h->arena, 32u * 4u,        64, NULL, &dt_bda, (void **)&dt_p);
                sc_vk_slab_suballoc(&h->arena, 32u * 4u,        64, NULL, &a_bda,  (void **)&a_p);
                sc_vk_slab_suballoc(&h->arena, 128u * 4u,       64, NULL, &nm_bda, (void **)&nm_p);
                sc_vk_slab_suballoc(&h->arena, M * 4096u * 4u,  64, NULL, &o0_bda, (void **)&o0_p);
                sc_vk_slab_suballoc(&h->arena, M * 4096u * 4u,  64, NULL, &o1_bda, (void **)&o1_p);
                sc_vk_slab_suballoc(&h->arena, M * 128u * sizeof(sc_block_q8_1_t), 64, NULL, &oq_bda, (void **)&oq_p);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t c = 0; c < 8192u; ++c) in_p[m * 12288u + c]         = qin_s[m * 8192u + c] = rand_f32(-0.5f, 0.5f);
                    for (uint32_t c = 0; c < 4096u; ++c) in_p[m * 12288u + 8192u + c] = zin_s[m * 4096u + c] = rand_f32(-0.5f, 0.5f);
                }
                for (uint32_t i = 0; i < 3u * 8192u; ++i) cs0_p[i] = cs1_p[i] = rand_f32(-0.3f, 0.3f);
                for (uint32_t i = 0; i < 32u * 128u * 128u; ++i) s0_p[i] = s1_p[i] = rand_f32(-0.1f, 0.1f);
                for (uint32_t i = 0; i < 8192u * 4u; ++i) cw_p[i] = rand_f32(-0.4f, 0.4f);
                for (uint32_t i = 0; i < M * 64u; ++i)    ba_p[i] = rand_f32(-1.0f, 1.0f);
                for (uint32_t i = 0; i < 32u; ++i) { dt_p[i] = rand_f32(-0.5f, 0.5f); a_p[i] = rand_f32(-1.0f, -0.05f); }
                for (uint32_t i = 0; i < 128u; ++i) nm_p[i] = rand_f32(0.5f, 1.5f);
                /* Save initial states for Q8_1 test */
                float *cs_bak = (float *)malloc(3u * 8192u * 4u);
                float *s_bak  = (float *)malloc(32u * 128u * 128u * 4u);
                memcpy(cs_bak, cs0_p, 3u * 8192u * 4u);
                memcpy(s_bak,  s0_p,  32u * 128u * 128u * 4u);

                pc_deltanet_t ps0 = { qin_s_bda, q0_bda, cs0_bda, cw_bda,    ba_bda, dt_bda, a_bda, nm_bda, M, 0u, 1e-6f, 16u };
                pc_deltanet_t ps1 = { q0_bda,    o0_bda, s0_bda,  zin_s_bda, ba_bda, dt_bda, a_bda, nm_bda, M, 1u, 1e-6f, 16u };
                pc_deltanet_ckpt_t pc0 = { in_bda, q1_bda, cs1_bda, cw_bda, ba_bda, dt_bda, a_bda, nm_bda, M, 0u, 1e-6f, 16u, 0, 0, 0, 0 };
                pc_deltanet_ckpt_t pc1 = { q1_bda, o1_bda, s1_bda,  in_bda, ba_bda, dt_bda, a_bda, nm_bda, M, 1u, 1e-6f, 16u, 0, 0, 0, 0 };
                bool ok = dispatch_one(h, &p_step, &ps0, 64u, 1u, 1u)
                       && dispatch_one(h, &p_step, &ps1, 32u, 1u, 1u)
                       && dispatch_one(h, &p_ckpt, &pc0, 32u, 1u, 1u)
                       && dispatch_one(h, &p_ckpt, &pc1, 32u, 1u, 1u);
                float e_out = max_abs_diff(o0_p, o1_p, M * 4096u);
                float e_st  = max_abs_diff(s0_p, s1_p, 32u * 128u * 128u);
                float emax  = fmaxf(e_out, e_st);
                char label[96];
                snprintf(label, sizeof(label), "deltanet_ckpt F32 vs ref (M=%u)", M);
                record_case(h, label, ok && emax < 1e-5f, emax, 1e-5f);

                /* Q8_1 inline quantization check */
                memcpy(cs1_p, cs_bak, 3u * 8192u * 4u);
                memcpy(s1_p,  s_bak,  32u * 128u * 128u * 4u);
                pc1.qkv_out_bda = oq_bda;
                pc1.out_q8      = 1u;
                ok = dispatch_one(h, &p_ckpt, &pc0, 32u, 1u, 1u)
                  && dispatch_one(h, &p_ckpt, &pc1, 32u, 1u, 1u);
                float q_err = 0.0f;
                for (uint32_t b = 0; b < M * 128u; ++b) {
                    float d = fp16_to_f32(oq_p[b].d);
                    for (uint32_t k = 0; k < 32u; ++k) {
                        float v = d * (float)oq_p[b].qs[k];
                        float diff = fabsf(v - o0_p[b * 32u + k]);
                        if (diff > q_err) q_err = diff;
                    }
                }
                snprintf(label, sizeof(label), "deltanet_ckpt inline Q8_1 (M=%u)", M);
                record_case(h, label, ok && q_err < 1.5e-2f, q_err, 1.5e-2f);
                free(cs_bak); free(s_bak);
            }
            sc_vk_pipeline_destroy(&h->ctx, &p_step);
            sc_vk_pipeline_destroy(&h->ctx, &p_ckpt);
        } else {
            h->n_fail++;
        }
    }
    sc_vk_pipeline_destroy(&h->ctx, &p_q81);
}

static double bench_dispatch_ms(
    harness_t              *h,
    VkQueryPool             qp,
    const sc_vk_pipeline_t *p,
    const void             *pc,
    uint32_t                gx,
    uint32_t                gy,
    uint32_t                gz,
    uint32_t                iters
) {
    /* 5 warmup dispatches */
    for (uint32_t w = 0; w < 5u; ++w) {
        if (!dispatch_one(h, p, pc, gx, gy, gz)) return -1.0;
    }
    vkResetCommandBuffer(h->cmd, 0);
    if (!sc_vk_cmd_begin_one_time(h->cmd)) return -1.0;
    vkCmdResetQueryPool(h->cmd, qp, 0u, 2u);
    vkCmdWriteTimestamp2(h->cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qp, 0u);
    for (uint32_t i = 0; i < iters; ++i) {
        sc_vk_cmd_dispatch(h->cmd, p, pc, gx, gy, gz);
        if (i + 1u < iters) sc_vk_cmd_barrier_compute(h->cmd);
    }
    vkCmdWriteTimestamp2(h->cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, qp, 1u);
    vkEndCommandBuffer(h->cmd);
    if (!sc_vk_submit_sync(&h->ctx, false, h->cmd)) return -1.0;
    uint64_t ts[2] = { 0, 0 };
    if (vkGetQueryPoolResults(h->ctx.device, qp, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return -1.0;
    return ((double)(ts[1] - ts[0]) * (double)h->ctx.timestamp_period_ns) / (1e6 * (double)iters);
}

static void run_p6_bench(harness_t *h) {
    printf("\n=== P6-1 Isolated Kernel Micro-Benchmark (DEVICE_LOCAL VRAM) ===\n");
    sc_vk_slab_t vram;
    if (!sc_vk_slab_alloc(&h->ctx, 64ULL * 1024ULL * 1024ULL, SC_VK_MEM_DEVICE_LOCAL, 0, &vram)) {
        fprintf(stderr, "FAIL: bench VRAM alloc\n");
        return;
    }
    VkQueryPoolCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2u
    };
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(h->ctx.device, &qci, NULL, &qp) != VK_SUCCESS) {
        sc_vk_slab_free(&h->ctx, &vram);
        return;
    }

    const uint32_t ms[2] = { 1u, 4u };
    /* 1. matvec_iq4_xs (N=2048, K=2048) */
    {
        sc_vk_pipeline_t p;
        if (load_pipe(h, "matvec_iq4_xs.spv", sizeof(pc_matvec_t), 32, NULL, &p)) {
            sc_vk_slab_reset_bump(&vram);
            VkDeviceAddress w_bda, x_bda, y_bda;
            uint64_t w_sz = 2048ULL * (2048ULL / 256ULL) * sizeof(sc_block_iq4_xs_t);
            sc_vk_slab_suballoc(&vram, w_sz, 256, NULL, &w_bda, NULL);
            sc_vk_slab_suballoc(&vram, 4ULL * 64ULL * sizeof(sc_block_q8_1_t), 256, NULL, &x_bda, NULL);
            sc_vk_slab_suballoc(&vram, 4ULL * 2048ULL * 4ULL, 256, NULL, &y_bda, NULL);
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t M = ms[mi];
                pc_matvec_t pc = { w_bda, x_bda, y_bda, 2048u, 2048u, M, 0u, 1.0f, 0u };
                uint32_t rpw = 128u / (p.subgroup_size ? p.subgroup_size : 32u);
                double dt = bench_dispatch_ms(h, qp, &p, &pc, (2048u + rpw - 1u) / rpw, 1u, 1u, 40u);
                printf("  matvec_iq4_xs   (2048x2048, M=%u): %.4f ms (%.2f GB/s)\n",
                       M, dt, ((double)w_sz / 1e9) / (dt / 1e3));
            }
            sc_vk_pipeline_destroy(&h->ctx, &p);
        }
    }
    /* 2. moe_expert_swiglu_fast (EXP_CLASS 0 & 4, Stage 0 & 1, 8 experts batched? No, direct 1-exp * 8 via ExpDesc or 1-exp) */
    {
        const uint32_t ecs[2] = { 0u, 4u };
        const char *enm[2] = { "Class0_IQ4XS_Q4K", "Class4_Q2K" };
        for (int ci = 0; ci < 2; ++ci) {
            uint32_t ec = ecs[ci];
            for (uint32_t stg = 0u; stg < 2u; ++stg) {
                sc_vk_pipeline_t p;
                uint32_t sv[3] = { ec, stg, 4u };
                VkSpecializationMapEntry se[3] = { {0,0,4}, {1,4,4}, {2,8,4} };
                VkSpecializationInfo si = { 3, se, sizeof(sv), sv };
                if (!load_pipe(h, "moe_expert_swiglu_fast.spv", sizeof(pc_moe_swiglu_t), 32, &si, &p)) continue;
                sc_vk_slab_reset_bump(&vram);
                VkDeviceAddress g_bda, u_bda, d_bda, x_bda, o_bda;
                uint64_t gu_sz = (ec == 0u) ? (512ULL * 8ULL * sizeof(sc_block_iq4_xs_t)) : (512ULL * 8ULL * sizeof(sc_block_q2_k_t));
                uint64_t dn_sz = (ec == 0u) ? (2048ULL * 2ULL * sizeof(sc_block_q4_k_t))  : (2048ULL * 2ULL * sizeof(sc_block_q2_k_t));
                sc_vk_slab_suballoc(&vram, gu_sz, 256, NULL, &g_bda, NULL);
                sc_vk_slab_suballoc(&vram, gu_sz, 256, NULL, &u_bda, NULL);
                sc_vk_slab_suballoc(&vram, dn_sz, 256, NULL, &d_bda, NULL);
                sc_vk_slab_suballoc(&vram, 4ULL * 64ULL * sizeof(sc_block_q8_1_t), 256, NULL, &x_bda, NULL);
                sc_vk_slab_suballoc(&vram, 4ULL * 2048ULL * 4ULL, 256, NULL, &o_bda, NULL);
                uint32_t sg = p.subgroup_size ? p.subgroup_size : 32u;
                uint32_t gx = (stg == 0u) ? (512u / (64u / sg)) : (2048u / ((sg == 32u) ? 4u : (64u / sg)));
                uint64_t bytes = (stg == 0u) ? (2ULL * gu_sz) : dn_sz;
                for (int mi = 0; mi < 2; ++mi) {
                    uint32_t M = ms[mi];
                    pc_moe_swiglu_t pc = { g_bda, u_bda, d_bda, x_bda, o_bda, 2048u, 512u, M, 0u, {0.25f,0.25f,0.25f,0.25f} };
                    double dt = bench_dispatch_ms(h, qp, &p, &pc, gx, 1u, 1u, 60u);
                    printf("  moe_fast %-16s stg=%u (M=%u): %.4f ms (%.2f GB/s)\n",
                           enm[ci], stg, M, dt, ((double)bytes / 1e9) / (dt / 1e3));
                }
                sc_vk_pipeline_destroy(&h->ctx, &p);
            }
        }
    }
    /* 3. qsa_attn Q8_0 (QSA_MODE=0 N=64, QSA_MODE=1 N=512 & N=2048 Split-K 24) */
    {
        sc_vk_pipeline_t pm0, pm1;
        uint32_t v0[2] = { 1u, 0u }, v1[2] = { 1u, 1u };
        VkSpecializationMapEntry qe[2] = { {0,0,4}, {1,4,4} };
        VkSpecializationInfo s0 = { 2, qe, sizeof(v0), v0 };
        VkSpecializationInfo s1 = { 2, qe, sizeof(v1), v1 };
        if (load_pipe(h, "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32, &s0, &pm0) &&
            load_pipe(h, "qsa_attn.spv", sizeof(pc_qsa_attn_t), 32, &s1, &pm1)) {
            sc_vk_slab_reset_bump(&vram);
            VkDeviceAddress qg_bda, k_bda, v_bda, sp_bda, o_bda;
            uint64_t kv_sz = 2048ULL * 2ULL * 8ULL * sizeof(sc_block_q8_0_t);
            sc_vk_slab_suballoc(&vram, 4ULL * 16ULL * 512ULL * 4ULL, 256, NULL, &qg_bda, NULL);
            sc_vk_slab_suballoc(&vram, kv_sz, 256, NULL, &k_bda, NULL);
            sc_vk_slab_suballoc(&vram, kv_sz, 256, NULL, &v_bda, NULL);
            sc_vk_slab_suballoc(&vram, 4ULL * 1024ULL * 1024ULL, 256, NULL, &sp_bda, NULL);
            sc_vk_slab_suballoc(&vram, 4ULL * 16ULL * 256ULL * 4ULL, 256, NULL, &o_bda, NULL);
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t M = ms[mi];
                pc_qsa_attn_t p0 = { qg_bda, qg_bda + 1024u, k_bda, v_bda, 0, 0, o_bda, 16u, 2u, 2051u, 64u, 512u, 512u, 0.0625f };
                double dt0 = bench_dispatch_ms(h, qp, &pm0, &p0, 16u, M, 1u, 60u);
                printf("  qsa_attn Q8_0 M0 (N=64,   M=%u): %.4f ms\n", M, dt0);
                pc_qsa_attn_t p1 = { qg_bda, qg_bda + 1024u, k_bda, v_bda, 0, 0, sp_bda, 16u, 2u, 2051u, 512u, 512u, 512u, 0.0625f };
                double dt1 = bench_dispatch_ms(h, qp, &pm1, &p1, 2u, M, 24u, 40u);
                double bw1 = (2.0 * (double)(512ULL * 2ULL * 8ULL * sizeof(sc_block_q8_0_t)) * M / 1e9) / (dt1 / 1e3);
                printf("  qsa_attn Q8_0 M1 (N=512,  M=%u): %.4f ms (%.2f GB/s)\n", M, dt1, bw1);
                p1.dense_len = 2048u;
                double dt2 = bench_dispatch_ms(h, qp, &pm1, &p1, 2u, M, 24u, 30u);
                double bw2 = (2.0 * (double)kv_sz * M / 1e9) / (dt2 / 1e3);
                printf("  qsa_attn Q8_0 M1 (N=2048, M=%u): %.4f ms (%.2f GB/s)\n", M, dt2, bw2);
            }
            sc_vk_pipeline_destroy(&h->ctx, &pm0);
            sc_vk_pipeline_destroy(&h->ctx, &pm1);
        }
    }
    /* 4. deltanet_ckpt mode=1 (out_q8=1, M=1 & M=4) */
    {
        sc_vk_pipeline_t p;
        if (load_pipe(h, "deltanet_ckpt.spv", sizeof(pc_deltanet_ckpt_t), 32, NULL, &p)) {
            sc_vk_slab_reset_bump(&vram);
            VkDeviceAddress qkv_bda, out_bda, st_bda, z_bda, ba_bda, dt_bda, a_bda, nm_bda;
            uint64_t st_sz = 32ULL * 128ULL * 128ULL * 4ULL;
            sc_vk_slab_suballoc(&vram, 4ULL * 8192ULL * 4ULL, 256, NULL, &qkv_bda, NULL);
            sc_vk_slab_suballoc(&vram, 4ULL * 128ULL * sizeof(sc_block_q8_1_t), 256, NULL, &out_bda, NULL);
            sc_vk_slab_suballoc(&vram, st_sz, 256, NULL, &st_bda, NULL);
            sc_vk_slab_suballoc(&vram, 4ULL * 12288ULL * 4ULL, 256, NULL, &z_bda, NULL);
            sc_vk_slab_suballoc(&vram, 4ULL * 64ULL * 4ULL, 256, NULL, &ba_bda, NULL);
            sc_vk_slab_suballoc(&vram, 32ULL * 4ULL, 256, NULL, &dt_bda, NULL);
            sc_vk_slab_suballoc(&vram, 32ULL * 4ULL, 256, NULL, &a_bda, NULL);
            sc_vk_slab_suballoc(&vram, 128ULL * 4ULL, 256, NULL, &nm_bda, NULL);
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t M = ms[mi];
                pc_deltanet_ckpt_t pc = { qkv_bda, out_bda, st_bda, z_bda, ba_bda, dt_bda, a_bda, nm_bda, M, 1u, 1e-6f, 16u, 0, 0, 0, 1u };
                double dt = bench_dispatch_ms(h, qp, &p, &pc, 32u, 1u, 1u, 40u);
                printf("  deltanet_ckpt m1 (Q8_1,   M=%u): %.4f ms (%.2f GB/s)\n",
                       M, dt, (2.0 * (double)st_sz / 1e9) / (dt / 1e3));
            }
            sc_vk_pipeline_destroy(&h->ctx, &p);
        }
    }
    /* 5. moe_gemm_prefill (Class 0 IQ4_XS+Q4_K, 8 experts x M=16) */
    {
        typedef struct {
            uint64_t gate_bda, up_bda, down_bda, x_q8_bda, inter_bda, inter_q8_bda, out_bda;
            uint32_t M;
            uint32_t tok_pack[4];
            float    rw[16];
            uint32_t pad;
        } pf_desc_t;
        typedef struct { uint64_t desc_bda, cb_bda; uint32_t hidden, ff_dim; } pf_pc_t;
        for (uint32_t stg = 0u; stg < 2u; ++stg) {
            sc_vk_pipeline_t p;
            uint32_t sv[2] = { 0u, stg };
            VkSpecializationMapEntry se[2] = { {0,0,4}, {1,4,4} };
            VkSpecializationInfo si = { 2, se, sizeof(sv), sv };
            if (!load_pipe(h, "moe_gemm_prefill.spv", sizeof(pf_pc_t), 32, &si, &p)) continue;
            sc_vk_slab_reset_bump(&vram);
            uint32_t cnt = 8u;
            VkDeviceAddress g_bda, u_bda, d_bda, x_bda, i_bda, iq_bda, o_bda, desc_bda;
            pf_desc_t *dp = NULL;
            uint64_t gu_sz = 512ULL * 8ULL * sizeof(sc_block_iq4_xs_t);
            uint64_t dn_sz = 2048ULL * 2ULL * sizeof(sc_block_q4_k_t);
            sc_vk_slab_suballoc(&vram, gu_sz, 256, NULL, &g_bda, NULL);
            sc_vk_slab_suballoc(&vram, gu_sz, 256, NULL, &u_bda, NULL);
            sc_vk_slab_suballoc(&vram, dn_sz, 256, NULL, &d_bda, NULL);
            sc_vk_slab_suballoc(&vram, 64ULL * 64ULL * sizeof(sc_block_q8_1_t), 256, NULL, &x_bda, NULL);
            sc_vk_slab_suballoc(&vram, cnt * 16ULL * 512ULL * 4ULL, 256, NULL, &i_bda, NULL);
            sc_vk_slab_suballoc(&vram, cnt * 16ULL * 16ULL * sizeof(sc_block_q8_1_t), 256, NULL, &iq_bda, NULL);
            sc_vk_slab_suballoc(&vram, cnt * 16ULL * 2048ULL * 4ULL, 256, NULL, &o_bda, NULL);
            sc_vk_slab_reset_bump(&h->arena);
            sc_vk_slab_suballoc(&h->arena, cnt * sizeof(pf_desc_t), 64, NULL, &desc_bda, (void **)&dp);
            for (uint32_t k = 0u; k < cnt; ++k) {
                memset(&dp[k], 0, sizeof(pf_desc_t));
                dp[k].gate_bda = g_bda; dp[k].up_bda = u_bda; dp[k].down_bda = d_bda;
                dp[k].x_q8_bda = x_bda; dp[k].inter_bda = i_bda + k * 16ULL * 512ULL * 4ULL;
                dp[k].inter_q8_bda = iq_bda + k * 16ULL * 16ULL * sizeof(sc_block_q8_1_t);
                dp[k].out_bda = o_bda + k * 16ULL * 2048ULL * 4ULL;
                dp[k].M = 16u;
                for (uint32_t m = 0u; m < 16u; ++m) { dp[k].tok_pack[m >> 2u] |= (m & 0xFFu) << ((m & 3u) << 3u); dp[k].rw[m] = 0.25f; }
            }
            pf_pc_t pc = { desc_bda, 0ULL, 2048u, 512u };
            uint32_t sg = p.subgroup_size ? p.subgroup_size : 32u;
            uint32_t gx = (stg == 0u) ? (512u / (256u / sg)) : (2048u / ((sg == 32u) ? 16u : (256u / sg)));
            double dt = bench_dispatch_ms(h, qp, &p, &pc, gx, cnt, 1u, 40u);
            printf("  moe_gemm_prefill Class0 stg=%u (8xM=16): %.4f ms\n", stg, dt);
            sc_vk_pipeline_destroy(&h->ctx, &p);
        }
    }

    vkDestroyQueryPool(h->ctx.device, qp, NULL);
    sc_vk_slab_free(&h->ctx, &vram);
}

int main(int argc, char **argv) {
    bool validate = true; /* always validate by default */
    bool do_bench = false;
    const char *spv_dir = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--validate") == 0) validate = true;
        else if (strcmp(argv[i], "--no-validate") == 0) validate = false;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) spv_dir = argv[++i];
    }

    harness_t h;
    memset(&h, 0, sizeof(h));
    h.spv_dir = spv_dir;

    sc_vk_config_t cfg = { .enable_validation = validate, .prefer_integrated = true };
    if (!sc_vk_init(&h.ctx, &cfg)) {
        fprintf(stderr, "FAIL: sc_vk_init\n");
        return 1;
    }
    if (validate && !h.ctx.has_validation) {
        fprintf(stderr, "FAIL: VK_LAYER_KHRONOS_validation requested but unavailable\n");
        sc_vk_destroy(&h.ctx);
        return 1;
    }

    printf("=== Scoria Phase 3 Vulkan Kernel Accuracy & Validation Suite ===\n");
    printf("Device: %s | Validation: %s | dot4x8=%d\n",
           h.ctx.device_name, h.ctx.has_validation ? "ENABLED" : "DISABLED",
           (int)h.ctx.has_dot_4x8_signed);

    if (!sc_vk_slab_alloc(&h.ctx, 128ULL * 1024ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &h.arena) ||
        !sc_vk_cmd_alloc_one(&h.ctx, false, &h.cmd)) {
        fprintf(stderr, "FAIL: arena/cmd alloc\n");
        sc_vk_destroy(&h.ctx);
        return 1;
    }

    test_quantize_and_matvecs(&h);
    test_moe_swiglu(&h);
    test_hc_mix_combine(&h);
    test_deltanet_step(&h);
    test_qsa_indexer_and_attn(&h);
    test_ple_engram(&h);
    test_moe_router_and_rmsnorm_rope(&h);
    test_p6_fast_kernels(&h);
    if (do_bench) run_p6_bench(&h);

    sc_vk_cmd_free_one(&h.ctx, false, h.cmd);
    sc_vk_slab_free(&h.ctx, &h.arena);

    uint32_t verr = h.ctx.validation_errors;
    uint32_t vwarn = h.ctx.validation_warnings;
    sc_vk_destroy(&h.ctx);

    printf("\n=== Summary: %d PASSED, %d FAILED | Validation: errors=%u warnings=%u ===\n",
           h.n_pass, h.n_fail, verr, vwarn);
    return (h.n_fail == 0 && verr == 0 && vwarn == 0) ? 0 : 1;
}
