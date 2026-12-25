#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "scoria_types.h"
#include "scoria_vk.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t a_bda, b_bda, s_bda, out_bda;
    uint32_t K, N, flags;
    float    scale;
} pc_matvec_exl3_t;

typedef struct {
    uint64_t desc_bda;
    uint32_t hidden, ff_dim, flags, pad0;
} pc_moe_exl3_t;

typedef struct {
    uint64_t desc_bda;
    uint32_t hidden, ff_dim, t0, pad0;
} pc_moe_pf_exl3_t;

typedef struct {
    uint64_t y_bda, r_bda;
    uint32_t D, M;
    float    scale;
    uint32_t pad0;
} pc_writer_overlay_t;

typedef struct {
    uint64_t exp_bda, x_bda, xh_g_bda, xh_u_bda, xh_d_bda, gate_bda, up_bda, out_bda;
    uint32_t M, b2_gu, b2_dn, pad0;
    float    rw[4];
} exl3_moe_desc_t;

typedef struct {
    uint64_t exp_bda, x_bda, a_rec_g_bda, a_rec_u_bda, gate_bda, up_bda, out_bda, rw_bda;
    uint32_t M, b2_gu, b2_dn, a_stride, tok_off, tok_pack[4], pad0, pad1, pad2;
} exl3_pf_desc_t;

static uint32_t rng_state = 0x13579BDFu;
static uint32_t rng_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}
static float rng_f32(void) {
    return ((float)(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t r = (m + 0x1000u) >> 13;
    if (r == 0x400u) { r = 0; ++e; if (e >= 31) return (uint16_t)(s | 0x7C00u); }
    return (uint16_t)(s | ((uint32_t)e << 10) | r);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0u) {
        if (m == 0u) out = s;
        else { e = 1u; while ((m & 0x400u) == 0u) { m <<= 1; --e; } m &= 0x3FFu; out = s | ((e + 127u - 15u) << 23) | (m << 13); }
    } else if (e == 31u) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e + 127u - 15u) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4);
    return f;
}

static double mul1_decode_f64(uint16_t idx) {
    uint32_t x = (uint32_t)idx * 0x83DCD12Du;
    uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
    double h = (double)(1024u + bsum);
    return (double)f16_to_f32(f32_to_f16((float)(h * (double)f16_to_f32(0x1EEEu) + (double)f16_to_f32(0xC931u))));
}

static void had128_f64(double *v) {
    for (int d = 1; d < 128; d <<= 1)
        for (int i = 0; i < 128; i += 2 * d)
            for (int j = 0; j < d; ++j) {
                double a = v[i + j], b = v[i + j + d];
                v[i + j] = a + b; v[i + j + d] = a - b;
            }
    const double inv = 1.0 / sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

static uint16_t extract_window_ring(const uint32_t *tile_u32, uint32_t bits2, uint32_t ring_pos) {
    uint32_t R = 128u * bits2, S = 0u;
    if ((bits2 & 1u) == 0u) S = (ring_pos + 1u) * (bits2 >> 1u);
    else {
        uint32_t ka = bits2 >> 1u;
        for (uint32_t i = 0u; i <= ring_pos; ++i) S += ka + ((0xAAAAu >> (i & 15u)) & 1u);
    }
    uint32_t w = 0u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        uint32_t p = (S + R - 16u + b) % R;
        w = (w << 1u) | ((tile_u32[p >> 5u] >> (31u - (p & 31u))) & 1u);
    }
    return (uint16_t)w;
}

static void cpu_exl3_linear_ref(
    const float *x, const uint32_t *trellis, const uint16_t *suh, const uint16_t *svh,
    uint32_t M, uint32_t K, uint32_t N, uint32_t bits2, float *out
) {
    uint32_t KT = K / 16u, NT = N / 16u, tile_u32 = 4u * bits2;
    double *xh = (double *)malloc((size_t)K * sizeof(double));
    double *u  = (double *)malloc((size_t)N * sizeof(double));
    for (uint32_t tm = 0u; tm < M; ++tm) {
        for (uint32_t k = 0u; k < K; ++k) xh[k] = (double)x[tm * K + k] * (double)f16_to_f32(suh[k]);
        for (uint32_t k = 0u; k < K; k += 128u) had128_f64(xh + k);
        memset(u, 0, (size_t)N * sizeof(double));
        for (uint32_t kt = 0u; kt < KT; ++kt)
            for (uint32_t nt = 0u; nt < NT; ++nt) {
                const uint32_t *tile = trellis + (size_t)(kt * NT + nt) * tile_u32;
                for (uint32_t lane = 0u; lane < 32u; ++lane)
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint32_t rp = lane * 8u + j;
                        uint32_t r  = (lane & 3u) * 2u + (j & 1u) + ((j & 2u) ? 8u : 0u);
                        uint32_t c  = (lane >> 2u) + ((j & 4u) ? 8u : 0u);
                        u[nt * 16u + c] += xh[kt * 16u + r] * mul1_decode_f64(extract_window_ring(tile, bits2, rp));
                    }
            }
        for (uint32_t n = 0u; n < N; n += 128u) had128_f64(u + n);
        for (uint32_t n = 0u; n < N; ++n) out[tm * N + n] = (float)(u[n] * (double)f16_to_f32(svh[n]));
    }
    free(xh); free(u);
}

static void cpu_exl3_expert_ref(
    const float *x, const uint8_t *blob, uint32_t M, uint32_t H, uint32_t F,
    uint32_t b2_gu, uint32_t b2_dn, const float *rw, float *out
) {
    uint64_t sz_gu = (uint64_t)(H / 16u) * (F / 16u) * b2_gu * 16ull;
    const uint16_t *g_suh = (const uint16_t *)(blob + 0u);
    const uint16_t *g_svh = (const uint16_t *)(blob + 4096u);
    const uint16_t *u_suh = (const uint16_t *)(blob + 5120u);
    const uint16_t *u_svh = (const uint16_t *)(blob + 9216u);
    const uint16_t *d_suh = (const uint16_t *)(blob + 10240u);
    const uint16_t *d_svh = (const uint16_t *)(blob + 11264u);
    const uint32_t *g_tr  = (const uint32_t *)(blob + 16384u);
    const uint32_t *u_tr  = (const uint32_t *)(blob + 16384u + sz_gu);
    const uint32_t *d_tr  = (const uint32_t *)(blob + 16384u + 2u * sz_gu);
    float *g = (float *)malloc((size_t)M * F * sizeof(float));
    float *u = (float *)malloc((size_t)M * F * sizeof(float));
    float *s = (float *)malloc((size_t)M * F * sizeof(float));
    cpu_exl3_linear_ref(x, g_tr, g_suh, g_svh, M, H, F, b2_gu, g);
    cpu_exl3_linear_ref(x, u_tr, u_suh, u_svh, M, H, F, b2_gu, u);
    for (uint32_t i = 0u; i < M * F; ++i) {
        double gv = (double)g[i];
        s[i] = (float)((gv / (1.0 + exp(-gv))) * (double)u[i]);
    }
    cpu_exl3_linear_ref(s, d_tr, d_suh, d_svh, M, F, H, b2_dn, out);
    if (rw) {
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t j = 0u; j < H; ++j)
                out[m * H + j] *= rw[m];
    }
    free(g); free(u); free(s);
}

static bool submit_and_wait(sc_vk_ctx_t *ctx, VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkSemaphore sem = VK_NULL_HANDLE;
    if (!sc_vk_timeline_create(ctx, 0, &sem)) return false;
    bool ok = sc_vk_submit_timeline(ctx, false, cmd, VK_NULL_HANDLE, 0, sem, 1) &&
              sc_vk_timeline_wait(ctx, sem, 1, UINT64_MAX);
    sc_vk_timeline_destroy(ctx, sem);
    return ok;
}

static void fill_rand_f16(uint16_t *p, uint32_t n, float mag) {
    for (uint32_t i = 0u; i < n; ++i) p[i] = f32_to_f16((rng_f32() >= 0.0f) ? mag : -mag);
}

static void fill_rand_u32(uint32_t *p, size_t n) {
    for (size_t i = 0u; i < n; ++i) p[i] = rng_u32();
}

static void err_metrics(const float *ref, const float *got, uint32_t n, double *out_max, double *out_rel) {
    double mx = 0.0, num = 0.0, den = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        double a = fabs(d);
        if (a > mx) mx = a;
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    *out_max = mx;
    *out_rel = (den > 0.0) ? sqrt(num / den) : 0.0;
}

int main(int argc, char **argv) {
    bool validate = false;
    const char *spv_dir = "build/spv";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--validate") == 0) validate = true;
        else spv_dir = argv[i];
    }

    sc_vk_config_t vcfg = { .enable_validation = validate, .prefer_integrated = true,
                            .global_ceiling_bytes = SC_VK_GLOBAL_CEILING_BYTES, .heap_budget_pct = 90U };
    sc_vk_ctx_t ctx;
    if (!sc_vk_init(&ctx, &vcfg)) { fprintf(stderr, "sc_vk_init failed\n"); return 1; }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    sc_vk_cmd_alloc_one(&ctx, false, &cmd);
    sc_vk_slab_t slab;
    if (!sc_vk_slab_alloc(&ctx, 32ULL * 1024ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &slab)) {
        fprintf(stderr, "slab alloc failed\n"); return 1;
    }
    uint8_t *base = (uint8_t *)slab.mapped;
    VkDeviceAddress bda = slab.bda;
    char spv[256];
    int fails = 0;

    /* 1. matvec_exl3.spv (BITS2 in {4,5,6,7,8,10,16}, K=2048, N=512, M=1..4) */
    {
        static const uint32_t b2s[7] = { 4U, 5U, 6U, 7U, 8U, 10U, 16U };
        const uint32_t K = 2048U, N = 512U, M = 4U;
        float *x = (float *)(base + 0);
        uint16_t *suh = (uint16_t *)(base + 65536);
        uint16_t *svh = (uint16_t *)(base + 73728);
        float *y  = (float *)(base + 147456);
        uint32_t *tr = (uint32_t *)(base + 262144);
        float *ref = (float *)malloc((size_t)M * N * sizeof(float));
        for (uint32_t i = 0U; i < M * K; ++i) x[i] = rng_f32() * 0.2f;
        fill_rand_f16(suh, K, 0.05f); fill_rand_f16(svh, N, 0.50f);
        snprintf(spv, sizeof(spv), "%s/matvec_exl3.spv", spv_dir);
        for (uint32_t bi = 0U; bi < 7U; ++bi) {
            uint32_t b2 = b2s[bi];
            fill_rand_u32(tr, (size_t)(K / 16U) * (N / 16U) * 4U * b2);
            VkSpecializationMapEntry e[4] = { {0,0,4},{1,4,4},{2,8,4},{3,12,4} };
            uint32_t v0[4] = { 0U, b2, M, 1U }, v1[4] = { 1U, b2, M, 1U };
            VkSpecializationInfo s0 = { 4, e, sizeof(v0), v0 }, s1 = { 4, e, sizeof(v1), v1 };
            sc_vk_pipeline_t p0, p1;
            if (!sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_matvec_exl3_t), 32U, &s0, &p0) ||
                !sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_matvec_exl3_t), 32U, &s1, &p1)) {
                fprintf(stderr, "FAIL load matvec_exl3 b2=%u\n", b2); fails++; continue;
            }
            vkResetCommandBuffer(cmd, 0); sc_vk_cmd_begin_one_time(cmd);
            pc_matvec_exl3_t pc0 = { bda + 0, 0, bda + 65536, bda + 81920, K, M, 0, 1.0f };
            sc_vk_cmd_dispatch(cmd, &p0, &pc0, M, K / 512U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            pc_matvec_exl3_t pc1 = { bda + 262144, bda + 81920, bda + 73728, bda + 147456, K, N, 0, 1.0f };
            sc_vk_cmd_dispatch(cmd, &p1, &pc1, N / 128U, 1U, 1U);
            submit_and_wait(&ctx, cmd);
            cpu_exl3_linear_ref(x, tr, suh, svh, M, K, N, b2, ref);
            double mx = 0.0, rel = 0.0;
            err_metrics(ref, y, M * N, &mx, &rel);
            bool ok = (mx < 1e-4 && rel < 1e-4);
            printf("[matvec_exl3] b2=%2u M=%u max_abs=%.3e rel=%.3e %s\n", b2, M, mx, rel, ok ? "PASS" : "FAIL");
            if (!ok) fails++;
            sc_vk_pipeline_destroy(&ctx, &p0);
            sc_vk_pipeline_destroy(&ctx, &p1);
        }
        free(ref);
    }

    /* 2. moe_expert_exl3.spv (mixed-K, M=1..4 + pad0 gather) */
    {
        const uint32_t H = 2048U, F = 512U;
        static const uint32_t bgu[3] = { 4U, 7U, 10U };
        static const uint32_t bdn[3] = { 5U, 6U, 8U };
        uint8_t *x_pool = base + 0x200000;
        uint8_t *blob   = base + 0x280000;
        uint8_t *out_b  = base + 0x800000;
        exl3_moe_desc_t *desc = (exl3_moe_desc_t *)(base + 0x880000);
        float *ref = (float *)malloc(4U * H * sizeof(float));
        float *xg  = (float *)malloc(4U * H * sizeof(float));
        for (uint32_t i = 0U; i < 8U * H; ++i) ((float *)x_pool)[i] = rng_f32() * 0.2f;
        snprintf(spv, sizeof(spv), "%s/moe_expert_exl3.spv", spv_dir);
        VkSpecializationMapEntry e[4] = { {0,0,4},{1,4,4},{2,8,4},{3,12,4} };
        uint32_t xf0[4] = {0,6,1,1}, xf1[4] = {1,6,1,1};
        VkSpecializationInfo sxf0 = {4,e,16,xf0}, sxf1 = {4,e,16,xf1};
        sc_vk_pipeline_t pxf0, pxf1;
        sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_exl3_t), 32U, &sxf0, &pxf0);
        sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_exl3_t), 32U, &sxf1, &pxf1);
        for (uint32_t c = 0U; c < 3U; ++c) {
            uint32_t bg = bgu[c], bd = bdn[c], M = (c == 0U) ? 1U : ((c == 1U) ? 2U : 4U);
            uint32_t sz_gu = bg * 65536U, sz_dn = bd * 65536U;
            fill_rand_f16((uint16_t *)(blob + 0), H, 0.05f); fill_rand_f16((uint16_t *)(blob + 4096), F, 0.50f);
            fill_rand_f16((uint16_t *)(blob + 5120), H, 0.05f); fill_rand_f16((uint16_t *)(blob + 9216), F, 0.50f);
            fill_rand_f16((uint16_t *)(blob + 10240), F, 0.05f); fill_rand_f16((uint16_t *)(blob + 11264), H, 0.50f);
            fill_rand_u32((uint32_t *)(blob + 16384), (2ULL * sz_gu + sz_dn) / 4ULL);
            uint32_t idxs[4] = { 0U, 2U, 5U, 7U };
            uint32_t pad0 = 0U;
            for (uint32_t m = 0U; m < M; ++m) {
                pad0 |= ((idxs[m] + 1U) & 0xFFU) << (m * 8U);
                memcpy(xg + (size_t)m * H, (float *)x_pool + (size_t)idxs[m] * H, H * sizeof(float));
            }
            float rws[4] = { 0.45f, 0.25f, 0.20f, 0.10f };
            *desc = (exl3_moe_desc_t){
                .exp_bda = bda + 0x280000, .x_bda = bda + 0x200000,
                .xh_g_bda = bda + 0x600000, .xh_u_bda = bda + 0x610000, .xh_d_bda = bda + 0x620000,
                .gate_bda = bda + 0x630000, .up_bda = bda + 0x640000, .out_bda = bda + 0x800000,
                .M = M, .b2_gu = bg, .b2_dn = bd, .pad0 = pad0,
                .rw = { rws[0], rws[1], rws[2], rws[3] }
            };
            uint32_t vg[4] = {2,bg,M,1}, vd[4] = {3,bd,M,1};
            VkSpecializationInfo sg = {4,e,16,vg}, sd = {4,e,16,vd};
            sc_vk_pipeline_t pg, pd;
            sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_exl3_t), 32U, &sg, &pg);
            sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_exl3_t), 32U, &sd, &pd);
            pc_moe_exl3_t pc = { bda + 0x880000, H, F, 0U, 0U };
            vkResetCommandBuffer(cmd, 0); sc_vk_cmd_begin_one_time(cmd);
            sc_vk_cmd_dispatch(cmd, &pxf0, &pc, M, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            sc_vk_cmd_dispatch(cmd, &pg, &pc, F / 128U, 1U, 2U);
            sc_vk_cmd_barrier_compute(cmd);
            sc_vk_cmd_dispatch(cmd, &pxf1, &pc, M, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            sc_vk_cmd_dispatch(cmd, &pd, &pc, H / 128U, 1U, 1U);
            submit_and_wait(&ctx, cmd);
            cpu_exl3_expert_ref(xg, blob, M, H, F, bg, bd, rws, ref);
            double mx = 0.0, rel = 0.0;
            err_metrics(ref, (float *)out_b, M * H, &mx, &rel);
            bool ok = (mx < 1e-4 && rel < 2e-4);
            printf("[moe_expert_exl3] gu=%2u dn=%2u M=%u max_abs=%.3e rel=%.3e %s\n", bg, bd, M, mx, rel, ok ? "PASS" : "FAIL");
            if (!ok) fails++;
            sc_vk_pipeline_destroy(&ctx, &pg); sc_vk_pipeline_destroy(&ctx, &pd);
        }
        sc_vk_pipeline_destroy(&ctx, &pxf0); sc_vk_pipeline_destroy(&ctx, &pxf1);
        free(ref); free(xg);
    }

    /* 3. moe_gemm_prefill_exl3.spv (M=16, tok_off=1, all 6 bitrates) */
    {
        const uint32_t H = 2048U, F = 512U, M = 16U;
        static const uint32_t b2s[6] = { 4U, 5U, 6U, 7U, 8U, 10U };
        uint32_t a_gu = (16U + H + 15U) & ~15U, a_dn = (16U + F + 15U) & ~15U;
        uint8_t *x_pool = base + 0x900000;
        uint8_t *blob   = base + 0xA00000;
        uint8_t *out_b  = base + 0x1000000;
        float   *rw_b   = (float *)(base + 0x1100000);
        exl3_pf_desc_t *d0 = (exl3_pf_desc_t *)(base + 0x1101000);
        exl3_pf_desc_t *d1 = (exl3_pf_desc_t *)(base + 0x1102000);
        float *xg = (float *)malloc((size_t)M * H * sizeof(float));
        float *ref = (float *)malloc((size_t)M * H * sizeof(float));
        for (uint32_t i = 0U; i < 32U * H; ++i) ((float *)x_pool)[i] = rng_f32() * 0.2f;
        uint32_t tpk[4] = { 0 };
        for (uint32_t m = 0U; m < M; ++m) {
            uint32_t src = m * 2U;
            tpk[m >> 2U] |= (src & 0xFFU) << ((m & 3U) * 8U);
            rw_b[m] = 0.05f + 0.01f * (float)m;
            memcpy(xg + (size_t)m * H, (float *)x_pool + (size_t)src * H, H * sizeof(float));
        }
        snprintf(spv, sizeof(spv), "%s/moe_gemm_prefill_exl3.spv", spv_dir);
        VkSpecializationMapEntry e[3] = { {0,0,4},{1,4,4},{2,8,4} };
        uint32_t qv0[3] = {0,6,0}, qv1[3] = {0,6,1};
        VkSpecializationInfo sq0 = {3,e,12,qv0}, sq1 = {3,e,12,qv1};
        sc_vk_pipeline_t pq0, pq1;
        sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sq0, &pq0);
        sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sq1, &pq1);
        for (uint32_t bi = 0U; bi < 6U; ++bi) {
            uint32_t b2 = b2s[bi];
            uint32_t sz_gu = b2 * 65536U, sz_dn = b2 * 65536U;
            fill_rand_f16((uint16_t *)(blob + 0), H, 0.05f); fill_rand_f16((uint16_t *)(blob + 4096), F, 0.50f);
            fill_rand_f16((uint16_t *)(blob + 5120), H, 0.05f); fill_rand_f16((uint16_t *)(blob + 9216), F, 0.50f);
            fill_rand_f16((uint16_t *)(blob + 10240), F, 0.05f); fill_rand_f16((uint16_t *)(blob + 11264), H, 0.50f);
            fill_rand_u32((uint32_t *)(blob + 16384), (2ULL * sz_gu + sz_dn) / 4ULL);
            memset(d0, 0, sizeof(*d0)); memset(d1, 0, sizeof(*d1));
            d0->exp_bda = bda + 0xA00000; d0->x_bda = bda + 0x900000;
            d0->a_rec_g_bda = bda + 0xD00000; d0->a_rec_u_bda = bda + 0xD00000 + 16ULL * a_gu;
            d0->gate_bda = bda + 0xD20000; d0->up_bda = bda + 0xD30000;
            d0->out_bda = bda + 0x1000000; d0->rw_bda = bda + 0x1100000;
            d0->M = M; d0->b2_gu = b2; d0->b2_dn = b2; d0->a_stride = a_gu; d0->tok_off = 1U;
            memcpy(d0->tok_pack, tpk, sizeof(tpk));
            *d1 = *d0; d1->a_rec_g_bda = bda + 0xD10000; d1->a_rec_u_bda = 0ULL; d1->a_stride = a_dn; d1->tok_off = 0U;
            uint32_t g0[3] = {1,b2,0}, g1[3] = {1,b2,1};
            VkSpecializationInfo sg0 = {3,e,12,g0}, sg1 = {3,e,12,g1};
            sc_vk_pipeline_t pg0, pg1;
            sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sg0, &pg0);
            sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sg1, &pg1);
            pc_moe_pf_exl3_t pc0 = { bda + 0x1101000, H, F, 0U, 0U }, pc1 = { bda + 0x1102000, H, F, 0U, 0U };
            vkResetCommandBuffer(cmd, 0); sc_vk_cmd_begin_one_time(cmd);
            sc_vk_cmd_dispatch(cmd, &pq0, &pc0, M, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            sc_vk_cmd_dispatch(cmd, &pg0, &pc0, F / 128U, 1U, 2U);
            sc_vk_cmd_barrier_compute(cmd);
            sc_vk_cmd_dispatch(cmd, &pq1, &pc1, M, 1U, 1U);
            sc_vk_cmd_barrier_compute(cmd);
            sc_vk_cmd_dispatch(cmd, &pg1, &pc1, H / 128U, 1U, 1U);
            submit_and_wait(&ctx, cmd);
            cpu_exl3_expert_ref(xg, blob, M, H, F, b2, b2, rw_b, ref);
            double mx = 0.0, rel = 0.0;
            err_metrics(ref, (float *)out_b, M * H, &mx, &rel);
            bool ok = (rel < 2e-2);
            printf("[moe_pf_exl3]     b2=%2u M=%u max_abs=%.3e rel_rmse=%.3e %s\n", b2, M, mx, rel, ok ? "PASS" : "FAIL");
            if (!ok) fails++;
            sc_vk_pipeline_destroy(&ctx, &pg0); sc_vk_pipeline_destroy(&ctx, &pg1);
        }
        sc_vk_pipeline_destroy(&ctx, &pq0); sc_vk_pipeline_destroy(&ctx, &pq1);
        free(xg); free(ref);
    }

    /* 3b. moe_gemm_prefill_exl3.spv TM_CFG=64 (M=64 & M=47, tok_off=2, all 6 bitrates) */
    {
        const uint32_t H = 2048U, F = 512U;
        static const uint32_t b2s[6] = { 4U, 5U, 6U, 7U, 8U, 10U };
        static const uint32_t ms[2]  = { 64U, 47U };
        uint32_t a_gu = (16U + H + 15U) & ~15U, a_dn = (16U + F + 15U) & ~15U;
        uint8_t *x_pool = base + 0x900000;
        uint8_t *blob   = base + 0xB00000;
        uint8_t *out_b  = base + 0x1000000;
        float   *rw_b   = (float *)(base + 0x1100000);
        uint32_t *tidx  = (uint32_t *)(base + 0x1100800);
        exl3_pf_desc_t *d0 = (exl3_pf_desc_t *)(base + 0x1101000);
        exl3_pf_desc_t *d1 = (exl3_pf_desc_t *)(base + 0x1102000);
        float *xg  = (float *)malloc(64U * H * sizeof(float));
        float *ref = (float *)malloc(64U * H * sizeof(float));
        for (uint32_t i = 0U; i < 256U * H; ++i) ((float *)x_pool)[i] = rng_f32() * 0.2f;
        snprintf(spv, sizeof(spv), "%s/moe_gemm_prefill_exl3.spv", spv_dir);
        VkSpecializationMapEntry e3[3] = { {0,0,4},{1,4,4},{2,8,4} };
        VkSpecializationMapEntry e4[4] = { {0,0,4},{1,4,4},{2,8,4},{3,12,4} };
        uint32_t qv0[3] = {0,6,0}, qv1[3] = {0,6,1};
        VkSpecializationInfo sq0 = {3,e3,12,qv0}, sq1 = {3,e3,12,qv1};
        sc_vk_pipeline_t pq0, pq1;
        sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sq0, &pq0);
        sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sq1, &pq1);
        for (uint32_t mi = 0U; mi < 2U; ++mi) {
            uint32_t M = ms[mi];
            for (uint32_t m = 0U; m < M; ++m) {
                uint32_t src = (m * 3U + 5U) & 255U;
                tidx[m] = src;
                rw_b[m] = 0.04f + 0.007f * (float)m;
                memcpy(xg + (size_t)m * H, (float *)x_pool + (size_t)src * H, H * sizeof(float));
            }
            for (uint32_t bi = 0U; bi < 6U; ++bi) {
                uint32_t b2 = b2s[bi];
                uint32_t sz_gu = b2 * 65536U, sz_dn = b2 * 65536U;
                fill_rand_f16((uint16_t *)(blob + 0), H, 0.05f); fill_rand_f16((uint16_t *)(blob + 4096), F, 0.50f);
                fill_rand_f16((uint16_t *)(blob + 5120), H, 0.05f); fill_rand_f16((uint16_t *)(blob + 9216), F, 0.50f);
                fill_rand_f16((uint16_t *)(blob + 10240), F, 0.05f); fill_rand_f16((uint16_t *)(blob + 11264), H, 0.50f);
                fill_rand_u32((uint32_t *)(blob + 16384), (2ULL * sz_gu + sz_dn) / 4ULL);
                memset(d0, 0, sizeof(*d0)); memset(d1, 0, sizeof(*d1));
                uint64_t tidx_bda = bda + 0x1100800ULL;
                d0->exp_bda = bda + 0xB00000; d0->x_bda = bda + 0x900000;
                d0->a_rec_g_bda = bda + 0xD80000; d0->a_rec_u_bda = bda + 0xD80000 + 64ULL * a_gu;
                d0->gate_bda = bda + 0xE00000; d0->up_bda = bda + 0xE40000;
                d0->out_bda = bda + 0x1000000; d0->rw_bda = bda + 0x1100000;
                d0->M = M; d0->b2_gu = b2; d0->b2_dn = b2; d0->a_stride = a_gu; d0->tok_off = 2U;
                d0->pad0 = (uint32_t)(tidx_bda & 0xFFFFFFFFULL);
                d0->pad1 = (uint32_t)(tidx_bda >> 32);
                *d1 = *d0; d1->a_rec_g_bda = bda + 0xDD0000; d1->a_rec_u_bda = 0ULL; d1->a_stride = a_dn; d1->tok_off = 0U;
                uint32_t g0[4] = {1,b2,0,64}, g1[4] = {1,b2,1,64};
                VkSpecializationInfo sg0 = {4,e4,16,g0}, sg1 = {4,e4,16,g1};
                sc_vk_pipeline_t pg0, pg1;
                sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sg0, &pg0);
                sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_moe_pf_exl3_t), 32U, &sg1, &pg1);
                pc_moe_pf_exl3_t pc0 = { bda + 0x1101000, H, F, 0U, 0U }, pc1 = { bda + 0x1102000, H, F, 0U, 0U };
                vkResetCommandBuffer(cmd, 0); sc_vk_cmd_begin_one_time(cmd);
                sc_vk_cmd_dispatch(cmd, &pq0, &pc0, M, 1U, 1U);
                sc_vk_cmd_barrier_compute(cmd);
                sc_vk_cmd_dispatch(cmd, &pg0, &pc0, F / 128U, 1U, 2U);
                sc_vk_cmd_barrier_compute(cmd);
                sc_vk_cmd_dispatch(cmd, &pq1, &pc1, M, 1U, 1U);
                sc_vk_cmd_barrier_compute(cmd);
                sc_vk_cmd_dispatch(cmd, &pg1, &pc1, H / 128U, 1U, 1U);
                submit_and_wait(&ctx, cmd);
                cpu_exl3_expert_ref(xg, blob, M, H, F, b2, b2, rw_b, ref);
                double mx = 0.0, rel = 0.0;
                err_metrics(ref, (float *)out_b, M * H, &mx, &rel);
                bool ok = (rel < 2e-2);
                printf("[moe_pf_exl3_64]  b2=%2u M=%u max_abs=%.3e rel_rmse=%.3e %s\n", b2, M, mx, rel, ok ? "PASS" : "FAIL");
                if (!ok) fails++;
                sc_vk_pipeline_destroy(&ctx, &pg0); sc_vk_pipeline_destroy(&ctx, &pg1);
            }
        }
        sc_vk_pipeline_destroy(&ctx, &pq0); sc_vk_pipeline_destroy(&ctx, &pq1);
        free(xg); free(ref);
    }

    /* 4. writer_overlay.spv (D=2048, M=4, scale=1.8) */
    {
        const uint32_t D = 2048U, M = 4U;
        const float scale = 1.8f;
        float *y = (float *)(base + 0x1200000);
        float *r = (float *)(base + 0x1210000);
        float *ref = (float *)malloc((size_t)M * D * sizeof(float));
        double norm2 = 0.0;
        for (uint32_t i = 0U; i < D; ++i) { r[i] = rng_f32(); norm2 += (double)r[i] * r[i]; }
        double invn = 1.0 / sqrt(norm2);
        for (uint32_t i = 0U; i < D; ++i) r[i] = (float)((double)r[i] * invn);
        for (uint32_t m = 0U; m < M; ++m) {
            double dot = 0.0;
            for (uint32_t i = 0U; i < D; ++i) { y[m * D + i] = rng_f32(); dot += (double)y[m * D + i] * r[i]; }
            double a = (double)scale * dot;
            for (uint32_t i = 0U; i < D; ++i) ref[m * D + i] = (float)((double)y[m * D + i] - a * r[i]);
        }
        snprintf(spv, sizeof(spv), "%s/writer_overlay.spv", spv_dir);
        sc_vk_pipeline_t po;
        sc_vk_pipeline_create_file(&ctx, spv, sizeof(pc_writer_overlay_t), 32U, NULL, &po);
        pc_writer_overlay_t pc = { bda + 0x1200000, bda + 0x1210000, D, M, scale, 0U };
        vkResetCommandBuffer(cmd, 0); sc_vk_cmd_begin_one_time(cmd);
        sc_vk_cmd_dispatch(cmd, &po, &pc, M, 1U, 1U);
        submit_and_wait(&ctx, cmd);
        double mx = 0.0, rel = 0.0;
        err_metrics(ref, y, M * D, &mx, &rel);
        bool ok = (mx < 1e-6);
        printf("[writer_overlay]  D=%u M=%u max_abs=%.3e rel=%.3e %s\n", D, M, mx, rel, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        sc_vk_pipeline_destroy(&ctx, &po);
        free(ref);
    }

    printf("vk_val=%u/%u\n", (unsigned)ctx.validation_errors, (unsigned)ctx.validation_warnings);
    if (validate && (ctx.validation_errors != 0U || ctx.validation_warnings != 0U)) fails++;

    sc_vk_slab_free(&ctx, &slab);
    sc_vk_cmd_free_one(&ctx, false, cmd);
    sc_vk_destroy(&ctx);
    printf("test_exl3_vk: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
