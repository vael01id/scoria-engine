#define WIN32_LEAN_AND_MEAN
#include "scoria_gguf.h"
#include "scoria_io.h"
#include "scoria_quant.h"
#include "scoria_requant.h"
#ifdef SCORIA_HAS_VK
#include "scoria_vk.h"
#endif

#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL %s:%d] ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fails++; \
    } \
} while (0)

static double now_sec(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static uint64_t g_rng = 0xCAFEBABE1337BEEFULL;
static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static float rng_weight(float sigma) {
    double u1 = ((double)(rng_u32() & 0x00FFFFFFU) + 1.0) / 16777217.0;
    double u2 = ((double)(rng_u32() & 0x00FFFFFFU)) / 16777216.0;
    double z  = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
    float  w  = (float)(z * (double)sigma);
    if ((rng_u32() & 1023U) == 0U) w *= 3.5f;
    return w;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static void quantize_iq4_xs_ref(const float *src, sc_block_iq4_xs_t *dst, size_t n) {
    const size_t nb = n / 256U;
    for (size_t i = 0; i < nb; ++i) {
        const float *xb = src + i * 256U;
        float amax_all = 0.0f;
        for (size_t k = 0; k < 256U; ++k) {
            float a = fabsf(xb[k]);
            if (a > amax_all) amax_all = a;
        }
        float d = (amax_all > 0.0f) ? (amax_all / (127.0f * 31.0f)) : 0.0f;
        dst[i].d = sc_fp32_to_fp16(d);
        float d_act = sc_fp16_to_fp32(dst[i].d);
        dst[i].scales_h = 0U;
        memset(dst[i].scales_l, 0, 4U);
        for (int ib = 0; ib < 8; ++ib) {
            const float *xs = xb + ib * 32;
            float s_amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = fabsf(xs[j]);
                if (a > s_amax) s_amax = a;
            }
            int ls = (d_act > 0.0f) ? (int)floorf(s_amax / (d_act * 127.0f) + 0.5f) + 32 : 32;
            if (ls < 33 && s_amax > 0.0f) ls = 33;
            if (ls > 63) ls = 63;
            dst[i].scales_l[ib / 2] |= (uint8_t)((ls & 0x0F) << (4 * (ib & 1)));
            dst[i].scales_h         |= (uint16_t)(((ls >> 4) & 3) << (2 * ib));
            float dl = d_act * (float)(ls - 32);
            uint8_t *qs = dst[i].qs + ib * 16;
            for (int j = 0; j < 16; ++j) {
                int best0 = 0, best1 = 0;
                float bd0 = 1e30f, bd1 = 1e30f;
                for (int q = 0; q < 16; ++q) {
                    float v = dl * (float)sc_kvalues_iq4nl[q];
                    float e0 = fabsf(xs[j] - v);
                    float e1 = fabsf(xs[j + 16] - v);
                    if (e0 < bd0) { bd0 = e0; best0 = q; }
                    if (e1 < bd1) { bd1 = e1; best1 = q; }
                }
                qs[j] = (uint8_t)(best0 | (best1 << 4));
            }
        }
    }
}

static void test_q2k_traits_and_edges(void) {
    const size_t q2_blk_sz = sizeof(sc_block_q2_k_t);
    CHECK(q2_blk_sz == 84U, "sizeof(sc_block_q2_k_t)=%zu", q2_blk_sz);
    sc_type_traits_t tr = sc_ggml_type_traits(SC_TYPE_Q2_K);
    CHECK(tr.block_size == 256U && tr.type_size == 84U && strcmp(tr.name, "Q2_K") == 0,
          "Q2_K traits invalid (%u, %u, %s)", tr.block_size, tr.type_size, tr.name);
    CHECK(sc_quant_row_bytes(SC_TYPE_Q2_K, 2048U) == 672U, "Q2_K 2048 row bytes mismatch");
    CHECK(sc_requant_output_bytes(SC_TYPE_Q2_K, 512ULL, 2048ULL) == 344064ULL, "Q2_K proj bytes mismatch");

    /* Invalid arg guards */
    uint8_t dummy[256] = {0};
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_Q4_K, NULL, dummy, 256ULL, 1U) < 0, "NULL src must fail");
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_Q4_K, dummy, NULL, 256ULL, 1U) < 0, "NULL dst must fail");
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_Q4_K, dummy, dummy, 128ULL, 1U) < 0, "non-256 must fail");
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_Q4_1, dummy, dummy, 256ULL, 1U) < 0, "unsupported src_type must fail");

    /* Edge rows: all-zero, const negative (-0.25), const positive (+0.50) */
    const uint64_t n_rows = 4ULL, row_elems = 2048ULL, n_tot = n_rows * row_elems;
    float *f_in = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_dq = (float *)malloc((size_t)n_tot * sizeof(float));
    sc_block_q2_k_t *q2_1t = (sc_block_q2_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q2_K, n_rows, row_elems));
    sc_block_q2_k_t *q2_mt = (sc_block_q2_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q2_K, n_rows, row_elems));
    for (uint64_t c = 0; c < row_elems; ++c) {
        f_in[0 * row_elems + c] = 0.0f;
        f_in[1 * row_elems + c] = -0.25f;
        f_in[2 * row_elems + c] = +0.50f;
        f_in[3 * row_elems + c] = rng_weight(0.05f);
    }
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_F32, f_in, q2_1t, n_tot, 1U) == 0, "F32->Q2_K 1T failed");
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_F32, f_in, q2_mt, n_tot, 4U) == 0, "F32->Q2_K MT failed");
    CHECK(memcmp(q2_1t, q2_mt, (size_t)sc_requant_output_bytes(SC_TYPE_Q2_K, n_rows, row_elems)) == 0,
          "Q2_K 1T vs MT mismatch!");

    sc_dequant_row_q2_k(q2_mt, f_dq, (size_t)n_tot);
    for (uint64_t c = 0; c < row_elems; ++c) {
        CHECK(f_dq[0 * row_elems + c] == 0.0f, "zero row drifted");
        CHECK(fabsf(f_dq[1 * row_elems + c] - (-0.25f)) < 1e-2f, "const neg drifted: %g", f_dq[1 * row_elems + c]);
        CHECK(fabsf(f_dq[2 * row_elems + c] - (+0.50f)) < 2e-2f, "const pos drifted: %g", f_dq[2 * row_elems + c]);
    }
    for (size_t i = 0; i < (size_t)n_tot; ++i) {
        CHECK(isfinite(f_dq[i]), "non-finite dequant at %zu", i);
    }
    printf("PASS: Q2_K traits, edge rows, invalid arg guards, 1T==MT bit-exactness\n");
    free(f_in); free(f_dq); free(q2_1t); free(q2_mt);
}

static void test_q2k_all_source_types(void) {
    const uint64_t n_rows    = 256ULL;
    const uint64_t row_elems = 2048ULL;
    const uint64_t n_tot     = n_rows * row_elems;
    const size_t   q2_bytes  = (size_t)sc_requant_output_bytes(SC_TYPE_Q2_K, n_rows, row_elems);

    float *f_ref  = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_src  = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_q2   = (float *)malloc((size_t)n_tot * sizeof(float));
    float *x_vec  = (float *)malloc((size_t)row_elems * sizeof(float));
    sc_block_q8_0_t   *q8  = (sc_block_q8_0_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q8_0, n_rows, row_elems));
    sc_block_q4_k_t   *q4  = (sc_block_q4_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q4_K, n_rows, row_elems));
    sc_block_q5_k_t   *q5  = (sc_block_q5_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q5_K, n_rows, row_elems));
    sc_block_iq4_xs_t *iq4 = (sc_block_iq4_xs_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_IQ4_XS, n_rows, row_elems));
    sc_block_q2_k_t   *q2  = (sc_block_q2_k_t *)malloc(q2_bytes);

    for (uint64_t r = 0; r < n_rows; ++r) {
        float sig = (r & 1U) ? 0.03f : 0.08f;
        for (uint64_t c = 0; c < row_elems; ++c) f_ref[r * row_elems + c] = rng_weight(sig);
        sc_quantize_row_q8_0(f_ref + r * row_elems, q8 + r * (row_elems / 32ULL), (size_t)row_elems);
    }
    for (uint64_t c = 0; c < row_elems; ++c) x_vec[c] = rng_weight(0.5f);

    CHECK(sc_requant_q8_0_to_qk_mt(q8, q4, SC_TYPE_Q4_K, n_rows, row_elems, 0U) == 0, "prep q4k");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q5, SC_TYPE_Q5_K, n_rows, row_elems, 0U) == 0, "prep q5k");
    quantize_iq4_xs_ref(f_ref, iq4, (size_t)n_tot);

    const uint32_t types[4] = { SC_TYPE_Q8_0, SC_TYPE_Q5_K, SC_TYPE_Q4_K, SC_TYPE_IQ4_XS };
    const void    *bufs[4]  = { q8, q5, q4, iq4 };
    const char    *names[4] = { "Q8_0", "Q5_K", "Q4_K", "IQ4_XS" };

    for (int ti = 0; ti < 4; ++ti) {
        sc_dequant_row(types[ti], bufs[ti], f_src, (size_t)n_tot);
        double t0 = now_sec();
        CHECK(sc_requant_to_q2_k_mt(types[ti], bufs[ti], q2, n_tot, 0U) == 0, "%s->Q2_K failed", names[ti]);
        double dt = now_sec() - t0;
        sc_dequant_row_q2_k(q2, f_q2, (size_t)n_tot);

        double w_cos = cosine_sim(f_src, f_q2, (size_t)n_tot);
        float  dot_src[256], dot_q2[256];
        const size_t src_row_b = sc_quant_row_bytes(types[ti], (size_t)row_elems);
        for (uint64_t r = 0; r < n_rows; ++r) {
            dot_src[r] = sc_vec_dot(types[ti], (const uint8_t *)bufs[ti] + r * src_row_b, x_vec, (size_t)row_elems);
            dot_q2[r]  = sc_vec_dot_q2_k_f32(q2 + r * (row_elems / 256ULL), x_vec, (size_t)row_elems);
        }
        double d_cos = cosine_sim(dot_src, dot_q2, (size_t)n_rows);
        CHECK(w_cos > 0.90, "%s->Q2_K weight cos=%.6f <= 0.90", names[ti], w_cos);
        CHECK(d_cos > 0.89, "%s->Q2_K dot cos=%.6f <= 0.89", names[ti], d_cos);
        printf("PASS: %-6s -> Q2_K | w_cos=%.5f dot_cos=%.5f | %.2f ms (%.2f M elem/s)\n",
               names[ti], w_cos, d_cos, dt * 1e3, ((double)n_tot / 1e6) / dt);
    }

    free(f_ref); free(f_src); free(f_q2); free(x_vec);
    free(q8); free(q4); free(q5); free(iq4); free(q2);
}

static bool read_file_exact(const char *path, uint64_t off, void *dst, size_t nbytes) {
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    bool ok = SetFilePointerEx(h, li, NULL, FILE_BEGIN) != 0;
    uint8_t *p = (uint8_t *)dst;
    size_t rem = nbytes;
    while (ok && rem > 0U) {
        DWORD chunk = (rem > (size_t)0x40000000U) ? 0x40000000U : (DWORD)rem;
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, NULL) || got == 0) { ok = false; break; }
        p += got; rem -= got;
    }
    CloseHandle(h);
    return ok;
}

static void verify_real_q2k_scpack(const char *s1, const char *s2, const char *ev_q2, const char *od_q2) {
    char err[256] = {0};
    sc_gguf_index_t *idx = NULL;
    CHECK(sc_gguf_load(&idx, s1, s2, false, err, sizeof(err)) == 0 && idx != NULL,
          "sc_gguf_load failed: %s", err);
    if (!idx) return;

    sc_scpack_hdr_t *hdr[2];
    const char *paths[2] = { ev_q2, od_q2 };
    uint64_t file_sizes[2] = {0, 0};
    for (uint32_t p = 0U; p < 2U; ++p) {
        hdr[p] = (sc_scpack_hdr_t *)malloc(sizeof(sc_scpack_hdr_t));
        CHECK(hdr[p] != NULL, "OOM hdr");
        CHECK(read_file_exact(paths[p], 0ULL, hdr[p], sizeof(sc_scpack_hdr_t)), "read hdr %s", paths[p]);

        WIN32_FILE_ATTRIBUTE_DATA fad;
        CHECK(GetFileAttributesExA(paths[p], GetFileExInfoStandard, &fad) != 0, "stat %s", paths[p]);
        file_sizes[p] = ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;

        CHECK(hdr[p]->magic == SC_SCPACK_MAGIC, "bad magic parity=%u", p);
        CHECK(hdr[p]->version == SC_SCPACK_VERSION_Q2K, "bad version=%u (expected 2)", hdr[p]->version);
        CHECK(hdr[p]->stripe_parity == p, "bad parity=%u", hdr[p]->stripe_parity);
        CHECK(hdr[p]->reserved[0] == (uint64_t)SC_TYPE_Q2_K, "bad reserved[0]=%llu", (unsigned long long)hdr[p]->reserved[0]);
        CHECK(hdr[p]->n_layers <= idx->hp.n_layers && hdr[p]->n_experts == idx->hp.n_experts, "dim mismatch");

        uint64_t exp_stored = 0ULL;
        for (uint32_t il = 0U; il < hdr[p]->n_layers; ++il) {
            for (uint32_t eid = 0U; eid < hdr[p]->n_experts; ++eid) {
                uint64_t off = hdr[p]->offset_table[il][eid];
                if ((eid & 1U) != p) {
                    CHECK(off == UINT64_MAX, "wrong parity entry stored at L%u E%u", il, eid);
                    continue;
                }
                CHECK(off != UINT64_MAX && off >= SC_SCPACK_DATA_OFF, "missing offset L%u E%u", il, eid);
                CHECK((off & (SC_SECTOR_SIZE - 1ULL)) == 0ULL, "unaligned offset L%u E%u", il, eid);
                uint32_t tl = hdr[p]->total_len[il][eid];
                uint64_t al = ((uint64_t)tl + SC_SECTOR_SIZE - 1ULL) & ~(SC_SECTOR_SIZE - 1ULL);
                CHECK(tl == 1032192U, "unexpected Q2_K expert len=%u at L%u E%u", tl, il, eid);
                CHECK(off + al <= file_sizes[p], "EOF overflow at L%u E%u", il, eid);
                exp_stored++;
            }
        }
        CHECK(hdr[p]->n_stored == exp_stored, "n_stored=%llu != %llu",
              (unsigned long long)hdr[p]->n_stored, (unsigned long long)exp_stored);
    }

    /* Sample Class B (L0 E0), Class A (L10 E17), Class C (L40 E255 if present) */
    const uint32_t sample_l[3] = { 0U, 10U, 40U };
    const uint32_t sample_e[3] = { 0U, 17U, 255U };
    const char *shard_paths[2] = { s1, s2 };
    float *f_orig = (float *)malloc(1048576U * sizeof(float));
    float *f_q2   = (float *)malloc(1048576U * sizeof(float));
    float *x_vec  = (float *)malloc(2048U * sizeof(float));
    for (size_t i = 0; i < 2048U; ++i) x_vec[i] = rng_weight(0.5f);

    for (int si = 0; si < 3; ++si) {
        uint32_t il = sample_l[si], eid = sample_e[si];
        if (il >= hdr[eid & 1U]->n_layers) continue;
        uint32_t par = eid & 1U;
        uint8_t *q2_exp = (uint8_t *)malloc(1032192U);
        CHECK(read_file_exact(paths[par], hdr[par]->offset_table[il][eid], q2_exp, 1032192U),
              "read q2_exp L%u E%u", il, eid);

        size_t q2_off = 0U;
        for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
            const sc_slice_loc_t *loc = &idx->expert_loc[il][eid][pr];
            uint8_t *src_raw = (uint8_t *)malloc(loc->logical_len);
            CHECK(read_file_exact(shard_paths[loc->shard_id], loc->file_off, src_raw, loc->logical_len),
                  "read orig shard L%u E%u P%u", il, eid, pr);
            sc_dequant_row(loc->ggml_type, src_raw, f_orig, 1048576U);
            sc_dequant_row_q2_k((const sc_block_q2_k_t *)(q2_exp + q2_off), f_q2, 1048576U);
            double w_cos = cosine_sim(f_orig, f_q2, 1048576U);

            const size_t row_elems = (pr == SC_EXP_DOWN) ? 512U : 2048U;
            const size_t n_rows    = 1048576U / row_elems;
            const size_t s_rb = sc_quant_row_bytes(loc->ggml_type, row_elems);
            const size_t q_rb = sc_quant_row_bytes(SC_TYPE_Q2_K, row_elems);
            float *ds = (float *)malloc(n_rows * sizeof(float));
            float *dq = (float *)malloc(n_rows * sizeof(float));
            for (size_t r = 0; r < n_rows; ++r) {
                ds[r] = sc_vec_dot(loc->ggml_type, src_raw + r * s_rb, x_vec, row_elems);
                dq[r] = sc_vec_dot_q2_k_f32((const sc_block_q2_k_t *)(q2_exp + q2_off + r * q_rb), x_vec, row_elems);
            }
            double d_cos = cosine_sim(ds, dq, n_rows);
            CHECK(w_cos > 0.89 && d_cos > 0.88, "real L%u E%u P%u cos=(%.5f, %.5f) too low!",
                  il, eid, pr, w_cos, d_cos);
            printf("REAL VERIFY L%02u E%03u P%u (%-6s): w_cos=%.5f dot_cos=%.5f\n",
                   il, eid, pr, sc_ggml_type_traits(loc->ggml_type).name, w_cos, d_cos);
            free(ds); free(dq); free(src_raw);
            q2_off += 344064U;
        }
        free(q2_exp);
    }

    free(f_orig); free(f_q2); free(x_vec);
    free(hdr[0]); free(hdr[1]);
    sc_gguf_free(idx);
    printf("PASS: Real Q2_K .scpack container & weight parity verified\n");
}

#ifdef SCORIA_HAS_VK
typedef struct { uint64_t src_bda, dst_bda; uint32_t K, M; } test_pc_q8_t;
typedef struct {
    uint64_t gate_bda, up_bda, down_bda, x_q8_bda, out_bda;
    uint32_t hidden, ff_dim, M, accum;
    float    rw[4];
} test_pc_swiglu_t;
typedef struct {
    uint64_t gate_bda, up_bda, down_bda, x_q8_bda, inter_bda, inter_q8_bda, out_bda;
    uint32_t M, pad;
    float    rw[4];
} test_exp_desc_t;
typedef struct {
    uint64_t gate_bda, up_bda, down_bda, x_q8_bda, inter_bda, inter_q8_bda, out_bda;
    uint32_t M, tok_pack[4];
    float    rw[16];
    uint32_t pad;
} test_pf_desc_t;
typedef struct { uint64_t desc_bda, cb_bda; uint32_t hidden, ff_dim; } test_pc_pf_t;

static bool resolve_test_spv(const char *name, char *out, size_t cap) {
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        char *sl = strrchr(exe, '\\');
        if (sl) {
            *sl = '\0';
            snprintf(out, cap, "%s\\spv\\%s", exe, name);
            if (GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES) return true;
        }
    }
    snprintf(out, cap, "build\\spv\\%s", name);
    return GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES;
}

static bool run_cmd_one(sc_vk_ctx_t *vk, VkCommandBuffer cmd, const sc_vk_pipeline_t *p,
                        const void *pc, uint32_t gx, uint32_t gy, uint32_t gz) {
    vkResetCommandBuffer(cmd, 0);
    if (!sc_vk_cmd_begin_one_time(cmd)) return false;
    sc_vk_cmd_dispatch(cmd, p, pc, gx, gy, gz);
    vkEndCommandBuffer(cmd);
    return sc_vk_submit_sync(vk, false, cmd);
}

static void test_q2k_gpu_shaders(void) {
    sc_vk_ctx_t vk;
    sc_vk_config_t vcfg = { .enable_validation = true, .prefer_integrated = true,
                            .global_ceiling_bytes = SC_VK_GLOBAL_CEILING_BYTES, .heap_budget_pct = 90U };
    CHECK(sc_vk_init(&vk, &vcfg), "sc_vk_init failed");
    sc_vk_slab_t arena;
    CHECK(sc_vk_slab_alloc(&vk, 64ULL * 1024ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &arena), "slab alloc");
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CHECK(sc_vk_cmd_alloc_one(&vk, false, &cmd), "cmd alloc");

    char p_q81[512], p_swg[512], p_pf[512];
    CHECK(resolve_test_spv("quantize_q8_1.spv", p_q81, sizeof(p_q81)), "find quantize_q8_1.spv");
    CHECK(resolve_test_spv("moe_expert_swiglu_fast.spv", p_swg, sizeof(p_swg)), "find moe_expert_swiglu_fast.spv");
    CHECK(resolve_test_spv("moe_gemm_prefill.spv", p_pf, sizeof(p_pf)), "find moe_gemm_prefill.spv");

    sc_vk_pipeline_t pq81, ps0_m1, ps1_m1, ps0_m4, ps1_m4, ppf0, ppf1;
    CHECK(sc_vk_pipeline_create_file(&vk, p_q81, sizeof(test_pc_q8_t), 32U, NULL, &pq81), "load pq81");
    uint32_t sv01[3] = { 4U, 0U, 1U }, sv11[3] = { 4U, 1U, 1U };
    uint32_t sv04[3] = { 4U, 0U, 4U }, sv14[3] = { 4U, 1U, 4U };
    VkSpecializationMapEntry se3[3] = { {0,0,4}, {1,4,4}, {2,8,4} };
    VkSpecializationInfo si01 = { 3, se3, sizeof(sv01), sv01 }, si11 = { 3, se3, sizeof(sv11), sv11 };
    VkSpecializationInfo si04 = { 3, se3, sizeof(sv04), sv04 }, si14 = { 3, se3, sizeof(sv14), sv14 };
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si01, &ps0_m1), "load swg s0 m1");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si11, &ps1_m1), "load swg s1 m1");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si04, &ps0_m4), "load swg s0 m4");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si14, &ps1_m4), "load swg s1 m4");
    uint32_t pv0[2] = { 4U, 0U }, pv1[2] = { 4U, 1U };
    VkSpecializationMapEntry pe2[2] = { {0,0,4}, {1,4,4} };
    VkSpecializationInfo pi0 = { 2, pe2, sizeof(pv0), pv0 }, pi1 = { 2, pe2, sizeof(pv1), pv1 };
    CHECK(sc_vk_pipeline_create_file(&vk, p_pf, sizeof(test_pc_pf_t), 32U, &pi0, &ppf0), "load pf s0");
    CHECK(sc_vk_pipeline_create_file(&vk, p_pf, sizeof(test_pc_pf_t), 32U, &pi1, &ppf1), "load pf s1");

    const uint32_t H = 2048U, F = 512U, M_MAX = 8U;
    float *wg_f = (float *)malloc((size_t)F * H * sizeof(float));
    float *wu_f = (float *)malloc((size_t)F * H * sizeof(float));
    float *wd_f = (float *)malloc((size_t)H * F * sizeof(float));
    float *ref_inter = (float *)malloc((size_t)M_MAX * F * sizeof(float));
    float *ref_out   = (float *)malloc((size_t)M_MAX * H * sizeof(float));
    for (size_t i = 0; i < (size_t)F * H; ++i) { wg_f[i] = rng_weight(0.05f); wu_f[i] = rng_weight(0.05f); }
    for (size_t i = 0; i < (size_t)H * F; ++i) wd_f[i] = rng_weight(0.05f);

    VkDeviceAddress g_bda, u_bda, d_bda, x_bda, xq_bda, int_bda, intq_bda, out_bda, desc_bda, pf_bda;
    void *g_ptr, *u_ptr, *d_ptr;
    float *x_ptr, *out_ptr;
    test_exp_desc_t *ed_ptr;
    test_pf_desc_t  *pf_ptr;
    sc_vk_slab_suballoc(&arena, (size_t)F * (H / 256U) * 84U, 64, NULL, &g_bda, &g_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)F * (H / 256U) * 84U, 64, NULL, &u_bda, &u_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)H * (F / 256U) * 84U, 64, NULL, &d_bda, &d_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * H * 4U, 64, NULL, &x_bda, (void **)&x_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * (H / 32U) * 36U, 64, NULL, &xq_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * F * 4U, 64, NULL, &int_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * (F / 32U) * 36U, 64, NULL, &intq_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * H * 4U, 64, NULL, &out_bda, (void **)&out_ptr);
    sc_vk_slab_suballoc(&arena, sizeof(test_exp_desc_t), 64, NULL, &desc_bda, (void **)&ed_ptr);
    sc_vk_slab_suballoc(&arena, sizeof(test_pf_desc_t), 64, NULL, &pf_bda, (void **)&pf_ptr);

    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_F32, wg_f, g_ptr, (uint64_t)F * H, 0U) == 0, "q2k g");
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_F32, wu_f, u_ptr, (uint64_t)F * H, 0U) == 0, "q2k u");
    CHECK(sc_requant_to_q2_k_mt(SC_TYPE_F32, wd_f, d_ptr, (uint64_t)H * F, 0U) == 0, "q2k d");
    sc_dequant_row_q2_k((const sc_block_q2_k_t *)g_ptr, wg_f, (size_t)F * H);
    sc_dequant_row_q2_k((const sc_block_q2_k_t *)u_ptr, wu_f, (size_t)F * H);
    sc_dequant_row_q2_k((const sc_block_q2_k_t *)d_ptr, wd_f, (size_t)H * F);

    float rw[8] = { 0.35f, 0.22f, 0.41f, 0.18f, 0.27f, 0.31f, 0.15f, 0.29f };
    for (uint32_t m = 0; m < M_MAX; ++m) {
        for (uint32_t k = 0; k < H; ++k) x_ptr[m * H + k] = rng_weight(0.5f);
        for (uint32_t r = 0; r < F; ++r) {
            double dg = 0.0, du = 0.0;
            for (uint32_t k = 0; k < H; ++k) {
                dg += (double)wg_f[r * H + k] * (double)x_ptr[m * H + k];
                du += (double)wu_f[r * H + k] * (double)x_ptr[m * H + k];
            }
            float fg = (float)dg;
            ref_inter[m * F + r] = (fg / (1.0f + expf(-fg))) * (float)du;
        }
        for (uint32_t r = 0; r < H; ++r) {
            double dd = 0.0;
            for (uint32_t k = 0; k < F; ++k) dd += (double)wd_f[r * F + k] * (double)ref_inter[m * F + k];
            ref_out[m * H + r] = (float)dd * rw[m];
        }
    }

    test_pc_q8_t qx = { x_bda, xq_bda, H, M_MAX };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qx, H / 32U, M_MAX, 1U), "quant x");

    /* 1. M=1 single */
    test_pc_swiglu_t pc = { g_bda, u_bda, d_bda, xq_bda, int_bda, H, F, 1U, 0U, { rw[0], 0, 0, 0 } };
    CHECK(run_cmd_one(&vk, cmd, &ps0_m1, &pc, (F + 1U) / 2U, 1U, 1U), "m1 s0");
    test_pc_q8_t qi = { int_bda, intq_bda, F, 1U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi, F / 32U, 1U, 1U), "m1 q");
    pc.x_q8_bda = intq_bda; pc.out_bda = out_bda;
    CHECK(run_cmd_one(&vk, cmd, &ps1_m1, &pc, (H + 3U) / 4U, 1U, 1U), "m1 s1");
    float max_e1 = 0.0f;
    for (uint32_t i = 0; i < H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e1) max_e1 = d; }
    double cos1 = cosine_sim(out_ptr, ref_out, H);
    CHECK(cos1 > 0.9995 && max_e1 < 5.0e-2f, "GPU Q2_K M=1 cos=%.6f err=%.3e", cos1, max_e1);

    /* 2. M=4 batched ExpDesc (accum=2) */
    memset(ed_ptr, 0, sizeof(*ed_ptr));
    ed_ptr->gate_bda = g_bda; ed_ptr->up_bda = u_bda; ed_ptr->down_bda = d_bda;
    ed_ptr->x_q8_bda = xq_bda; ed_ptr->inter_bda = int_bda; ed_ptr->inter_q8_bda = intq_bda;
    ed_ptr->out_bda = out_bda; ed_ptr->M = 4U;
    for (int m = 0; m < 4; ++m) ed_ptr->rw[m] = rw[m];
    test_pc_swiglu_t pcb = { desc_bda, 0, 0, 0, 0, H, F, 4U, 2U, { 0 } };
    CHECK(run_cmd_one(&vk, cmd, &ps0_m4, &pcb, (F + 1U) / 2U, 1U, 1U), "m4 s0");
    test_pc_q8_t qi4 = { int_bda, intq_bda, F, 4U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi4, F / 32U, 4U, 1U), "m4 q");
    CHECK(run_cmd_one(&vk, cmd, &ps1_m4, &pcb, (H + 3U) / 4U, 1U, 1U), "m4 s1");
    float max_e4 = 0.0f;
    for (uint32_t i = 0; i < 4U * H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e4) max_e4 = d; }
    double cos4 = cosine_sim(out_ptr, ref_out, 4U * H);
    CHECK(cos4 > 0.9995 && max_e4 < 5.0e-2f, "GPU Q2_K M=4 batched cos=%.6f err=%.3e", cos4, max_e4);

    /* 3. M=8 prefill gemm */
    memset(pf_ptr, 0, sizeof(*pf_ptr));
    pf_ptr->gate_bda = g_bda; pf_ptr->up_bda = u_bda; pf_ptr->down_bda = d_bda;
    pf_ptr->x_q8_bda = xq_bda; pf_ptr->inter_bda = int_bda; pf_ptr->inter_q8_bda = intq_bda;
    pf_ptr->out_bda = out_bda; pf_ptr->M = 8U;
    for (uint32_t m = 0; m < 8U; ++m) {
        pf_ptr->tok_pack[m >> 2U] |= (m & 0xFFU) << ((m & 3U) << 3U);
        pf_ptr->rw[m] = rw[m];
    }
    test_pc_pf_t ppf = { pf_bda, 0ULL, H, F };
    uint32_t rpw0 = 256U / (ppf0.subgroup_size ? ppf0.subgroup_size : 32U);
    uint32_t rpw1 = 512U / (ppf1.subgroup_size ? ppf1.subgroup_size : 32U);
    CHECK(run_cmd_one(&vk, cmd, &ppf0, &ppf, (F + rpw0 - 1U) / rpw0, 1U, 1U), "m8 pf s0");
    test_pc_q8_t qi8 = { int_bda, intq_bda, F, 8U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi8, F / 32U, 8U, 1U), "m8 q");
    CHECK(run_cmd_one(&vk, cmd, &ppf1, &ppf, (H + rpw1 - 1U) / rpw1, 1U, 1U), "m8 pf s1");
    float max_e8 = 0.0f;
    for (uint32_t i = 0; i < 8U * H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e8) max_e8 = d; }
    double cos8 = cosine_sim(out_ptr, ref_out, 8U * H);
    CHECK(cos8 > 0.9995 && max_e8 < 5.0e-2f, "GPU Q2_K M=8 prefill cos=%.6f err=%.3e", cos8, max_e8);

    CHECK(vk.validation_errors == 0U && vk.validation_warnings == 0U,
          "vk_val=%u/%u", vk.validation_errors, vk.validation_warnings);
    printf("PASS: GPU Q2_K SwiGLU shaders (M=1 cos=%.5f err=%.3e, M=4 cos=%.5f err=%.3e, M=8 cos=%.5f err=%.3e, vk_val=%u/%u)\n",
           cos1, max_e1, cos4, max_e4, cos8, max_e8, vk.validation_errors, vk.validation_warnings);

    free(wg_f); free(wu_f); free(wd_f); free(ref_inter); free(ref_out);
    sc_vk_pipeline_destroy(&vk, &pq81);
    sc_vk_pipeline_destroy(&vk, &ps0_m1); sc_vk_pipeline_destroy(&vk, &ps1_m1);
    sc_vk_pipeline_destroy(&vk, &ps0_m4); sc_vk_pipeline_destroy(&vk, &ps1_m4);
    sc_vk_pipeline_destroy(&vk, &ppf0);   sc_vk_pipeline_destroy(&vk, &ppf1);
    sc_vk_cmd_free_one(&vk, false, cmd);
    sc_vk_slab_free(&vk, &arena);
    sc_vk_destroy(&vk);
}
#endif

static void test_kbvq_traits_and_accuracy(void) {
    const size_t kbvq_blk_sz = sizeof(sc_block_kbvq_t);
    CHECK(kbvq_blk_sz == 80U, "sizeof(sc_block_kbvq_t)=%zu", kbvq_blk_sz);
    sc_type_traits_t tr = sc_ggml_type_traits(SC_TYPE_KBVQ);
    CHECK(tr.block_size == 256U && tr.type_size == 80U && strcmp(tr.name, "KBVQ") == 0,
          "KBVQ traits invalid (%u, %u, %s)", tr.block_size, tr.type_size, tr.name);
    CHECK(sc_quant_row_bytes(SC_TYPE_KBVQ, 2048U) == 640U, "KBVQ 2048 row bytes mismatch");
    CHECK(sc_requant_output_bytes(SC_TYPE_KBVQ, 512ULL, 2048ULL) == 327680ULL, "KBVQ proj bytes mismatch");

    const uint64_t n_rows = 512ULL, row_elems = 2048ULL, n_tot = n_rows * row_elems;
    float *f_ref = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_src = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_q2  = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_kb  = (float *)malloc((size_t)n_tot * sizeof(float));
    float *x_vec = (float *)malloc((size_t)row_elems * sizeof(float));
    sc_block_q8_0_t   *q8  = (sc_block_q8_0_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q8_0, n_rows, row_elems));
    sc_block_q4_k_t   *q4  = (sc_block_q4_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q4_K, n_rows, row_elems));
    sc_block_q5_k_t   *q5  = (sc_block_q5_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q5_K, n_rows, row_elems));
    sc_block_iq4_xs_t *iq4 = (sc_block_iq4_xs_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_IQ4_XS, n_rows, row_elems));
    sc_block_q2_k_t   *q2  = (sc_block_q2_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q2_K, n_rows, row_elems));
    sc_block_kbvq_t   *kb1 = (sc_block_kbvq_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_KBVQ, n_rows, row_elems));
    sc_block_kbvq_t   *kbm = (sc_block_kbvq_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_KBVQ, n_rows, row_elems));

    for (uint64_t r = 0; r < n_rows; ++r) {
        float sig = (r & 1U) ? 0.03f : 0.08f;
        for (uint64_t c = 0; c < row_elems; ++c) f_ref[r * row_elems + c] = rng_weight(sig);
        sc_quantize_row_q8_0(f_ref + r * row_elems, q8 + r * (row_elems / 32ULL), (size_t)row_elems);
    }
    for (uint64_t c = 0; c < row_elems; ++c) x_vec[c] = rng_weight(0.5f);
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q4, SC_TYPE_Q4_K, n_rows, row_elems, 0U) == 0, "prep q4k");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q5, SC_TYPE_Q5_K, n_rows, row_elems, 0U) == 0, "prep q5k");
    quantize_iq4_xs_ref(f_ref, iq4, (size_t)n_tot);

    uint32_t cb512[SC_KBVQ_CB_ENTRIES];
    CHECK(sc_kbvq_train_codebook(f_ref, 8192U, cb512) == 0, "train cb512");
    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, NULL, cb512, kb1, n_tot, 1U) < 0, "KBVQ NULL src");
    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, f_ref, NULL, kb1, n_tot, 1U) < 0, "KBVQ NULL cb");
    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, f_ref, cb512, kb1, 128ULL, 1U) < 0, "KBVQ non-256");
    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, f_ref, cb512, kb1, n_tot, 1U) == 0, "KBVQ 1T");
    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, f_ref, cb512, kbm, n_tot, 4U) == 0, "KBVQ MT");
    CHECK(memcmp(kb1, kbm, (size_t)sc_requant_output_bytes(SC_TYPE_KBVQ, n_rows, row_elems)) == 0,
          "KBVQ 1T vs MT mismatch");

    const uint32_t types[4] = { SC_TYPE_Q8_0, SC_TYPE_Q5_K, SC_TYPE_Q4_K, SC_TYPE_IQ4_XS };
    const void    *bufs[4]  = { q8, q5, q4, iq4 };
    const char    *names[4] = { "Q8_0", "Q5_K", "Q4_K", "IQ4_XS" };
    for (int ti = 0; ti < 4; ++ti) {
        sc_dequant_row(types[ti], bufs[ti], f_src, (size_t)n_tot);
        CHECK(sc_requant_to_q2_k_mt(types[ti], bufs[ti], q2, n_tot, 0U) == 0, "Q2_K %s", names[ti]);
        double t0 = now_sec();
        CHECK(sc_requant_to_kbvq_mt(types[ti], bufs[ti], cb512, kbm, n_tot, 0U) == 0, "KBVQ %s", names[ti]);
        double dt = now_sec() - t0;
        sc_dequant_row_q2_k(q2, f_q2, (size_t)n_tot);
        sc_dequant_row_kbvq(kbm, cb512, f_kb, (size_t)n_tot);
        double w_q2 = cosine_sim(f_src, f_q2, (size_t)n_tot);
        double w_kb = cosine_sim(f_src, f_kb, (size_t)n_tot);
        float d_src[512], d_q2[512], d_kb[512];
        const size_t s_rb = sc_quant_row_bytes(types[ti], (size_t)row_elems);
        for (uint64_t r = 0; r < n_rows; ++r) {
            d_src[r] = sc_vec_dot(types[ti], (const uint8_t *)bufs[ti] + r * s_rb, x_vec, (size_t)row_elems);
            d_q2[r]  = sc_vec_dot_q2_k_f32(q2 + r * (row_elems / 256ULL), x_vec, (size_t)row_elems);
            d_kb[r]  = sc_vec_dot_kbvq_f32(kbm + r * (row_elems / 256ULL), cb512, x_vec, (size_t)row_elems);
        }
        double dc_q2 = cosine_sim(d_src, d_q2, (size_t)n_rows);
        double dc_kb = cosine_sim(d_src, d_kb, (size_t)n_rows);
        CHECK(w_kb > w_q2 && dc_kb > dc_q2, "KBVQ must beat Q2_K on %s: w=(%.5f vs %.5f) d=(%.5f vs %.5f)",
              names[ti], w_kb, w_q2, dc_kb, dc_q2);
        printf("PASS: %-6s -> KBVQ w_cos=%.5f (Q2K %.5f) | dot_cos=%.5f (Q2K %.5f) | %.2f ms\n",
               names[ti], w_kb, w_q2, dc_kb, dc_q2, dt * 1e3);
    }
    free(f_ref); free(f_src); free(f_q2); free(f_kb); free(x_vec);
    free(q8); free(q4); free(q5); free(iq4); free(q2); free(kb1); free(kbm);
}

static void verify_real_kbvq_scpack(const char *s1, const char *s2, const char *ev_kb, const char *od_kb) {
    char err[256] = {0};
    sc_gguf_index_t *idx = NULL;
    CHECK(sc_gguf_load(&idx, s1, s2, false, err, sizeof(err)) == 0 && idx != NULL, "gguf load");
    if (!idx) return;
    sc_scpack_hdr_t *hdr[2];
    const char *paths[2] = { ev_kb, od_kb };
    uint32_t cb[2][SC_KBVQ_CB_ENTRIES];
    for (uint32_t p = 0U; p < 2U; ++p) {
        hdr[p] = (sc_scpack_hdr_t *)malloc(sizeof(sc_scpack_hdr_t));
        CHECK(read_file_exact(paths[p], 0ULL, hdr[p], sizeof(sc_scpack_hdr_t)), "read hdr");
        CHECK(read_file_exact(paths[p], SC_SCPACK_KBVQ_CB_OFF, cb[p], sizeof(cb[p])), "read cb");
        CHECK(hdr[p]->magic == SC_SCPACK_MAGIC && hdr[p]->version == SC_SCPACK_VERSION_KBVQ, "kbvq hdr");
        CHECK(hdr[p]->reserved[0] == (uint64_t)SC_TYPE_KBVQ && hdr[p]->reserved[1] == SC_SCPACK_KBVQ_CB_OFF, "res");
    }
    CHECK(memcmp(cb[0], cb[1], sizeof(cb[0])) == 0, "even/odd codebook mismatch");

    const uint32_t sample_l[3] = { 0U, 10U, 30U };
    const uint32_t sample_e[3] = { 0U, 17U, 88U };
    const char *shard_paths[2] = { s1, s2 };
    float *f_orig = (float *)malloc(1048576U * sizeof(float));
    float *f_kb   = (float *)malloc(1048576U * sizeof(float));
    float *f_q2   = (float *)malloc(1048576U * sizeof(float));
    float *x_vec  = (float *)malloc(2048U * sizeof(float));
    sc_block_q2_k_t *q2_tmp = (sc_block_q2_k_t *)malloc(344064U);
    for (size_t i = 0; i < 2048U; ++i) x_vec[i] = rng_weight(0.5f);

    for (int si = 0; si < 3; ++si) {
        uint32_t il = sample_l[si], eid = sample_e[si];
        if (il >= hdr[eid & 1U]->n_layers || eid >= idx->hp.n_experts) continue;
        uint32_t par = eid & 1U;
        uint8_t *kb_exp = (uint8_t *)malloc(983040U);
        CHECK(read_file_exact(paths[par], hdr[par]->offset_table[il][eid], kb_exp, 983040U), "read kb_exp");
        size_t kb_off = 0U;
        for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
            const sc_slice_loc_t *loc = &idx->expert_loc[il][eid][pr];
            uint8_t *src_raw = (uint8_t *)malloc(loc->logical_len);
            CHECK(read_file_exact(shard_paths[loc->shard_id], loc->file_off, src_raw, loc->logical_len), "read src");
            sc_dequant_row(loc->ggml_type, src_raw, f_orig, 1048576U);
            sc_dequant_row_kbvq((const sc_block_kbvq_t *)(kb_exp + kb_off), cb[0], f_kb, 1048576U);
            sc_requant_to_q2_k_mt(loc->ggml_type, src_raw, q2_tmp, 1048576ULL, 0U);
            sc_dequant_row_q2_k(q2_tmp, f_q2, 1048576U);
            double w_kb = cosine_sim(f_orig, f_kb, 1048576U);
            double w_q2 = cosine_sim(f_orig, f_q2, 1048576U);
            const size_t row_elems = (pr == SC_EXP_DOWN) ? 512U : 2048U;
            const size_t n_rows    = 1048576U / row_elems;
            const size_t s_rb = sc_quant_row_bytes(loc->ggml_type, row_elems);
            const size_t k_rb = sc_quant_row_bytes(SC_TYPE_KBVQ, row_elems);
            const size_t q_rb = sc_quant_row_bytes(SC_TYPE_Q2_K, row_elems);
            float *ds = (float *)malloc(n_rows * sizeof(float));
            float *dk = (float *)malloc(n_rows * sizeof(float));
            float *dq = (float *)malloc(n_rows * sizeof(float));
            for (size_t r = 0; r < n_rows; ++r) {
                ds[r] = sc_vec_dot(loc->ggml_type, src_raw + r * s_rb, x_vec, row_elems);
                dk[r] = sc_vec_dot_kbvq_f32((const sc_block_kbvq_t *)(kb_exp + kb_off + r * k_rb), cb[0], x_vec, row_elems);
                dq[r] = sc_vec_dot_q2_k_f32((const sc_block_q2_k_t *)((const uint8_t *)q2_tmp + r * q_rb), x_vec, row_elems);
            }
            double dc_kb = cosine_sim(ds, dk, n_rows);
            double dc_q2 = cosine_sim(ds, dq, n_rows);
            CHECK(w_kb > w_q2 && dc_kb > dc_q2, "real KBVQ <= Q2_K at L%u E%u P%u", il, eid, pr);
            printf("REAL KBVQ L%02u E%03u P%u (%-6s): w_cos=%.5f (Q2K %.5f) dot_cos=%.5f (Q2K %.5f)\n",
                   il, eid, pr, sc_ggml_type_traits(loc->ggml_type).name, w_kb, w_q2, dc_kb, dc_q2);
            free(ds); free(dk); free(dq); free(src_raw);
            kb_off += 327680U;
        }
        free(kb_exp);
    }
    free(q2_tmp); free(f_orig); free(f_kb); free(f_q2); free(x_vec);
    free(hdr[0]); free(hdr[1]);
    sc_gguf_free(idx);
    printf("PASS: Real KBVQ .scpack container & accuracy strictly beats Q2_K\n");
}

#ifdef SCORIA_HAS_VK
static void test_kbvq_gpu_shaders(void) {
    sc_vk_ctx_t vk;
    sc_vk_config_t vcfg = { .enable_validation = true, .prefer_integrated = true,
                            .global_ceiling_bytes = SC_VK_GLOBAL_CEILING_BYTES, .heap_budget_pct = 90U };
    CHECK(sc_vk_init(&vk, &vcfg), "kbvq sc_vk_init");
    sc_vk_slab_t arena;
    CHECK(sc_vk_slab_alloc(&vk, 64ULL * 1024ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &arena), "kbvq slab");
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CHECK(sc_vk_cmd_alloc_one(&vk, false, &cmd), "kbvq cmd");

    char p_q81[512], p_swg[512], p_pf[512];
    CHECK(resolve_test_spv("quantize_q8_1.spv", p_q81, sizeof(p_q81)), "find q8_1");
    CHECK(resolve_test_spv("moe_expert_swiglu_fast.spv", p_swg, sizeof(p_swg)), "find swiglu");
    CHECK(resolve_test_spv("moe_gemm_prefill.spv", p_pf, sizeof(p_pf)), "find pf");

    sc_vk_pipeline_t pq81, ps0_m1, ps1_m1, ps0_m4, ps1_m4, ppf0, ppf1;
    CHECK(sc_vk_pipeline_create_file(&vk, p_q81, sizeof(test_pc_q8_t), 32U, NULL, &pq81), "kbvq q81");
    uint32_t sv01[3] = { 5U, 0U, 1U }, sv11[3] = { 5U, 1U, 1U };
    uint32_t sv04[3] = { 5U, 0U, 4U }, sv14[3] = { 5U, 1U, 4U };
    VkSpecializationMapEntry se3[3] = { {0,0,4}, {1,4,4}, {2,8,4} };
    VkSpecializationInfo si01 = { 3, se3, sizeof(sv01), sv01 }, si11 = { 3, se3, sizeof(sv11), sv11 };
    VkSpecializationInfo si04 = { 3, se3, sizeof(sv04), sv04 }, si14 = { 3, se3, sizeof(sv14), sv14 };
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si01, &ps0_m1), "kbvq s0 m1");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si11, &ps1_m1), "kbvq s1 m1");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si04, &ps0_m4), "kbvq s0 m4");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si14, &ps1_m4), "kbvq s1 m4");
    uint32_t pv0[2] = { 5U, 0U }, pv1[2] = { 5U, 1U };
    VkSpecializationMapEntry pe2[2] = { {0,0,4}, {1,4,4} };
    VkSpecializationInfo pi0 = { 2, pe2, sizeof(pv0), pv0 }, pi1 = { 2, pe2, sizeof(pv1), pv1 };
    CHECK(sc_vk_pipeline_create_file(&vk, p_pf, sizeof(test_pc_pf_t), 32U, &pi0, &ppf0), "kbvq pf s0");
    CHECK(sc_vk_pipeline_create_file(&vk, p_pf, sizeof(test_pc_pf_t), 32U, &pi1, &ppf1), "kbvq pf s1");

    const uint32_t H = 2048U, F = 512U, M_MAX = 8U;
    float *wg_f = (float *)malloc((size_t)F * H * sizeof(float));
    float *wu_f = (float *)malloc((size_t)F * H * sizeof(float));
    float *wd_f = (float *)malloc((size_t)H * F * sizeof(float));
    float *ref_inter = (float *)malloc((size_t)M_MAX * F * sizeof(float));
    float *ref_out   = (float *)malloc((size_t)M_MAX * H * sizeof(float));
    for (size_t i = 0; i < (size_t)F * H; ++i) { wg_f[i] = rng_weight(0.05f); wu_f[i] = rng_weight(0.05f); }
    for (size_t i = 0; i < (size_t)H * F; ++i) wd_f[i] = rng_weight(0.05f);

    uint32_t cb_host[SC_KBVQ_CB_ENTRIES];
    CHECK(sc_kbvq_train_codebook(wg_f, 4096U, cb_host) == 0, "kbvq gpu train");

    VkDeviceAddress g_bda, u_bda, d_bda, cb_bda, x_bda, xq_bda, int_bda, intq_bda, out_bda, desc_bda, pf_bda;
    void *g_ptr, *u_ptr, *d_ptr, *cb_ptr;
    float *x_ptr, *out_ptr;
    test_exp_desc_t *ed_ptr;
    test_pf_desc_t  *pf_ptr;
    sc_vk_slab_suballoc(&arena, (size_t)F * (H / 256U) * 80U, 64, NULL, &g_bda, &g_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)F * (H / 256U) * 80U, 64, NULL, &u_bda, &u_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)H * (F / 256U) * 80U, 64, NULL, &d_bda, &d_ptr);
    sc_vk_slab_suballoc(&arena, sizeof(cb_host), 64, NULL, &cb_bda, &cb_ptr);
    memcpy(cb_ptr, cb_host, sizeof(cb_host));
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * H * 4U, 64, NULL, &x_bda, (void **)&x_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * (H / 32U) * 36U, 64, NULL, &xq_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * F * 4U, 64, NULL, &int_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * (F / 32U) * 36U, 64, NULL, &intq_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * H * 4U, 64, NULL, &out_bda, (void **)&out_ptr);
    sc_vk_slab_suballoc(&arena, sizeof(test_exp_desc_t), 64, NULL, &desc_bda, (void **)&ed_ptr);
    sc_vk_slab_suballoc(&arena, sizeof(test_pf_desc_t), 64, NULL, &pf_bda, (void **)&pf_ptr);

    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, wg_f, cb_host, g_ptr, (uint64_t)F * H, 0U) == 0, "kbvq g");
    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, wu_f, cb_host, u_ptr, (uint64_t)F * H, 0U) == 0, "kbvq u");
    CHECK(sc_requant_to_kbvq_mt(SC_TYPE_F32, wd_f, cb_host, d_ptr, (uint64_t)H * F, 0U) == 0, "kbvq d");
    sc_dequant_row_kbvq((const sc_block_kbvq_t *)g_ptr, cb_host, wg_f, (size_t)F * H);
    sc_dequant_row_kbvq((const sc_block_kbvq_t *)u_ptr, cb_host, wu_f, (size_t)F * H);
    sc_dequant_row_kbvq((const sc_block_kbvq_t *)d_ptr, cb_host, wd_f, (size_t)H * F);

    float rw[8] = { 0.35f, 0.22f, 0.41f, 0.18f, 0.27f, 0.31f, 0.15f, 0.29f };
    for (uint32_t m = 0; m < M_MAX; ++m) {
        for (uint32_t k = 0; k < H; ++k) x_ptr[m * H + k] = rng_weight(0.5f);
        for (uint32_t r = 0; r < F; ++r) {
            double dg = 0.0, du = 0.0;
            for (uint32_t k = 0; k < H; ++k) {
                dg += (double)wg_f[r * H + k] * (double)x_ptr[m * H + k];
                du += (double)wu_f[r * H + k] * (double)x_ptr[m * H + k];
            }
            float fg = (float)dg;
            ref_inter[m * F + r] = (fg / (1.0f + expf(-fg))) * (float)du;
        }
        for (uint32_t r = 0; r < H; ++r) {
            double dd = 0.0;
            for (uint32_t k = 0; k < F; ++k) dd += (double)wd_f[r * F + k] * (double)ref_inter[m * F + k];
            ref_out[m * H + r] = (float)dd * rw[m];
        }
    }

    test_pc_q8_t qx = { x_bda, xq_bda, H, M_MAX };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qx, H / 32U, M_MAX, 1U), "kbvq quant x");

    /* 1. M=1 single (STAGE=0 uses pc.down_bda=cb_bda, STAGE=1 uses pc.gate_bda=cb_bda) */
    test_pc_swiglu_t pc = { g_bda, u_bda, cb_bda, xq_bda, int_bda, H, F, 1U, 0U, { rw[0], 0, 0, 0 } };
    CHECK(run_cmd_one(&vk, cmd, &ps0_m1, &pc, (F + 1U) / 2U, 1U, 1U), "kbvq m1 s0");
    test_pc_q8_t qi = { int_bda, intq_bda, F, 1U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi, F / 32U, 1U, 1U), "kbvq m1 q");
    pc.gate_bda = cb_bda; pc.down_bda = d_bda; pc.x_q8_bda = intq_bda; pc.out_bda = out_bda;
    CHECK(run_cmd_one(&vk, cmd, &ps1_m1, &pc, (H + 3U) / 4U, 1U, 1U), "kbvq m1 s1");
    float max_e1 = 0.0f;
    for (uint32_t i = 0; i < H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e1) max_e1 = d; }
    double cos1 = cosine_sim(out_ptr, ref_out, H);
    CHECK(cos1 > 0.9995 && max_e1 < 5.0e-2f, "GPU KBVQ M=1 cos=%.6f err=%.3e", cos1, max_e1);

    /* 2. M=4 batched ExpDesc (accum=2, pc.up_bda=cb_bda) */
    memset(ed_ptr, 0, sizeof(*ed_ptr));
    ed_ptr->gate_bda = g_bda; ed_ptr->up_bda = u_bda; ed_ptr->down_bda = d_bda;
    ed_ptr->x_q8_bda = xq_bda; ed_ptr->inter_bda = int_bda; ed_ptr->inter_q8_bda = intq_bda;
    ed_ptr->out_bda = out_bda; ed_ptr->M = 4U;
    for (int m = 0; m < 4; ++m) ed_ptr->rw[m] = rw[m];
    test_pc_swiglu_t pcb = { desc_bda, cb_bda, 0, 0, 0, H, F, 4U, 2U, { 0 } };
    CHECK(run_cmd_one(&vk, cmd, &ps0_m4, &pcb, (F + 1U) / 2U, 1U, 1U), "kbvq m4 s0");
    test_pc_q8_t qi4 = { int_bda, intq_bda, F, 4U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi4, F / 32U, 4U, 1U), "kbvq m4 q");
    CHECK(run_cmd_one(&vk, cmd, &ps1_m4, &pcb, (H + 3U) / 4U, 1U, 1U), "kbvq m4 s1");
    float max_e4 = 0.0f;
    for (uint32_t i = 0; i < 4U * H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e4) max_e4 = d; }
    double cos4 = cosine_sim(out_ptr, ref_out, 4U * H);
    CHECK(cos4 > 0.9995 && max_e4 < 5.0e-2f, "GPU KBVQ M=4 batched cos=%.6f err=%.3e", cos4, max_e4);

    /* 3. M=8 prefill gemm */
    memset(pf_ptr, 0, sizeof(*pf_ptr));
    pf_ptr->gate_bda = g_bda; pf_ptr->up_bda = u_bda; pf_ptr->down_bda = d_bda;
    pf_ptr->x_q8_bda = xq_bda; pf_ptr->inter_bda = int_bda; pf_ptr->inter_q8_bda = intq_bda;
    pf_ptr->out_bda = out_bda; pf_ptr->M = 8U;
    for (uint32_t m = 0; m < 8U; ++m) {
        pf_ptr->tok_pack[m >> 2U] |= (m & 0xFFU) << ((m & 3U) << 3U);
        pf_ptr->rw[m] = rw[m];
    }
    test_pc_pf_t ppf = { pf_bda, cb_bda, H, F };
    uint32_t rpw0 = 256U / (ppf0.subgroup_size ? ppf0.subgroup_size : 32U);
    uint32_t rpw1 = 512U / (ppf1.subgroup_size ? ppf1.subgroup_size : 32U);
    CHECK(run_cmd_one(&vk, cmd, &ppf0, &ppf, (F + rpw0 - 1U) / rpw0, 1U, 1U), "kbvq m8 pf s0");
    test_pc_q8_t qi8 = { int_bda, intq_bda, F, 8U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi8, F / 32U, 8U, 1U), "kbvq m8 q");
    CHECK(run_cmd_one(&vk, cmd, &ppf1, &ppf, (H + rpw1 - 1U) / rpw1, 1U, 1U), "kbvq m8 pf s1");
    float max_e8 = 0.0f;
    for (uint32_t i = 0; i < 8U * H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e8) max_e8 = d; }
    double cos8 = cosine_sim(out_ptr, ref_out, 8U * H);
    CHECK(cos8 > 0.9995 && max_e8 < 5.0e-2f, "GPU KBVQ M=8 prefill cos=%.6f err=%.3e", cos8, max_e8);

    CHECK(vk.validation_errors == 0U && vk.validation_warnings == 0U,
          "kbvq vk_val=%u/%u", vk.validation_errors, vk.validation_warnings);
    printf("PASS: GPU KBVQ SwiGLU shaders (M=1 cos=%.5f err=%.3e, M=4 cos=%.5f err=%.3e, M=8 cos=%.5f err=%.3e, vk_val=%u/%u)\n",
           cos1, max_e1, cos4, max_e4, cos8, max_e8, vk.validation_errors, vk.validation_warnings);

    free(wg_f); free(wu_f); free(wd_f); free(ref_inter); free(ref_out);
    sc_vk_pipeline_destroy(&vk, &pq81);
    sc_vk_pipeline_destroy(&vk, &ps0_m1); sc_vk_pipeline_destroy(&vk, &ps1_m1);
    sc_vk_pipeline_destroy(&vk, &ps0_m4); sc_vk_pipeline_destroy(&vk, &ps1_m4);
    sc_vk_pipeline_destroy(&vk, &ppf0);   sc_vk_pipeline_destroy(&vk, &ppf1);
    sc_vk_cmd_free_one(&vk, false, cmd);
    sc_vk_slab_free(&vk, &arena);
    sc_vk_destroy(&vk);
}

static void test_q3s_gpu_shaders(void) {
    sc_vk_ctx_t vk;
    sc_vk_config_t vcfg = { .enable_validation = true, .prefer_integrated = true,
                            .global_ceiling_bytes = SC_VK_GLOBAL_CEILING_BYTES, .heap_budget_pct = 90U };
    CHECK(sc_vk_init(&vk, &vcfg), "q3s sc_vk_init");
    sc_vk_slab_t arena;
    CHECK(sc_vk_slab_alloc(&vk, 64ULL * 1024ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &arena), "q3s slab");
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CHECK(sc_vk_cmd_alloc_one(&vk, false, &cmd), "q3s cmd");

    char p_q81[512], p_swg[512], p_pf[512];
    CHECK(resolve_test_spv("quantize_q8_1.spv", p_q81, sizeof(p_q81)), "find q8_1");
    CHECK(resolve_test_spv("moe_expert_swiglu_fast.spv", p_swg, sizeof(p_swg)), "find swiglu");
    CHECK(resolve_test_spv("moe_gemm_prefill.spv", p_pf, sizeof(p_pf)), "find pf");

    sc_vk_pipeline_t pq81, ps0_m1, ps1_m1, ps0_m4, ps1_m4, ppf0, ppf1;
    CHECK(sc_vk_pipeline_create_file(&vk, p_q81, sizeof(test_pc_q8_t), 32U, NULL, &pq81), "q3s q81");
    uint32_t sv01[3] = { 6U, 0U, 1U }, sv11[3] = { 6U, 1U, 1U };
    uint32_t sv04[3] = { 6U, 0U, 4U }, sv14[3] = { 6U, 1U, 4U };
    VkSpecializationMapEntry se3[3] = { {0,0,4}, {1,4,4}, {2,8,4} };
    VkSpecializationInfo si01 = { 3, se3, sizeof(sv01), sv01 }, si11 = { 3, se3, sizeof(sv11), sv11 };
    VkSpecializationInfo si04 = { 3, se3, sizeof(sv04), sv04 }, si14 = { 3, se3, sizeof(sv14), sv14 };
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si01, &ps0_m1), "q3s s0 m1");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si11, &ps1_m1), "q3s s1 m1");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si04, &ps0_m4), "q3s s0 m4");
    CHECK(sc_vk_pipeline_create_file(&vk, p_swg, sizeof(test_pc_swiglu_t), 32U, &si14, &ps1_m4), "q3s s1 m4");
    uint32_t pv0[2] = { 6U, 0U }, pv1[2] = { 6U, 1U };
    VkSpecializationMapEntry pe2[2] = { {0,0,4}, {1,4,4} };
    VkSpecializationInfo pi0 = { 2, pe2, sizeof(pv0), pv0 }, pi1 = { 2, pe2, sizeof(pv1), pv1 };
    CHECK(sc_vk_pipeline_create_file(&vk, p_pf, sizeof(test_pc_pf_t), 32U, &pi0, &ppf0), "q3s pf s0");
    CHECK(sc_vk_pipeline_create_file(&vk, p_pf, sizeof(test_pc_pf_t), 32U, &pi1, &ppf1), "q3s pf s1");

    const uint32_t H = 2048U, F = 512U, M_MAX = 8U;
    float *wg_f = (float *)malloc((size_t)F * H * sizeof(float));
    float *wu_f = (float *)malloc((size_t)F * H * sizeof(float));
    float *wd_f = (float *)malloc((size_t)H * F * sizeof(float));
    float *ref_inter = (float *)malloc((size_t)M_MAX * F * sizeof(float));
    float *ref_out   = (float *)malloc((size_t)M_MAX * H * sizeof(float));
    for (size_t i = 0; i < (size_t)F * H; ++i) { wg_f[i] = rng_weight(0.05f); wu_f[i] = rng_weight(0.05f); }
    for (size_t i = 0; i < (size_t)H * F; ++i) wd_f[i] = rng_weight(0.05f);

    VkDeviceAddress g_bda, u_bda, d_bda, x_bda, xq_bda, int_bda, intq_bda, out_bda, desc_bda, pf_bda;
    void *g_ptr, *u_ptr, *d_ptr;
    float *x_ptr, *out_ptr;
    test_exp_desc_t *ed_ptr;
    test_pf_desc_t  *pf_ptr;
    sc_vk_slab_suballoc(&arena, (size_t)F * (H / 256U) * 112U, 64, NULL, &g_bda, &g_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)F * (H / 256U) * 112U, 64, NULL, &u_bda, &u_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)H * (F / 256U) * 112U, 64, NULL, &d_bda, &d_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * H * 4U, 64, NULL, &x_bda, (void **)&x_ptr);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * (H / 32U) * 36U, 64, NULL, &xq_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * F * 4U, 64, NULL, &int_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * (F / 32U) * 36U, 64, NULL, &intq_bda, NULL);
    sc_vk_slab_suballoc(&arena, (size_t)M_MAX * H * 4U, 64, NULL, &out_bda, (void **)&out_ptr);
    sc_vk_slab_suballoc(&arena, sizeof(test_exp_desc_t), 64, NULL, &desc_bda, (void **)&ed_ptr);
    sc_vk_slab_suballoc(&arena, sizeof(test_pf_desc_t), 64, NULL, &pf_bda, (void **)&pf_ptr);

    CHECK(sc_requant_to_q3_s_mt(SC_TYPE_F32, wg_f, g_ptr, (uint64_t)F * H, 0U) == 0, "q3s g");
    CHECK(sc_requant_to_q3_s_mt(SC_TYPE_F32, wu_f, u_ptr, (uint64_t)F * H, 0U) == 0, "q3s u");
    CHECK(sc_requant_to_q3_s_mt(SC_TYPE_F32, wd_f, d_ptr, (uint64_t)H * F, 0U) == 0, "q3s d");
    sc_dequant_row_q3_s((const sc_block_q3_s_t *)g_ptr, wg_f, (size_t)F * H);
    sc_dequant_row_q3_s((const sc_block_q3_s_t *)u_ptr, wu_f, (size_t)F * H);
    sc_dequant_row_q3_s((const sc_block_q3_s_t *)d_ptr, wd_f, (size_t)H * F);

    float rw[8] = { 0.35f, 0.22f, 0.41f, 0.18f, 0.27f, 0.31f, 0.15f, 0.29f };
    for (uint32_t m = 0; m < M_MAX; ++m) {
        for (uint32_t k = 0; k < H; ++k) x_ptr[m * H + k] = rng_weight(0.5f);
        for (uint32_t r = 0; r < F; ++r) {
            double dg = 0.0, du = 0.0;
            for (uint32_t k = 0; k < H; ++k) {
                dg += (double)wg_f[r * H + k] * (double)x_ptr[m * H + k];
                du += (double)wu_f[r * H + k] * (double)x_ptr[m * H + k];
            }
            float fg = (float)dg;
            ref_inter[m * F + r] = (fg / (1.0f + expf(-fg))) * (float)du;
        }
        for (uint32_t r = 0; r < H; ++r) {
            double dd = 0.0;
            for (uint32_t k = 0; k < F; ++k) dd += (double)wd_f[r * F + k] * (double)ref_inter[m * F + k];
            ref_out[m * H + r] = (float)dd * rw[m];
        }
    }

    test_pc_q8_t qx = { x_bda, xq_bda, H, M_MAX };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qx, H / 32U, M_MAX, 1U), "q3s quant x");

    /* 1. M=1 single */
    test_pc_swiglu_t pc = { g_bda, u_bda, 0ULL, xq_bda, int_bda, H, F, 1U, 0U, { rw[0], 0, 0, 0 } };
    CHECK(run_cmd_one(&vk, cmd, &ps0_m1, &pc, (F + 1U) / 2U, 1U, 1U), "q3s m1 s0");
    test_pc_q8_t qi = { int_bda, intq_bda, F, 1U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi, F / 32U, 1U, 1U), "q3s m1 q");
    pc.gate_bda = 0ULL; pc.down_bda = d_bda; pc.x_q8_bda = intq_bda; pc.out_bda = out_bda;
    CHECK(run_cmd_one(&vk, cmd, &ps1_m1, &pc, (H + 3U) / 4U, 1U, 1U), "q3s m1 s1");
    float max_e1 = 0.0f;
    for (uint32_t i = 0; i < H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e1) max_e1 = d; }
    double cos1 = cosine_sim(out_ptr, ref_out, H);
    CHECK(cos1 > 0.9995 && max_e1 < 5.0e-2f, "GPU Q3_S M=1 cos=%.6f err=%.3e", cos1, max_e1);

    /* 2. M=4 batched ExpDesc */
    memset(ed_ptr, 0, sizeof(*ed_ptr));
    ed_ptr->gate_bda = g_bda; ed_ptr->up_bda = u_bda; ed_ptr->down_bda = d_bda;
    ed_ptr->x_q8_bda = xq_bda; ed_ptr->inter_bda = int_bda; ed_ptr->inter_q8_bda = intq_bda;
    ed_ptr->out_bda = out_bda; ed_ptr->M = 4U;
    for (int m = 0; m < 4; ++m) ed_ptr->rw[m] = rw[m];
    test_pc_swiglu_t pcb = { desc_bda, 0ULL, 0, 0, 0, H, F, 4U, 2U, { 0 } };
    CHECK(run_cmd_one(&vk, cmd, &ps0_m4, &pcb, (F + 1U) / 2U, 1U, 1U), "q3s m4 s0");
    test_pc_q8_t qi4 = { int_bda, intq_bda, F, 4U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi4, F / 32U, 4U, 1U), "q3s m4 q");
    CHECK(run_cmd_one(&vk, cmd, &ps1_m4, &pcb, (H + 3U) / 4U, 1U, 1U), "q3s m4 s1");
    float max_e4 = 0.0f;
    for (uint32_t i = 0; i < 4U * H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e4) max_e4 = d; }
    double cos4 = cosine_sim(out_ptr, ref_out, 4U * H);
    CHECK(cos4 > 0.9995 && max_e4 < 5.0e-2f, "GPU Q3_S M=4 batched cos=%.6f err=%.3e", cos4, max_e4);

    /* 3. M=8 prefill gemm */
    memset(pf_ptr, 0, sizeof(*pf_ptr));
    pf_ptr->gate_bda = g_bda; pf_ptr->up_bda = u_bda; pf_ptr->down_bda = d_bda;
    pf_ptr->x_q8_bda = xq_bda; pf_ptr->inter_bda = int_bda; pf_ptr->inter_q8_bda = intq_bda;
    pf_ptr->out_bda = out_bda; pf_ptr->M = 8U;
    for (uint32_t m = 0; m < 8U; ++m) {
        pf_ptr->tok_pack[m >> 2U] |= (m & 0xFFU) << ((m & 3U) << 3U);
        pf_ptr->rw[m] = rw[m];
    }
    test_pc_pf_t ppf = { pf_bda, 0ULL, H, F };
    uint32_t rpw0 = 256U / (ppf0.subgroup_size ? ppf0.subgroup_size : 32U);
    uint32_t rpw1 = 512U / (ppf1.subgroup_size ? ppf1.subgroup_size : 32U);
    CHECK(run_cmd_one(&vk, cmd, &ppf0, &ppf, (F + rpw0 - 1U) / rpw0, 1U, 1U), "q3s m8 pf s0");
    test_pc_q8_t qi8 = { int_bda, intq_bda, F, 8U };
    CHECK(run_cmd_one(&vk, cmd, &pq81, &qi8, F / 32U, 8U, 1U), "q3s m8 q");
    CHECK(run_cmd_one(&vk, cmd, &ppf1, &ppf, (H + rpw1 - 1U) / rpw1, 1U, 1U), "q3s m8 pf s1");
    float max_e8 = 0.0f;
    for (uint32_t i = 0; i < 8U * H; ++i) { float d = fabsf(out_ptr[i] - ref_out[i]); if (d > max_e8) max_e8 = d; }
    double cos8 = cosine_sim(out_ptr, ref_out, 8U * H);
    CHECK(cos8 > 0.9995 && max_e8 < 5.0e-2f, "GPU Q3_S M=8 prefill cos=%.6f err=%.3e", cos8, max_e8);

    CHECK(vk.validation_errors == 0U && vk.validation_warnings == 0U,
          "q3s vk_val=%u/%u", vk.validation_errors, vk.validation_warnings);
    printf("PASS: GPU Q3_S SwiGLU shaders (M=1 cos=%.5f err=%.3e, M=4 cos=%.5f err=%.3e, M=8 cos=%.5f err=%.3e, vk_val=%u/%u)\n",
           cos1, max_e1, cos4, max_e4, cos8, max_e8, vk.validation_errors, vk.validation_warnings);

    free(wg_f); free(wu_f); free(wd_f); free(ref_inter); free(ref_out);
    sc_vk_pipeline_destroy(&vk, &pq81);
    sc_vk_pipeline_destroy(&vk, &ps0_m1); sc_vk_pipeline_destroy(&vk, &ps1_m1);
    sc_vk_pipeline_destroy(&vk, &ps0_m4); sc_vk_pipeline_destroy(&vk, &ps1_m4);
    sc_vk_pipeline_destroy(&vk, &ppf0);   sc_vk_pipeline_destroy(&vk, &ppf1);
    sc_vk_cmd_free_one(&vk, false, cmd);
    sc_vk_slab_free(&vk, &arena);
    sc_vk_destroy(&vk);
}
#endif

static void test_q3s_traits_and_accuracy(void) {
    const size_t q3_blk_sz = sizeof(sc_block_q3_s_t);
    CHECK(q3_blk_sz == 112U, "sizeof(sc_block_q3_s_t)=%zu", q3_blk_sz);
    sc_type_traits_t tr = sc_ggml_type_traits(SC_TYPE_Q3_S);
    CHECK(tr.block_size == 256U && tr.type_size == 112U && strcmp(tr.name, "Q3_S") == 0,
          "Q3_S traits invalid (%u, %u, %s)", tr.block_size, tr.type_size, tr.name);
    CHECK(sc_quant_row_bytes(SC_TYPE_Q3_S, 2048U) == 896U, "Q3_S 2048 row bytes mismatch");
    CHECK(sc_requant_output_bytes(SC_TYPE_Q3_S, 512ULL, 2048ULL) == 458752ULL, "Q3_S proj bytes mismatch");

    uint8_t dummy[256] = {0};
    CHECK(sc_requant_to_q3_s_mt(SC_TYPE_Q4_K, NULL, dummy, 256ULL, 1U) < 0, "Q3_S NULL src must fail");
    CHECK(sc_requant_to_q3_s_mt(SC_TYPE_Q4_K, dummy, NULL, 256ULL, 1U) < 0, "Q3_S NULL dst must fail");
    CHECK(sc_requant_to_q3_s_mt(SC_TYPE_Q4_K, dummy, dummy, 128ULL, 1U) < 0, "Q3_S non-256 must fail");
    CHECK(sc_requant_to_q3_s_mt(SC_TYPE_Q4_1, dummy, dummy, 256ULL, 1U) < 0, "Q3_S bad src_type must fail");

    const uint64_t n_rows = 64ULL, row_elems = 2048ULL, n_tot = n_rows * row_elems;
    const size_t q3_bytes = (size_t)sc_requant_output_bytes(SC_TYPE_Q3_S, n_rows, row_elems);
    float *f_ref = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_src = (float *)malloc((size_t)n_tot * sizeof(float));
    float *f_q3  = (float *)malloc((size_t)n_tot * sizeof(float));
    sc_block_q8_0_t   *q8  = (sc_block_q8_0_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q8_0, n_rows, row_elems));
    sc_block_q4_k_t   *q4  = (sc_block_q4_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q4_K, n_rows, row_elems));
    sc_block_q5_k_t   *q5  = (sc_block_q5_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q5_K, n_rows, row_elems));
    sc_block_iq4_xs_t *iq4 = (sc_block_iq4_xs_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_IQ4_XS, n_rows, row_elems));
    sc_block_q3_s_t   *q3  = (sc_block_q3_s_t *)malloc(q3_bytes);
    sc_block_q3_s_t   *q3s = (sc_block_q3_s_t *)malloc(q3_bytes);

    for (uint64_t r = 0; r < n_rows; ++r) {
        float sig = (r & 1U) ? 0.03f : 0.08f;
        for (uint64_t c = 0; c < row_elems; ++c) f_ref[r * row_elems + c] = rng_weight(sig);
        sc_quantize_row_q8_0(f_ref + r * row_elems, q8 + r * (row_elems / 32ULL), (size_t)row_elems);
    }
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q4, SC_TYPE_Q4_K, n_rows, row_elems, 0U) == 0, "q3s prep q4k");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q5, SC_TYPE_Q5_K, n_rows, row_elems, 0U) == 0, "q3s prep q5k");
    quantize_iq4_xs_ref(f_ref, iq4, (size_t)n_tot);

    const uint32_t types[5] = { SC_TYPE_F32, SC_TYPE_Q8_0, SC_TYPE_Q5_K, SC_TYPE_Q4_K, SC_TYPE_IQ4_XS };
    const void    *bufs[5]  = { f_ref, q8, q5, q4, iq4 };
    const char    *names[5] = { "F32", "Q8_0", "Q5_K", "Q4_K", "IQ4_XS" };
    for (int ti = 0; ti < 5; ++ti) {
        sc_dequant_row(types[ti], bufs[ti], f_src, (size_t)n_tot);
        CHECK(sc_requant_to_q3_s_mt(types[ti], bufs[ti], q3s, n_tot, 1U) == 0, "%s->Q3_S 1T", names[ti]);
        CHECK(sc_requant_to_q3_s_mt(types[ti], bufs[ti], q3,  n_tot, 0U) == 0, "%s->Q3_S MT", names[ti]);
        CHECK(memcmp(q3s, q3, q3_bytes) == 0, "%s->Q3_S 1T vs MT", names[ti]);
        sc_dequant_row(SC_TYPE_Q3_S, q3, f_q3, (size_t)n_tot);
        double w_cos = cosine_sim(f_src, f_q3, (size_t)n_tot);
        CHECK(w_cos >= 0.982, "%s->Q3_S cos=%.6f < 0.982", names[ti], w_cos);
        printf("PASS: %-6s -> Q3_S | w_cos=%.5f\n", names[ti], w_cos);
    }
    free(f_ref); free(f_src); free(f_q3);
    free(q8); free(q4); free(q5); free(iq4); free(q3); free(q3s);
}

int main(int argc, char **argv) {
    printf("=== Scoria Phase 4 P4-5a/b HOBBIT Q2_K + P6-4 KBVQ Unit Suite ===\n");
    test_q2k_traits_and_edges();
    test_q2k_all_source_types();
    test_kbvq_traits_and_accuracy();
    test_q3s_traits_and_accuracy();
#ifdef SCORIA_HAS_VK
    test_q2k_gpu_shaders();
    test_kbvq_gpu_shaders();
    test_q3s_gpu_shaders();
#endif

    if (argc >= 6 && strcmp(argv[1], "--verify-scpack") == 0) {
        verify_real_q2k_scpack(argv[2], argv[3], argv[4], argv[5]);
    } else if (argc >= 6 && strcmp(argv[1], "--verify-kbvq") == 0) {
        verify_real_kbvq_scpack(argv[2], argv[3], argv[4], argv[5]);
    }

    if (g_fails != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    printf("ALL HOBBIT Q2_K TESTS PASSED (0 failures)\n");
    return 0;
}
