#define WIN32_LEAN_AND_MEAN
#include "scoria_gguf.h"
#include "scoria_io.h"
#include "scoria_quant.h"
#include "scoria_requant.h"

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

int main(int argc, char **argv) {
    printf("=== Scoria Phase 4 P4-5a HOBBIT Q2_K Unit Suite ===\n");
    test_q2k_traits_and_edges();
    test_q2k_all_source_types();

    if (argc >= 6 && strcmp(argv[1], "--verify-scpack") == 0) {
        verify_real_q2k_scpack(argv[2], argv[3], argv[4], argv[5]);
    }

    if (g_fails != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    printf("ALL HOBBIT Q2_K TESTS PASSED (0 failures)\n");
    return 0;
}
