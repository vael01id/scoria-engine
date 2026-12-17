#include "scoria_gguf.h"
#include "scoria_quant.h"
#include "scoria_requant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

static int g_fails = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL %s:%d] ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fails++; \
    } \
} while (0)

static uint64_t g_rng = 0x123456789ABCDEF0ULL;
static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

/* Box-Muller normal(0, sigma) with occasional heavy-tail outliers like LLM weights */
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

/* ---- Test 1: Exact Shard 1 (911 tensors) classification & memory audit ---- */
static void test_shard1_classification(const char *s1_path, const char *s2_path) {
    char err[256] = {0};
    sc_gguf_index_t *idx = NULL;
    int rc = sc_gguf_load(&idx, s1_path, s2_path, true, err, sizeof(err));
    CHECK(rc == 0 && idx != NULL, "sc_gguf_load(%s) failed (%d): %s", s1_path, rc, err);
    if (!idx) return;

    CHECK(idx->shards[0].n_tensors == 911U, "Shard 1 tensor count=%u (expected 911)", idx->shards[0].n_tensors);

    uint64_t exact_orig = 0, exact_new = 0;
    uint64_t hyb_new = 0, hyb_q8_src = 0, fb_new = 0;
    uint32_t cnt_q4k = 0, cnt_q5k = 0, cnt_f16 = 0, cnt_keep = 0;
    uint32_t cnt_fb_q4k = 0, cnt_fb_q5k = 0;

    for (uint32_t i = 0; i < idx->n_tensors; ++i) {
        const sc_tensor_info_t *t = &idx->tensors[i];
        if (t->shard_id != 0) continue;

        /* Verify routed experts and token_embd are NEVER requantized */
        const bool is_exp  = (strstr(t->name, "_exps.weight") != NULL);
        const bool is_embd = (strcmp(t->name, "token_embd.weight") == 0);
        if (is_exp || is_embd) {
            CHECK(sc_requant_target_type(t->name, t->ggml_type, true, false) == (sc_ggml_type_t)t->ggml_type,
                  "non-resident tensor %s must stay unchanged", t->name);
            continue;
        }

        uint64_t n_rows = 1ULL;
        for (uint32_t d = 1; d < t->n_dims; ++d) n_rows *= t->dims[d];
        uint64_t row_elems = t->dims[0];

        /* Mode A: exact (hybrid_q4 = false) */
        sc_ggml_type_t dt_ex = sc_requant_target_type(t->name, t->ggml_type, false, false);
        uint64_t b_ex = sc_requant_output_bytes(dt_ex, n_rows, row_elems);
        CHECK(b_ex == t->nbytes, "exact mode size changed for %s (%llu != %llu)",
              t->name, (unsigned long long)b_ex, (unsigned long long)t->nbytes);
        if (t->ggml_type == SC_TYPE_BF16) {
            CHECK(dt_ex == SC_TYPE_F16, "BF16 tensor %s must map to F16 in exact mode", t->name);
        } else {
            CHECK(dt_ex == (sc_ggml_type_t)t->ggml_type, "exact mode altered %s", t->name);
        }
        exact_orig += t->nbytes;
        exact_new  += b_ex;

        /* Mode B: hybrid_q4 (ssm_q5k_fallback = false) */
        sc_ggml_type_t dt_h = sc_requant_target_type(t->name, t->ggml_type, true, false);
        uint64_t b_h = sc_requant_output_bytes(dt_h, n_rows, row_elems);
        CHECK(b_h > 0ULL, "hybrid_q4 output_bytes == 0 for %s", t->name);
        hyb_new += b_h;
        if (dt_h == SC_TYPE_Q4_K && t->ggml_type == SC_TYPE_Q8_0) { cnt_q4k++; hyb_q8_src += t->nbytes; }
        else if (dt_h == SC_TYPE_Q5_K && t->ggml_type == SC_TYPE_Q8_0) { cnt_q5k++; hyb_q8_src += t->nbytes; }
        else if (dt_h == SC_TYPE_F16 && t->ggml_type == SC_TYPE_BF16) { cnt_f16++; }
        else { cnt_keep++; }

        /* Verify sensitive tensors ALWAYS stay original */
        if (strstr(t->name, "hc_") || strstr(t->name, "nextn.") ||
            strstr(t->name, "ffn_gate_inp") || strstr(t->name, "ple_key") ||
            strstr(t->name, "ple_value") || strstr(t->name, "ssm_beta_alpha") ||
            strstr(t->name, "norm")) {
            CHECK(dt_h == (sc_ggml_type_t)t->ggml_type, "sensitive tensor %s was wrongly requantized!", t->name);
        }

        /* Mode C: hybrid_q4 + ssm_q5k_fallback = true */
        sc_ggml_type_t dt_fb = sc_requant_target_type(t->name, t->ggml_type, true, true);
        uint64_t b_fb = sc_requant_output_bytes(dt_fb, n_rows, row_elems);
        CHECK(b_fb > 0ULL, "ssm_q5k_fallback output_bytes == 0 for %s", t->name);
        fb_new += b_fb;
        if (dt_fb == SC_TYPE_Q4_K && t->ggml_type == SC_TYPE_Q8_0) cnt_fb_q4k++;
        else if (dt_fb == SC_TYPE_Q5_K && t->ggml_type == SC_TYPE_Q8_0) cnt_fb_q5k++;
    }

    const double orig_mib  = (double)exact_orig / 1048576.0;
    const double hyb_mib   = (double)hyb_new    / 1048576.0;
    const double saved_mib = (double)(exact_orig - hyb_new) / 1048576.0;
    const double fb_mib    = (double)fb_new     / 1048576.0;
    const double fb_saved  = (double)(exact_orig - fb_new)  / 1048576.0;
    const double q8_mib    = (double)hyb_q8_src / 1048576.0;

    printf("Shard 1 Backbone Audit (787 resident tensors):\n");
    printf("  Exact           : %.2f MiB (%llu B)\n", orig_mib, (unsigned long long)exact_orig);
    printf("  Hybrid Q4       : %.2f MiB (%llu B), saved %.2f MiB | Q4_K=%u Q5_K=%u BF16->F16=%u keep=%u (src Q8_0=%.2f MiB)\n",
           hyb_mib, (unsigned long long)hyb_new, saved_mib, cnt_q4k, cnt_q5k, cnt_f16, cnt_keep, q8_mib);
    printf("  Hybrid SSM-Q5K  : %.2f MiB (%llu B), saved %.2f MiB | Q4_K=%u Q5_K=%u\n",
           fb_mib, (unsigned long long)fb_new, fb_saved, cnt_fb_q4k, cnt_fb_q5k);

    /* Exact counts: 60 SSM + 44 QSA + 123 shexp = 227 Q4_K; 1 output.weight = Q5_K; 23 BF16->F16; 536 keep */
    CHECK(cnt_q4k == 227U, "hybrid Q4_K count=%u (expected 227)", cnt_q4k);
    CHECK(cnt_q5k == 1U,   "hybrid Q5_K count=%u (expected 1)", cnt_q5k);
    CHECK(cnt_f16 == 23U,  "BF16->F16 count=%u (expected 23)", cnt_f16);
    CHECK(cnt_keep == 536U,"keep count=%u (expected 536)", cnt_keep);
    CHECK(cnt_fb_q4k == 167U && cnt_fb_q5k == 61U, "ssm_q5k_fallback counts=(%u,%u) expected (167,61)", cnt_fb_q4k, cnt_fb_q5k);
    CHECK(sc_requant_target_type_ex("output.weight", SC_TYPE_Q8_0, true, false, true) == SC_TYPE_Q4_K,
          "lm_q4k target type must be Q4_K");
    CHECK(sc_requant_target_type_ex("output.weight", SC_TYPE_Q8_0, false, false, true) == SC_TYPE_Q4_K,
          "lm_q4k without hybrid_q4 must still map output.weight to Q4_K");
    CHECK(sc_requant_target_type_ex("blk.0.attn_q.weight", SC_TYPE_Q8_0, false, false, true) == SC_TYPE_Q8_0,
          "lm_q4k without hybrid_q4 must keep non-output tensors Q8_0");

    CHECK(exact_orig == 2600234496ULL, "exact resident bytes=%llu", (unsigned long long)exact_orig);
    CHECK(hyb_new    == 1691774464ULL, "hybrid_q4 resident bytes=%llu", (unsigned long long)hyb_new);
    CHECK(fb_new     == 1817603584ULL, "ssm_q5k resident bytes=%llu", (unsigned long long)fb_new);
    CHECK(fabs(saved_mib - 866.38) < 1.0, "saved_mib=%.2f", saved_mib);
    CHECK(fabs(fb_saved  - 746.38) < 1.0, "fb_saved=%.2f", fb_saved);

    sc_gguf_free(idx);
}

/* ---- Test 2: BF16 -> F16 bit-exactness ---- */
static void test_bf16_to_f16(void) {
    const size_t lens[] = {1U, 7U, 8U, 15U, 16U, 4099U};
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); ++li) {
        size_t n = lens[li];
        uint16_t *src = (uint16_t *)malloc(n * sizeof(uint16_t));
        uint16_t *dst = (uint16_t *)malloc(n * sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) {
            float v = (i == 0) ? 0.0f : ((i == 1) ? -0.0f : ((i == 2) ? 1e-5f : rng_weight(2.0f)));
            src[i] = sc_fp32_to_bf16(v);
        }
        sc_bf16_to_f16_buf(src, dst, n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t ref = sc_fp32_to_fp16(sc_bf16_to_fp32(src[i]));
            CHECK(dst[i] == ref, "bf16->f16 mismatch at len=%zu i=%zu: got 0x%04x ref 0x%04x", n, i, dst[i], ref);
            float f = sc_fp16_to_fp32(dst[i]);
            CHECK(isfinite(f), "bf16->f16 non-finite at i=%zu", i);
        }
        free(src);
        free(dst);
    }
    printf("PASS: sc_bf16_to_f16_buf AVX2/F16C bit-exact across all lengths & tails\n");
}

/* ---- Test 3: Q8_0 -> Q4_K / Q5_K accuracy, edge cases, dot parity, MT bit-determinism ---- */
static void test_requant_accuracy_and_edges(void) {
    const uint64_t n_rows    = 128ULL;
    const uint64_t row_elems = 2048ULL;
    const size_t   n_tot     = (size_t)(n_rows * row_elems);

    float           *f_orig = (float *)malloc(n_tot * sizeof(float));
    sc_block_q8_0_t *q8     = (sc_block_q8_0_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q8_0, n_rows, row_elems));
    float           *f_q8   = (float *)malloc(n_tot * sizeof(float));
    sc_block_q4_k_t *q4_1t  = (sc_block_q4_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q4_K, n_rows, row_elems));
    sc_block_q4_k_t *q4_mt  = (sc_block_q4_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q4_K, n_rows, row_elems));
    sc_block_q5_k_t *q5_1t  = (sc_block_q5_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q5_K, n_rows, row_elems));
    sc_block_q5_k_t *q5_mt  = (sc_block_q5_k_t *)malloc((size_t)sc_requant_output_bytes(SC_TYPE_Q5_K, n_rows, row_elems));
    float           *f_q4   = (float *)malloc(n_tot * sizeof(float));
    float           *f_q5   = (float *)malloc(n_tot * sizeof(float));
    float           *x_vec  = (float *)malloc((size_t)row_elems * sizeof(float));

    for (uint64_t r = 0; r < n_rows; ++r) {
        float *row = f_orig + (size_t)(r * row_elems);
        if (r == 0) {
            memset(row, 0, (size_t)row_elems * sizeof(float)); /* all-zero row */
        } else if (r == 1) {
            for (uint64_t c = 0; c < row_elems; ++c) row[c] = -0.25f; /* constant negative */
        } else if (r == 2) {
            for (uint64_t c = 0; c < row_elems; ++c) row[c] = +0.50f; /* constant positive */
        } else {
            float sig = (r & 1U) ? 0.04f : 0.15f;
            for (uint64_t c = 0; c < row_elems; ++c) row[c] = rng_weight(sig);
        }
        sc_quantize_row_q8_0(row, q8 + (size_t)(r * (row_elems / 32ULL)), (size_t)row_elems);
        sc_dequant_row_q8_0(q8 + (size_t)(r * (row_elems / 32ULL)), f_q8 + (size_t)(r * row_elems), (size_t)row_elems);
    }
    for (uint64_t c = 0; c < row_elems; ++c) x_vec[c] = rng_weight(0.5f);

    CHECK(sc_requant_q8_0_to_qk_mt(q8, q4_1t, SC_TYPE_Q4_K, n_rows, row_elems, 1U) == 0, "q4_k 1t failed");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q4_mt, SC_TYPE_Q4_K, n_rows, row_elems, 0U) == 0, "q4_k mt failed");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q5_1t, SC_TYPE_Q5_K, n_rows, row_elems, 1U) == 0, "q5_k 1t failed");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q5_mt, SC_TYPE_Q5_K, n_rows, row_elems, 0U) == 0, "q5_k mt failed");

    /* MT vs 1T bit-exact determinism */
    CHECK(memcmp(q4_1t, q4_mt, (size_t)sc_requant_output_bytes(SC_TYPE_Q4_K, n_rows, row_elems)) == 0,
          "Q4_K 1T vs MT mismatch!");
    CHECK(memcmp(q5_1t, q5_mt, (size_t)sc_requant_output_bytes(SC_TYPE_Q5_K, n_rows, row_elems)) == 0,
          "Q5_K 1T vs MT mismatch!");

    /* Dequantize & verify zero NaN/Inf + high cosine similarity */
    sc_dequant_row_q4_k(q4_mt, f_q4, n_tot);
    sc_dequant_row_q5_k(q5_mt, f_q5, n_tot);

    uint64_t bad = 0;
    for (size_t i = 0; i < n_tot; ++i) {
        if (!isfinite(f_q4[i]) || !isfinite(f_q5[i])) bad++;
    }
    CHECK(bad == 0ULL, "non-finite values in dequantized output: %llu", (unsigned long long)bad);

    /* Verify edge rows: all-zero, const negative, const positive */
    for (uint64_t c = 0; c < row_elems; ++c) {
        CHECK(f_q4[c] == 0.0f && f_q5[c] == 0.0f, "zero row drifted at %llu", (unsigned long long)c);
        CHECK(fabsf(f_q4[row_elems + c] - f_q8[row_elems + c]) < 1e-2f, "const-neg q4 drifted");
        CHECK(fabsf(f_q5[row_elems + c] - f_q8[row_elems + c]) < 1e-2f, "const-neg q5 drifted");
        CHECK(fabsf(f_q4[2U * row_elems + c] - f_q8[2U * row_elems + c]) < 2e-2f, "const-pos q4 drifted");
        CHECK(fabsf(f_q5[2U * row_elems + c] - f_q8[2U * row_elems + c]) < 2e-2f, "const-pos q5 drifted");
    }

    const double cos_q4 = cosine_sim(f_q8, f_q4, n_tot);
    const double cos_q5 = cosine_sim(f_q8, f_q5, n_tot);
    CHECK(cos_q4 > 0.995, "Q4_K cosine=%.6f <= 0.995", cos_q4);
    CHECK(cos_q5 > 0.999, "Q5_K cosine=%.6f <= 0.999", cos_q5);

    /* Verify AVX2 vec_dot parity (matches GPU dot layout!) */
    float dot_q8[128], dot_q4[128], dot_q5[128];
    for (uint64_t r = 0; r < n_rows; ++r) {
        dot_q8[r] = sc_vec_dot_q8_0_f32(q8    + (size_t)(r * (row_elems / 32ULL)),  x_vec, (size_t)row_elems);
        dot_q4[r] = sc_vec_dot_q4_k_f32(q4_mt + (size_t)(r * (row_elems / 256ULL)), x_vec, (size_t)row_elems);
        dot_q5[r] = sc_vec_dot_q5_k_f32(q5_mt + (size_t)(r * (row_elems / 256ULL)), x_vec, (size_t)row_elems);
    }
    const double cos_dot4 = cosine_sim(dot_q8, dot_q4, (size_t)n_rows);
    const double cos_dot5 = cosine_sim(dot_q8, dot_q5, (size_t)n_rows);
    CHECK(cos_dot4 > 0.995, "Q4_K vec_dot cosine=%.6f <= 0.995", cos_dot4);
    CHECK(cos_dot5 > 0.999, "Q5_K vec_dot cosine=%.6f <= 0.999", cos_dot5);

    /* Convenience wrapper test + invalid arg guards */
    sc_ggml_type_t out_t = SC_TYPE_COUNT;
    uint64_t out_b = 0ULL;
    CHECK(sc_requant_backbone_tensor("output.weight", SC_TYPE_Q8_0, q8, q5_1t, n_rows, row_elems,
                                     true, false, 0U, &out_t, &out_b) == 0, "backbone wrapper output.weight");
    CHECK(out_t == SC_TYPE_Q5_K && memcmp(q5_1t, q5_mt, (size_t)out_b) == 0, "wrapper Q5_K mismatch");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q4_mt, SC_TYPE_Q4_K, 1ULL, 128ULL, 1U) < 0, "non-256 multiple must fail");
    CHECK(sc_requant_q8_0_to_qk_mt(q8, q4_mt, SC_TYPE_F32, 1ULL, 256ULL, 1U) < 0, "invalid dst_type must fail");

    printf("PASS: Requant accuracy (Q4_K cos=%.6f dot=%.6f | Q5_K cos=%.6f dot=%.6f | 0 NaN/Inf | 1T==MT exact)\n",
           cos_q4, cos_dot4, cos_q5, cos_dot5);

    free(f_orig); free(q8); free(f_q8);
    free(q4_1t);  free(q4_mt); free(q5_1t); free(q5_mt);
    free(f_q4);   free(f_q5);  free(x_vec);
}

/* ---- Test 4: 256 MiB Multi-Threaded Throughput Benchmark (extrapolated to 1,970 MiB) ---- */
static void test_requant_benchmark(void) {
    /* 256 MiB of Q8_0 = 268,435,456 B. With row_elems = 2048 -> 64 Q8_0 blocks/row = 2,176 B/row.
       123,362 rows = 268,435,712 B (~256.00 MiB). */
    const uint64_t row_elems = 2048ULL;
    const uint64_t n_rows    = 123362ULL;
    const uint64_t src_bytes = sc_requant_output_bytes(SC_TYPE_Q8_0, n_rows, row_elems);
    const uint64_t q4_bytes  = sc_requant_output_bytes(SC_TYPE_Q4_K, n_rows, row_elems);
    const uint64_t q5_bytes  = sc_requant_output_bytes(SC_TYPE_Q5_K, n_rows, row_elems);

    uint8_t *src = (uint8_t *)malloc((size_t)src_bytes);
    uint8_t *dst = (uint8_t *)malloc((size_t)q5_bytes);
    CHECK(src != NULL && dst != NULL, "benchmark OOM");
    if (!src || !dst) { free(src); free(dst); return; }

    /* Fill 1 MiB template with realistic Q8_0 weights and tile across 256 MiB */
    const uint64_t tpl_rows = 512ULL;
    float tmp_row[2048];
    for (uint64_t r = 0; r < tpl_rows; ++r) {
        for (uint64_t c = 0; c < row_elems; ++c) tmp_row[c] = rng_weight(0.06f);
        sc_quantize_row_q8_0(tmp_row, (sc_block_q8_0_t *)(src + r * 2176ULL), (size_t)row_elems);
    }
    const size_t tpl_bytes = (size_t)(tpl_rows * 2176ULL);
    for (size_t off = tpl_bytes; off < (size_t)src_bytes; off += tpl_bytes) {
        size_t chunk = ((size_t)src_bytes - off < tpl_bytes) ? ((size_t)src_bytes - off) : tpl_bytes;
        memcpy(src + off, src, chunk);
    }

    /* Warmup */
    CHECK(sc_requant_q8_0_to_qk_mt(src, dst, SC_TYPE_Q4_K, 4096ULL, row_elems, 0U) == 0, "warmup q4");

    double best_q4 = 1e9, best_q5 = 1e9;
    for (int it = 0; it < 3; ++it) {
        double t0 = now_sec();
        CHECK(sc_requant_q8_0_to_qk_mt(src, dst, SC_TYPE_Q4_K, n_rows, row_elems, 0U) == 0, "bench q4");
        double dt = now_sec() - t0;
        if (dt < best_q4) best_q4 = dt;
    }
    for (int it = 0; it < 3; ++it) {
        double t0 = now_sec();
        CHECK(sc_requant_q8_0_to_qk_mt(src, dst, SC_TYPE_Q5_K, n_rows, row_elems, 0U) == 0, "bench q5");
        double dt = now_sec() - t0;
        if (dt < best_q5) best_q5 = dt;
    }

    const double src_mib   = (double)src_bytes / 1048576.0;
    const double gbs_q4    = ((double)src_bytes / 1e9) / best_q4;
    const double gbs_q5    = ((double)src_bytes / 1e9) / best_q5;
    /* Exact Shard 1 workload: 1,454.56 MiB Q8_0->Q4_K + 515.31 MiB Q8_0->Q5_K = 1,969.88 MiB */
    const double est_q4_s  = best_q4 * (1454.5625 / src_mib);
    const double est_q5_s  = best_q5 * (515.3125  / src_mib);
    const double est_tot_s = est_q4_s + est_q5_s;

    printf("Benchmark (%.2f MiB Q8_0 MT):\n", src_mib);
    printf("  Q8_0 -> Q4_K (%.2f MiB dst): %.1f ms (%.2f GB/s src)\n",
           (double)q4_bytes / 1048576.0, best_q4 * 1e3, gbs_q4);
    printf("  Q8_0 -> Q5_K (%.2f MiB dst): %.1f ms (%.2f GB/s src)\n",
           (double)q5_bytes / 1048576.0, best_q5 * 1e3, gbs_q5);
    printf("  Extrapolated Full 1,969.88 MiB Backbone: %.1f ms (%.3f s) [target < 1.000 s]\n",
           est_tot_s * 1e3, est_tot_s);

    CHECK(est_tot_s < 1.0, "1,970 MiB requant extrapolated %.3f s >= 1.0 s target!", est_tot_s);

    free(src);
    free(dst);
}

int main(int argc, char **argv) {
    const char *s1 = (argc > 1) ? argv[1] : "C:\\models\\qwen4-35b-a3b\\shard1_header_12mb.bin";
    const char *s2 = (argc > 2) ? argv[2] : "C:\\models\\qwen4-35b-a3b\\shard2_header_4kb.bin";

    printf("=== Scoria Phase 5 Requantizer Test Suite ===\n");
    test_shard1_classification(s1, s2);
    test_bf16_to_f16();
    test_requant_accuracy_and_edges();
    test_requant_benchmark();

    if (g_fails != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    printf("ALL REQUANT TESTS PASSED (0 failures)\n");
    return 0;
}
