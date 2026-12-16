#include "scoria_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x12345678U;
static uint32_t rng_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00FFFFFFU) / (float)0x01000000U);
}

static float ref_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t u;
    if (exp == 0U) {
        if (mant == 0U) {
            u = sign;
        } else {
            while ((mant & 0x0400U) == 0U) { mant <<= 1; exp--; }
            exp++;
            mant &= ~0x0400U;
            u = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        u = sign | 0x7F800000U | (mant << 13);
    } else {
        u = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void ref_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63U);
        *m = (uint8_t)(q[j + 4] & 63U);
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

static int fail_count = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        fail_count++; \
    } \
} while (0)

static void test_fp16_bf16(void) {
    /* Exhaustive check of all 65,536 FP16 bit patterns */
    for (uint32_t h = 0; h < 65536U; ++h) {
        float a = sc_fp16_to_fp32((uint16_t)h);
        float b = ref_fp16_to_fp32((uint16_t)h);
        if (isnan(b)) {
            CHECK(isnan(a), "fp16 NaN mismatch at 0x%04x", h);
        } else {
            uint32_t ua, ub;
            memcpy(&ua, &a, 4);
            memcpy(&ub, &b, 4);
            CHECK(ua == ub, "fp16 bit mismatch at 0x%04x: got 0x%08x want 0x%08x", h, ua, ub);
        }
        /* Round-trip non-NaN */
        if (!isnan(b)) {
            uint16_t rt = sc_fp32_to_fp16(b);
            CHECK(rt == (uint16_t)h, "fp16 roundtrip mismatch at 0x%04x: got 0x%04x", h, rt);
        }
    }

    /* BF16 exact shift + round-to-nearest-even */
    const uint16_t bf_cases[] = { 0x0000U, 0x8000U, 0x3F80U, 0xBF80U, 0x4049U, 0x7F80U, 0xFF80U };
    for (size_t i = 0; i < sizeof(bf_cases) / sizeof(bf_cases[0]); ++i) {
        float f = sc_bf16_to_fp32(bf_cases[i]);
        uint16_t rt = sc_fp32_to_bf16(f);
        CHECK(rt == bf_cases[i], "bf16 roundtrip mismatch idx=%zu", i);
    }
    /* Tie-to-even test: 1.0 + 0.5 ULP(bf16) -> stays even (0x3F80); +1.5 ULP -> rounds to even (0x3F82) */
    uint32_t tie_even = 0x3F808000U, tie_odd = 0x3F818000U;
    float fe, fo;
    memcpy(&fe, &tie_even, 4);
    memcpy(&fo, &tie_odd, 4);
    CHECK(sc_fp32_to_bf16(fe) == 0x3F80U, "bf16 tie-to-even failed");
    CHECK(sc_fp32_to_bf16(fo) == 0x3F82U, "bf16 tie-to-odd->even failed");
    printf("PASS: FP16 exhaustive (65536 values) & BF16 conversions\n");
}

static void check_dequant_and_dot(const char *name, uint32_t type, const void *buf,
                                  const float *ref_w, const float *x, size_t n) {
    float *dq = (float *)malloc(n * sizeof(float));
    CHECK(sc_dequant_row(type, buf, dq, n), "%s sc_dequant_row failed", name);

    float max_dq_err = 0.0f;
    double ref_dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float e = fabsf(dq[i] - ref_w[i]);
        if (e > max_dq_err) max_dq_err = e;
        ref_dot += (double)ref_w[i] * (double)x[i];
    }
    CHECK(max_dq_err == 0.0f, "%s dequant mismatch vs ggml scalar ref: max_err=%g", name, max_dq_err);

    float got_dot = sc_vec_dot(type, buf, x, n);
    float abs_err = fabsf(got_dot - (float)ref_dot);
    float rel_err = abs_err / fmaxf(fabsf((float)ref_dot), 1.0f);
    CHECK(rel_err < 1e-5f, "%s vec_dot mismatch: got=%.7f ref=%.7f rel=%.2e",
          name, got_dot, (float)ref_dot, rel_err);

    printf("PASS: %-6s (n=%zu) dequant_err=%.1e dot_rel_err=%.2e\n", name, n, max_dq_err, rel_err);
    free(dq);
}

int main(void) {
    test_fp16_bf16();

    const size_t N = 2048U; /* exact qwen4exp hidden_size, multiple of 256 and 32 */
    float *x   = (float *)malloc(N * sizeof(float));
    float *ref = (float *)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; ++i) x[i] = rng_f32(-1.5f, 1.5f);

    /* 1. F32 */
    {
        float *w = (float *)malloc(N * sizeof(float));
        for (size_t i = 0; i < N; ++i) w[i] = ref[i] = rng_f32(-2.0f, 2.0f);
        check_dequant_and_dot("F32", SC_TYPE_F32, w, ref, x, N);
        free(w);
    }

    /* 2. F16 */
    {
        uint16_t *w = (uint16_t *)malloc(N * sizeof(uint16_t));
        for (size_t i = 0; i < N; ++i) {
            w[i] = sc_fp32_to_fp16(rng_f32(-3.0f, 3.0f));
            ref[i] = ref_fp16_to_fp32(w[i]);
        }
        check_dequant_and_dot("F16", SC_TYPE_F16, w, ref, x, N);
        /* Test sc_quantize_row_f16 */
        uint16_t *q16 = (uint16_t *)malloc(N * sizeof(uint16_t));
        sc_quantize_row_f16(ref, q16, N);
        CHECK(memcmp(w, q16, N * sizeof(uint16_t)) == 0, "sc_quantize_row_f16 roundtrip mismatch");
        free(q16);
        free(w);
    }

    /* 3. BF16 */
    {
        uint16_t *w = (uint16_t *)malloc(N * sizeof(uint16_t));
        for (size_t i = 0; i < N; ++i) {
            w[i] = sc_fp32_to_bf16(rng_f32(-3.0f, 3.0f));
            uint32_t u = (uint32_t)w[i] << 16;
            memcpy(&ref[i], &u, 4);
        }
        check_dequant_and_dot("BF16", SC_TYPE_BF16, w, ref, x, N);
        free(w);
    }

    /* 4. Q4_1 */
    {
        const size_t nb = N / 32U;
        sc_block_q4_1_t *w = (sc_block_q4_1_t *)malloc(nb * sizeof(sc_block_q4_1_t));
        for (size_t i = 0; i < nb; ++i) {
            w[i].d = sc_fp32_to_fp16(rng_f32(0.01f, 0.25f));
            w[i].m = sc_fp32_to_fp16(rng_f32(-1.0f, 1.0f));
            float d = ref_fp16_to_fp32(w[i].d);
            float m = ref_fp16_to_fp32(w[i].m);
            for (int j = 0; j < 16; ++j) {
                w[i].qs[j] = (uint8_t)(rng_u32() & 0xFFU);
                ref[i * 32U + j]      = (float)(w[i].qs[j] & 0x0FU) * d + m;
                ref[i * 32U + j + 16] = (float)(w[i].qs[j] >> 4)    * d + m;
            }
        }
        check_dequant_and_dot("Q4_1", SC_TYPE_Q4_1, w, ref, x, N);
        free(w);
    }

    /* 5. Q8_0 (also verify quantize_row_q8_0 accuracy) */
    {
        const size_t nb = N / 32U;
        sc_block_q8_0_t *w = (sc_block_q8_0_t *)malloc(nb * sizeof(sc_block_q8_0_t));
        float *orig = (float *)malloc(N * sizeof(float));
        for (size_t i = 0; i < N; ++i) orig[i] = rng_f32(-2.0f, 2.0f);
        sc_quantize_row_q8_0(orig, w, N);

        float max_qerr = 0.0f;
        for (size_t i = 0; i < nb; ++i) {
            float d = ref_fp16_to_fp32(w[i].d);
            for (int j = 0; j < 32; ++j) {
                ref[i * 32U + j] = (float)w[i].qs[j] * d;
                float e = fabsf(ref[i * 32U + j] - orig[i * 32U + j]);
                if (e > max_qerr) max_qerr = e;
            }
        }
        CHECK(max_qerr < 0.02f, "Q8_0 quantize error too large: %g", max_qerr);
        check_dequant_and_dot("Q8_0", SC_TYPE_Q8_0, w, ref, x, N);
        free(orig);
        free(w);
    }

    /* 6. Q4_K */
    {
        const size_t nb = N / 256U;
        sc_block_q4_k_t *w = (sc_block_q4_k_t *)malloc(nb * sizeof(sc_block_q4_k_t));
        float *y = ref;
        for (size_t i = 0; i < nb; ++i) {
            w[i].d    = sc_fp32_to_fp16(rng_f32(0.002f, 0.05f));
            w[i].dmin = sc_fp32_to_fp16(rng_f32(0.002f, 0.05f));
            for (int k = 0; k < 12; ++k)  w[i].scales[k] = (uint8_t)(rng_u32() & 0xFFU);
            for (int k = 0; k < 128; ++k) w[i].qs[k]     = (uint8_t)(rng_u32() & 0xFFU);
            float d = ref_fp16_to_fp32(w[i].d), mn = ref_fp16_to_fp32(w[i].dmin);
            const uint8_t *q = w[i].qs;
            int is = 0;
            uint8_t sc, m;
            for (int j = 0; j < 256; j += 64) {
                ref_get_scale_min_k4(is + 0, w[i].scales, &sc, &m);
                float d1 = d * (float)sc, m1 = mn * (float)m;
                ref_get_scale_min_k4(is + 1, w[i].scales, &sc, &m);
                float d2 = d * (float)sc, m2 = mn * (float)m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0FU) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)    - m2;
                q += 32; is += 2;
            }
        }
        check_dequant_and_dot("Q4_K", SC_TYPE_Q4_K, w, ref, x, N);
        free(w);
    }

    /* 7. Q5_K */
    {
        const size_t nb = N / 256U;
        sc_block_q5_k_t *w = (sc_block_q5_k_t *)malloc(nb * sizeof(sc_block_q5_k_t));
        float *y = ref;
        for (size_t i = 0; i < nb; ++i) {
            w[i].d    = sc_fp32_to_fp16(rng_f32(0.002f, 0.05f));
            w[i].dmin = sc_fp32_to_fp16(rng_f32(0.002f, 0.05f));
            for (int k = 0; k < 12; ++k)  w[i].scales[k] = (uint8_t)(rng_u32() & 0xFFU);
            for (int k = 0; k < 32; ++k)  w[i].qh[k]     = (uint8_t)(rng_u32() & 0xFFU);
            for (int k = 0; k < 128; ++k) w[i].qs[k]     = (uint8_t)(rng_u32() & 0xFFU);
            float d = ref_fp16_to_fp32(w[i].d), mn = ref_fp16_to_fp32(w[i].dmin);
            const uint8_t *ql = w[i].qs, *qh = w[i].qh;
            int is = 0;
            uint8_t sc, m, u1 = 1U, u2 = 2U;
            for (int j = 0; j < 256; j += 64) {
                ref_get_scale_min_k4(is + 0, w[i].scales, &sc, &m);
                float d1 = d * (float)sc, m1 = mn * (float)m;
                ref_get_scale_min_k4(is + 1, w[i].scales, &sc, &m);
                float d2 = d * (float)sc, m2 = mn * (float)m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((int)(ql[l] & 0x0FU) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((int)(ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
            }
        }
        check_dequant_and_dot("Q5_K", SC_TYPE_Q5_K, w, ref, x, N);
        free(w);
    }

    /* 8. IQ4_XS */
    {
        const size_t nb = N / 256U;
        sc_block_iq4_xs_t *w = (sc_block_iq4_xs_t *)malloc(nb * sizeof(sc_block_iq4_xs_t));
        float *y = ref;
        for (size_t i = 0; i < nb; ++i) {
            w[i].d        = sc_fp32_to_fp16(rng_f32(0.0005f, 0.01f));
            w[i].scales_h = (uint16_t)(rng_u32() & 0xFFFFU);
            for (int k = 0; k < 4; ++k)   w[i].scales_l[k] = (uint8_t)(rng_u32() & 0xFFU);
            for (int k = 0; k < 128; ++k) w[i].qs[k]       = (uint8_t)(rng_u32() & 0xFFU);
            float d = ref_fp16_to_fp32(w[i].d);
            const uint8_t *qs = w[i].qs;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((w[i].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
                       | (((w[i].scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = dl * (float)sc_kvalues_iq4nl[qs[j] & 0x0FU];
                    y[j + 16] = dl * (float)sc_kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32; qs += 16;
            }
        }
        check_dequant_and_dot("IQ4_XS", SC_TYPE_IQ4_XS, w, ref, x, N);
        free(w);
    }

    /* 9. Q2_K */
    {
        const size_t nb = N / 256U;
        sc_block_q2_k_t *w = (sc_block_q2_k_t *)malloc(nb * sizeof(sc_block_q2_k_t));
        float *y = ref;
        for (size_t i = 0; i < nb; ++i) {
            w[i].d    = sc_fp32_to_fp16(rng_f32(0.005f, 0.08f));
            w[i].dmin = sc_fp32_to_fp16(rng_f32(0.005f, 0.08f));
            for (int k = 0; k < 16; ++k) w[i].scales[k] = (uint8_t)(rng_u32() & 0xFFU);
            for (int k = 0; k < 64; ++k) w[i].qs[k]     = (uint8_t)(rng_u32() & 0xFFU);
            float d = ref_fp16_to_fp32(w[i].d), mn = ref_fp16_to_fp32(w[i].dmin);
            const uint8_t *q = w[i].qs;
            int is = 0;
            for (int n2 = 0; n2 < 2; ++n2) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc0 = w[i].scales[is++];
                    float dl0 = d * (float)(sc0 & 0x0FU), ml0 = mn * (float)(sc0 >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl0 * (float)((q[l] >> shift) & 3U) - ml0;
                    uint8_t sc1 = w[i].scales[is++];
                    float dl1 = d * (float)(sc1 & 0x0FU), ml1 = mn * (float)(sc1 >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl1 * (float)((q[l + 16] >> shift) & 3U) - ml1;
                    shift += 2;
                }
                q += 32;
            }
        }
        check_dequant_and_dot("Q2_K", SC_TYPE_Q2_K, w, ref, x, N);
        free(w);
    }

    /* Row byte size sanity checks matching GGUF audit */
    CHECK(sc_quant_row_bytes(SC_TYPE_Q4_1,   128U) == 80U,   "PLE row size");
    CHECK(sc_quant_row_bytes(SC_TYPE_Q8_0,  2048U) == 2176U, "token_embd row size");
    CHECK(sc_quant_row_bytes(SC_TYPE_Q2_K,  2048U) == 672U,  "Q2_K row size");
    CHECK(sc_quant_row_bytes(SC_TYPE_IQ4_XS,2048U) == 1088U, "IQ4_XS row size");
    CHECK(sc_quant_row_bytes(SC_TYPE_Q4_K,   512U) == 288U,  "Q4_K row size");
    CHECK(sc_quant_row_bytes(SC_TYPE_Q5_K,  2048U) == 1408U, "Q5_K row size");
    CHECK(sc_quant_row_bytes(SC_TYPE_F16,    256U) == 512U,  "F16 row size");

    free(x);
    free(ref);

    if (fail_count != 0) {
        fprintf(stderr, "FAILED: %d errors\n", fail_count);
        return 1;
    }
    printf("ALL QUANT CPU TESTS PASSED\n");
    return 0;
}
