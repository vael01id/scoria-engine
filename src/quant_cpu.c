#include "scoria_quant.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#define SC_USE_AVX2 1
#include <immintrin.h>
#else
#define SC_USE_AVX2 0
#endif

const int8_t sc_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

/* Exact IEEE 754 binary16 -> binary32 */
float sc_fp16_to_fp32(uint16_t h) {
#if SC_USE_AVX2
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    if (exp == 0U) {
        if (mant == 0U) return u32_to_f32(sign);
        while ((mant & 0x0400U) == 0U) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400U;
        return u32_to_f32(sign | ((exp + 112U) << 23) | (mant << 13));
    }
    if (exp == 31U) {
        return u32_to_f32(sign | 0x7F800000U | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 112U) << 23) | (mant << 13));
#endif
}

/* Exact IEEE 754 binary32 -> binary16 (round-to-nearest-even) */
uint16_t sc_fp32_to_fp16(float f) {
#if SC_USE_AVX2
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
#else
    uint32_t u    = f32_to_u32(f);
    uint32_t sign = (u >> 16) & 0x8000U;
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u >= 0x47800000U) {
        if (abs_u > 0x7F800000U) {
            return (uint16_t)(sign | 0x7E00U | ((abs_u >> 13) & 0x03FFU));
        }
        return (uint16_t)(sign | 0x7C00U);
    }
    if (abs_u < 0x38800000U) {
        uint32_t exp = abs_u >> 23;
        if (exp < 102U) return (uint16_t)sign;
        uint32_t mant = (abs_u & 0x007FFFFFU) | 0x00800000U;
        uint32_t shift = 126U - exp;
        uint32_t round_bit = 1U << (shift - 1U);
        uint32_t rem = mant & ((1U << shift) - 1U);
        uint32_t res = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (res & 1U))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t exp = (abs_u >> 23) - 112U;
    uint32_t mant = abs_u & 0x007FFFFFU;
    uint32_t res = (exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (res & 1U))) res++;
    return (uint16_t)(sign | res);
#endif
}

float sc_bf16_to_fp32(uint16_t b) {
    return u32_to_f32((uint32_t)b << 16);
}

uint16_t sc_fp32_to_bf16(float f) {
    uint32_t u = f32_to_u32(f);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((u >> 16) | 0x0040U);
    }
    uint32_t bias = 0x00007FFFU + ((u >> 16) & 1U);
    return (uint16_t)((u + bias) >> 16);
}

size_t sc_quant_row_bytes(uint32_t ggml_type, size_t n) {
    if (ggml_type == SC_TYPE_F16) return n * 2U;
    sc_type_traits_t tr = sc_ggml_type_traits(ggml_type);
    if (tr.block_size == 0U || (n % tr.block_size) != 0U) return 0U;
    return (n / tr.block_size) * (size_t)tr.type_size;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63U);
        *m = (uint8_t)(q[j + 4] & 63U);
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

#if SC_USE_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

/* ---- Quantization ---- */

void sc_quantize_row_q8_0(const float *src, sc_block_q8_0_t *dst, size_t n) {
    const size_t nb = n / 32U;
    for (size_t i = 0; i < nb; ++i) {
        const float *x = src + i * 32U;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(x[j]);
            if (a > amax) amax = a;
        }
        const float d  = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[i].d = sc_fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            float q = roundf(x[j] * id);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            dst[i].qs[j] = (int8_t)q;
        }
    }
}

void sc_quantize_row_f16(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#if SC_USE_AVX2
    for (; i + 8U <= n; i += 8U) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = sc_fp32_to_fp16(src[i]);
    }
}

/* ---- Dequantization (bit-for-bit identical to ggml-quants.c) ---- */

void sc_dequant_row_f32(const float *src, float *dst, size_t n) {
    memcpy(dst, src, n * sizeof(float));
}

void sc_dequant_row_f16(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
#if SC_USE_AVX2
    for (; i + 8U <= n; i += 8U) {
        __m128i h = _mm_loadu_si128((const __m128i *)(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = sc_fp16_to_fp32(src[i]);
    }
}

void sc_dequant_row_bf16(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
#if SC_USE_AVX2
    for (; i + 8U <= n; i += 8U) {
        __m128i b = _mm_loadu_si128((const __m128i *)(src + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = sc_bf16_to_fp32(src[i]);
    }
}

void sc_dequant_row_q4_1(const sc_block_q4_1_t *src, float *dst, size_t n) {
    const size_t nb = n / 32U;
    for (size_t i = 0; i < nb; ++i) {
        const float d = sc_fp16_to_fp32(src[i].d);
        const float m = sc_fp16_to_fp32(src[i].m);
        float *y = dst + i * 32U;
        for (int j = 0; j < 16; ++j) {
            const int x0 = src[i].qs[j] & 0x0F;
            const int x1 = src[i].qs[j] >> 4;
            y[j]      = (float)x0 * d + m;
            y[j + 16] = (float)x1 * d + m;
        }
    }
}

void sc_dequant_row_q8_0(const sc_block_q8_0_t *src, float *dst, size_t n) {
    const size_t nb = n / 32U;
    for (size_t i = 0; i < nb; ++i) {
        const float d = sc_fp16_to_fp32(src[i].d);
        float *y = dst + i * 32U;
#if SC_USE_AVX2
        __m256 vd = _mm256_set1_ps(d);
        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(src[i].qs + j));
            __m256 vf  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            _mm256_storeu_ps(y + j, _mm256_mul_ps(vf, vd));
        }
#else
        for (int j = 0; j < 32; ++j) {
            y[j] = (float)src[i].qs[j] * d;
        }
#endif
    }
}

void sc_dequant_row_q2_k(const sc_block_q2_k_t *src, float *dst, size_t n) {
    const size_t nb = n / 256U;
    float *y = dst;
    for (size_t i = 0; i < nb; ++i) {
        const float d   = sc_fp16_to_fp32(src[i].d);
        const float min = sc_fp16_to_fp32(src[i].dmin);
        const uint8_t *q = src[i].qs;
        int is = 0;
        for (int n2 = 0; n2 < 2; ++n2) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = src[i].scales[is++];
                float dl = d   * (float)(sc & 0x0FU);
                float ml = min * (float)(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (float)((q[l] >> shift) & 3U) - ml;
                }
                sc = src[i].scales[is++];
                dl = d   * (float)(sc & 0x0FU);
                ml = min * (float)(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (float)((q[l + 16] >> shift) & 3U) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

void sc_dequant_row_q4_k(const sc_block_q4_k_t *src, float *dst, size_t n) {
    const size_t nb = n / 256U;
    float *y = dst;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *q = src[i].qs;
        const float d   = sc_fp16_to_fp32(src[i].d);
        const float min = sc_fp16_to_fp32(src[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, src[i].scales, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = min * (float)m;
            get_scale_min_k4(is + 1, src[i].scales, &sc, &m);
            const float d2 = d * (float)sc;
            const float m2 = min * (float)m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0FU) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)     - m2;
            q += 32;
            is += 2;
        }
    }
}

void sc_dequant_row_q5_k(const sc_block_q5_k_t *src, float *dst, size_t n) {
    const size_t nb = n / 256U;
    float *y = dst;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *ql = src[i].qs;
        const uint8_t *qh = src[i].qh;
        const float d   = sc_fp16_to_fp32(src[i].d);
        const float min = sc_fp16_to_fp32(src[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1U, u2 = 2U;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, src[i].scales, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = min * (float)m;
            get_scale_min_k4(is + 1, src[i].scales, &sc, &m);
            const float d2 = d * (float)sc;
            const float m2 = min * (float)m;
            for (int l = 0; l < 32; ++l) {
                const int q5 = (int)(ql[l] & 0x0FU) + ((qh[l] & u1) ? 16 : 0);
                *y++ = d1 * (float)q5 - m1;
            }
            for (int l = 0; l < 32; ++l) {
                const int q5 = (int)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                *y++ = d2 * (float)q5 - m2;
            }
            ql += 32;
            is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
    }
}

void sc_dequant_row_iq4_xs(const sc_block_iq4_xs_t *src, float *dst, size_t n) {
    const size_t nb = n / 256U;
    float *y = dst;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *qs = src[i].qs;
        const float d = sc_fp16_to_fp32(src[i].d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((src[i].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
                         | (((src[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j +  0] = dl * (float)sc_kvalues_iq4nl[qs[j] & 0x0FU];
                y[j + 16] = dl * (float)sc_kvalues_iq4nl[qs[j] >> 4];
            }
            y  += 32;
            qs += 16;
        }
    }
}

void sc_dequant_row_kbvq(const sc_block_kbvq_t *src, const uint32_t *cb1024, float *dst, size_t n) {
    const size_t nb = n / 256U;
    float *y = dst;
    for (size_t i = 0; i < nb; ++i) {
        uint64_t h64 = 0ULL;
        memcpy(&h64, &src[i].d, sizeof(h64));
        const float d = sc_fp16_to_fp32(src[i].d);
        for (uint32_t ib = 0U; ib < 8U; ++ib) {
            const uint32_t field   = (uint32_t)((h64 >> (16U + ib * 6U)) & 0x3FULL);
            const float    dl      = d * (float)(field & 31U);
            const uint32_t cb_base = (field >> 5U) << 9U;
            const uint8_t *idxs    = src[i].idx + (size_t)ib * 8U;
            const uint8_t  qhb     = src[i].qh[ib];
            for (uint32_t j = 0U; j < 8U; ++j) {
                uint32_t idx9 = (uint32_t)idxs[j] | (((uint32_t)(qhb >> j) & 1U) << 8U);
                uint32_t w4   = cb1024[cb_base + idx9];
                int8_t c[4];
                memcpy(c, &w4, 4U);
                y[0] = dl * (float)c[0];
                y[1] = dl * (float)c[1];
                y[2] = dl * (float)c[2];
                y[3] = dl * (float)c[3];
                y += 4;
            }
        }
    }
}

void sc_dequant_row_q3_s(const sc_block_q3_s_t *src, float *dst, size_t n) {
    const size_t nb = n / 256U;
    float *y = dst;
    for (size_t i = 0; i < nb; ++i) {
        const sc_block_q3_s_t *b = &src[i];
        const float d = sc_fp16_to_fp32(b->d);
        for (uint32_t ib = 0U; ib < 8U; ++ib) {
            const uint32_t b_lo = (uint32_t)b->scales[ib];
            const uint32_t b_hi = ((uint32_t)b->scales[8U + (ib >> 1U)] >> ((ib & 1U) * 4U)) & 0xFU;
            const float ds0 = d * (float)((int32_t)((b_lo & 0xFU) | ((b_hi & 3U) << 4U)) - 32);
            const float ds1 = d * (float)((int32_t)((b_lo >> 4U)  | ((b_hi >> 2U) << 4U)) - 32);
            const uint32_t h32 = b->qh[ib];
            const uint32_t q0  = b->qs[ib * 2U];
            const uint32_t q1  = b->qs[ib * 2U + 1U];
            for (uint32_t g = 0U; g < 8U; ++g) {
                const uint32_t q_word = (g < 4U) ? q0 : q1;
                const uint32_t q_sh   = 2U * (g & 3U);
                const float    ds     = (g < 4U) ? ds0 : ds1;
                for (uint32_t j = 0U; j < 4U; ++j) {
                    const uint32_t lo   = (q_word >> (8U * j + q_sh)) & 3U;
                    const uint32_t hi   = (h32 >> (8U * j + g)) & 1U;
                    const int32_t  q_s8 = (int32_t)(lo | (hi << 2U)) - 4;
                    y[ib * 32U + g * 4U + j] = ds * (float)q_s8;
                }
            }
        }
        y += 256U;
    }
}

bool sc_dequant_row(uint32_t ggml_type, const void *src, float *dst, size_t n) {
    switch (ggml_type) {
        case SC_TYPE_F32:    sc_dequant_row_f32((const float *)src, dst, n); return true;
        case SC_TYPE_F16:    sc_dequant_row_f16((const uint16_t *)src, dst, n); return true;
        case SC_TYPE_BF16:   sc_dequant_row_bf16((const uint16_t *)src, dst, n); return true;
        case SC_TYPE_Q4_1:   sc_dequant_row_q4_1((const sc_block_q4_1_t *)src, dst, n); return true;
        case SC_TYPE_Q8_0:   sc_dequant_row_q8_0((const sc_block_q8_0_t *)src, dst, n); return true;
        case SC_TYPE_Q2_K:   sc_dequant_row_q2_k((const sc_block_q2_k_t *)src, dst, n); return true;
        case SC_TYPE_Q4_K:   sc_dequant_row_q4_k((const sc_block_q4_k_t *)src, dst, n); return true;
        case SC_TYPE_Q5_K:   sc_dequant_row_q5_k((const sc_block_q5_k_t *)src, dst, n); return true;
        case SC_TYPE_IQ4_XS: sc_dequant_row_iq4_xs((const sc_block_iq4_xs_t *)src, dst, n); return true;
        case SC_TYPE_Q3_S:   sc_dequant_row_q3_s((const sc_block_q3_s_t *)src, dst, n); return true;
        default:             return false;
    }
}

/* ---- AVX2/FMA3/F16C Vector Dot Products ---- */

float sc_vec_dot_f32(const float *w, const float *x, size_t n) {
    size_t i = 0;
    float sum = 0.0f;
#if SC_USE_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16U <= n; i += 16U) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),      _mm256_loadu_ps(x + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8U), _mm256_loadu_ps(x + i + 8U), acc1);
    }
    for (; i + 8U <= n; i += 8U) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    }
    sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
#endif
    for (; i < n; ++i) sum += w[i] * x[i];
    return sum;
}

float sc_vec_dot_f16_f32(const uint16_t *w, const float *x, size_t n) {
    size_t i = 0;
    float sum = 0.0f;
#if SC_USE_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16U <= n; i += 16U) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8U)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i),      acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8U), acc1);
    }
    for (; i + 8U <= n; i += 8U) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    }
    sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
#endif
    for (; i < n; ++i) sum += sc_fp16_to_fp32(w[i]) * x[i];
    return sum;
}

float sc_vec_dot_bf16_f32(const uint16_t *w, const float *x, size_t n) {
    size_t i = 0;
    float sum = 0.0f;
#if SC_USE_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16U <= n; i += 16U) {
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i))), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i + 8U))), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i),      acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8U), acc1);
    }
    for (; i + 8U <= n; i += 8U) {
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + i))), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    }
    sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
#endif
    for (; i < n; ++i) sum += sc_bf16_to_fp32(w[i]) * x[i];
    return sum;
}

float sc_vec_dot_q4_1_f32(const sc_block_q4_1_t *w, const float *x, size_t n) {
    const size_t nb = n / 32U;
#if SC_USE_AVX2
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const float d = sc_fp16_to_fp32(w[i].d);
        const float m = sc_fp16_to_fp32(w[i].m);
        const float *xb = x + i * 32U;

        __m128i bytes = _mm_loadu_si128((const __m128i *)w[i].qs);
        __m128i qlo = _mm_and_si128(bytes, mask0f);
        __m128i qhi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);

        __m256 x0 = _mm256_loadu_ps(xb +  0);
        __m256 x1 = _mm256_loadu_ps(xb +  8);
        __m256 x2 = _mm256_loadu_ps(xb + 16);
        __m256 x3 = _mm256_loadu_ps(xb + 24);

        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlo));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qlo, 8)));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhi));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qhi, 8)));

        __m256 qx = _mm256_mul_ps(f0, x0);
        qx = _mm256_fmadd_ps(f1, x1, qx);
        qx = _mm256_fmadd_ps(f2, x2, qx);
        qx = _mm256_fmadd_ps(f3, x3, qx);

        __m256 sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), qx, acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(m), sx, acc);
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const float d = sc_fp16_to_fp32(w[i].d);
        const float m = sc_fp16_to_fp32(w[i].m);
        const float *xb = x + i * 32U;
        float qx = 0.0f, sx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            qx += (float)(w[i].qs[j] & 0x0FU) * xb[j] + (float)(w[i].qs[j] >> 4) * xb[j + 16];
            sx += xb[j] + xb[j + 16];
        }
        sum += d * qx + m * sx;
    }
    return sum;
#endif
}

float sc_vec_dot_q8_0_f32(const sc_block_q8_0_t *w, const float *x, size_t n) {
    const size_t nb = n / 32U;
#if SC_USE_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const float d = sc_fp16_to_fp32(w[i].d);
        const int8_t *qs = w[i].qs;
        const float  *xb = x + i * 32U;

        __m128i q01 = _mm_loadu_si128((const __m128i *)(qs +  0));
        __m128i q23 = _mm_loadu_si128((const __m128i *)(qs + 16));

        __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01)), _mm256_loadu_ps(xb + 0));
        b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8))), _mm256_loadu_ps(xb +  8), b);
        b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23)),                    _mm256_loadu_ps(xb + 16), b);
        b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8))), _mm256_loadu_ps(xb + 24), b);

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), b, acc);
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const float d = sc_fp16_to_fp32(w[i].d);
        const float *xb = x + i * 32U;
        float b = 0.0f;
        for (int j = 0; j < 32; ++j) b += (float)w[i].qs[j] * xb[j];
        sum += d * b;
    }
    return sum;
#endif
}

float sc_vec_dot_q2_k_f32(const sc_block_q2_k_t *w, const float *x, size_t n) {
    const size_t nb = n / 256U;
#if SC_USE_AVX2
    const __m128i mask03 = _mm_set1_epi8(0x03);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *q  = w[i].qs;
        const float   *xb = x + i * 256U;
        const float    d  = sc_fp16_to_fp32(w[i].d);
        const float    mn = sc_fp16_to_fp32(w[i].dmin);
        int is = 0;
        for (int n2 = 0; n2 < 2; ++n2) {
            __m128i b0 = _mm_loadu_si128((const __m128i *)(q + 0));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(q + 16));
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc0 = w[i].scales[is++];
                const float dl0 = d  * (float)(sc0 & 0x0FU);
                const float ml0 = mn * (float)(sc0 >> 4);
                const uint8_t sc1 = w[i].scales[is++];
                const float dl1 = d  * (float)(sc1 & 0x0FU);
                const float ml1 = mn * (float)(sc1 >> 4);

                __m128i q0 = _mm_and_si128(b0, mask03);
                __m128i q1 = _mm_and_si128(b1, mask03);

                const float *xp = xb + (size_t)j * 32U;
                __m256 xl0 = _mm256_loadu_ps(xp +  0);
                __m256 xl1 = _mm256_loadu_ps(xp +  8);
                __m256 qxl = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0)), xl0);
                qxl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8))), xl1, qxl);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dl0), qxl, acc);
                acc = _mm256_fnmadd_ps(_mm256_set1_ps(ml0), _mm256_add_ps(xl0, xl1), acc);

                __m256 xh0 = _mm256_loadu_ps(xp + 16);
                __m256 xh1 = _mm256_loadu_ps(xp + 24);
                __m256 qxh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1)), xh0);
                qxh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8))), xh1, qxh);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dl1), qxh, acc);
                acc = _mm256_fnmadd_ps(_mm256_set1_ps(ml1), _mm256_add_ps(xh0, xh1), acc);

                b0 = _mm_srli_epi16(b0, 2);
                b1 = _mm_srli_epi16(b1, 2);
            }
            q  += 32;
            xb += 128;
        }
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *q  = w[i].qs;
        const float   *xb = x + i * 256U;
        const float    d  = sc_fp16_to_fp32(w[i].d);
        const float    mn = sc_fp16_to_fp32(w[i].dmin);
        int is = 0;
        for (int n2 = 0; n2 < 2; ++n2) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc0 = w[i].scales[is++];
                const float dl0 = d  * (float)(sc0 & 0x0FU);
                const float ml0 = mn * (float)(sc0 >> 4);
                const uint8_t sc1 = w[i].scales[is++];
                const float dl1 = d  * (float)(sc1 & 0x0FU);
                const float ml1 = mn * (float)(sc1 >> 4);
                const float *xp = xb + (size_t)j * 32U;
                float q1s = 0.0f, s1 = 0.0f, q2s = 0.0f, s2 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    q1s += (float)((q[l]      >> shift) & 3U) * xp[l];
                    s1  += xp[l];
                    q2s += (float)((q[l + 16] >> shift) & 3U) * xp[l + 16];
                    s2  += xp[l + 16];
                }
                sum += dl0 * q1s - ml0 * s1 + dl1 * q2s - ml1 * s2;
                shift += 2;
            }
            q  += 32;
            xb += 128;
        }
    }
    return sum;
#endif
}

float sc_vec_dot_q4_k_f32(const sc_block_q4_k_t *w, const float *x, size_t n) {
    const size_t nb = n / 256U;
#if SC_USE_AVX2
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *q = w[i].qs;
        const float *xb = x + i * 256U;
        const float d   = sc_fp16_to_fp32(w[i].d);
        const float min = sc_fp16_to_fp32(w[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, w[i].scales, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = min * (float)m;
            get_scale_min_k4(is + 1, w[i].scales, &sc, &m);
            const float d2 = d * (float)sc;
            const float m2 = min * (float)m;

            __m128i b0 = _mm_loadu_si128((const __m128i *)(q +  0));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(q + 16));
            __m128i lo0 = _mm_and_si128(b0, mask0f);
            __m128i lo1 = _mm_and_si128(b1, mask0f);
            __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), mask0f);
            __m128i hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), mask0f);

            __m256 xl0 = _mm256_loadu_ps(xb +  0);
            __m256 xl1 = _mm256_loadu_ps(xb +  8);
            __m256 xl2 = _mm256_loadu_ps(xb + 16);
            __m256 xl3 = _mm256_loadu_ps(xb + 24);
            __m256 qxl = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), xl0);
            qxl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), xl1, qxl);
            qxl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)),                    xl2, qxl);
            qxl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), xl3, qxl);
            __m256 sxl = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), qxl, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(m1), sxl, acc);

            __m256 xh0 = _mm256_loadu_ps(xb + 32);
            __m256 xh1 = _mm256_loadu_ps(xb + 40);
            __m256 xh2 = _mm256_loadu_ps(xb + 48);
            __m256 xh3 = _mm256_loadu_ps(xb + 56);
            __m256 qxh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), xh0);
            qxh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), xh1, qxh);
            qxh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)),                    xh2, qxh);
            qxh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), xh3, qxh);
            __m256 sxh = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), qxh, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(m2), sxh, acc);

            q  += 32;
            xb += 64;
            is += 2;
        }
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *q = w[i].qs;
        const float *xb = x + i * 256U;
        const float d   = sc_fp16_to_fp32(w[i].d);
        const float min = sc_fp16_to_fp32(w[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, w[i].scales, &sc, &m);
            const float d1 = d * (float)sc, m1 = min * (float)m;
            get_scale_min_k4(is + 1, w[i].scales, &sc, &m);
            const float d2 = d * (float)sc, m2 = min * (float)m;
            float q1 = 0.0f, s1 = 0.0f, q2 = 0.0f, s2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                q1 += (float)(q[l] & 0x0FU) * xb[l];
                s1 += xb[l];
                q2 += (float)(q[l] >> 4) * xb[l + 32];
                s2 += xb[l + 32];
            }
            sum += d1 * q1 - m1 * s1 + d2 * q2 - m2 * s2;
            q += 32; xb += 64; is += 2;
        }
    }
    return sum;
#endif
}

float sc_vec_dot_q5_k_f32(const sc_block_q5_k_t *w, const float *x, size_t n) {
    const size_t nb = n / 256U;
#if SC_USE_AVX2
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bit16  = _mm_set1_epi8(16);
    const __m128i zero   = _mm_setzero_si128();
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *ql = w[i].qs;
        const float   *xb = x + i * 256U;
        const float d   = sc_fp16_to_fp32(w[i].d);
        const float min = sc_fp16_to_fp32(w[i].dmin);
        __m128i qh0 = _mm_loadu_si128((const __m128i *)(w[i].qh +  0));
        __m128i qh1 = _mm_loadu_si128((const __m128i *)(w[i].qh + 16));
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1U, u2 = 2U;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, w[i].scales, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = min * (float)m;
            get_scale_min_k4(is + 1, w[i].scales, &sc, &m);
            const float d2 = d * (float)sc;
            const float m2 = min * (float)m;

            __m128i b0 = _mm_loadu_si128((const __m128i *)(ql +  0));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(ql + 16));

            __m128i vu1 = _mm_set1_epi8((char)u1);
            __m128i vu2 = _mm_set1_epi8((char)u2);
            __m128i h1_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), zero), bit16);
            __m128i h1_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), zero), bit16);
            __m128i h2_0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), zero), bit16);
            __m128i h2_1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), zero), bit16);

            __m128i lo0 = _mm_or_si128(_mm_and_si128(b0, mask0f), h1_0);
            __m128i lo1 = _mm_or_si128(_mm_and_si128(b1, mask0f), h1_1);
            __m128i hi0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(b0, 4), mask0f), h2_0);
            __m128i hi1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(b1, 4), mask0f), h2_1);

            __m256 xl0 = _mm256_loadu_ps(xb +  0);
            __m256 xl1 = _mm256_loadu_ps(xb +  8);
            __m256 xl2 = _mm256_loadu_ps(xb + 16);
            __m256 xl3 = _mm256_loadu_ps(xb + 24);
            __m256 qxl = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), xl0);
            qxl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), xl1, qxl);
            qxl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)),                    xl2, qxl);
            qxl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), xl3, qxl);
            __m256 sxl = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d1), qxl, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(m1), sxl, acc);

            __m256 xh0 = _mm256_loadu_ps(xb + 32);
            __m256 xh1 = _mm256_loadu_ps(xb + 40);
            __m256 xh2 = _mm256_loadu_ps(xb + 48);
            __m256 xh3 = _mm256_loadu_ps(xb + 56);
            __m256 qxh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), xh0);
            qxh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), xh1, qxh);
            qxh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)),                    xh2, qxh);
            qxh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), xh3, qxh);
            __m256 sxh = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d2), qxh, acc);
            acc = _mm256_fnmadd_ps(_mm256_set1_ps(m2), sxh, acc);

            ql += 32;
            xb += 64;
            is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *ql = w[i].qs;
        const uint8_t *qh = w[i].qh;
        const float *xb = x + i * 256U;
        const float d   = sc_fp16_to_fp32(w[i].d);
        const float min = sc_fp16_to_fp32(w[i].dmin);
        int is = 0;
        uint8_t sc, m, u1 = 1U, u2 = 2U;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, w[i].scales, &sc, &m);
            const float d1 = d * (float)sc, m1 = min * (float)m;
            get_scale_min_k4(is + 1, w[i].scales, &sc, &m);
            const float d2 = d * (float)sc, m2 = min * (float)m;
            float q1 = 0.0f, s1 = 0.0f, q2 = 0.0f, s2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                q1 += (float)((int)(ql[l] & 0x0FU) + ((qh[l] & u1) ? 16 : 0)) * xb[l];
                s1 += xb[l];
                q2 += (float)((int)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) * xb[l + 32];
                s2 += xb[l + 32];
            }
            sum += d1 * q1 - m1 * s1 + d2 * q2 - m2 * s2;
            ql += 32; xb += 64; is += 2;
            u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
        }
    }
    return sum;
#endif
}

float sc_vec_dot_iq4_xs_f32(const sc_block_iq4_xs_t *w, const float *x, size_t n) {
    const size_t nb = n / 256U;
#if SC_USE_AVX2
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i lut    = _mm_loadu_si128((const __m128i *)sc_kvalues_iq4nl);
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *qs = w[i].qs;
        const float   *xb = x + i * 256U;
        const float d = sc_fp16_to_fp32(w[i].d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((w[i].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
                         | (((w[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);

            __m128i bytes = _mm_loadu_si128((const __m128i *)qs);
            __m128i idx_lo = _mm_and_si128(bytes, mask0f);
            __m128i idx_hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);

            __m128i val_lo = _mm_shuffle_epi8(lut, idx_lo);
            __m128i val_hi = _mm_shuffle_epi8(lut, idx_hi);

            __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(val_lo)), _mm256_loadu_ps(xb + 0));
            b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(val_lo, 8))), _mm256_loadu_ps(xb +  8), b);
            b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(val_hi)),                    _mm256_loadu_ps(xb + 16), b);
            b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(val_hi, 8))), _mm256_loadu_ps(xb + 24), b);

            acc = _mm256_fmadd_ps(_mm256_set1_ps(dl), b, acc);
            qs += 16;
            xb += 32;
        }
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t *qs = w[i].qs;
        const float   *xb = x + i * 256U;
        const float d = sc_fp16_to_fp32(w[i].d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((w[i].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F)
                         | (((w[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            float b = 0.0f;
            for (int j = 0; j < 16; ++j) {
                b += (float)sc_kvalues_iq4nl[qs[j] & 0x0FU] * xb[j]
                   + (float)sc_kvalues_iq4nl[qs[j] >> 4]    * xb[j + 16];
            }
            sum += dl * b;
            qs += 16;
            xb += 32;
        }
    }
    return sum;
#endif
}

float sc_vec_dot_kbvq_f32(const sc_block_kbvq_t *w, const uint32_t *cb1024, const float *x, size_t n) {
    const size_t nb = n / 256U;
#if SC_USE_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; ++i) {
        uint64_t h64 = 0ULL;
        memcpy(&h64, &w[i].d, sizeof(h64));
        const float  d  = sc_fp16_to_fp32(w[i].d);
        const float *xb = x + i * 256U;
        for (uint32_t ib = 0U; ib < 8U; ++ib) {
            const uint32_t field   = (uint32_t)((h64 >> (16U + ib * 6U)) & 0x3FULL);
            const float    dl      = d * (float)(field & 31U);
            const uint32_t cb_base = (field >> 5U) << 9U;
            const uint8_t *idxs    = w[i].idx + (size_t)ib * 8U;
            const uint8_t  qhb     = w[i].qh[ib];

            uint32_t lo[4], hi[4];
            for (uint32_t j = 0U; j < 4U; ++j) {
                uint32_t i_lo = (uint32_t)idxs[j]      | (((uint32_t)(qhb >> j)        & 1U) << 8U);
                uint32_t i_hi = (uint32_t)idxs[4U + j] | (((uint32_t)(qhb >> (4U + j)) & 1U) << 8U);
                lo[j] = cb1024[cb_base + i_lo];
                hi[j] = cb1024[cb_base + i_hi];
            }
            __m128i v_lo = _mm_loadu_si128((const __m128i *)lo);
            __m128i v_hi = _mm_loadu_si128((const __m128i *)hi);

            __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)),                    _mm256_loadu_ps(xb + 0));
            b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8))),     _mm256_loadu_ps(xb + 8),  b);
            b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)),                         _mm256_loadu_ps(xb + 16), b);
            b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8))),     _mm256_loadu_ps(xb + 24), b);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dl), b, acc);
            xb += 32;
        }
    }
    return hsum256_ps(acc);
#else
    float sum = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        uint64_t h64 = 0ULL;
        memcpy(&h64, &w[i].d, sizeof(h64));
        const float  d  = sc_fp16_to_fp32(w[i].d);
        const float *xb = x + i * 256U;
        for (uint32_t ib = 0U; ib < 8U; ++ib) {
            const uint32_t field   = (uint32_t)((h64 >> (16U + ib * 6U)) & 0x3FULL);
            const float    dl      = d * (float)(field & 31U);
            const uint32_t cb_base = (field >> 5U) << 9U;
            const uint8_t *idxs    = w[i].idx + (size_t)ib * 8U;
            const uint8_t  qhb     = w[i].qh[ib];
            float b = 0.0f;
            for (uint32_t j = 0U; j < 8U; ++j) {
                uint32_t idx9 = (uint32_t)idxs[j] | (((uint32_t)(qhb >> j) & 1U) << 8U);
                uint32_t w4   = cb1024[cb_base + idx9];
                int8_t c[4];
                memcpy(c, &w4, 4U);
                b += (float)c[0] * xb[j * 4U + 0U] + (float)c[1] * xb[j * 4U + 1U]
                   + (float)c[2] * xb[j * 4U + 2U] + (float)c[3] * xb[j * 4U + 3U];
            }
            sum += dl * b;
            xb += 32;
        }
    }
    return sum;
#endif
}

float sc_vec_dot(uint32_t ggml_type, const void *w, const float *x, size_t n) {
    switch (ggml_type) {
        case SC_TYPE_F32:    return sc_vec_dot_f32((const float *)w, x, n);
        case SC_TYPE_F16:    return sc_vec_dot_f16_f32((const uint16_t *)w, x, n);
        case SC_TYPE_BF16:   return sc_vec_dot_bf16_f32((const uint16_t *)w, x, n);
        case SC_TYPE_Q4_1:   return sc_vec_dot_q4_1_f32((const sc_block_q4_1_t *)w, x, n);
        case SC_TYPE_Q8_0:   return sc_vec_dot_q8_0_f32((const sc_block_q8_0_t *)w, x, n);
        case SC_TYPE_Q2_K:   return sc_vec_dot_q2_k_f32((const sc_block_q2_k_t *)w, x, n);
        case SC_TYPE_Q4_K:   return sc_vec_dot_q4_k_f32((const sc_block_q4_k_t *)w, x, n);
        case SC_TYPE_Q5_K:   return sc_vec_dot_q5_k_f32((const sc_block_q5_k_t *)w, x, n);
        case SC_TYPE_IQ4_XS: return sc_vec_dot_iq4_xs_f32((const sc_block_iq4_xs_t *)w, x, n);
        default:             return 0.0f;
    }
}
