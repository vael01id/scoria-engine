#include "scoria_requant.h"
#include "scoria_quant.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#define SC_REQ_AVX2 1
#include <immintrin.h>
#else
#define SC_REQ_AVX2 0
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#include <stddef.h>

#define SC_REQ_MAX_THREADS 32U

/* ---- Tensor classifier for --backbone-hybrid-q4 ---- */

static bool name_has_suffix_comp(const char *name, const char *comp) {
    const size_t nlen = strlen(name);
    const size_t clen = strlen(comp);
    if (nlen < clen) return false;
    if (memcmp(name + (nlen - clen), comp, clen) != 0) return false;
    return (nlen == clen) || (name[nlen - clen - 1U] == '.');
}

sc_ggml_type_t sc_requant_target_type_ex(
    const char *tensor_name,
    uint32_t    src_type,
    bool        hybrid_q4,
    bool        ssm_q5k_fallback,
    bool        lm_q4k
) {
    if (src_type == SC_TYPE_BF16) {
        return SC_TYPE_F16;
    }
    if (src_type != SC_TYPE_Q8_0 || !tensor_name) {
        return (sc_ggml_type_t)src_type;
    }
    if (strcmp(tensor_name, "output.weight") == 0) {
        if (lm_q4k) return SC_TYPE_Q4_K;
        return hybrid_q4 ? SC_TYPE_Q5_K : (sc_ggml_type_t)src_type;
    }
    if (!hybrid_q4) {
        return (sc_ggml_type_t)src_type;
    }
    if (strcmp(tensor_name, "token_embd.weight") == 0 ||
        strstr(tensor_name, "_exps.weight") != NULL) {
        return (sc_ggml_type_t)src_type;
    }
    if (name_has_suffix_comp(tensor_name, "attn_qkv_gate.weight") ||
        name_has_suffix_comp(tensor_name, "ssm_out.weight")) {
        return ssm_q5k_fallback ? SC_TYPE_Q5_K : SC_TYPE_Q4_K;
    }
    if (name_has_suffix_comp(tensor_name, "attn_q.weight") ||
        name_has_suffix_comp(tensor_name, "attn_k.weight") ||
        name_has_suffix_comp(tensor_name, "attn_v.weight") ||
        name_has_suffix_comp(tensor_name, "attn_output.weight")) {
        return SC_TYPE_Q4_K;
    }
    if (name_has_suffix_comp(tensor_name, "ffn_gate_shexp.weight") ||
        name_has_suffix_comp(tensor_name, "ffn_up_shexp.weight") ||
        name_has_suffix_comp(tensor_name, "ffn_down_shexp.weight")) {
        return SC_TYPE_Q4_K;
    }
    return (sc_ggml_type_t)src_type;
}

sc_ggml_type_t sc_requant_target_type(
    const char *tensor_name,
    uint32_t    src_type,
    bool        hybrid_q4,
    bool        ssm_q5k_fallback
) {
    return sc_requant_target_type_ex(tensor_name, src_type, hybrid_q4, ssm_q5k_fallback, false);
}

uint64_t sc_requant_output_bytes(
    sc_ggml_type_t dst_type,
    uint64_t       n_rows,
    uint64_t       row_elems
) {
    uint32_t bs = 0U, ts = 0U;
    if (dst_type == SC_TYPE_F16) {
        bs = 1U;
        ts = 2U;
    } else {
        sc_type_traits_t tr = sc_ggml_type_traits((uint32_t)dst_type);
        bs = tr.block_size;
        ts = tr.type_size;
    }
    if (bs == 0U || (row_elems % (uint64_t)bs) != 0ULL) return 0ULL;
    return (row_elems / (uint64_t)bs) * (uint64_t)ts * n_rows;
}

/* ---- BF16 -> F16 buffer conversion ---- */

void sc_bf16_to_f16_buf(const uint16_t *src_bf16, uint16_t *dst_f16, size_t n) {
    if (!src_bf16 || !dst_f16 || n == 0U) return;
    size_t i = 0U;
#if SC_REQ_AVX2
    for (; i + 8U <= n; i += 8U) {
        __m128i b = _mm_loadu_si128((const __m128i *)(src_bf16 + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
        __m128i h = _mm256_cvtps_ph(_mm256_castsi256_ps(u), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst_f16 + i), h);
    }
#endif
    for (; i < n; ++i) {
        dst_f16[i] = sc_fp32_to_fp16(sc_bf16_to_fp32(src_bf16[i]));
    }
}

/* ---- K-quant scale packing helpers (exact GGML layout) ---- */

static inline int req_nearest_int(float fval) {
    return (int)floorf(fval + 0.5f);
}

static inline void req_pack_scales_k4(
    const float scales[8],
    const float mins[8],
    float       max_scale,
    float       max_min,
    uint8_t     out_scales[12],
    uint16_t   *out_d,
    uint16_t   *out_dmin
) {
    const float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
    const float inv_min   = max_min   > 0.0f ? 63.0f / max_min   : 0.0f;
    for (int j = 0; j < 8; ++j) {
        int ls_i = req_nearest_int(inv_scale * scales[j]);
        int lm_i = req_nearest_int(inv_min   * mins[j]);
        uint8_t ls = (uint8_t)(ls_i < 0 ? 0 : (ls_i > 63 ? 63 : ls_i));
        uint8_t lm = (uint8_t)(lm_i < 0 ? 0 : (lm_i > 63 ? 63 : lm_i));
        if (j < 4) {
            out_scales[j]     = ls;
            out_scales[j + 4] = lm;
        } else {
            out_scales[j + 4]  = (uint8_t)((ls & 0x0FU) | ((lm & 0x0FU) << 4));
            out_scales[j - 4] |= (uint8_t)((ls >> 4) << 6);
            out_scales[j]     |= (uint8_t)((lm >> 4) << 6);
        }
    }
    *out_d    = sc_fp32_to_fp16(max_scale / 63.0f);
    *out_dmin = sc_fp32_to_fp16(max_min   / 63.0f);
}

static inline void req_get_scale_min_k4(int j, const uint8_t q[12], uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63U;
        *m = q[j + 4] & 63U;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

/* ---- AVX2 / scalar weighted-OLS 32-element sub-block fitter ---- */

#if SC_REQ_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline float hmin256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline float fit_subblock_q8_0(
    const sc_block_q8_0_t *qb,
    float                  xf_out[32],
    int                    nmax,
    float                  rmin,
    float                  rdelta,
    int                    nstep,
    float                 *out_min
) {
    float dq = sc_fp16_to_fp32(qb->d);
    if (!isfinite(dq)) dq = 0.0f;

    const __m256 vd = _mm256_set1_ps(dq);
    const __m256 x0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb->qs +  0)))), vd);
    const __m256 x1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb->qs +  8)))), vd);
    const __m256 x2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb->qs + 16)))), vd);
    const __m256 x3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb->qs + 24)))), vd);

    _mm256_storeu_ps(xf_out +  0, x0);
    _mm256_storeu_ps(xf_out +  8, x1);
    _mm256_storeu_ps(xf_out + 16, x2);
    _mm256_storeu_ps(xf_out + 24, x3);

    float xmin = hmin256_ps(_mm256_min_ps(_mm256_min_ps(x0, x1), _mm256_min_ps(x2, x3)));
    float xmax = hmax256_ps(_mm256_max_ps(_mm256_max_ps(x0, x1), _mm256_max_ps(x2, x3)));
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax <= xmin) {
        *out_min = -xmin;
        return 0.0f;
    }

    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 ax0  = _mm256_and_ps(x0, vabs);
    const __m256 ax1  = _mm256_and_ps(x1, vabs);
    const __m256 ax2  = _mm256_and_ps(x2, vabs);
    const __m256 ax3  = _mm256_and_ps(x3, vabs);
    const float  sum_abs = hsum256_ps(_mm256_add_ps(_mm256_add_ps(ax0, ax1), _mm256_add_ps(ax2, ax3)));
    const __m256 vavx = _mm256_set1_ps(sum_abs * 0.0390625f); /* ~1.25 * mean(|x|) ~= rms */
    const __m256 w0   = _mm256_add_ps(vavx, ax0);
    const __m256 w1   = _mm256_add_ps(vavx, ax1);
    const __m256 w2   = _mm256_add_ps(vavx, ax2);
    const __m256 w3   = _mm256_add_ps(vavx, ax3);

    const double sum_w = (double)sum_abs * 2.25;
    const double sum_x = (double)hsum256_ps(
        _mm256_fmadd_ps(w0, x0, _mm256_fmadd_ps(w1, x1, _mm256_fmadd_ps(w2, x2, _mm256_mul_ps(w3, x3))))
    );

    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vnmax = _mm256_set1_ps((float)nmax);
    const __m256 vmin  = _mm256_set1_ps(xmin);
    const float  inv_span = 1.0f / (xmax - xmin);

    double best_scale = (double)((xmax - xmin) / (float)nmax);
    double best_min   = (double)xmin;
    double best_obj   = 1e300;

    for (int is = -1; is <= nstep; ++is) {
        const float eff = (is < 0) ? (float)nmax : ((float)nmax + rmin + rdelta * (float)is);
        const __m256 visc = _mm256_set1_ps(eff * inv_span);

        const __m256 l0 = _mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(x0, vmin), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        const __m256 l1 = _mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(x1, vmin), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        const __m256 l2 = _mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(x2, vmin), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        const __m256 l3 = _mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(x3, vmin), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));

        const __m256 wl0 = _mm256_mul_ps(w0, l0);
        const __m256 wl1 = _mm256_mul_ps(w1, l1);
        const __m256 wl2 = _mm256_mul_ps(w2, l2);
        const __m256 wl3 = _mm256_mul_ps(w3, l3);

        const double sum_l  = (double)hsum256_ps(_mm256_add_ps(_mm256_add_ps(wl0, wl1), _mm256_add_ps(wl2, wl3)));
        const double sum_l2 = (double)hsum256_ps(
            _mm256_fmadd_ps(wl0, l0, _mm256_fmadd_ps(wl1, l1, _mm256_fmadd_ps(wl2, l2, _mm256_mul_ps(wl3, l3))))
        );
        const double sum_xl = (double)hsum256_ps(
            _mm256_fmadd_ps(wl0, x0, _mm256_fmadd_ps(wl1, x1, _mm256_fmadd_ps(wl2, x2, _mm256_mul_ps(wl3, x3))))
        );

        if (is < 0) {
            best_obj = best_scale * (best_scale * sum_l2 + 2.0 * (best_min * sum_l - sum_xl))
                     + best_min   * (best_min   * sum_w  - 2.0 * sum_x);
        }

        const double D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 1e-18) {
            double sc = (sum_w * sum_xl - sum_x * sum_l) / D;
            double mn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (mn > 0.0) {
                mn = 0.0;
                sc = (sum_l2 > 1e-18) ? (sum_xl / sum_l2) : 0.0;
            }
            if (sc < 0.0) sc = 0.0;
            const double obj = sc * (sc * sum_l2 + 2.0 * (mn * sum_l - sum_xl))
                             + mn * (mn * sum_w  - 2.0 * sum_x);
            if (obj < best_obj) {
                best_obj   = obj;
                best_scale = sc;
                best_min   = mn;
            }
        }
    }

    *out_min = (best_min < 0.0) ? (float)(-best_min) : 0.0f;
    return (best_scale > 0.0) ? (float)best_scale : 0.0f;
}

static inline __m256i quant32_to_v256_avx2(
    const float *xf,
    float        d_eff,
    float        dm_eff,
    int          nmax
) {
    if (d_eff <= 0.0f) {
        return _mm256_setzero_si256();
    }
    const __m256 vdm   = _mm256_set1_ps(dm_eff);
    const __m256 vinvd = _mm256_set1_ps(1.0f / d_eff);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vnmax = _mm256_set1_ps((float)nmax);

    const __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(xf +  0), vdm), vinvd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
    const __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(xf +  8), vdm), vinvd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
    const __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(xf + 16), vdm), vinvd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
    const __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(xf + 24), vdm), vinvd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));

    __m256i p01   = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q1), 0xD8);
    __m256i p23   = _mm256_permute4x64_epi64(_mm256_packus_epi32(q2, q3), 0xD8);
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
}

#else
static float fit_subblock_q8_0(
    const sc_block_q8_0_t *qb,
    float                  xf_out[32],
    int                    nmax,
    float                  rmin,
    float                  rdelta,
    int                    nstep,
    float                 *out_min
) {
    float dq = sc_fp16_to_fp32(qb->d);
    if (!isfinite(dq)) dq = 0.0f;
    float xmin = 0.0f, xmax = 0.0f, sum_x2 = 0.0f;
    for (int l = 0; l < 32; ++l) {
        float v = (float)qb->qs[l] * dq;
        xf_out[l] = v;
        if (l == 0) { xmin = v; xmax = v; }
        else { if (v < xmin) xmin = v; if (v > xmax) xmax = v; }
        sum_x2 += v * v;
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax <= xmin) {
        *out_min = -xmin;
        return 0.0f;
    }
    const float av_x = sqrtf(sum_x2 * 0.03125f);
    float w[32];
    double sum_w = 0.0, sum_x = 0.0;
    for (int l = 0; l < 32; ++l) {
        w[l] = av_x + fabsf(xf_out[l]);
        sum_w += (double)w[l];
        sum_x += (double)w[l] * (double)xf_out[l];
    }
    double best_scale = (double)((xmax - xmin) / (float)nmax);
    double best_min   = (double)xmin;
    double best_obj   = 1e300;
    const float inv_span = 1.0f / (xmax - xmin);

    for (int is = -1; is <= nstep; ++is) {
        const float eff = (is < 0) ? (float)nmax : ((float)nmax + rmin + rdelta * (float)is);
        const float isc = eff * inv_span;
        double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
        for (int l = 0; l < 32; ++l) {
            int q = req_nearest_int((xf_out[l] - xmin) * isc);
            if (q < 0) q = 0;
            if (q > nmax) q = nmax;
            double wl = (double)w[l] * (double)q;
            sum_l  += wl;
            sum_l2 += wl * (double)q;
            sum_xl += wl * (double)xf_out[l];
        }
        if (is < 0) {
            best_obj = best_scale * (best_scale * sum_l2 + 2.0 * (best_min * sum_l - sum_xl))
                     + best_min   * (best_min   * sum_w  - 2.0 * sum_x);
        }
        const double D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 1e-18) {
            double sc = (sum_w * sum_xl - sum_x * sum_l) / D;
            double mn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (mn > 0.0) {
                mn = 0.0;
                sc = (sum_l2 > 1e-18) ? (sum_xl / sum_l2) : 0.0;
            }
            if (sc < 0.0) sc = 0.0;
            const double obj = sc * (sc * sum_l2 + 2.0 * (mn * sum_l - sum_xl))
                             + mn * (mn * sum_w  - 2.0 * sum_x);
            if (obj < best_obj) {
                best_obj   = obj;
                best_scale = sc;
                best_min   = mn;
            }
        }
    }
    *out_min = (best_min < 0.0) ? (float)(-best_min) : 0.0f;
    return (best_scale > 0.0) ? (float)best_scale : 0.0f;
}

static void quant32_to_u8_avx2(
    const float *xf,
    float        d_eff,
    float        dm_eff,
    int          nmax,
    uint8_t      out_l[32]
) {
    if (d_eff <= 0.0f) {
        memset(out_l, 0, 32U);
        return;
    }
    const float inv_d = 1.0f / d_eff;
    for (int l = 0; l < 32; ++l) {
        int q = req_nearest_int((xf[l] + dm_eff) * inv_d);
        if (q < 0) q = 0;
        if (q > nmax) q = nmax;
        out_l[l] = (uint8_t)q;
    }
}
#endif

/* ---- Super-block converters (8 x Q8_0 -> 1 x Q4_K / Q5_K in L1 cache) ---- */

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
} sc_block_q4_k_hdr_t;

static void requant_range_q4_k_impl(
    const sc_block_q8_0_t *src,
    sc_block_q4_k_t       *dst_aos,
    uint8_t               *dst_qs,
    sc_block_q4_k_hdr_t   *dst_hdr,
    uint64_t               sb_begin,
    uint64_t               sb_end
) {
    float xf[256];
    float scales[8];
    float mins[8];
#if !SC_REQ_AVX2
    uint8_t L0[32];
    uint8_t L1[32];
#endif

    for (uint64_t sb = sb_begin; sb < sb_end; ++sb) {
        const sc_block_q8_0_t *sb_src = src + sb * 8ULL;
        uint16_t *p_d;
        uint16_t *p_dmin;
        uint8_t  *p_scales;
        uint8_t  *q;
        if (dst_hdr) {
            sc_block_q4_k_hdr_t *h = dst_hdr + sb;
            p_d      = &h->d;
            p_dmin   = &h->dmin;
            p_scales = h->scales;
            q        = dst_qs + sb * 128ULL;
        } else {
            sc_block_q4_k_t *y = dst_aos + sb;
            p_d      = &y->d;
            p_dmin   = &y->dmin;
            p_scales = y->scales;
            q        = y->qs;
        }

        float max_scale = 0.0f;
        float max_min   = 0.0f;
        for (int j = 0; j < 8; ++j) {
            scales[j] = fit_subblock_q8_0(&sb_src[j], xf + j * 32, 15, -0.55f, 0.80f, 1, &mins[j]);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j]   > max_min)   max_min   = mins[j];
        }

        req_pack_scales_k4(scales, mins, max_scale, max_min, p_scales, p_d, p_dmin);
        const float d_f  = sc_fp16_to_fp32(*p_d);
        const float dm_f = sc_fp16_to_fp32(*p_dmin);

        for (int jg = 0; jg < 4; ++jg) {
            uint8_t sc0, m0, sc1, m1;
            req_get_scale_min_k4(2 * jg + 0, p_scales, &sc0, &m0);
            req_get_scale_min_k4(2 * jg + 1, p_scales, &sc1, &m1);
#if SC_REQ_AVX2
            __m256i v0 = quant32_to_v256_avx2(xf + jg * 64 +  0, d_f * (float)sc0, dm_f * (float)m0, 15);
            __m256i v1 = quant32_to_v256_avx2(xf + jg * 64 + 32, d_f * (float)sc1, dm_f * (float)m1, 15);
            __m256i hi = _mm256_and_si256(_mm256_slli_epi16(v1, 4), _mm256_set1_epi8(-16));
            _mm256_storeu_si256((__m256i *)q, _mm256_or_si256(v0, hi));
#else
            quant32_to_u8_avx2(xf + jg * 64 +  0, d_f * (float)sc0, dm_f * (float)m0, 15, L0);
            quant32_to_u8_avx2(xf + jg * 64 + 32, d_f * (float)sc1, dm_f * (float)m1, 15, L1);
            for (int l = 0; l < 32; ++l) {
                q[l] = (uint8_t)(L0[l] | (L1[l] << 4));
            }
#endif
            q += 32;
        }
    }
}

static void requant_range_q5_k(
    const sc_block_q8_0_t *src,
    sc_block_q5_k_t       *dst,
    uint64_t               sb_begin,
    uint64_t               sb_end
) {
    float xf[256];
    float scales[8];
    float mins[8];
#if !SC_REQ_AVX2
    uint8_t L0[32];
    uint8_t L1[32];
#endif

    for (uint64_t sb = sb_begin; sb < sb_end; ++sb) {
        const sc_block_q8_0_t *sb_src = src + sb * 8ULL;
        sc_block_q5_k_t       *y      = dst + sb;

        float max_scale = 0.0f;
        float max_min   = 0.0f;
        for (int j = 0; j < 8; ++j) {
            scales[j] = fit_subblock_q8_0(&sb_src[j], xf + j * 32, 31, -0.35f, 0.50f, 0, &mins[j]);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j]   > max_min)   max_min   = mins[j];
        }

        req_pack_scales_k4(scales, mins, max_scale, max_min, y->scales, &y->d, &y->dmin);
        const float d_f  = sc_fp16_to_fp32(y->d);
        const float dm_f = sc_fp16_to_fp32(y->dmin);

        uint8_t *ql = y->qs;
#if SC_REQ_AVX2
        const __m256i v0f = _mm256_set1_epi8(0x0F);
        const __m256i v10 = _mm256_set1_epi8(0x10);
        const __m256i vf0 = _mm256_set1_epi8(-16);
        __m256i vqh = _mm256_setzero_si256();
        uint8_t m1 = 1U, m2 = 2U;
        for (int jg = 0; jg < 4; ++jg) {
            uint8_t sc0, m0, sc1, m1s;
            req_get_scale_min_k4(2 * jg + 0, y->scales, &sc0, &m0);
            req_get_scale_min_k4(2 * jg + 1, y->scales, &sc1, &m1s);
            __m256i v0 = quant32_to_v256_avx2(xf + jg * 64 +  0, d_f * (float)sc0, dm_f * (float)m0,  31);
            __m256i v1 = quant32_to_v256_avx2(xf + jg * 64 + 32, d_f * (float)sc1, dm_f * (float)m1s, 31);

            __m256i lo0 = _mm256_and_si256(v0, v0f);
            __m256i lo1 = _mm256_and_si256(_mm256_slli_epi16(v1, 4), vf0);
            _mm256_storeu_si256((__m256i *)ql, _mm256_or_si256(lo0, lo1));

            __m256i b0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v0, v10), v10), _mm256_set1_epi8((int8_t)m1));
            __m256i b1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v1, v10), v10), _mm256_set1_epi8((int8_t)m2));
            vqh = _mm256_or_si256(vqh, _mm256_or_si256(b0, b1));

            m1 = (uint8_t)(m1 << 2);
            m2 = (uint8_t)(m2 << 2);
            ql += 32;
        }
        _mm256_storeu_si256((__m256i *)y->qh, vqh);
#else
        uint8_t *qh = y->qh;
        memset(qh, 0, 32U);
        uint8_t m1 = 1U, m2 = 2U;
        for (int jg = 0; jg < 4; ++jg) {
            uint8_t sc0, m0, sc1, m1s;
            req_get_scale_min_k4(2 * jg + 0, y->scales, &sc0, &m0);
            req_get_scale_min_k4(2 * jg + 1, y->scales, &sc1, &m1s);
            quant32_to_u8_avx2(xf + jg * 64 +  0, d_f * (float)sc0, dm_f * (float)m0,  31, L0);
            quant32_to_u8_avx2(xf + jg * 64 + 32, d_f * (float)sc1, dm_f * (float)m1s, 31, L1);

            for (int l = 0; l < 32; ++l) {
                uint8_t a = L0[l];
                uint8_t b = L1[l];
                if (a > 15U) { a = (uint8_t)(a - 16U); qh[l] |= m1; }
                if (b > 15U) { b = (uint8_t)(b - 16U); qh[l] |= m2; }
                ql[l] = (uint8_t)(a | (b << 4));
            }
            m1 = (uint8_t)(m1 << 2);
            m2 = (uint8_t)(m2 << 2);
            ql += 32;
        }
#endif
    }
}

/* ---- Super-block converter: source (Q4_K/Q5_K/IQ4_XS/Q8_0/F32) -> Q2_K (84 B / 256) ---- */

static inline float fit_subblock_16(const float x[16], float *out_min, float *out_w) {
#if SC_REQ_AVX2
    const __m256 x0 = _mm256_loadu_ps(x + 0);
    const __m256 x1 = _mm256_loadu_ps(x + 8);
    float xmin = hmin256_ps(_mm256_min_ps(x0, x1));
    float xmax = hmax256_ps(_mm256_max_ps(x0, x1));
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax <= xmin) {
        *out_min = -xmin;
        *out_w   = 0.0f;
        return 0.0f;
    }
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 ax0  = _mm256_and_ps(x0, vabs);
    const __m256 ax1  = _mm256_and_ps(x1, vabs);
    const float  sum_abs = hsum256_ps(_mm256_add_ps(ax0, ax1));
    const __m256 vavx = _mm256_set1_ps(sum_abs * 0.078125f); /* 1.25 * mean(|x|) */
    const __m256 w0   = _mm256_add_ps(vavx, ax0);
    const __m256 w1   = _mm256_add_ps(vavx, ax1);
    const double sum_w = (double)sum_abs * 2.25;
    const double sum_x = (double)hsum256_ps(_mm256_fmadd_ps(w0, x0, _mm256_mul_ps(w1, x1)));

    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vnmax = _mm256_set1_ps(3.0f);
    const __m256 vmin  = _mm256_set1_ps(xmin);
    const float  inv_span = 1.0f / (xmax - xmin);

    double best_scale = (double)((xmax - xmin) / 3.0f);
    double best_min   = (double)xmin;
    double best_obj   = 1e300;

    for (int is = -1; is <= 15; ++is) {
        const float eff = (is < 0) ? 3.0f : (2.5f + 0.1f * (float)is);
        const __m256 visc = _mm256_set1_ps(eff * inv_span);
        const __m256 l0 = _mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(x0, vmin), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        const __m256 l1 = _mm256_min_ps(vnmax, _mm256_max_ps(vzero, _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(x1, vmin), visc), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        const __m256 wl0 = _mm256_mul_ps(w0, l0);
        const __m256 wl1 = _mm256_mul_ps(w1, l1);

        const double sum_l  = (double)hsum256_ps(_mm256_add_ps(wl0, wl1));
        const double sum_l2 = (double)hsum256_ps(_mm256_fmadd_ps(wl0, l0, _mm256_mul_ps(wl1, l1)));
        const double sum_xl = (double)hsum256_ps(_mm256_fmadd_ps(wl0, x0, _mm256_mul_ps(wl1, x1)));

        if (is < 0) {
            best_obj = best_scale * (best_scale * sum_l2 + 2.0 * (best_min * sum_l - sum_xl))
                     + best_min   * (best_min   * sum_w  - 2.0 * sum_x);
        }
        const double D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 1e-18) {
            double sc = (sum_w * sum_xl - sum_x * sum_l) / D;
            double mn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (mn > 0.0) {
                mn = 0.0;
                sc = (sum_l2 > 1e-18) ? (sum_xl / sum_l2) : 0.0;
            }
            if (sc < 0.0) sc = 0.0;
            const double obj = sc * (sc * sum_l2 + 2.0 * (mn * sum_l - sum_xl))
                             + mn * (mn * sum_w  - 2.0 * sum_x);
            if (obj < best_obj) {
                best_obj   = obj;
                best_scale = sc;
                best_min   = mn;
            }
        }
    }
    *out_min = (best_min < 0.0) ? (float)(-best_min) : 0.0f;
    *out_w   = sum_abs;
    return (best_scale > 0.0) ? (float)best_scale : 0.0f;
#else
    float xmin = x[0], xmax = x[0], sum_abs = 0.0f;
    for (int l = 0; l < 16; ++l) {
        if (x[l] < xmin) xmin = x[l];
        if (x[l] > xmax) xmax = x[l];
        sum_abs += fabsf(x[l]);
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax <= xmin) {
        *out_min = -xmin;
        *out_w   = 0.0f;
        return 0.0f;
    }
    const float av_x = sum_abs * 0.078125f;
    float w[16];
    double sum_w = 0.0, sum_x = 0.0;
    for (int l = 0; l < 16; ++l) {
        w[l] = av_x + fabsf(x[l]);
        sum_w += (double)w[l];
        sum_x += (double)w[l] * (double)x[l];
    }
    double best_scale = (double)((xmax - xmin) / 3.0f);
    double best_min   = (double)xmin;
    double best_obj   = 1e300;
    const float inv_span = 1.0f / (xmax - xmin);
    for (int is = -1; is <= 15; ++is) {
        const float eff = (is < 0) ? 3.0f : (2.5f + 0.1f * (float)is);
        const float isc = eff * inv_span;
        double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
        for (int l = 0; l < 16; ++l) {
            int q = req_nearest_int((x[l] - xmin) * isc);
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            double wl = (double)w[l] * (double)q;
            sum_l  += wl;
            sum_l2 += wl * (double)q;
            sum_xl += wl * (double)x[l];
        }
        if (is < 0) {
            best_obj = best_scale * (best_scale * sum_l2 + 2.0 * (best_min * sum_l - sum_xl))
                     + best_min   * (best_min   * sum_w  - 2.0 * sum_x);
        }
        const double D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 1e-18) {
            double sc = (sum_w * sum_xl - sum_x * sum_l) / D;
            double mn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (mn > 0.0) {
                mn = 0.0;
                sc = (sum_l2 > 1e-18) ? (sum_xl / sum_l2) : 0.0;
            }
            if (sc < 0.0) sc = 0.0;
            const double obj = sc * (sc * sum_l2 + 2.0 * (mn * sum_l - sum_xl))
                             + mn * (mn * sum_w  - 2.0 * sum_x);
            if (obj < best_obj) {
                best_obj   = obj;
                best_scale = sc;
                best_min   = mn;
            }
        }
    }
    *out_min = (best_min < 0.0) ? (float)(-best_min) : 0.0f;
    *out_w   = sum_abs;
    return (best_scale > 0.0) ? (float)best_scale : 0.0f;
#endif
}

static void fit_4bit_scales_q2k(
    const float vals[16],
    const float sw[16],
    uint8_t     out_q[16],
    uint16_t   *out_fp16
) {
    float max_v = 0.0f;
    for (int j = 0; j < 16; ++j) {
        if (vals[j] > max_v) max_v = vals[j];
    }
    if (max_v <= 0.0f) {
        memset(out_q, 0, 16U);
        *out_fp16 = 0U;
        return;
    }

    double best_d   = (double)(max_v / 15.0f);
    double best_err = 1e300;
    uint8_t lq[16];
    for (int is = 0; is <= 12; ++is) {
        const float iscale = (15.0f + 0.35f * (float)is) / max_v;
        double sum_wl2 = 0.0, sum_wvl = 0.0;
        for (int j = 0; j < 16; ++j) {
            int q = req_nearest_int(vals[j] * iscale);
            if (q < 0) q = 0;
            if (q > 15) q = 15;
            lq[j] = (uint8_t)q;
            const double w = (double)sw[j] + 1e-6;
            sum_wl2 += w * (double)q * (double)q;
            sum_wvl += w * (double)vals[j] * (double)q;
        }
        const double d = (sum_wl2 > 1e-18) ? (sum_wvl / sum_wl2) : (double)(max_v / 15.0f);
        double err = 0.0;
        for (int j = 0; j < 16; ++j) {
            const double diff = d * (double)lq[j] - (double)vals[j];
            err += ((double)sw[j] + 1e-6) * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_d   = d;
        }
    }

    *out_fp16 = sc_fp32_to_fp16((float)best_d);
    const float actual_d = sc_fp16_to_fp32(*out_fp16);
    if (actual_d <= 0.0f) {
        memset(out_q, 0, 16U);
        return;
    }
    const float inv_d = 1.0f / actual_d;
    for (int j = 0; j < 16; ++j) {
        int q = req_nearest_int(vals[j] * inv_d);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        out_q[j] = (uint8_t)q;
    }
}

static void requant_range_q2_k(
    uint32_t         src_type,
    const uint8_t   *src,
    sc_block_q2_k_t *dst,
    uint64_t         sb_begin,
    uint64_t         sb_end
) {
    const size_t src_sb_bytes = sc_quant_row_bytes(src_type, 256U);
    float xf[256];
    float scales[16];
    float mins[16];
    float sw[16];
    uint8_t q_sc[16];
    uint8_t q_mn[16];

    for (uint64_t sb = sb_begin; sb < sb_end; ++sb) {
        sc_dequant_row(src_type, src + sb * (uint64_t)src_sb_bytes, xf, 256U);
        sc_block_q2_k_t *y = dst + sb;

        for (int j = 0; j < 16; ++j) {
            scales[j] = fit_subblock_16(xf + j * 16, &mins[j], &sw[j]);
        }
        fit_4bit_scales_q2k(scales, sw, q_sc, &y->d);
        fit_4bit_scales_q2k(mins,   sw, q_mn, &y->dmin);

        for (int j = 0; j < 16; ++j) {
            y->scales[j] = (uint8_t)((q_sc[j] & 0x0FU) | ((q_mn[j] & 0x0FU) << 4));
        }

        const float d_f  = sc_fp16_to_fp32(y->d);
        const float dm_f = sc_fp16_to_fp32(y->dmin);
        memset(y->qs, 0, 64U);

        int is = 0;
        for (int n2 = 0; n2 < 2; ++n2) {
            uint8_t *q = y->qs + n2 * 32;
            const float *xh = xf + n2 * 128;
            for (int j = 0; j < 4; ++j) {
                const uint32_t shift = (uint32_t)j * 2U;
                const uint8_t sc0 = y->scales[is++];
                const float dl0   = d_f  * (float)(sc0 & 0x0FU);
                const float ml0   = dm_f * (float)(sc0 >> 4);
                const float inv0  = (dl0 > 0.0f) ? (1.0f / dl0) : 0.0f;
                const float *xp0  = xh + j * 32;
                for (int l = 0; l < 16; ++l) {
                    int ql = (inv0 > 0.0f) ? req_nearest_int((xp0[l] + ml0) * inv0) : 0;
                    if (ql < 0) ql = 0;
                    if (ql > 3) ql = 3;
                    q[l] = (uint8_t)(q[l] | (uint8_t)((uint32_t)ql << shift));
                }

                const uint8_t sc1 = y->scales[is++];
                const float dl1   = d_f  * (float)(sc1 & 0x0FU);
                const float ml1   = dm_f * (float)(sc1 >> 4);
                const float inv1  = (dl1 > 0.0f) ? (1.0f / dl1) : 0.0f;
                const float *xp1  = xp0 + 16;
                for (int l = 0; l < 16; ++l) {
                    int ql = (inv1 > 0.0f) ? req_nearest_int((xp1[l] + ml1) * inv1) : 0;
                    if (ql < 0) ql = 0;
                    if (ql > 3) ql = 3;
                    q[l + 16] = (uint8_t)(q[l + 16] | (uint8_t)((uint32_t)ql << shift));
                }
            }
        }
    }
}

/* ---- Multi-threaded dispatch via Win32 _beginthreadex ---- */

typedef struct {
    float cb_x[2][512];
    float cb_y[2][512];
    float cb_z[2][512];
    float cb_w[2][512];
    float cb_n2[2][512];
    float cb_rms[2];
    bool  is_antipodal;
} kbvq_tables_t;

typedef struct {
    const sc_block_q8_0_t *src;
    void                  *dst;
    void                  *dst_hdr;
    const kbvq_tables_t   *kbvq_tbl;
    sc_ggml_type_t         dst_type;
    uint32_t               src_type;
    uint64_t               sb_begin;
    uint64_t               sb_end;
} req_worker_arg_t;

static void requant_range_kbvq(
    uint32_t              src_type,
    const uint8_t        *src,
    const kbvq_tables_t  *tbl,
    sc_block_kbvq_t      *dst,
    uint64_t              sb_begin,
    uint64_t              sb_end
);

static void requant_range_q3_s(
    uint32_t         src_type,
    const uint8_t   *src,
    sc_block_q3_s_t *dst,
    uint64_t         sb_begin,
    uint64_t         sb_end
) {
    const size_t src_sb_bytes = (src_type == SC_TYPE_F32) ? (256U * sizeof(float)) : sc_quant_row_bytes(src_type, 256U);
    float xf_buf[256];

    for (uint64_t sb = sb_begin; sb < sb_end; ++sb) {
        const float *xf;
        if (src_type == SC_TYPE_F32) {
            xf = (const float *)(src + sb * 256ULL * sizeof(float));
        } else {
            sc_dequant_row(src_type, src + sb * (uint64_t)src_sb_bytes, xf_buf, 256U);
            xf = xf_buf;
        }

        float sc[16];
        float max_abs_sc = 0.0f;
        for (uint32_t s16 = 0U; s16 < 16U; ++s16) {
            const float *xp = xf + (size_t)s16 * 16U;
            double sum_x2 = 0.0;
            float max_abs = 0.0f;
            for (int j = 0; j < 16; ++j) {
                sum_x2 += (double)xp[j] * (double)xp[j];
                float a = fabsf(xp[j]);
                if (a > max_abs) max_abs = a;
            }
            if (sum_x2 <= 1e-24 || max_abs <= 1e-20f) {
                sc[s16] = 0.0f;
                continue;
            }
            const float sigma2 = (float)(sum_x2 / 16.0) + 1e-12f;
            float best_s = 0.0f;
            double best_err = 1e300;
            for (int dir = 0; dir < 2; ++dir) {
                float s = (dir == 0) ? (max_abs / 3.5f) : (-max_abs / 3.5f);
                for (int it = 0; it < 3; ++it) {
                    const float inv = (fabsf(s) > 1e-20f) ? (1.0f / s) : 0.0f;
                    double num = 0.0, den = 0.0;
                    for (int j = 0; j < 16; ++j) {
                        const float xj = xp[j];
                        const float w  = xj * xj + sigma2;
                        int q = req_nearest_int(xj * inv);
                        if (q < -4) q = -4;
                        else if (q > 3) q = 3;
                        num += (double)w * (double)xj * (double)q;
                        den += (double)w * (double)q * (double)q;
                    }
                    if (den > 1e-24) s = (float)(num / den);
                }
                const float inv = (fabsf(s) > 1e-20f) ? (1.0f / s) : 0.0f;
                double err = 0.0;
                for (int j = 0; j < 16; ++j) {
                    const float xj = xp[j];
                    const float w  = xj * xj + sigma2;
                    int q = req_nearest_int(xj * inv);
                    if (q < -4) q = -4;
                    else if (q > 3) q = 3;
                    const float diff = xj - s * (float)q;
                    err += (double)w * (double)diff * (double)diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_s   = s;
                }
            }
            sc[s16] = best_s;
            float asc = fabsf(best_s);
            if (asc > max_abs_sc) max_abs_sc = asc;
        }

        sc_block_q3_s_t *y = dst + sb;
        memset(y, 0, sizeof(*y));
        if (max_abs_sc <= 1e-20f) continue;

        y->d = sc_fp32_to_fp16(max_abs_sc / 31.0f);
        const float d_act = sc_fp16_to_fp32(y->d);
        if (fabsf(d_act) <= 1e-24f) {
            memset(y, 0, sizeof(*y));
            continue;
        }
        const float inv_d = 1.0f / d_act;
        for (uint32_t ib = 0U; ib < 8U; ++ib) {
            int isc0 = req_nearest_int(sc[ib * 2U] * inv_d);
            int isc1 = req_nearest_int(sc[ib * 2U + 1U] * inv_d);
            if (isc0 < -32) isc0 = -32; else if (isc0 > 31) isc0 = 31;
            if (isc1 < -32) isc1 = -32; else if (isc1 > 31) isc1 = 31;
            const uint32_t u0 = (uint32_t)(isc0 + 32);
            const uint32_t u1 = (uint32_t)(isc1 + 32);
            y->scales[ib] = (uint8_t)((u0 & 0xFU) | ((u1 & 0xFU) << 4U));
            const uint32_t hi4 = ((u0 >> 4U) & 3U) | (((u1 >> 4U) & 3U) << 2U);
            y->scales[8U + (ib >> 1U)] |= (uint8_t)(hi4 << ((ib & 1U) * 4U));

            const float dl[2] = { d_act * (float)isc0, d_act * (float)isc1 };
            const float *xp = xf + (size_t)ib * 32U;
            uint32_t h32 = 0U, q0 = 0U, q1 = 0U;
            for (uint32_t g = 0U; g < 8U; ++g) {
                const float s_half = dl[g >> 2U];
                const float inv_dl = (fabsf(s_half) > 1e-24f) ? (1.0f / s_half) : 0.0f;
                for (uint32_t j = 0U; j < 4U; ++j) {
                    int q = (inv_dl != 0.0f) ? req_nearest_int(xp[g * 4U + j] * inv_dl) : 0;
                    if (q < -4) q = -4;
                    else if (q > 3) q = 3;
                    const uint32_t q_u = (uint32_t)(q + 4);
                    const uint32_t lo  = q_u & 3U;
                    const uint32_t hi  = (q_u >> 2U) & 1U;
                    h32 |= hi << (8U * j + g);
                    if (g < 4U) q0 |= lo << (8U * j + 2U * g);
                    else        q1 |= lo << (8U * j + 2U * (g - 4U));
                }
            }
            y->qh[ib]          = h32;
            y->qs[ib * 2U]     = q0;
            y->qs[ib * 2U + 1] = q1;
        }
    }
}

static void req_run_chunk(const req_worker_arg_t *a) {
    if (a->dst_type == SC_TYPE_KBVQ) {
        requant_range_kbvq(a->src_type, (const uint8_t *)a->src, a->kbvq_tbl,
                           (sc_block_kbvq_t *)a->dst, a->sb_begin, a->sb_end);
    } else if (a->dst_type == SC_TYPE_Q3_S) {
        requant_range_q3_s(a->src_type, (const uint8_t *)a->src, (sc_block_q3_s_t *)a->dst,
                           a->sb_begin, a->sb_end);
    } else if (a->dst_type == SC_TYPE_Q2_K) {
        requant_range_q2_k(a->src_type, (const uint8_t *)a->src, (sc_block_q2_k_t *)a->dst,
                           a->sb_begin, a->sb_end);
    } else if (a->dst_type == SC_TYPE_Q4_K) {
        if (a->dst_hdr) {
            requant_range_q4_k_impl(a->src, NULL, (uint8_t *)a->dst,
                                    (sc_block_q4_k_hdr_t *)a->dst_hdr, a->sb_begin, a->sb_end);
        } else {
            requant_range_q4_k_impl(a->src, (sc_block_q4_k_t *)a->dst, NULL, NULL,
                                    a->sb_begin, a->sb_end);
        }
    } else {
        requant_range_q5_k(a->src, (sc_block_q5_k_t *)a->dst, a->sb_begin, a->sb_end);
    }
}

#ifdef _WIN32
static unsigned __stdcall req_win32_thread(void *p) {
    req_run_chunk((const req_worker_arg_t *)p);
    return 0U;
}

static uint32_t req_detect_threads(void) {
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0U) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors;
    }
    if (n < 1U) n = 1U;
    if (n > SC_REQ_MAX_THREADS) n = SC_REQ_MAX_THREADS;
    return (uint32_t)n;
}
#else
static void *req_posix_thread(void *p) {
    req_run_chunk((const req_worker_arg_t *)p);
    return NULL;
}

static uint32_t req_detect_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) n = 1L;
    if (n > (long)SC_REQ_MAX_THREADS) n = (long)SC_REQ_MAX_THREADS;
    return (uint32_t)n;
}
#endif

static int req_launch_workers(req_worker_arg_t *args, uint32_t nt) {
    if (nt == 1U) {
        req_run_chunk(&args[0]);
        return 0;
    }
#ifdef _WIN32
    HANDLE handles[SC_REQ_MAX_THREADS];
    uint32_t spawned = 0U;
    for (uint32_t t = 1U; t < nt; ++t) {
        uintptr_t h = _beginthreadex(NULL, 0U, req_win32_thread, &args[t], 0U, NULL);
        if (h != 0U) {
            handles[spawned++] = (HANDLE)h;
        } else {
            req_run_chunk(&args[t]);
        }
    }
    req_run_chunk(&args[0]);
    if (spawned > 0U) {
        WaitForMultipleObjects(spawned, handles, TRUE, INFINITE);
        for (uint32_t i = 0U; i < spawned; ++i) {
            CloseHandle(handles[i]);
        }
    }
#else
    pthread_t tids[SC_REQ_MAX_THREADS];
    uint32_t spawned = 0U;
    for (uint32_t t = 1U; t < nt; ++t) {
        if (pthread_create(&tids[spawned], NULL, req_posix_thread, &args[t]) == 0) {
            spawned++;
        } else {
            req_run_chunk(&args[t]);
        }
    }
    req_run_chunk(&args[0]);
    for (uint32_t i = 0U; i < spawned; ++i) {
        pthread_join(tids[i], NULL);
    }
#endif
    return 0;
}

static int requant_q8_0_to_qk_dispatch(
    const void    *src_q8_0,
    void          *dst_qk,
    void          *dst_hdr,
    sc_ggml_type_t dst_type,
    uint64_t       n_rows,
    uint64_t       row_elems,
    uint32_t       n_threads
) {
    if (!src_q8_0 || !dst_qk) return -1;
    if (dst_type != SC_TYPE_Q4_K && dst_type != SC_TYPE_Q5_K) return -2;
    if (row_elems == 0ULL || (row_elems % 256ULL) != 0ULL) return -3;
    if (n_rows == 0ULL) return 0;

    const uint64_t total_sb = n_rows * (row_elems / 256ULL);
    uint32_t nt = (n_threads == 0U) ? req_detect_threads() : n_threads;
    if (nt > SC_REQ_MAX_THREADS) nt = SC_REQ_MAX_THREADS;
    if (total_sb < 256ULL) nt = 1U;
    if ((uint64_t)nt > total_sb) nt = (uint32_t)total_sb;

    req_worker_arg_t args[SC_REQ_MAX_THREADS];
    for (uint32_t t = 0U; t < nt; ++t) {
        args[t].src      = (const sc_block_q8_0_t *)src_q8_0;
        args[t].dst      = dst_qk;
        args[t].dst_hdr  = dst_hdr;
        args[t].kbvq_tbl = NULL;
        args[t].dst_type = dst_type;
        args[t].src_type = SC_TYPE_Q8_0;
        args[t].sb_begin = (total_sb * (uint64_t)t) / (uint64_t)nt;
        args[t].sb_end   = (total_sb * (uint64_t)(t + 1U)) / (uint64_t)nt;
    }
    return req_launch_workers(args, nt);
}

int sc_requant_to_q2_k_mt(
    uint32_t    src_type,
    const void *src_data,
    void       *dst_q2_k,
    uint64_t    n_elems,
    uint32_t    n_threads
) {
    if (!src_data || !dst_q2_k) return -1;
    if (src_type != SC_TYPE_Q4_K && src_type != SC_TYPE_Q5_K &&
        src_type != SC_TYPE_IQ4_XS && src_type != SC_TYPE_Q8_0 && src_type != SC_TYPE_F32) {
        return -2;
    }
    if (n_elems == 0ULL || (n_elems % 256ULL) != 0ULL) return -3;

    const uint64_t total_sb = n_elems / 256ULL;
    uint32_t nt = (n_threads == 0U) ? req_detect_threads() : n_threads;
    if (nt > SC_REQ_MAX_THREADS) nt = SC_REQ_MAX_THREADS;
    if (total_sb < 256ULL) nt = 1U;
    if ((uint64_t)nt > total_sb) nt = (uint32_t)total_sb;

    req_worker_arg_t args[SC_REQ_MAX_THREADS];
    for (uint32_t t = 0U; t < nt; ++t) {
        args[t].src      = (const sc_block_q8_0_t *)src_data;
        args[t].dst      = dst_q2_k;
        args[t].dst_hdr  = NULL;
        args[t].kbvq_tbl = NULL;
        args[t].dst_type = SC_TYPE_Q2_K;
        args[t].src_type = src_type;
        args[t].sb_begin = (total_sb * (uint64_t)t) / (uint64_t)nt;
        args[t].sb_end   = (total_sb * (uint64_t)(t + 1U)) / (uint64_t)nt;
    }
    return req_launch_workers(args, nt);
}

/* ---- P6-4 KBVQ-MoE Antipodal 2-Codebook K-Means Trainer & AVX2 Quantizer ---- */

static inline uint32_t kbvq_pack_i8x4(int q0, int q1, int q2, int q3) {
    return ((uint32_t)(uint8_t)(int8_t)q0)
         | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
         | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
         | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

static inline uint64_t kbvq_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static inline uint16_t kbvq_best_entry(
    const float *vx4,
    float        s,
    const float *cb_x,
    const float *cb_y,
    const float *cb_z,
    const float *cb_w,
    const float *cb_n2,
    bool         antipodal
) {
    const uint32_t n_search = antipodal ? 256U : 512U;
#if SC_REQ_AVX2
    const __m256 vx = _mm256_set1_ps(vx4[0]);
    const __m256 vy = _mm256_set1_ps(vx4[1]);
    const __m256 vz = _mm256_set1_ps(vx4[2]);
    const __m256 vw = _mm256_set1_ps(vx4[3]);
    const __m256 hs = _mm256_set1_ps(0.5f * s);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256i eight = _mm256_set1_epi32(8);

    __m256  best_sc  = _mm256_set1_ps(-1e30f);
    __m256i best_idx = _mm256_setzero_si256();
    __m256i best_neg = _mm256_setzero_si256();
    __m256i cur_idx  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    for (uint32_t k = 0U; k < n_search; k += 8U) {
        __m256 dot = _mm256_mul_ps(vx, _mm256_loadu_ps(cb_x + k));
        dot = _mm256_fmadd_ps(vy, _mm256_loadu_ps(cb_y + k), dot);
        dot = _mm256_fmadd_ps(vz, _mm256_loadu_ps(cb_z + k), dot);
        dot = _mm256_fmadd_ps(vw, _mm256_loadu_ps(cb_w + k), dot);

        __m256 n2 = _mm256_loadu_ps(cb_n2 + k);
        __m256 sc, neg_m;
        if (antipodal) {
            neg_m = _mm256_cmp_ps(dot, zero, _CMP_LT_OQ);
            __m256 adot = _mm256_andnot_ps(sign_bit, dot);
            sc = _mm256_fnmadd_ps(hs, n2, adot);
        } else {
            neg_m = zero;
            sc = _mm256_fnmadd_ps(hs, n2, dot);
        }
        __m256 gt = _mm256_cmp_ps(sc, best_sc, _CMP_GT_OQ);
        best_sc  = _mm256_blendv_ps(best_sc, sc, gt);
        best_idx = _mm256_blendv_epi8(best_idx, cur_idx, _mm256_castps_si256(gt));
        best_neg = _mm256_blendv_epi8(best_neg, _mm256_castps_si256(neg_m), _mm256_castps_si256(gt));
        cur_idx  = _mm256_add_epi32(cur_idx, eight);
    }

    float sc8[8];
    int32_t idx8[8], neg8[8];
    _mm256_storeu_ps(sc8, best_sc);
    _mm256_storeu_si256((__m256i *)idx8, best_idx);
    _mm256_storeu_si256((__m256i *)neg8, best_neg);

    uint32_t best_lane = 0U;
    float    max_sc    = sc8[0];
    for (uint32_t l = 1U; l < 8U; ++l) {
        if (sc8[l] > max_sc) {
            max_sc = sc8[l];
            best_lane = l;
        }
    }
    int32_t idx = idx8[best_lane] + (neg8[best_lane] ? 256 : 0);
    return (uint16_t)idx;
#else
    float    best_sc  = -1e30f;
    uint32_t best_idx = 0U;
    const float hs = 0.5f * s;
    for (uint32_t k = 0U; k < n_search; ++k) {
        float dot = vx4[0] * cb_x[k] + vx4[1] * cb_y[k] + vx4[2] * cb_z[k] + vx4[3] * cb_w[k];
        if (antipodal) {
            float sc = fabsf(dot) - hs * cb_n2[k];
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = (dot < 0.0f) ? (k + 256U) : k;
            }
        } else {
            float sc = dot - hs * cb_n2[k];
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = k;
            }
        }
    }
    return (uint16_t)best_idx;
#endif
}

static void kbvq_build_tables(const uint32_t cb1024[1024], kbvq_tables_t *tbl) {
    memset(tbl, 0, sizeof(*tbl));
    tbl->is_antipodal = true;
    for (uint32_t c = 0U; c < 2U; ++c) {
        double sum_n2 = 0.0;
        for (uint32_t i = 0U; i < 512U; ++i) {
            int8_t q[4];
            uint32_t w4 = cb1024[c * 512U + i];
            memcpy(q, &w4, 4U);
            float fx = (float)q[0], fy = (float)q[1], fz = (float)q[2], fw = (float)q[3];
            float n2 = fx * fx + fy * fy + fz * fz + fw * fw;
            tbl->cb_x[c][i]  = fx;
            tbl->cb_y[c][i]  = fy;
            tbl->cb_z[c][i]  = fz;
            tbl->cb_w[c][i]  = fw;
            tbl->cb_n2[c][i] = n2;
            sum_n2 += (double)n2;
        }
        tbl->cb_rms[c] = (float)sqrt(sum_n2 / (512.0 * 4.0));
        if (tbl->cb_rms[c] < 1e-6f) tbl->cb_rms[c] = 1.0f;
        for (uint32_t i = 0U; i < 256U; ++i) {
            if (tbl->cb_x[c][i] != -tbl->cb_x[c][i + 256U] ||
                tbl->cb_y[c][i] != -tbl->cb_y[c][i + 256U] ||
                tbl->cb_z[c][i] != -tbl->cb_z[c][i + 256U] ||
                tbl->cb_w[c][i] != -tbl->cb_w[c][i + 256U]) {
                tbl->is_antipodal = false;
            }
        }
    }
}

int sc_kbvq_train_codebook(
    const float *samples,
    size_t       n_subblocks_32,
    uint32_t     out_cb1024[1024]
) {
    if (!samples || !out_cb1024 || n_subblocks_32 == 0U) return -1;

    float *norm_v = (float *)malloc(n_subblocks_32 * 32U * sizeof(float));
    float *kurt   = (float *)malloc(n_subblocks_32 * sizeof(float));
    if (!norm_v || !kurt) {
        free(norm_v);
        free(kurt);
        return -2;
    }

    size_t nv = 0U;
    double sum_k = 0.0;
    for (size_t sb = 0U; sb < n_subblocks_32; ++sb) {
        const float *x = samples + sb * 32U;
        double sum2 = 0.0;
        float  amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float v = x[j];
            if (!isfinite(v)) { sum2 = 0.0; break; }
            sum2 += (double)v * (double)v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        if (sum2 <= 1e-20) continue;
        const float rms = (float)sqrt(sum2 / 32.0);
        const float inv = 1.0f / rms;
        float *dst = norm_v + nv * 32U;
        for (int j = 0; j < 32; ++j) dst[j] = x[j] * inv;
        float k = amax * inv;
        kurt[nv] = k;
        sum_k += (double)k;
        nv++;
    }

    if (nv < 256U) {
        free(norm_v);
        free(kurt);
        uint64_t rng = 0x53434B4256513236ULL;
        for (uint32_t c = 0U; c < 2U; ++c) {
            for (uint32_t i = 0U; i < 256U; ++i) {
                int q[4];
                for (int d = 0; d < 4; ++d) {
                    q[d] = (int)(kbvq_xorshift64(&rng) % 255ULL) - 127;
                }
                out_cb1024[c * 512U + i]        = kbvq_pack_i8x4(q[0], q[1], q[2], q[3]);
                out_cb1024[c * 512U + i + 256U] = kbvq_pack_i8x4(-q[0], -q[1], -q[2], -q[3]);
            }
        }
        return 0;
    }

    const float mean_k = (float)(sum_k / (double)nv);
    size_t *pool0 = (size_t *)malloc(nv * sizeof(size_t));
    size_t *pool1 = (size_t *)malloc(nv * sizeof(size_t));
    if (!pool0 || !pool1) {
        free(pool0); free(pool1); free(norm_v); free(kurt);
        return -2;
    }
    size_t n_p0 = 0U, n_p1 = 0U;
    for (size_t i = 0U; i < nv; ++i) {
        if (kurt[i] <= mean_k) pool0[n_p0++] = i;
        else                    pool1[n_p1++] = i;
    }

    float cx[2][256], cy[2][256], cz[2][256], cw[2][256], cn2[2][256];
    uint64_t rng = 0x53434B4256513236ULL;
    for (uint32_t c = 0U; c < 2U; ++c) {
        const size_t *pl = (c == 0U && n_p0 >= 32U) ? pool0 : ((c == 1U && n_p1 >= 32U) ? pool1 : NULL);
        const size_t  pn = (c == 0U && n_p0 >= 32U) ? n_p0  : ((c == 1U && n_p1 >= 32U) ? n_p1  : nv);
        for (uint32_t i = 0U; i < 256U; ++i) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int tries = 0; tries < 16; ++tries) {
                size_t pick = (size_t)(kbvq_xorshift64(&rng) % (uint64_t)pn);
                size_t sbi  = pl ? pl[pick] : pick;
                uint32_t j  = (uint32_t)(kbvq_xorshift64(&rng) & 7ULL);
                const float *vp = norm_v + sbi * 32U + (size_t)j * 4U;
                float n2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2] + vp[3] * vp[3];
                if (n2 > 0.05f || tries == 15) {
                    memcpy(v, vp, sizeof(v));
                    break;
                }
            }
            cx[c][i] = v[0]; cy[c][i] = v[1]; cz[c][i] = v[2]; cw[c][i] = v[3];
        }
    }
    free(pool0);
    free(pool1);
    free(kurt);

    double sum_sv[2][256][4];
    double sum_s2[2][256];
    size_t cnt[2][256];

    for (int iter = 0; iter < 15; ++iter) {
        memset(sum_sv, 0, sizeof(sum_sv));
        memset(sum_s2, 0, sizeof(sum_s2));
        memset(cnt,    0, sizeof(cnt));

        for (uint32_t c = 0U; c < 2U; ++c) {
            for (uint32_t i = 0U; i < 256U; ++i) {
                cn2[c][i] = cx[c][i] * cx[c][i] + cy[c][i] * cy[c][i]
                          + cz[c][i] * cz[c][i] + cw[c][i] * cw[c][i];
            }
        }

        double max_verr[2] = { -1.0, -1.0 };
        float  max_v[2][4] = { {1.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f} };

        for (size_t sb = 0U; sb < nv; ++sb) {
            const float *xv = norm_v + sb * 32U;
            float    best_s_c[2]   = { 1.0f, 1.0f };
            float    best_err_c[2] = { 1e30f, 1e30f };
            uint16_t idx_c[2][8];

            for (uint32_t c = 0U; c < 2U; ++c) {
                float s = 1.0f;
                float last_vq = 0.0f;
                for (int step = 0; step < 2; ++step) {
                    double vq = 0.0, qq = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        const float *vp = xv + j * 4;
                        uint16_t id = kbvq_best_entry(vp, s, cx[c], cy[c], cz[c], cw[c], cn2[c], true);
                        idx_c[c][j] = id;
                        uint32_t bi = id & 255U;
                        float sgn = (id >= 256U) ? -1.0f : 1.0f;
                        vq += (double)(sgn * (vp[0] * cx[c][bi] + vp[1] * cy[c][bi] +
                                              vp[2] * cz[c][bi] + vp[3] * cw[c][bi]));
                        qq += (double)cn2[c][bi];
                    }
                    if (qq > 1e-12 && vq > 0.0) s = (float)(vq / qq);
                    last_vq = (float)vq;
                }
                best_s_c[c]   = s;
                best_err_c[c] = 32.0f - s * last_vq;
            }

            uint32_t win_c = (best_err_c[1] < best_err_c[0]) ? 1U : 0U;
            float    s     = best_s_c[win_c];
            if (s < 1e-4f) s = 1e-4f;
            for (int j = 0; j < 8; ++j) {
                const float *vp = xv + j * 4;
                uint16_t id  = idx_c[win_c][j];
                uint32_t bi  = id & 255U;
                float    sgn = (id >= 256U) ? -1.0f : 1.0f;
                double   ss  = (double)(sgn * s);
                sum_sv[win_c][bi][0] += ss * (double)vp[0];
                sum_sv[win_c][bi][1] += ss * (double)vp[1];
                sum_sv[win_c][bi][2] += ss * (double)vp[2];
                sum_sv[win_c][bi][3] += ss * (double)vp[3];
                sum_s2[win_c][bi]    += (double)s * (double)s;
                cnt[win_c][bi]++;

                double ex = (double)vp[0] - ss * (double)cx[win_c][bi];
                double ey = (double)vp[1] - ss * (double)cy[win_c][bi];
                double ez = (double)vp[2] - ss * (double)cz[win_c][bi];
                double ew = (double)vp[3] - ss * (double)cw[win_c][bi];
                double verr = ex * ex + ey * ey + ez * ez + ew * ew;
                if (verr > max_verr[win_c]) {
                    max_verr[win_c] = verr;
                    float inv_s = 1.0f / s;
                    max_v[win_c][0] = vp[0] * inv_s;
                    max_v[win_c][1] = vp[1] * inv_s;
                    max_v[win_c][2] = vp[2] * inv_s;
                    max_v[win_c][3] = vp[3] * inv_s;
                }
            }
        }

        for (uint32_t c = 0U; c < 2U; ++c) {
            for (uint32_t i = 0U; i < 256U; ++i) {
                if (cnt[c][i] > 0U && sum_s2[c][i] > 1e-12) {
                    double inv = 1.0 / sum_s2[c][i];
                    cx[c][i] = (float)(sum_sv[c][i][0] * inv);
                    cy[c][i] = (float)(sum_sv[c][i][1] * inv);
                    cz[c][i] = (float)(sum_sv[c][i][2] * inv);
                    cw[c][i] = (float)(sum_sv[c][i][3] * inv);
                } else {
                    float jitter = 0.95f + 0.1f * (float)(kbvq_xorshift64(&rng) & 1023ULL) / 1023.0f;
                    cx[c][i] = max_v[c][0] * jitter;
                    cy[c][i] = max_v[c][1] * jitter;
                    cz[c][i] = max_v[c][2] * jitter;
                    cw[c][i] = max_v[c][3] * jitter;
                }
            }
        }
    }

    free(norm_v);

    for (uint32_t c = 0U; c < 2U; ++c) {
        float max_c = 0.0f;
        for (uint32_t i = 0U; i < 256U; ++i) {
            float a0 = fabsf(cx[c][i]), a1 = fabsf(cy[c][i]), a2 = fabsf(cz[c][i]), a3 = fabsf(cw[c][i]);
            if (a0 > max_c) max_c = a0;
            if (a1 > max_c) max_c = a1;
            if (a2 > max_c) max_c = a2;
            if (a3 > max_c) max_c = a3;
        }
        const float sf = (max_c > 1e-9f) ? (127.0f / max_c) : 1.0f;
        for (uint32_t i = 0U; i < 256U; ++i) {
            int q0 = req_nearest_int(cx[c][i] * sf);
            int q1 = req_nearest_int(cy[c][i] * sf);
            int q2 = req_nearest_int(cz[c][i] * sf);
            int q3 = req_nearest_int(cw[c][i] * sf);
            if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;
            if (q2 < -127) q2 = -127; else if (q2 > 127) q2 = 127;
            if (q3 < -127) q3 = -127; else if (q3 > 127) q3 = 127;
            out_cb1024[c * 512U + i]        = kbvq_pack_i8x4(q0, q1, q2, q3);
            out_cb1024[c * 512U + i + 256U] = kbvq_pack_i8x4(-q0, -q1, -q2, -q3);
        }
    }
    return 0;
}

static void requant_range_kbvq(
    uint32_t              src_type,
    const uint8_t        *src,
    const kbvq_tables_t  *tbl,
    sc_block_kbvq_t      *dst,
    uint64_t              sb_begin,
    uint64_t              sb_end
) {
    const size_t src_sb_bytes = sc_quant_row_bytes(src_type, 256U);
    float xf_buf[256];
    const bool anti = tbl->is_antipodal;

    for (uint64_t sb = sb_begin; sb < sb_end; ++sb) {
        const float *xf;
        if (src_type == SC_TYPE_F32) {
            xf = (const float *)(src + sb * 256ULL * sizeof(float));
        } else {
            sc_dequant_row(src_type, src + sb * (uint64_t)src_sb_bytes, xf_buf, 256U);
            xf = xf_buf;
        }

        float    best_s[8];
        uint32_t best_cb[8];
        float    max_s = 0.0f;

        for (uint32_t ib = 0U; ib < 8U; ++ib) {
            const float *xb = xf + (size_t)ib * 32U;
            double sum_v2 = 0.0;
            for (int l = 0; l < 32; ++l) sum_v2 += (double)xb[l] * (double)xb[l];
            if (sum_v2 <= 1e-24) {
                best_s[ib]  = 0.0f;
                best_cb[ib] = 0U;
                continue;
            }
            const float rms = (float)sqrt(sum_v2 / 32.0);
            float    s_c[2];
            double   err_c[2];
            for (uint32_t c = 0U; c < 2U; ++c) {
                float s = rms / tbl->cb_rms[c];
                double last_vq = 0.0;
                for (int step = 0; step < 2; ++step) {
                    double vq = 0.0, qq = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        const float *vp = xb + j * 4;
                        uint16_t id = kbvq_best_entry(vp, s, tbl->cb_x[c], tbl->cb_y[c],
                                                      tbl->cb_z[c], tbl->cb_w[c], tbl->cb_n2[c], anti);
                        vq += (double)(vp[0] * tbl->cb_x[c][id] + vp[1] * tbl->cb_y[c][id] +
                                       vp[2] * tbl->cb_z[c][id] + vp[3] * tbl->cb_w[c][id]);
                        qq += (double)tbl->cb_n2[c][id];
                    }
                    if (qq > 1e-12 && vq > 0.0) s = (float)(vq / qq);
                    last_vq = vq;
                }
                s_c[c]   = s;
                err_c[c] = sum_v2 - (double)s * last_vq;
            }
            uint32_t win = (err_c[1] < err_c[0]) ? 1U : 0U;
            best_s[ib]  = s_c[win];
            best_cb[ib] = win;
            if (s_c[win] > max_s) max_s = s_c[win];
        }

        sc_block_kbvq_t *y = dst + sb;
        const uint16_t d16   = (max_s > 0.0f) ? sc_fp32_to_fp16(max_s / 31.0f) : 0U;
        const float    d_act = sc_fp16_to_fp32(d16);
        uint64_t       h64   = (uint64_t)d16;

        if (d_act <= 0.0f) {
            memset(y, 0, sizeof(*y));
            continue;
        }

        const float inv_d = 1.0f / d_act;
        for (uint32_t ib = 0U; ib < 8U; ++ib) {
            int sc5 = req_nearest_int(best_s[ib] * inv_d);
            if (sc5 < 0) sc5 = 0;
            if (sc5 > 31) sc5 = 31;
            const uint32_t c = best_cb[ib];
            const uint32_t field = ((c & 1U) << 5) | (uint32_t)sc5;
            h64 |= ((uint64_t)field) << (16U + ib * 6U);

            uint8_t *out_idx = y->idx + (size_t)ib * 8U;
            uint8_t  qhb     = 0U;
            if (sc5 == 0) {
                memset(out_idx, 0, 8U);
            } else {
                const float dl = d_act * (float)sc5;
                const float *xb = xf + (size_t)ib * 32U;
                for (int j = 0; j < 8; ++j) {
                    uint16_t id9 = kbvq_best_entry(xb + j * 4, dl, tbl->cb_x[c], tbl->cb_y[c],
                                                   tbl->cb_z[c], tbl->cb_w[c], tbl->cb_n2[c], anti);
                    out_idx[j] = (uint8_t)(id9 & 0xFFU);
                    qhb |= (uint8_t)(((id9 >> 8U) & 1U) << j);
                }
            }
            y->qh[ib] = qhb;
        }
        memcpy(&y->d, &h64, sizeof(h64));
    }
}

int sc_requant_to_kbvq_mt(
    uint32_t        src_type,
    const void     *src_data,
    const uint32_t  cb1024[1024],
    void           *dst_kbvq,
    uint64_t        n_elems,
    uint32_t        n_threads
) {
    if (!src_data || !cb1024 || !dst_kbvq) return -1;
    if (src_type != SC_TYPE_Q4_K && src_type != SC_TYPE_Q5_K &&
        src_type != SC_TYPE_IQ4_XS && src_type != SC_TYPE_Q8_0 && src_type != SC_TYPE_F32) {
        return -2;
    }
    if (n_elems == 0ULL || (n_elems % 256ULL) != 0ULL) return -3;

    kbvq_tables_t tbl;
    kbvq_build_tables(cb1024, &tbl);

    const uint64_t total_sb = n_elems / 256ULL;
    uint32_t nt = (n_threads == 0U) ? req_detect_threads() : n_threads;
    if (nt > SC_REQ_MAX_THREADS) nt = SC_REQ_MAX_THREADS;
    if (total_sb < 128ULL) nt = 1U;
    if ((uint64_t)nt > total_sb) nt = (uint32_t)total_sb;

    req_worker_arg_t args[SC_REQ_MAX_THREADS];
    for (uint32_t t = 0U; t < nt; ++t) {
        args[t].src      = (const sc_block_q8_0_t *)src_data;
        args[t].dst      = dst_kbvq;
        args[t].dst_hdr  = NULL;
        args[t].kbvq_tbl = &tbl;
        args[t].dst_type = SC_TYPE_KBVQ;
        args[t].src_type = src_type;
        args[t].sb_begin = (total_sb * (uint64_t)t) / (uint64_t)nt;
        args[t].sb_end   = (total_sb * (uint64_t)(t + 1U)) / (uint64_t)nt;
    }
    return req_launch_workers(args, nt);
}

int sc_requant_to_q3_s_mt(
    uint32_t    src_type,
    const void *src_data,
    void       *dst_q3_s,
    uint64_t    n_elems,
    uint32_t    n_threads
) {
    if (!src_data || !dst_q3_s) return -1;
    if (src_type != SC_TYPE_Q4_K && src_type != SC_TYPE_Q5_K &&
        src_type != SC_TYPE_IQ4_XS && src_type != SC_TYPE_Q8_0 && src_type != SC_TYPE_F32) {
        return -2;
    }
    if (n_elems == 0ULL || (n_elems % 256ULL) != 0ULL) return -3;

    const uint64_t total_sb = n_elems / 256ULL;
    uint32_t nt = (n_threads == 0U) ? req_detect_threads() : n_threads;
    if (nt > SC_REQ_MAX_THREADS) nt = SC_REQ_MAX_THREADS;
    if (total_sb < 256ULL) nt = 1U;
    if ((uint64_t)nt > total_sb) nt = (uint32_t)total_sb;

    req_worker_arg_t args[SC_REQ_MAX_THREADS];
    for (uint32_t t = 0U; t < nt; ++t) {
        args[t].src      = (const sc_block_q8_0_t *)src_data;
        args[t].dst      = dst_q3_s;
        args[t].dst_hdr  = NULL;
        args[t].kbvq_tbl = NULL;
        args[t].dst_type = SC_TYPE_Q3_S;
        args[t].src_type = src_type;
        args[t].sb_begin = (total_sb * (uint64_t)t) / (uint64_t)nt;
        args[t].sb_end   = (total_sb * (uint64_t)(t + 1U)) / (uint64_t)nt;
    }
    return req_launch_workers(args, nt);
}

int sc_requant_q8_0_to_qk_mt(
    const void    *src_q8_0,
    void          *dst_qk,
    sc_ggml_type_t dst_type,
    uint64_t       n_rows,
    uint64_t       row_elems,
    uint32_t       n_threads
) {
    return requant_q8_0_to_qk_dispatch(src_q8_0, dst_qk, NULL, dst_type, n_rows, row_elems, n_threads);
}

int sc_requant_q8_0_to_q4_k_soa_mt(
    const void *src_q8_0,
    void       *dst_qs,
    void       *dst_hdr,
    uint64_t    n_rows,
    uint64_t    row_elems,
    uint32_t    n_threads
) {
    if (!dst_hdr) return -1;
    return requant_q8_0_to_qk_dispatch(src_q8_0, dst_qs, dst_hdr, SC_TYPE_Q4_K, n_rows, row_elems, n_threads);
}

int sc_requant_backbone_tensor(
    const char     *tensor_name,
    uint32_t        src_type,
    const void     *src_data,
    void           *dst_data,
    uint64_t        n_rows,
    uint64_t        row_elems,
    bool            hybrid_q4,
    bool            ssm_q5k_fallback,
    uint32_t        n_threads,
    sc_ggml_type_t *out_dst_type,
    uint64_t       *out_dst_bytes
) {
    if (!src_data || !dst_data) return -1;
    const sc_ggml_type_t dst_type = sc_requant_target_type(tensor_name, src_type, hybrid_q4, ssm_q5k_fallback);
    const uint64_t dst_bytes = sc_requant_output_bytes(dst_type, n_rows, row_elems);
    if (dst_bytes == 0ULL) return -2;

    int rc = 0;
    if (src_type == SC_TYPE_Q8_0 && (dst_type == SC_TYPE_Q4_K || dst_type == SC_TYPE_Q5_K)) {
        rc = sc_requant_q8_0_to_qk_mt(src_data, dst_data, dst_type, n_rows, row_elems, n_threads);
    } else if (src_type == SC_TYPE_BF16 && dst_type == SC_TYPE_F16) {
        sc_bf16_to_f16_buf((const uint16_t *)src_data, (uint16_t *)dst_data, (size_t)(n_rows * row_elems));
    } else if (dst_data != src_data) {
        memcpy(dst_data, src_data, (size_t)dst_bytes);
    }

    if (rc == 0) {
        if (out_dst_type)  *out_dst_type  = dst_type;
        if (out_dst_bytes) *out_dst_bytes = dst_bytes;
    }
    return rc;
}
