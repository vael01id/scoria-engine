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

#define SC_REQ_MAX_THREADS 32U

/* ---- Tensor classifier for --backbone-hybrid-q4 ---- */

static bool name_has_suffix_comp(const char *name, const char *comp) {
    const size_t nlen = strlen(name);
    const size_t clen = strlen(comp);
    if (nlen < clen) return false;
    if (memcmp(name + (nlen - clen), comp, clen) != 0) return false;
    return (nlen == clen) || (name[nlen - clen - 1U] == '.');
}

sc_ggml_type_t sc_requant_target_type(
    const char *tensor_name,
    uint32_t    src_type,
    bool        hybrid_q4,
    bool        ssm_q5k_fallback
) {
    if (src_type == SC_TYPE_BF16) {
        return SC_TYPE_F16;
    }
    if (!hybrid_q4 || src_type != SC_TYPE_Q8_0 || !tensor_name) {
        return (sc_ggml_type_t)src_type;
    }
    if (strcmp(tensor_name, "output.weight") == 0) {
        return SC_TYPE_Q5_K;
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

/* ---- Multi-threaded dispatch via Win32 _beginthreadex ---- */

typedef struct {
    const sc_block_q8_0_t *src;
    void                  *dst;
    void                  *dst_hdr;
    sc_ggml_type_t         dst_type;
    uint64_t               sb_begin;
    uint64_t               sb_end;
} req_worker_arg_t;

static void req_run_chunk(const req_worker_arg_t *a) {
    if (a->dst_type == SC_TYPE_Q4_K) {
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
        args[t].dst_type = dst_type;
        args[t].sb_begin = (total_sb * (uint64_t)t) / (uint64_t)nt;
        args[t].sb_end   = (total_sb * (uint64_t)(t + 1U)) / (uint64_t)nt;
    }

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
