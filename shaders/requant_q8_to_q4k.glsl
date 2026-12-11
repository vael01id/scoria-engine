#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* GPU Q8_0 -> Q4_K requantizer for blk.40 MTP draft experts ONLY (0% trunk loss).
 * 1 workgroup = 256 threads = 8 Wave32 subgroups = 1 BlockQ4_K (8 x BlockQ8_0 sub-blocks).
 * Weighted-OLS sub-block fitter matches src/requant_backbone.c (nmax=15, is=-1..1).
 * Dispatch: gx = max(n_blk0, n_blk1, n_blk2), gy = 3, gz = 1. Wave32 required.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t src_bda0;
    uint64_t src_bda1;
    uint64_t src_bda2;
    uint64_t dst_bda0;
    uint64_t dst_bda1;
    uint64_t dst_bda2;
    uint     n_blk0;
    uint     n_blk1;
    uint     n_blk2;
    uint     pad;
} pc;

shared float s_sc[8];
shared float s_mn[8];
shared float s_deff[8];
shared float s_dmeff[8];
shared uint  s_q[8][32];

void main() {
    uint p = gl_WorkGroupID.y;
    uint64_t src_bda = (p == 0u) ? pc.src_bda0 : ((p == 1u) ? pc.src_bda1 : pc.src_bda2);
    uint64_t dst_bda = (p == 0u) ? pc.dst_bda0 : ((p == 1u) ? pc.dst_bda1 : pc.dst_bda2);
    uint     n_blk   = (p == 0u) ? pc.n_blk0   : ((p == 1u) ? pc.n_blk1   : pc.n_blk2);

    uint blk = gl_WorkGroupID.x;
    if (blk >= n_blk) return;

    uint tid  = gl_LocalInvocationID.x;
    uint sg   = gl_SubgroupID;           /* 0..7 */
    uint lane = gl_SubgroupInvocationID; /* 0..31 */

    /* 1. Dequantize BlockQ8_0[blk * 8 + sg] -> 1 float x per thread */
    BlockQ8_0Buf SRC = BlockQ8_0Buf(src_bda);
    uint sb_idx = blk * 8u + sg;
    float dq = float(SRC.b[sb_idx].d);
    if (isnan(dq) || isinf(dq)) dq = 0.0;
    uint w16 = uint(SRC.b[sb_idx].qs[lane >> 1u]);
    int  q8  = bitfieldExtract(int(w16), int((lane & 1u) << 3u), 8);
    float x  = float(q8) * dq;

    /* 2. Weighted-OLS sub-block fitter (matches fit_subblock_q8_0 nmax=15, rmin=-0.55, rdelta=0.80, nstep=1) */
    float xmin = min(0.0, subgroupMin(x));
    float xmax = subgroupMax(x);

    float sc_out = 0.0;
    float mn_out = -xmin;
    if (xmax > xmin) {
        float ax      = abs(x);
        float sum_abs = subgroupAdd(ax);
        float w       = sum_abs * 0.0390625 + ax;
        float sum_w   = sum_abs * 2.25;
        float sum_x   = subgroupAdd(w * x);
        float inv_sp  = 1.0 / (xmax - xmin);

        float best_sc  = (xmax - xmin) / 15.0;
        float best_mn  = xmin;
        float best_obj = 1e30;

        for (int is = -1; is <= 1; ++is) {
            float eff = (is < 0) ? 15.0 : (14.45 + 0.80 * float(is));
            float l   = clamp(round((x - xmin) * (eff * inv_sp)), 0.0, 15.0);
            float wl  = w * l;
            float sum_l  = subgroupAdd(wl);
            float sum_l2 = subgroupAdd(wl * l);
            float sum_xl = subgroupAdd(wl * x);

            if (is < 0) {
                best_obj = best_sc * (best_sc * sum_l2 + 2.0 * (best_mn * sum_l - sum_xl))
                         + best_mn * (best_mn * sum_w  - 2.0 * sum_x);
            }

            float D = sum_w * sum_l2 - sum_l * sum_l;
            if (D > 1e-12) {
                float sc = (sum_w * sum_xl - sum_x * sum_l) / D;
                float mn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
                if (mn > 0.0) {
                    mn = 0.0;
                    sc = (sum_l2 > 1e-12) ? (sum_xl / sum_l2) : 0.0;
                }
                sc = max(sc, 0.0);
                float obj = sc * (sc * sum_l2 + 2.0 * (mn * sum_l - sum_xl))
                          + mn * (mn * sum_w  - 2.0 * sum_x);
                if (obj < best_obj) {
                    best_obj = obj;
                    best_sc  = sc;
                    best_mn  = mn;
                }
            }
        }
        sc_out = max(best_sc, 0.0);
        mn_out = max(-best_mn, 0.0);
    }

    if (lane == 0u) {
        s_sc[sg] = sc_out;
        s_mn[sg] = mn_out;
    }
    barrier();

    /* 3. Pack super-block d, dmin, scales[12] on thread 0 */
    BlockQ4_KBuf DST = BlockQ4_KBuf(dst_bda);
    if (tid == 0u) {
        float max_sc = 0.0;
        float max_mn = 0.0;
        for (uint j = 0u; j < 8u; ++j) {
            max_sc = max(max_sc, s_sc[j]);
            max_mn = max(max_mn, s_mn[j]);
        }
        float inv_sc = (max_sc > 0.0) ? (63.0 / max_sc) : 0.0;
        float inv_mn = (max_mn > 0.0) ? (63.0 / max_mn) : 0.0;

        uint sc_b[12];
        for (uint k = 0u; k < 12u; ++k) sc_b[k] = 0u;
        uint ls_arr[8], lm_arr[8];
        for (uint j = 0u; j < 8u; ++j) {
            uint ls = uint(clamp(int(floor(inv_sc * s_sc[j] + 0.5)), 0, 63));
            uint lm = uint(clamp(int(floor(inv_mn * s_mn[j] + 0.5)), 0, 63));
            ls_arr[j] = ls;
            lm_arr[j] = lm;
            if (j < 4u) {
                sc_b[j]      = ls;
                sc_b[j + 4u] = lm;
            } else {
                sc_b[j + 4u]  = (ls & 0x0Fu) | ((lm & 0x0Fu) << 4u);
                sc_b[j - 4u] |= (ls >> 4u) << 6u;
                sc_b[j]      |= (lm >> 4u) << 6u;
            }
        }
        float16_t d_h  = sc_to_f16_rte(max_sc / 63.0);
        float16_t dm_h = sc_to_f16_rte(max_mn / 63.0);
        DST.b[blk].d    = d_h;
        DST.b[blk].dmin = dm_h;
        for (uint k = 0u; k < 12u; ++k) DST.b[blk].scales[k] = uint8_t(sc_b[k]);

        float df  = float(d_h);
        float dmf = float(dm_h);
        for (uint j = 0u; j < 8u; ++j) {
            s_deff[j]  = df  * float(ls_arr[j]);
            s_dmeff[j] = dmf * float(lm_arr[j]);
        }
    }
    barrier();

    /* 4. Quantize x -> 4-bit q [0..15] and coalesce-pack into DST.b[blk].qs[32] */
    float deff  = s_deff[sg];
    float dmeff = s_dmeff[sg];
    uint  q4    = (deff > 0.0) ? uint(clamp(int(round((x + dmeff) / deff)), 0, 15)) : 0u;
    s_q[sg][lane] = q4;
    barrier();

    if (tid < 32u) {
        uint jg = tid >> 3u;
        uint l0 = (tid & 7u) << 2u;
        uint b0 = s_q[2u * jg][l0]      | (s_q[2u * jg + 1u][l0]      << 4u);
        uint b1 = s_q[2u * jg][l0 + 1u] | (s_q[2u * jg + 1u][l0 + 1u] << 4u);
        uint b2 = s_q[2u * jg][l0 + 2u] | (s_q[2u * jg + 1u][l0 + 2u] << 4u);
        uint b3 = s_q[2u * jg][l0 + 3u] | (s_q[2u * jg + 1u][l0 + 3u] << 4u);
        DST.b[blk].qs[tid] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}
