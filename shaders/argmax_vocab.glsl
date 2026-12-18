#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* GPU Fused Greedy Top-3 Argmax (modes 0 & 1) + GPU MTP enorm/hnorm/concat (mode 2).
 *   mode = 0: Argmax Stage 1 (gx = 256, gy = M, gz = 1) -> partial_val/idx[M, 256, 3]
 *   mode = 1: Argmax Stage 2 (gx = 1,   gy = M, gz = 1) -> out_ids[M, 3] (lowest ID wins ties)
 *   mode = 2: MTP norm+cat   (gx = 1,   gy = 1, gz = 1) -> out_cat[hc, 2*D]
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t a_bda;    /* m0: logits[M,vocab]   | m1: pval[M,256,3] | m2: emb[D] */
    uint64_t b_bda;    /* m0: pval[M,256,3]     | m1: pidx[M,256,3] | m2: h_in[hc*D] */
    uint64_t c_bda;    /* m0: pidx[M,256,3]     | m1: out_ids[M,3]  | m2: enorm[D] */
    uint64_t d_bda;    /* m1: optional logits_bda (for ASD)        | m2: hnorm[hc*D] */
    uint64_t e_bda;    /* m1: optional out_vals[2*stride] (ASD)    | m2: out_cat[hc, 2*D] */
    uint64_t f_bda;    /* m1: optional draft_ids[M] (ASD) */
    uint     vocab;    /* full vocab stride per M */
    uint     r0_len;   /* m0: range0 [0..r0_len) | m1: ASD val stride | m2: D */
    uint     r1_start; /* m0: range1 start       | m2: hc */
    uint     r1_len;   /* m0: range1 len (0 or 40) */
    uint     mode;     /* 0, 1, or 2 */
    float    eps;      /* m2: rms_eps */
} pc;

shared float s_v[48];
shared uint  s_i[48];
shared float s_v2[16];

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;

    if (pc.mode == 2u) {
        uint D      = pc.r0_len;
        uint hc     = pc.r1_start;
        uint hc_dim = hc * D;

        F32Buf EMB = F32Buf(pc.a_bda);
        F32Buf HIN = F32Buf(pc.b_bda);
        F32Buf ENW = F32Buf(pc.c_bda);
        F32Buf HNW = F32Buf(pc.d_bda);
        F32Buf CAT = F32Buf(pc.e_bda);

        float se = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float v = EMB.d[i];
            se += v * v;
        }
        se = subgroupAdd(se);
        if (subgroupElect()) s_v[sg_id] = se;

        float sh = 0.0;
        for (uint i = tid; i < hc_dim; i += 256u) {
            float v = HIN.d[i];
            sh += v * v;
        }
        sh = subgroupAdd(sh);
        if (subgroupElect()) s_v2[sg_id] = sh;
        barrier();

        float te = s_v[0], th = s_v2[0];
        for (uint k = 1u; k < gl_NumSubgroups; ++k) {
            te += s_v[k];
            th += s_v2[k];
        }
        float inv_e = inversesqrt(te / float(D) + pc.eps);
        float inv_h = inversesqrt(th / float(hc_dim) + pc.eps);

        for (uint i = tid; i < D; i += 256u) {
            float en = EMB.d[i] * inv_e * ENW.d[i];
            for (uint s = 0u; s < hc; ++s) {
                uint h_idx = s * D + i;
                CAT.d[s * (2u * D) + i]     = en;
                CAT.d[s * (2u * D) + D + i] = HIN.d[h_idx] * inv_h * HNW.d[h_idx];
            }
        }
        return;
    }

    uint m = gl_WorkGroupID.y;
    ScTop3 local = sc_top3_init();

    if (pc.mode == 0u) {
        uint wg   = gl_WorkGroupID.x;
        uint gid  = wg * 256u + tid;
        uint base = m * pc.vocab;
        F32Buf L  = F32Buf(pc.a_bda);

        for (uint i = gid; i < pc.r0_len; i += 65536u) {
            sc_top3_insert(local, L.d[base + i], i);
        }
        if (pc.r1_len > 0u && wg == 0u && tid < pc.r1_len) {
            uint i = pc.r1_start + tid;
            sc_top3_insert(local, L.d[base + i], i);
        }
    } else {
        uint base = (m * 256u + tid) * 3u;
        F32Buf PV = F32Buf(pc.a_bda);
        U32Buf PI = U32Buf(pc.b_bda);
        sc_top3_insert(local, PV.d[base + 0u], PI.d[base + 0u]);
        sc_top3_insert(local, PV.d[base + 1u], PI.d[base + 1u]);
        sc_top3_insert(local, PV.d[base + 2u], PI.d[base + 2u]);
    }

    for (uint r = 0u; r < 3u; ++r) {
        float smax = subgroupMax(local.v0);
        uint  smin = subgroupMin((local.i0 != 0xFFFFFFFFu && local.v0 == smax) ? local.i0 : 0xFFFFFFFFu);
        if (subgroupElect()) {
            s_v[sg_id * 3u + r] = smax;
            s_i[sg_id * 3u + r] = smin;
        }
        if (smin != 0xFFFFFFFFu && local.i0 == smin) {
            local.v0 = local.v1; local.i0 = local.i1;
            local.v1 = local.v2; local.i1 = local.i2;
            local.v2 = -3.402823466e+38; local.i2 = 0xFFFFFFFFu;
        }
    }
    barrier();

    if (tid == 0u) {
        ScTop3 win = sc_top3_init();
        for (uint k = 0u; k < gl_NumSubgroups; ++k) {
            uint off = k * 3u;
            sc_top3_insert(win, s_v[off + 0u], s_i[off + 0u]);
            sc_top3_insert(win, s_v[off + 1u], s_i[off + 1u]);
            sc_top3_insert(win, s_v[off + 2u], s_i[off + 2u]);
        }
        if (pc.mode == 0u) {
            uint o = (m * 256u + gl_WorkGroupID.x) * 3u;
            F32Buf(pc.b_bda).d[o + 0u] = win.v0;
            F32Buf(pc.b_bda).d[o + 1u] = win.v1;
            F32Buf(pc.b_bda).d[o + 2u] = win.v2;
            U32Buf(pc.c_bda).d[o + 0u] = win.i0;
            U32Buf(pc.c_bda).d[o + 1u] = win.i1;
            U32Buf(pc.c_bda).d[o + 2u] = win.i2;
        } else {
            uint o = m * 3u;
            I32Buf(pc.c_bda).d[o + 0u] = int(win.i0);
            I32Buf(pc.c_bda).d[o + 1u] = int(win.i1);
            I32Buf(pc.c_bda).d[o + 2u] = int(win.i2);
            if (pc.e_bda != 0ul) {
                F32Buf(pc.e_bda).d[m] = win.v0;
                if (pc.d_bda != 0ul && pc.f_bda != 0ul) {
                    int did = I32Buf(pc.f_bda).d[m];
                    if (did >= 0 && uint(did) < pc.vocab) {
                        F32Buf(pc.e_bda).d[pc.r0_len + m] = F32Buf(pc.d_bda).d[m * pc.vocab + uint(did)];
                    }
                } else if (pc.d_bda == 0ul && pc.f_bda == 0ul && pc.r0_len > 0u) {
                    F32Buf(pc.e_bda).d[pc.r0_len + m] = win.v1;
                }
            }
        }
    }
}
