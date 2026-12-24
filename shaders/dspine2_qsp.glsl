#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DSpine2 QSP-Bridge utility shaders (dispatched via pc.mode):
 *   0: core_dyn_softmax  (gx = 6: core[8192] + dyn[512] -> p_core[8192], p_dyn[512])
 *   1: spine7_fused      (gx = 1, 512 threads: 8-head causal ALiBi + rec gate -> u_next, u_mod, steer_in)
 *   2: top2_clusters     (gx = 6: c_logits[1024] -> dyn_ids[512], dyn_nov[512])
 *   3: weighted_emb_core (gx = 6, gy = 16: p_core[8192] @ emb_core[8192, D] Q8_0 -> e_in7[1..6, D])
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t c_bda;
    uint64_t d_bda;
    uint64_t e_bda;
    uint64_t f_bda;
    uint64_t g_bda;
    uint64_t h_bda;
    uint     mode;
    uint     K_core;  /* 8192 */
    uint     K_dyn;   /* 512 */
    uint     flags;   /* mode 1: bit0 = has_uprev */
    float    beta;
    uint     D;       /* 2048 */
} pc;

shared float s_sg[8];
shared float s_vals[1024];
shared uint  s_idx[8];
shared float s_m[8];
shared float s_l[8];

float wg_max(float v, uint sg_id) {
    float m = subgroupMax(v);
    if (subgroupElect()) s_sg[sg_id] = m;
    barrier();
    float tot = max(max(max(s_sg[0], s_sg[1]), max(s_sg[2], s_sg[3])),
                    max(max(s_sg[4], s_sg[5]), max(s_sg[6], s_sg[7])));
    barrier();
    return tot;
}

float wg_sum(float v, uint sg_id) {
    float s = subgroupAdd(v);
    if (subgroupElect()) s_sg[sg_id] = s;
    barrier();
    float tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]
              + s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];
    barrier();
    return tot;
}

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;
    uint row   = gl_WorkGroupID.x;

    if (pc.mode == 0u) {
        /* core_dyn_softmax: a=core[6,Kc], b=dyn[6,Kd], c=p_core[6,Kc], d=p_dyn[6,Kd], beta */
        F32Buf C  = F32Buf(pc.a_bda + uint64_t(row * pc.K_core) * 4ul);
        F32Buf DY = F32Buf(pc.b_bda + uint64_t(row * pc.K_dyn) * 4ul);
        F32Buf PC = F32Buf(pc.c_bda + uint64_t(row * pc.K_core) * 4ul);
        F32Buf PD = F32Buf(pc.d_bda + uint64_t(row * pc.K_dyn) * 4ul);
        float m = -1.0e30;
        for (uint i = tid; i < pc.K_core; i += 256u) m = max(m, C.d[i] * pc.beta);
        for (uint i = tid; i < pc.K_dyn;  i += 256u) m = max(m, DY.d[i] * pc.beta);
        m = wg_max(m, sg_id);
        float ls = 0.0;
        for (uint i = tid; i < pc.K_core; i += 256u) ls += exp(C.d[i] * pc.beta - m);
        for (uint i = tid; i < pc.K_dyn;  i += 256u) ls += exp(DY.d[i] * pc.beta - m);
        float inv_l = 1.0 / wg_sum(ls, sg_id);
        for (uint i = tid; i < pc.K_core; i += 256u) PC.d[i] = exp(C.d[i] * pc.beta - m) * inv_l;
        for (uint i = tid; i < pc.K_dyn;  i += 256u) PD.d[i] = exp(DY.d[i] * pc.beta - m) * inv_l;
        return;
    }

    if (pc.mode == 1u) {
        /* spine7_fused: gx = 1 (256T, 2 elements per thread across 512 spine dim)
         * a=hn_all[7,1536] (q_p|gq_p|ctx_raw), b=en_all[7,2560] (k_p|v_p|adj_v|ge_p|e_lat),
         * c=u_spine[7,512] (in/out), d=alibi[8,7,7], e=gate_bias[512], f=rec_bias[512],
         * g=u_mod[7,512], h=steer_in[7,1024]
         */
        F32Buf HN   = F32Buf(pc.a_bda);
        F32Buf EN   = F32Buf(pc.b_bda);
        F32Buf U    = F32Buf(pc.c_bda);
        F32Buf AL   = F32Buf(pc.d_bda);
        F32Buf GB   = F32Buf(pc.e_bda);
        F32Buf RB   = F32Buf(pc.f_bda);
        F32Buf UMOD = F32Buf(pc.g_bda);
        F32Buf STIN = F32Buf(pc.h_bda);
        bool has_uprev = (pc.flags & 1u) != 0u;

        /* Map 8 subgroups -> 8 heads (head_dim=64, 2 floats/lane inside Wave32!) */
        uint hd   = sg_id;
        uint d0   = hd * 64u + lane;
        uint d1   = hd * 64u + 32u + lane;
        float gb0 = GB.d[d0], gb1 = GB.d[d1];
        float rg0 = has_uprev ? sc_sigmoid(RB.d[d0]) : 0.0;
        float rg1 = has_uprev ? sc_sigmoid(RB.d[d1]) : 0.0;

        for (uint i = 0u; i < 7u; ++i) {
            float qi0 = HN.d[i * 1536u + d0];
            float qi1 = HN.d[i * 1536u + d1];
            float m_val = -1.0e30, l_sum = 0.0;
            float a0_v = 0.0, a1_v = 0.0;
            for (uint j = 0u; j <= i; ++j) {
                float kj0 = EN.d[j * 2560u + d0];
                float kj1 = EN.d[j * 2560u + d1];
                float ab  = AL.d[hd * 49u + i * 7u + j];
                float sc  = subgroupAdd(qi0 * kj0 + qi1 * kj1) * 0.125 + ab;
                float mn  = max(m_val, sc);
                float alpha = exp(m_val - mn);
                float pj    = exp(sc - mn);
                a0_v  = a0_v * alpha + pj * EN.d[j * 2560u + 512u + d0];
                a1_v  = a1_v * alpha + pj * EN.d[j * 2560u + 512u + d1];
                l_sum = l_sum * alpha + pj;
                m_val = mn;
            }
            float inv_l = 1.0 / l_sum;
            a0_v *= inv_l; a1_v *= inv_l;

            float g0 = sc_sigmoid(HN.d[i * 1536u + 512u + d0] + EN.d[i * 2560u + 1536u + d0] + gb0);
            float g1 = sc_sigmoid(HN.d[i * 1536u + 512u + d1] + EN.d[i * 2560u + 1536u + d1] + gb1);
            float m0 = g0 * (a0_v + EN.d[i * 2560u + 1024u + d0]);
            float m1 = g1 * (a1_v + EN.d[i * 2560u + 1024u + d1]);
            float u0 = has_uprev ? (rg0 * U.d[i * 512u + d0] + m0) : m0;
            float u1 = has_uprev ? (rg1 * U.d[i * 512u + d1] + m1) : m1;
            U.d[i * 512u + d0] = u0;
            U.d[i * 512u + d1] = u1;

            float cx0 = 2.0 * sc_sigmoid(2.0 * HN.d[i * 1536u + 1024u + d0]) - 1.0;
            float cx1 = 2.0 * sc_sigmoid(2.0 * HN.d[i * 1536u + 1024u + d1]) - 1.0;
            UMOD.d[i * 512u + d0] = u0 * (1.0 + cx0);
            UMOD.d[i * 512u + d1] = u1 * (1.0 + cx1);

            STIN.d[i * 1024u + d0]        = EN.d[i * 2560u + 2048u + d0];
            STIN.d[i * 1024u + d1]        = EN.d[i * 2560u + 2048u + d1];
            STIN.d[i * 1024u + 512u + d0] = u0;
            STIN.d[i * 1024u + 512u + d1] = u1;
        }
        return;
    }

    if (pc.mode == 2u) {
        /* top2_clusters: gx = 6, K_core = num_clusters (1024), K_dyn = cluster_cap (256)
         * a=c_logits[6,1024], b=cluster_token_ids[1024,256] I32, c=cluster_is_novel[1024,256] U8,
         * d=dyn_ids[6,512] I32, e=dyn_nov[6,512] U32
         */
        F32Buf CL  = F32Buf(pc.a_bda + uint64_t(row * pc.K_core) * 4ul);
        I32Buf CID = I32Buf(pc.b_bda);
        U32Buf CNV = U32Buf(pc.c_bda); /* read byte-packed U8 via word extract */
        I32Buf DID = I32Buf(pc.d_bda + uint64_t(row * (2u * pc.K_dyn)) * 4ul);
        U32Buf DNV = U32Buf(pc.e_bda + uint64_t(row * (2u * pc.K_dyn)) * 4ul);
        for (uint i = tid; i < pc.K_core; i += 256u) s_vals[i] = CL.d[i];
        barrier();

        uint best_c[2];
        for (uint t = 0u; t < 2u; ++t) {
            float mv = -1.0e30;
            uint  mi = 0u;
            for (uint i = tid; i < pc.K_core; i += 256u) {
                float v = s_vals[i];
                if (v > mv) { mv = v; mi = i; }
            }
            float gm = subgroupMax(mv);
            uint  cand = (mv == gm) ? mi : 0xFFFFFFFFu;
            uint  gi = subgroupMin(cand);
            if (subgroupElect()) { s_m[sg_id] = gm; s_idx[sg_id] = gi; }
            barrier();
            if (tid == 0u) {
                float bm = -1.0e30; uint bi = 0u;
                for (uint g = 0u; g < 8u; ++g) {
                    if (s_m[g] > bm || (s_m[g] == bm && s_idx[g] < bi)) { bm = s_m[g]; bi = s_idx[g]; }
                }
                s_idx[0] = bi;
                s_vals[bi] = -1.0e30;
            }
            barrier();
            best_c[t] = s_idx[0];
            uint c_base = best_c[t] * pc.K_dyn;
            for (uint i = tid; i < pc.K_dyn; i += 256u) {
                uint fidx = c_base + i;
                uint w = CNV.d[fidx >> 2u];
                uint nov = (w >> ((fidx & 3u) * 8u)) & 0xFFu;
                DID.d[t * pc.K_dyn + i] = CID.d[fidx];
                DNV.d[t * pc.K_dyn + i] = nov;
            }
        }
        return;
    }

    if (pc.mode == 3u) {
        /* weighted_emb_core: gx = 6 (s=0..5), gy = 16 (128 dims/WG)
         * a=p_core[6, 8192] F32, b=emb_core[8192, D] Q8_0 (34B/32), c=e_in7[7, D] F32 (writes row+1)
         */
        uint d_base = gl_WorkGroupID.y * 128u;
        uint d_blk0 = d_base >> 5u; /* 4 Q8_0 blocks per WG */
        F32Buf      PC = F32Buf(pc.a_bda + uint64_t(row * pc.K_core) * 4ul);
        BlockQ8_0Buf EC = BlockQ8_0Buf(pc.b_bda);
        F32Buf      EO = F32Buf(pc.c_bda + uint64_t((row + 1u) * pc.D + d_base) * 4ul);

        /* 128 threads -> each thread handles 1 output dim across K_core (threads 128..255 split K!) */
        uint half_k = tid >> 7u; /* 0 or 1 */
        uint d_loc  = tid & 127u;
        uint b_off  = d_loc >> 5u;
        uint e_off  = d_loc & 31u;
        uint n_blk_row = pc.D >> 5u;
        F32Vec4Buf PC4 = F32Vec4Buf(pc.a_bda + uint64_t(row * pc.K_core) * 4ul);
        uint k4_cnt = pc.K_core >> 2u;
        float acc = 0.0;
        for (uint k4 = half_k; k4 < k4_cnt; k4 += 2u) {
            vec4 pv = PC4.d[k4];
            if (max(max(pv.x, pv.y), max(pv.z, pv.w)) <= 1.0e-5) continue;
            uint k_base = k4 << 2u;
            if (pv.x > 1.0e-5) {
                BlockQ8_0 blk = EC.b[(k_base + 0u) * n_blk_row + d_blk0 + b_off];
                int qv = bitfieldExtract(int(uint(blk.qs[e_off >> 1u])), int((e_off & 1u) * 8u), 8);
                acc += pv.x * float(blk.d) * float(qv);
            }
            if (pv.y > 1.0e-5) {
                BlockQ8_0 blk = EC.b[(k_base + 1u) * n_blk_row + d_blk0 + b_off];
                int qv = bitfieldExtract(int(uint(blk.qs[e_off >> 1u])), int((e_off & 1u) * 8u), 8);
                acc += pv.y * float(blk.d) * float(qv);
            }
            if (pv.z > 1.0e-5) {
                BlockQ8_0 blk = EC.b[(k_base + 2u) * n_blk_row + d_blk0 + b_off];
                int qv = bitfieldExtract(int(uint(blk.qs[e_off >> 1u])), int((e_off & 1u) * 8u), 8);
                acc += pv.z * float(blk.d) * float(qv);
            }
            if (pv.w > 1.0e-5) {
                BlockQ8_0 blk = EC.b[(k_base + 3u) * n_blk_row + d_blk0 + b_off];
                int qv = bitfieldExtract(int(uint(blk.qs[e_off >> 1u])), int((e_off & 1u) * 8u), 8);
                acc += pv.w * float(blk.d) * float(qv);
            }
        }
        s_vals[tid] = acc;
        barrier();
        if (half_k == 0u) EO.d[d_loc] = s_vals[d_loc] + s_vals[d_loc + 128u];
    }
}
