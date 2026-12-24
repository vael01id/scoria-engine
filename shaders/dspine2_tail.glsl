#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DSpine2 CausalTailCorrector utility kernels (dispatched via pc.mode):
 *   0: tail_innov_prep     (gx = 1: e, w, eh, u -> cat[2048:6144], innov_cat[2560])
 *   1: tail_innov_finish   (gx = 1: hs + in_delta -> m_buf, cat[0:2048])
 *   2: tail_add_rmsnorm    (gx = 1: m_buf = h_base + sw_delta; mn = rmsnorm(m_buf))
 *   3: pfx7_kv_store_attn  (gx = 16 heads: store k_t/v_t at slot s, causal ALiBi attn over 0..s)
 *   4: cand_argmax         (gx = 1: argmax over cand_sc[0..K-1] -> out_toks[s], cur_tok[0])
 *   5: fetch_lm_row        (gx = 1: dequant 1 row of output.weight into w_out[D], LM_TYPE spec 0)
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
    uint     step_s;
    uint     D;      /* 2048 */
    uint     DS;     /* 512 or K_cand */
    float    eps;
    uint     flags;
} pc;

shared float s_sg[8];
shared uint  s_idx[8];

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
    uint D     = pc.D;

    if (pc.mode == 0u) {
        /* a=e[D], b=w[D], c=eh[D], d=u[DS], e=en_w, f=ln_w, g=in_w, h=sp_w
         * Wait: write cat[2048..6144] at a_bda + D*4 (no! pass cat/innov via flags? better: separate offsets!)
         * To stay strictly <= 8 BDAs:
         *   a=e_cur (overwritten? no: caller passes cat_out = e_bda? no, use packed tail_pack struct in a_bda!)
         *   Simpler: a=e[D], b=w[D], c=eh[D], d=u[DS], e=en_w|ln_w|in_w|sp_w (packed 3*D+DS), f=cat[3*D], g=innov[D+DS]
         */
        F32Buf E   = F32Buf(pc.a_bda);
        F32Buf W   = F32Buf(pc.b_bda);
        F32Buf EH  = F32Buf(pc.c_bda);
        F32Buf U   = F32Buf(pc.d_bda);
        F32Buf ENW = F32Buf(pc.e_bda);
        F32Buf LNW = F32Buf(pc.e_bda + uint64_t(D) * 4ul);
        F32Buf INW = F32Buf(pc.e_bda + uint64_t(2u * D) * 4ul);
        F32Buf SPW = F32Buf(pc.e_bda + uint64_t(3u * D) * 4ul);
        F32Buf CAT = F32Buf(pc.f_bda);
        F32Buf INN = F32Buf(pc.g_bda);

        float e_ss = 0.0, w_ss = 0.0, d_ss = 0.0, u_ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float ev = E.d[i], wv = W.d[i], dv = ev - EH.d[i];
            e_ss += ev * ev; w_ss += wv * wv; d_ss += dv * dv;
        }
        for (uint i = tid; i < pc.DS; i += 256u) { float uv = U.d[i]; u_ss += uv * uv; }
        float e_inv = inversesqrt(wg_sum(e_ss, sg_id) / float(D) + pc.eps);
        float w_inv = inversesqrt(wg_sum(w_ss, sg_id) / float(D) + pc.eps);
        float d_inv = inversesqrt(wg_sum(d_ss, sg_id) / float(D) + pc.eps);
        float u_inv = inversesqrt(wg_sum(u_ss, sg_id) / float(pc.DS) + pc.eps);
        for (uint i = tid; i < D; i += 256u) {
            CAT.d[D + i]      = E.d[i] * e_inv * ENW.d[i];
            CAT.d[2u * D + i] = W.d[i] * w_inv * LNW.d[i];
            INN.d[i]          = (E.d[i] - EH.d[i]) * d_inv * INW.d[i];
        }
        for (uint i = tid; i < pc.DS; i += 256u) INN.d[D + i] = U.d[i] * u_inv * SPW.d[i];
        return;
    }

    if (pc.mode == 1u) {
        /* tail_innov_finish: a=hs[D], b=in_delta[D], c=hn_w[D], d=m_out[D], e=cat[3*D] */
        F32Buf HS  = F32Buf(pc.a_bda);
        F32Buf DL  = F32Buf(pc.b_bda);
        F32Buf HNW = F32Buf(pc.c_bda);
        F32Buf MO  = F32Buf(pc.d_bda);
        F32Buf CAT = F32Buf(pc.e_bda);
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) { float v = HS.d[i] + DL.d[i]; MO.d[i] = v; ss += v * v; }
        float inv = inversesqrt(wg_sum(ss, sg_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) CAT.d[i] = MO.d[i] * inv * HNW.d[i];
        return;
    }

    if (pc.mode == 2u) {
        /* tail_add_rmsnorm: a=h_base[D], b=sw_delta[D], c=pfx_norm_w[D], d=m_out[D], e=mn_out[D] */
        F32Buf A  = F32Buf(pc.a_bda);
        F32Buf B  = F32Buf(pc.b_bda);
        F32Buf NW = F32Buf(pc.c_bda);
        F32Buf MO = F32Buf(pc.d_bda);
        F32Buf MN = F32Buf(pc.e_bda);
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) { float v = A.d[i] + B.d[i]; MO.d[i] = v; ss += v * v; }
        float inv = inversesqrt(wg_sum(ss, sg_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) MN.d[i] = MO.d[i] * inv * NW.d[i];
        return;
    }

    if (pc.mode == 3u) {
        /* pfx7_kv_store_attn: gx = 16 heads (first 128 threads active; all 256 hit barrier) */
        uint h = gl_WorkGroupID.x;
        uint s = pc.step_s;
        F32Buf Q  = F32Buf(pc.a_bda);
        F32Buf K  = F32Buf(pc.b_bda);
        F32Buf V  = F32Buf(pc.c_bda);
        F32Buf KB = F32Buf(pc.d_bda + uint64_t(h * 7u * 128u) * 4ul);
        F32Buf VB = F32Buf(pc.e_bda + uint64_t(h * 7u * 128u) * 4ul);
        F32Buf AL = F32Buf(pc.f_bda + uint64_t((h * 7u + s) * 7u) * 4ul);
        F32Buf AO = F32Buf(pc.g_bda);

        float q = 0.0, kc = 0.0, vc = 0.0;
        if (tid < 128u) {
            q  = Q.d[h * 128u + tid];
            kc = K.d[h * 128u + tid];
            vc = V.d[h * 128u + tid];
            KB.d[s * 128u + tid] = kc;
            VB.d[s * 128u + tid] = vc;
        }
        if (s == 0u) {
            if (tid < 128u) AO.d[h * 128u + tid] = vc;
            return;
        }
        barrier();
        const float SCALE = 0.08838834764831845; /* 128 ** -0.5 */
        float m_val = -1.0e30, l_sum = 0.0, acc = 0.0;
        for (uint j = 0u; j <= s; ++j) {
            float kj = (tid < 128u) ? KB.d[j * 128u + tid] : 0.0;
            float vj = (tid < 128u) ? VB.d[j * 128u + tid] : 0.0;
            float sc = wg_sum(q * kj, sg_id) * SCALE + AL.d[j];
            float mn = max(m_val, sc);
            float a0 = exp(m_val - mn);
            float pj = exp(sc - mn);
            l_sum = l_sum * a0 + pj;
            acc   = acc * a0 + pj * vj;
            m_val = mn;
        }
        if (tid < 128u) AO.d[h * 128u + tid] = acc / l_sum;
        return;
    }

    if (pc.mode == 4u) {
        /* cand_argmax: a=cand_sc[K], b=cand_ids[K] I32, c=out_toks[7] I32 + out_confs[7] F32, d=cur_tok[1] I32 */
        F32Buf SC  = F32Buf(pc.a_bda);
        I32Buf CID = I32Buf(pc.b_bda);
        I32Buf OT  = I32Buf(pc.c_bda);
        I32Buf CT  = I32Buf(pc.d_bda);
        float mv = -1.0e30; uint mi = 0u;
        for (uint i = tid; i < pc.DS; i += 256u) {
            float v = SC.d[i];
            if (v > mv) { mv = v; mi = i; }
        }
        float gm = subgroupMax(mv);
        uint  gi = subgroupMin((mv == gm) ? mi : 0xFFFFFFFFu);
        if (subgroupElect()) { s_sg[sg_id] = gm; s_idx[sg_id] = gi; }
        barrier();
        float bm = -1.0e30; uint bi = 0u;
        for (uint g = 0u; g < 8u; ++g) {
            if (s_sg[g] > bm || (s_sg[g] == bm && s_idx[g] < bi)) { bm = s_sg[g]; bi = s_idx[g]; }
        }
        barrier();
        float lsum = 0.0;
        for (uint i = tid; i < pc.DS; i += 256u) {
            lsum += exp(SC.d[i] - bm);
        }
        float tot_l = wg_sum(lsum, sg_id);
        if (tid == 0u) {
            int tok = CID.d[bi];
            OT.d[pc.step_s] = tok;
            OT.d[7u + pc.step_s] = floatBitsToInt((tot_l > 0.0) ? (1.0 / tot_l) : 0.0);
            CT.d[0] = tok;
        }
    }
}
