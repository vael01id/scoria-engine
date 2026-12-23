#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DSpine2 fused utility kernels (dispatched via pc.mode):
 *   0: aux5_rmsnorm             (aux[5,D] -> aux_cat[10240], masked by valid_prev)
 *   1: entry_dual_eh_norm       (ea, hf -> mtp_cat[4096], si_cat[4096], anc_rms[0])
 *   2: slot_init_with_ctx0      (ea, mtp_d, tail_d[6,D], slot_e[6,D], anc_rms, ctx0 -> h[7,D], hn[7,D])
 *   3: ctx5_fold_norm           (base_ctx, taps6[6,D], probs_5x6 -> ctx5_n[5,D])
 *   4: conv2_prep_steer         (hn[7,D], c[7,512], base[2,2,D], steer -> hn_conv, hq, hkv)
 *   5: conv2_finish_add_rmsnorm (sub[7,D], c[7,512], base[2,2,D], res, extra, norm_w -> h, hn)
 *   6: swiglu                   (g[M,N], u[M,N] -> out[M,N])
 *   7: rmsnorm                  (x[M,D], w[D] -> y[M,D])
 *   8: clsm_gate_apply_add      (ao += go * (base_scale + 0.5 * tanh(2 * dyn_g)))
 *   9: qsp_rms_writeback_norm   (h_wb = h + rms(h) * w_scale * wproj + ctx_next; hn = rmsnorm)
 *  10: add_mul_res              (y += a * scale)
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
    uint     M;
    uint     D;
    uint     flags; /* mode 1/2/5/9: bit0=valid_prev, bit1=has_steer/has_extra/do_norm */
    float    eps;
    float    scale;
} pc;

shared float s_sg[8];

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
    uint row   = gl_WorkGroupID.x;
    uint D     = pc.D;

    if (pc.mode == 0u) {
        /* aux5_rmsnorm: gx = 5 */
        F32Buf AUX = F32Buf(pc.a_bda);
        F32Buf W   = F32Buf(pc.b_bda + uint64_t(row) * uint64_t(D) * 4ul);
        F32Buf OUT = F32Buf(pc.c_bda);
        bool vp = (pc.flags & 1u) != 0u;
        uint base = row * D;
        if (!vp) {
            for (uint i = tid; i < D; i += 256u) OUT.d[base + i] = 0.0;
            return;
        }
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) { float x = AUX.d[base + i]; ss += x * x; }
        float inv = inversesqrt(wg_sum(ss, sg_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) OUT.d[base + i] = AUX.d[base + i] * inv * W.d[i];
        return;
    }

    if (pc.mode == 1u) {
        /* entry_dual_eh_norm: gx = 1 */
        F32Buf EA  = F32Buf(pc.a_bda);
        F32Buf HF  = F32Buf(pc.b_bda);
        F32Buf MEW = F32Buf(pc.c_bda);
        F32Buf MHW = F32Buf(pc.d_bda);
        F32Buf SEW = F32Buf(pc.e_bda);
        F32Buf SHW = F32Buf(pc.f_bda);
        F32Buf MC  = F32Buf(pc.g_bda); /* [4096] */
        F32Buf SC  = F32Buf(pc.h_bda); /* [4096]; anc_rms written at MC[2*D] via flags? no: separate? wait! */
        bool vp = (pc.flags & 1u) != 0u;
        float e_ss = 0.0, h_ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float e = EA.d[i]; e_ss += e * e;
            if (vp) { float h = HF.d[i]; h_ss += h * h; }
        }
        float e_mean = wg_sum(e_ss, sg_id) / float(D);
        float e_inv  = inversesqrt(e_mean + pc.eps);
        if (tid == 0u) MC.d[2u * D] = sqrt(max(e_mean, 1.0e-6));
        float h_inv = vp ? inversesqrt(wg_sum(h_ss, sg_id) / float(D) + pc.eps) : 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float ef = EA.d[i] * e_inv;
            MC.d[i] = ef * MEW.d[i];
            SC.d[i] = ef * SEW.d[i];
            if (vp) {
                float hf = HF.d[i] * h_inv;
                MC.d[D + i] = hf * MHW.d[i];
                SC.d[D + i] = hf * SHW.d[i];
            } else {
                MC.d[D + i] = 0.0;
                SC.d[D + i] = 0.0;
            }
        }
        return;
    }

    if (pc.mode == 2u) {
        /* slot_init_assemble_with_ctx0: gx = 7 (s = 0..6)
         * a=ea, b=mtp_delta, c=tail_delta[6,D], d=slot_embed[6,D], e=mtp_cat(anc_rms@2D),
         * f=ctx0, g=in_norm_w, h=h_out[7,D] (hn_out written to h_out + 7*D)
         */
        F32Buf EA  = F32Buf(pc.a_bda);
        F32Buf MD  = F32Buf(pc.b_bda);
        F32Buf TD  = F32Buf(pc.c_bda);
        F32Buf SE  = F32Buf(pc.d_bda);
        F32Buf AMC = F32Buf(pc.e_bda);
        F32Buf C0  = F32Buf(pc.f_bda);
        F32Buf NW  = F32Buf(pc.g_bda);
        F32Buf HO  = F32Buf(pc.h_bda);
        F32Buf HNO = F32Buf(pc.h_bda + uint64_t(7u * D) * 4ul);
        bool vp = (pc.flags & 1u) != 0u;
        float arms = AMC.d[2u * D];
        uint base = row * D;
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float v;
            if (row == 0u) {
                v = EA.d[i] + (vp ? MD.d[i] : 0.0);
            } else {
                uint sr = (row - 1u) * D + i;
                v = arms * (SE.d[sr] + (vp ? TD.d[sr] : 0.0));
            }
            if (vp) v += C0.d[i];
            HO.d[base + i] = v;
            ss += v * v;
        }
        float inv = inversesqrt(wg_sum(ss, sg_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) HNO.d[base + i] = HO.d[base + i] * inv * NW.d[i];
        return;
    }

    if (pc.mode == 3u) {
        /* ctx5_fold_norm: gx = 5 (li = 0..4)
         * a=base_ctx[D], b=taps6[6,D], c=probs_5x6[5,6], d=ctx_norm_w[D], e=ctx5_n[5,D]
         */
        F32Buf BC  = F32Buf(pc.a_bda);
        F32Buf T6  = F32Buf(pc.b_bda);
        F32Buf PR  = F32Buf(pc.c_bda);
        F32Buf NW  = F32Buf(pc.d_bda);
        F32Buf OUT = F32Buf(pc.e_bda);
        float p0 = PR.d[row * 6u + 0u], p1 = PR.d[row * 6u + 1u], p2 = PR.d[row * 6u + 2u];
        float p3 = PR.d[row * 6u + 3u], p4 = PR.d[row * 6u + 4u], p5 = PR.d[row * 6u + 5u];
        uint base = row * D;
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float v = BC.d[i]
                    + p0 * T6.d[0u * D + i] + p1 * T6.d[1u * D + i] + p2 * T6.d[2u * D + i]
                    + p3 * T6.d[3u * D + i] + p4 * T6.d[4u * D + i] + p5 * T6.d[5u * D + i];
            OUT.d[base + i] = v;
            ss += v * v;
        }
        float inv = inversesqrt(wg_sum(ss, sg_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) OUT.d[base + i] = OUT.d[base + i] * inv * NW.d[i];
        return;
    }

    if (pc.mode == 4u) {
        /* conv2_prep_steer: gx = 7 (s = 0..6)
         * a=hn[7,D], b=ck[7,512], c=base[2,2,D], d=steer[7,D], e=hn_conv[7,D], f=hq[7,D], g=hkv[7,D]
         */
        F32Buf HN  = F32Buf(pc.a_bda);
        F32Buf CK  = F32Buf(pc.b_bda);
        F32Buf BK  = F32Buf(pc.c_bda);
        F32Buf ST  = F32Buf(pc.d_bda);
        F32Buf HC  = F32Buf(pc.e_bda);
        F32Buf HQ  = F32Buf(pc.f_bda);
        F32Buf HKV = F32Buf(pc.g_bda);
        bool has_steer = (pc.flags & 2u) != 0u;
        uint base = row * D;
        uint cbase = row * 512u;
        for (uint i = tid; i < D; i += 256u) {
            uint g = i >> 4u;
            float acc = (BK.d[i] + CK.d[cbase + g]) * HN.d[base + i];
            if (row > 0u) {
                acc += (BK.d[D + i] + CK.d[cbase + 128u + g]) * HN.d[base - D + i];
            }
            HC.d[base + i] = acc;
            if (has_steer) {
                float sv = ST.d[base + i];
                HQ.d[base + i]  = acc + sv;
                HKV.d[base + i] = acc + 0.5 * sv;
            }
        }
        return;
    }

    if (pc.mode == 5u) {
        /* conv2_finish_add_rmsnorm: gx = 7 (s = 0..6)
         * a=sub[7,D], b=ck[7,512], c=base[2,2,D], d=res[7,D], e=extra[D], f=norm_w[D], g=h_out[7,D], h=hn_out[7,D]
         */
        F32Buf SUB = F32Buf(pc.a_bda);
        F32Buf CK  = F32Buf(pc.b_bda);
        F32Buf BK  = F32Buf(pc.c_bda);
        F32Buf RES = F32Buf(pc.d_bda);
        F32Buf EXT = F32Buf(pc.e_bda);
        F32Buf NW  = F32Buf(pc.f_bda);
        F32Buf HO  = F32Buf(pc.g_bda);
        F32Buf HNO = F32Buf(pc.h_bda);
        bool has_extra = (pc.flags & 2u) != 0u;
        bool do_norm   = (pc.flags & 4u) != 0u;
        uint base = row * D;
        uint cbase = row * 512u + 256u;
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            uint g = i >> 4u;
            float acc = (BK.d[2u * D + i] + CK.d[cbase + g]) * SUB.d[base + i];
            if (row > 0u) {
                acc += (BK.d[3u * D + i] + CK.d[cbase + 128u + g]) * SUB.d[base - D + i];
            }
            float hv = RES.d[base + i] + acc;
            if (has_extra) hv += EXT.d[i];
            HO.d[base + i] = hv;
            if (do_norm) ss += hv * hv;
        }
        if (do_norm) {
            float inv = inversesqrt(wg_sum(ss, sg_id) / float(D) + pc.eps);
            for (uint i = tid; i < D; i += 256u) HNO.d[base + i] = HO.d[base + i] * inv * NW.d[i];
        }
        return;
    }

    if (pc.mode == 6u) {
        /* swiglu (flags=0) or pure silu (flags=1): gx = M, D = N */
        F32Buf G = F32Buf(pc.a_bda);
        F32Buf U = F32Buf(pc.b_bda);
        F32Buf O = F32Buf(pc.c_bda);
        bool pure_silu = (pc.flags & 1u) != 0u;
        uint base = row * D;
        for (uint i = tid; i < D; i += 256u) {
            float g = G.d[base + i];
            O.d[base + i] = pure_silu ? sc_silu(g) : (sc_silu(g) * U.d[base + i]);
        }
        return;
    }

    if (pc.mode == 7u) {
        /* rmsnorm: gx = M */
        F32Buf X = F32Buf(pc.a_bda);
        F32Buf W = F32Buf(pc.b_bda);
        F32Buf Y = F32Buf(pc.c_bda);
        uint base = row * D;
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) { float v = X.d[base + i]; ss += v * v; }
        float inv = inversesqrt(wg_sum(ss, sg_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) Y.d[base + i] = X.d[base + i] * inv * W.d[i];
        return;
    }

    if (pc.mode == 8u) {
        /* clsm_gate_apply_add: gx = 7, ao += go * (base_sc + 0.5 * tanh(2 * dyn_g)) */
        F32Buf AO = F32Buf(pc.a_bda);
        F32Buf GO = F32Buf(pc.b_bda);
        F32Buf DY = F32Buf(pc.c_bda);
        F32Buf BS = F32Buf(pc.d_bda);
        uint base = row * D;
        for (uint i = tid; i < D; i += 256u) {
            float th = 2.0 * sc_sigmoid(2.0 * DY.d[base + i]) - 1.0;
            AO.d[base + i] += GO.d[base + i] * (BS.d[i] + 0.5 * th);
        }
        return;
    }

    if (pc.mode == 9u) {
        /* qsp_rms_writeback_ctx_rmsnorm: gx = 7
         * a=h[7,D], b=wproj[7,D], c=ctx_next[D], d=norm_w[D], e=h_out[7,D], f=hn_out[7,D], scale=w_scale
         */
        F32Buf H   = F32Buf(pc.a_bda);
        F32Buf WP  = F32Buf(pc.b_bda);
        F32Buf CX  = F32Buf(pc.c_bda);
        F32Buf NW  = F32Buf(pc.d_bda);
        F32Buf HO  = F32Buf(pc.e_bda);
        F32Buf HNO = F32Buf(pc.f_bda);
        bool vp = (pc.flags & 1u) != 0u;
        uint base = row * D;
        float ss = 0.0;
        for (uint i = tid; i < D; i += 256u) { float v = H.d[base + i]; ss += v * v; }
        float rms = sqrt(max(wg_sum(ss, sg_id) / float(D), 1.0e-30));
        float ss2 = 0.0;
        for (uint i = tid; i < D; i += 256u) {
            float hv = H.d[base + i] + rms * pc.scale * WP.d[base + i];
            if (vp) hv += CX.d[i];
            HO.d[base + i] = hv;
            ss2 += hv * hv;
        }
        float inv = inversesqrt(wg_sum(ss2, sg_id) / float(D) + pc.eps);
        for (uint i = tid; i < D; i += 256u) HNO.d[base + i] = HO.d[base + i] * inv * NW.d[i];
        return;
    }

    if (pc.mode == 10u) {
        /* add_mul_res: y[M,D] += a[M,D] * scale */
        F32Buf Y = F32Buf(pc.a_bda);
        F32Buf A = F32Buf(pc.b_bda);
        uint base = row * D;
        for (uint i = tid; i < D; i += 256u) Y.d[base + i] += A.d[base + i] * pc.scale;
        return;
    }

    if (pc.mode == 11u) {
        /* add_bias_silu: y[M,D] = silu(y[M,D] + b[D]) */
        F32Buf Y = F32Buf(pc.a_bda);
        F32Buf B = F32Buf(pc.b_bda);
        uint base = row * D;
        for (uint i = tid; i < D; i += 256u) Y.d[base + i] = sc_silu(Y.d[base + i] + B.d[i]);
        return;
    }
}
