#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Fused Gated DeltaNet with inline GPU MTP checkpointing + optional Q8_1 output quantization.
 *   mode = 0 (CONV_SILU_L2NORM + optional ckpt_conv): Dispatch gx = 32 (2 heads/WG, 256 threads/WG)
 *   mode = 1 (Coalesced Wave32 Recurrence + optional ckpt_ssm + RMSNorm*sigmoid(z) + optional Q8_1):
 *            Dispatch gx = 32 (1 WG per V-head, 8 Wave32 subgroups, 2x MLP on 512B S4/CKS4 rows).
 *   mode = 2 (P8-5B Fused mode 0 + mode 1 via Q/K conv ping-pong, eliminates dn0->dn1 barrier & b3 round-trip):
 *            Dispatch gx = 32 (1 WG per V-head, w_conv_or_z=ssm_conv1d, Z=qkv_in_bda+8192).
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t qkv_in_bda;   /* mode 0: merged [M, 12288] (0..8191 qkv, 8192..12287 z) */
    uint64_t qkv_out_bda;  /* mode 1: F32 [M, 4096] when out_q8 == 0, BlockQ8_1 [M, 128] when out_q8 == 1 */
    uint64_t state_bda;
    uint64_t w_conv_or_z;  /* mode 0: vec4 conv1d weights [8192]; mode 1: merged [M, 12288] (z at +8192) */
    uint64_t ba_bda;
    uint64_t ssm_dt_bda;
    uint64_t ssm_a_bda;
    uint64_t ssm_norm_bda;
    uint     M;            /* 1..4 */
    uint     mode;         /* 0 or 1 */
    float    eps;          /* 1e-6 */
    uint     n_k_heads;    /* 16 */
    uint64_t ckpt_bda;     /* base BDA of ckpt[ckpt_base + 0] for this layer's conv/ssm */
    uint64_t ckpt_stride;  /* state_slab.size in bytes */
    uint     n_save;       /* 0..M-1 */
    uint     out_q8;       /* mode 1/2: 1 = emit BlockQ8_1 directly to qkv_out_bda */
    uint64_t conv_alt_bda; /* mode 2: Q/K ping-pong conv buffer [3, 4096] F32 */
    int      conv_rel_off; /* mode 2: byte delta (conv_off - ssm_off) inside state_slab & ckpt_slab */
    uint     conv_parity;  /* mode 2: bit0=parity, bit1=tree, bit31=save_replay (skip CKS4[1..]) */
    uint64_t replay_bda;   /* mode 2 save / mode 3 replay: [M<=8, 16448] F32 (q,k,v,beta,decay,conv_in[8192]) */
} pc;

#ifndef DN_MAX_M
#define DN_MAX_M 4
#endif

shared float s_sg[2][8];
shared vec4  s_q[DN_MAX_M][32];
shared vec4  s_k[DN_MAX_M][32];
shared float s_v[DN_MAX_M][128];
shared float s_out[DN_MAX_M][128];
shared float s_beta[DN_MAX_M];
shared float s_decay[DN_MAX_M];

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;

    if (pc.mode == 0u) {
        const uint CONV_CH   = 8192u;
        const uint IN_STRIDE = 12288u;
        uint local_h = tid >> 7u; /* 0 or 1 */
        uint head    = gl_WorkGroupID.x * 2u + local_h;
        uint c       = head * 128u + (tid & 127u);
        if (c >= CONV_CH) return;

        F32Buf     QKV_IN  = F32Buf(pc.qkv_in_bda);
        F32Buf     QKV_OUT = F32Buf(pc.qkv_out_bda);
        F32Buf     CSTATE  = F32Buf(pc.state_bda);
        F32Vec4Buf CW4     = F32Vec4Buf(pc.w_conv_or_z);

        float s0 = CSTATE.d[0u * CONV_CH + c];
        float s1 = CSTATE.d[1u * CONV_CH + c];
        float s2 = CSTATE.d[2u * CONV_CH + c];

        vec4 cw    = CW4.d[c];
        bool is_qk = (head < 2u * pc.n_k_heads);
        uint sg0   = local_h * 4u;

        bool is_tree = (pc.conv_parity & 2u) != 0u;
        float init_s0 = s0, init_s1 = s1, init_s2 = s2;
        for (uint m = 0u; m < pc.M; ++m) {
            if (is_tree) {
                uint par = (pc.conv_parity >> (2u + 3u * m)) & 7u;
                if (par != 7u) {
                    F32Buf CKP = F32Buf(pc.ckpt_bda + uint64_t(par) * pc.ckpt_stride);
                    s0 = CKP.d[0u * CONV_CH + c];
                    s1 = CKP.d[1u * CONV_CH + c];
                    s2 = CKP.d[2u * CONV_CH + c];
                } else {
                    s0 = init_s0; s1 = init_s1; s2 = init_s2;
                }
            }
            float s3  = QKV_IN.d[m * IN_STRIDE + c];
            float cv  = cw.x * s0 + cw.y * s1 + cw.z * s2 + cw.w * s3;
            float val = sc_silu(cv);
            if (is_qk) {
                uint  sb    = m & 1u;
                float sg_ss = subgroupAdd(val * val);
                if (subgroupElect()) s_sg[sb][sg_id] = sg_ss;
                barrier();
                float ss = s_sg[sb][sg0] + s_sg[sb][sg0 + 1u] + s_sg[sb][sg0 + 2u] + s_sg[sb][sg0 + 3u];
                val *= inversesqrt(ss + pc.eps);
            }
            QKV_OUT.d[m * CONV_CH + c] = val;
            if (m < pc.n_save) {
                F32Buf CKC = F32Buf(pc.ckpt_bda + uint64_t(m) * pc.ckpt_stride);
                CKC.d[0u * CONV_CH + c] = s1;
                CKC.d[1u * CONV_CH + c] = s2;
                CKC.d[2u * CONV_CH + c] = s3;
            }
            s0 = s1; s1 = s2; s2 = s3;
        }

        CSTATE.d[0u * CONV_CH + c] = s0;
        CSTATE.d[1u * CONV_CH + c] = s1;
        CSTATE.d[2u * CONV_CH + c] = s2;
        return;
    }

    /* mode == 1 or mode == 2: Coalesced 256-thread (8 Wave32) recurrence [+ fused conv] + inline ckpt + RMSNorm*sigmoid(z) [+ Q8_1] */
    uint h  = gl_WorkGroupID.x;
    uint kh = h % pc.n_k_heads;

    F32Vec4Buf S4   = F32Vec4Buf(pc.state_bda);
    F32Buf     Z    = F32Buf((pc.mode == 2u) ? pc.qkv_in_bda : pc.w_conv_or_z);
    F32Buf     BA   = F32Buf(pc.ba_bda);
    F32Buf     DT   = F32Buf(pc.ssm_dt_bda);
    F32Buf     A    = F32Buf(pc.ssm_a_bda);
    F32Buf     NORM = F32Buf(pc.ssm_norm_bda);

    const uint  CONV_CH   = 8192u;
    const uint  IN_STRIDE = 12288u;
    const uint  K_OFF     = 2048u;
    const uint  V_OFF     = 4096u;
    const float SCALE     = 0.08838834764831844;

    float dt_bias = DT.d[h];
    float a_val   = A.d[h];
    uint  half_id = tid >> 7u;      /* 0 or 1 */
    uint  local_t = tid & 127u;     /* 0..127 */
    uint  sg_base = half_id * 4u;   /* 0 or 4 */
    uint  sub_sg  = sg_id & 3u;     /* 0..3 */
    float norm_w  = NORM.d[local_t];
    uint  h_base  = h * 128u * 32u;

    /* mode == 3: Exact bit-identical SSM + Conv Reject-Replay from ckpt[0] -> state_bda for tokens [n_save .. n_save+M-1] */
    if (pc.mode == 3u) {
        const uint RP_STRIDE = 16448u;
        const uint RP_CONV_OFF = 8256u;
        uint h  = gl_WorkGroupID.x;
        uint kh = h % pc.n_k_heads;
        uint h_base = h * 128u * 32u;
        F32Vec4Buf CKS0 = F32Vec4Buf(pc.ckpt_bda);
        F32Vec4Buf SDST = F32Vec4Buf(pc.state_bda);
        F32Buf     RP   = F32Buf(pc.replay_bda);
        F32Vec4Buf RP4  = F32Vec4Buf(pc.replay_bda);
        for (uint m = 0u; m < pc.M; ++m) {
            uint base = (pc.n_save + m) * RP_STRIDE;
            if (sg_id == 0u) s_k[m][lane] = RP4.d[((base + 2048u + kh * 128u) >> 2u) + lane];
            else if (sg_id >= 2u && sg_id < 6u) {
                uint j = (sg_id - 2u) * 32u + lane;
                s_v[m][j] = RP.d[base + 4096u + h * 128u + j];
            } else if (sg_id == 6u && lane == 0u) {
                s_beta[m]  = RP.d[base + 8192u + h];
                s_decay[m] = RP.d[base + 8224u + h];
            }
        }
        barrier();
        for (uint j = sg_id; j < 128u; j += 8u) {
            uint s_idx = h_base + j * 32u + lane;
            vec4 sv = CKS0.d[s_idx];
            for (uint m = 0u; m < pc.M; ++m) {
                sv *= s_decay[m];
                vec4 kv = s_k[m][lane];
                float kv_mem  = subgroupAdd(dot(sv, kv));
                float delta_j = (s_v[m][j] - kv_mem) * s_beta[m];
                sv += delta_j * kv;
            }
            SDST.d[s_idx] = sv;
        }
        uint64_t conv_dst_bda = (pc.conv_rel_off >= 0)
            ? (pc.state_bda + uint64_t(pc.conv_rel_off))
            : (pc.state_bda - uint64_t(-pc.conv_rel_off));
        uint64_t conv_ck0_bda = (pc.conv_rel_off >= 0)
            ? (pc.ckpt_bda + uint64_t(pc.conv_rel_off))
            : (pc.ckpt_bda - uint64_t(-pc.conv_rel_off));
        F32Buf CDST = F32Buf(conv_dst_bda);
        F32Buf CCK0 = F32Buf(conv_ck0_bda);
        int last_t = int(pc.n_save + pc.M - 1u);
        if (h < pc.n_k_heads) {
            uint qc = half_id * K_OFF + kh * 128u + local_t;
            for (uint sl = 0u; sl < 3u; ++sl) {
                int idx = last_t - (2 - int(sl));
                if (idx <= 0) {
                    CDST.d[sl * CONV_CH + qc] = CCK0.d[uint(clamp(idx + 2, 0, 2)) * CONV_CH + qc];
                } else {
                    CDST.d[sl * CONV_CH + qc] = RP.d[uint(max(idx, 1)) * RP_STRIDE + RP_CONV_OFF + qc];
                }
            }
        }
        if (half_id == 0u) {
            uint vc = V_OFF + h * 128u + local_t;
            for (uint sl = 0u; sl < 3u; ++sl) {
                int idx = last_t - (2 - int(sl));
                if (idx <= 0) {
                    CDST.d[sl * CONV_CH + vc] = CCK0.d[uint(clamp(idx + 2, 0, 2)) * CONV_CH + vc];
                } else {
                    CDST.d[sl * CONV_CH + vc] = RP.d[uint(max(idx, 1)) * RP_STRIDE + RP_CONV_OFF + vc];
                }
            }
        }
        return;
    }

    uint parity_raw  = pc.conv_parity & 0x7FFFFFFFu;
    bool save_replay = (pc.mode == 2u) && ((pc.conv_parity & 0x80000000u) != 0u) && (pc.replay_bda != 0ul);

    if (pc.mode == 2u) {
#if DN_MAX_M >= 8
        bool is_tree_2 = ((parity_raw & 2u) != 0u);
#else
        const bool is_tree_2 = false;
#endif
        uint64_t conv_bda = (pc.conv_rel_off >= 0)
            ? (pc.state_bda + uint64_t(pc.conv_rel_off))
            : (pc.state_bda - uint64_t(-pc.conv_rel_off));
        uint64_t ck_conv_bda = (pc.n_save > 0u)
            ? ((pc.conv_rel_off >= 0)
                ? (pc.ckpt_bda + uint64_t(pc.conv_rel_off))
                : (pc.ckpt_bda - uint64_t(-pc.conv_rel_off)))
            : 0ul;
        uint64_t qk_in_bda   = (is_tree_2 || parity_raw == 0u) ? conv_bda        : pc.conv_alt_bda;
        uint64_t qk_out_bda  = (is_tree_2 || parity_raw == 0u) ? pc.conv_alt_bda : conv_bda;
        uint     qk_in_str   = (is_tree_2 || parity_raw == 0u) ? CONV_CH         : 4096u;
        uint     qk_out_str  = (is_tree_2 || parity_raw == 0u) ? 4096u           : CONV_CH;

        F32Buf     QKV_IN = F32Buf(pc.qkv_in_bda);
        F32Vec4Buf CW4    = F32Vec4Buf(pc.w_conv_or_z);
        F32Buf     QK_IN  = F32Buf(qk_in_bda);
        F32Buf     QK_OUT = F32Buf(qk_out_bda);

        /* Pass 1: Q[kh] (half_id=0) & K[kh] (half_id=1) conv + SiLU + L2Norm -> s_q / s_k */
        uint qc = half_id * K_OFF + kh * 128u + local_t;
        float s0 = QK_IN.d[0u * qk_in_str + qc];
        float s1 = QK_IN.d[1u * qk_in_str + qc];
        float s2 = QK_IN.d[2u * qk_in_str + qc];
        vec4  cw = CW4.d[qc];
#if DN_MAX_M >= 8
        float init_s0 = s0, init_s1 = s1, init_s2 = s2;
        float qk_h0[DN_MAX_M], qk_h1[DN_MAX_M], qk_h2[DN_MAX_M];
#endif
        for (uint m = 0u; m < pc.M; ++m) {
#if DN_MAX_M >= 8
            if (is_tree_2) {
                uint par = (pc.conv_parity >> (2u + 3u * m)) & 7u;
                if (par == 7u) { s0 = init_s0; s1 = init_s1; s2 = init_s2; }
                else if (par + 1u != m) { s0 = qk_h0[par]; s1 = qk_h1[par]; s2 = qk_h2[par]; }
            }
#endif
            float s3  = QKV_IN.d[m * IN_STRIDE + qc];
            float val = sc_silu(cw.x * s0 + cw.y * s1 + cw.z * s2 + cw.w * s3);
            uint  sb  = m & 1u;
            float sg_ss = subgroupAdd(val * val);
            if (subgroupElect()) s_sg[sb][sg_id] = sg_ss;
            barrier();
            float ss = s_sg[sb][sg_base] + s_sg[sb][sg_base + 1u]
                     + s_sg[sb][sg_base + 2u] + s_sg[sb][sg_base + 3u];
            val *= inversesqrt(ss + pc.eps);
            float v1 = subgroupShuffleXor(val, 1u);
            float v2 = subgroupShuffleXor(val, 2u);
            float v3 = subgroupShuffleXor(val, 3u);
            if ((lane & 3u) == 0u) {
                uint vi = sub_sg * 8u + (lane >> 2u);
                if (half_id == 0u) s_q[m][vi] = vec4(val, v1, v2, v3);
                else               s_k[m][vi] = vec4(val, v1, v2, v3);
            }
            if (m < pc.n_save && h < pc.n_k_heads && (!save_replay || m == 0u)) {
                F32Buf CKC = F32Buf(ck_conv_bda + uint64_t(m) * pc.ckpt_stride);
                CKC.d[0u * CONV_CH + qc] = s1;
                CKC.d[1u * CONV_CH + qc] = s2;
                CKC.d[2u * CONV_CH + qc] = s3;
            }
            if (save_replay && h < pc.n_k_heads) {
                F32Buf(pc.replay_bda).d[m * 16448u + 8256u + qc] = s3;
            }
#if DN_MAX_M >= 8
            if (is_tree_2) { qk_h0[m] = s1; qk_h1[m] = s2; qk_h2[m] = s3; }
#endif
            s0 = s1; s1 = s2; s2 = s3;
        }
        if (!is_tree_2 && h < pc.n_k_heads) {
            QK_OUT.d[0u * qk_out_str + qc] = s0;
            QK_OUT.d[1u * qk_out_str + qc] = s1;
            QK_OUT.d[2u * qk_out_str + qc] = s2;
        }

        /* Pass 2: V[h] (half_id=0, strictly disjoint per WG) + beta/decay */
        if (half_id == 0u) {
            F32Buf CSTATE = F32Buf(conv_bda);
            uint vc = V_OFF + h * 128u + local_t;
            float vs0 = CSTATE.d[0u * CONV_CH + vc];
            float vs1 = CSTATE.d[1u * CONV_CH + vc];
            float vs2 = CSTATE.d[2u * CONV_CH + vc];
            vec4  vcw = CW4.d[vc];
#if DN_MAX_M >= 8
            float v_init0 = vs0, v_init1 = vs1, v_init2 = vs2;
            float v_h0[DN_MAX_M], v_h1[DN_MAX_M], v_h2[DN_MAX_M];
#endif
            for (uint m = 0u; m < pc.M; ++m) {
#if DN_MAX_M >= 8
                if (is_tree_2) {
                    uint par = (pc.conv_parity >> (2u + 3u * m)) & 7u;
                    if (par == 7u) { vs0 = v_init0; vs1 = v_init1; vs2 = v_init2; }
                    else if (par + 1u != m) { vs0 = v_h0[par]; vs1 = v_h1[par]; vs2 = v_h2[par]; }
                }
#endif
                float vs3 = QKV_IN.d[m * IN_STRIDE + vc];
                s_v[m][local_t] = sc_silu(vcw.x * vs0 + vcw.y * vs1 + vcw.z * vs2 + vcw.w * vs3);
                if (m < pc.n_save && (!save_replay || m == 0u)) {
                    F32Buf CKC = F32Buf(ck_conv_bda + uint64_t(m) * pc.ckpt_stride);
                    CKC.d[0u * CONV_CH + vc] = vs1;
                    CKC.d[1u * CONV_CH + vc] = vs2;
                    CKC.d[2u * CONV_CH + vc] = vs3;
                }
                if (save_replay) {
                    F32Buf(pc.replay_bda).d[m * 16448u + 8256u + vc] = vs3;
                }
#if DN_MAX_M >= 8
                if (is_tree_2) { v_h0[m] = vs1; v_h1[m] = vs2; v_h2[m] = vs3; }
#endif
                vs0 = vs1; vs1 = vs2; vs2 = vs3;
            }
            if (!is_tree_2) {
                CSTATE.d[0u * CONV_CH + vc] = vs0;
                CSTATE.d[1u * CONV_CH + vc] = vs1;
                CSTATE.d[2u * CONV_CH + vc] = vs2;
            }
        }
        if (tid < pc.M) {
            float alpha = BA.d[tid * 64u + 32u + h];
            s_beta[tid]  = sc_sigmoid(BA.d[tid * 64u + h]);
            s_decay[tid] = exp(sc_softplus(alpha + dt_bias) * a_val);
        }
    } else {
        /* Parallel 256T header load: sg 0..3 load s_q[0..M-1], sg 4..7 load s_k[0..M-1] via vec4 */
        F32Buf     QKV  = F32Buf(pc.qkv_in_bda);
        F32Vec4Buf QKV4 = F32Vec4Buf(pc.qkv_in_bda);
        for (uint mb = 0u; mb < pc.M; mb += 4u) {
            if (sg_id < 4u) {
                uint mm = mb + sg_id;
                if (mm < pc.M) s_q[mm][lane] = QKV4.d[((mm * CONV_CH + kh * 128u) >> 2u) + lane];
            } else {
                uint mm = mb + (sg_id - 4u);
                if (mm < pc.M) s_k[mm][lane] = QKV4.d[((mm * CONV_CH + K_OFF + kh * 128u) >> 2u) + lane];
            }
        }
        for (uint mb = 0u; mb < pc.M; mb += 2u) {
            uint mm = mb + half_id;
            if (mm < pc.M) s_v[mm][local_t] = QKV.d[mm * CONV_CH + V_OFF + h * 128u + local_t];
        }
        if (tid < pc.M) {
            float alpha = BA.d[tid * 64u + 32u + h];
            s_beta[tid]  = sc_sigmoid(BA.d[tid * 64u + h]);
            s_decay[tid] = exp(sc_softplus(alpha + dt_bias) * a_val);
        }
    }
    barrier();

#if DN_MAX_M >= 8
    bool is_tree = (pc.mode == 1u || pc.mode == 2u) && ((parity_raw & 2u) != 0u);
#else
    bool is_tree = (pc.mode == 1u) && ((parity_raw & 2u) != 0u);
#endif
    if (save_replay) {
        const uint RP_STRIDE = 16448u;
        F32Buf     RP  = F32Buf(pc.replay_bda);
        F32Vec4Buf RP4 = F32Vec4Buf(pc.replay_bda);
        for (uint m = 0u; m < pc.M; ++m) {
            uint base = m * RP_STRIDE;
            if (h < pc.n_k_heads && sg_id == 0u) {
                RP4.d[((base + 2048u + kh * 128u) >> 2u) + lane] = s_k[m][lane];
            }
            if (sg_id >= 2u && sg_id < 6u) {
                uint j = (sg_id - 2u) * 32u + lane;
                RP.d[base + 4096u + h * 128u + j] = s_v[m][j];
            } else if (sg_id == 6u && lane == 0u) {
                RP.d[base + 8192u + h] = s_beta[m];
                RP.d[base + 8224u + h] = s_decay[m];
            }
        }
    }
    for (uint j = sg_id; j < 128u; j += 8u) {
        uint s_idx = h_base + j * 32u + lane;
        vec4 sv_init = S4.d[s_idx];
        vec4 sv = sv_init;
        for (uint m = 0u; m < pc.M; ++m) {
            if (is_tree) {
                uint par = (parity_raw >> (2u + 3u * m)) & 7u;
                if (par == 7u) sv = sv_init;
                else if (par + 1u != m) sv = F32Vec4Buf(pc.ckpt_bda + uint64_t(par) * pc.ckpt_stride).d[s_idx];
            }
            sv *= s_decay[m];
            vec4 kv = s_k[m][lane];
            float kv_mem  = subgroupAdd(dot(sv, kv));
            float delta_j = (s_v[m][j] - kv_mem) * s_beta[m];
            sv += delta_j * kv;
            if (m < pc.n_save && (!save_replay || m == 0u)) {
                F32Vec4Buf CKS4 = F32Vec4Buf(pc.ckpt_bda + uint64_t(m) * pc.ckpt_stride);
                CKS4.d[s_idx] = sv;
            }
            float out_j = subgroupAdd(dot(sv, s_q[m][lane])) * SCALE;
            if (lane == 0u) s_out[m][j] = out_j;
        }
        if (!is_tree) S4.d[s_idx] = sv;
    }
    barrier();

    /* P6-1 256T Dual-Token Tail: process 2 tokens in parallel (sg 0..3 = mb, sg 4..7 = mb+1) -> 0% idle! */
    for (uint mb = 0u; mb < pc.M; mb += 2u) {
        uint  m     = mb + half_id;
        uint  sb    = (mb >> 1u) & 1u;
        float out_j = (m < pc.M) ? s_out[m][local_t] : 0.0;
        float sg_ss = subgroupAdd(out_j * out_j);
        if (subgroupElect()) s_sg[sb][sg_id] = sg_ss;
        barrier();

        if (m < pc.M) {
            float ss      = s_sg[sb][sg_base] + s_sg[sb][sg_base + 1u]
                          + s_sg[sb][sg_base + 2u] + s_sg[sb][sg_base + 3u];
            float inv_rms = inversesqrt(ss / 128.0 + pc.eps);
            uint  o_idx   = m * 4096u + h * 128u + local_t;
            uint  z_idx   = m * IN_STRIDE + CONV_CH + h * 128u + local_t;
            float val     = out_j * inv_rms * norm_w * sc_sigmoid(Z.d[z_idx]);

            if (pc.out_q8 != 0u) {
                float amax  = subgroupMax(abs(val));
                float d     = amax / 127.0;
                float id    = (d != 0.0) ? (1.0 / d) : 0.0;
                int   q     = clamp(int(round(val * id)), -127, 127);
                int   sum_q = subgroupAdd(q);
                uint  qi    = (lane & 7u) * 4u;
                int   q0    = subgroupShuffle(q, qi);
                int   q1    = subgroupShuffle(q, qi + 1u);
                int   q2    = subgroupShuffle(q, qi + 2u);
                int   q3    = subgroupShuffle(q, qi + 3u);

                BlockQ8_1Buf Q8 = BlockQ8_1Buf(pc.qkv_out_bda);
                uint out_blk = m * 128u + h * 4u + sub_sg;
                if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
                if (lane == 0u) {
                    Q8.b[out_blk].d = sc_to_f16_rte(d);
                    Q8.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
                }
            } else {
                F32Buf(pc.qkv_out_bda).d[o_idx] = val;
            }
        }
    }
}
