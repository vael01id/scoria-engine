#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DSpine2 Register-Resident CLSM GDN Reader (read-only target dn_state, K_LAST=true [32,128,128] F32).
 *   is_wy = 0 (L2): readonly query against target L34 SSM state
 *   is_wy = 1 (L3, L4): exact 7x7 nilpotent WY update (I-L)(I+L^2)(I+L^4) over target SSM state
 * Dispatch: gx = 32 (1 WG per V-head, 128 threads = 4 Wave32 subgroups)
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t q_draft_bda;   /* F32 [7, 2048] */
    uint64_t kv_draft_bda;  /* F32 [7, 6144] (k[2048]|v[4096], used if is_wy) */
    uint64_t z_draft_bda;   /* F32 [7, 4096] */
    uint64_t ab_draft_bda;  /* F32 [7, 64] (a[32]|b[32], used if is_wy) */
    uint64_t bnd_qkv_bda;   /* F32 [3, 2048] (readonly) or [3, 6144] (is_wy) */
    uint64_t bnd_valid_bda; /* U32 [3] */
    uint64_t conv_q_bda;    /* F32 [2048, 4] */
    uint64_t conv_kv_bda;   /* F32 [6144, 4] */
    uint64_t a_log_bda;     /* F32 [32] */
    uint64_t dt_bias_bda;   /* F32 [32] */
    uint64_t ssm_bda;       /* target F32 [32, 128, 128] K_LAST */
    uint64_t norm_w_bda;    /* F32 [128] */
    uint64_t out_bda;       /* F32 [7, 4096] */
    uint     is_wy;
    uint     valid_prev;
    float    eps;
} pc;

shared float s_sg[4];
shared float s_q[7][128];
shared float s_k[7][128];
shared float s_v[7][128];
shared float s_g[7];
shared float s_beta[7];
shared float s_rq[7][128];
shared float s_rk[7][128];
shared float s_kk[7][7];
shared float s_qk[7][7];
shared float s_rhs[7][128];
shared float s_delta[7][128];

float wg_sum4(float v, uint sg_id) {
    float s = subgroupAdd(v);
    if (subgroupElect()) s_sg[sg_id] = s;
    barrier();
    float tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3];
    barrier();
    return tot;
}

void main() {
    uint hv    = gl_WorkGroupID.x;
    uint hk    = hv >> 1u;
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;

    const float SCALE = 0.08838834764831845; /* 128 ** -0.5 */

    U32Buf BV = U32Buf(pc.bnd_valid_bda);
    bool bv0 = (BV.d[0] != 0u), bv1 = (BV.d[1] != 0u), bv2 = (BV.d[2] != 0u);

    uint q_col = hk * 128u + tid;
    F32Buf CWQ = F32Buf(pc.conv_q_bda + uint64_t(q_col * 4u) * 4ul);
    float cwq0 = CWQ.d[0], cwq1 = CWQ.d[1], cwq2 = CWQ.d[2], cwq3 = CWQ.d[3];
    F32Buf BQ = F32Buf(pc.bnd_qkv_bda);
    float qm3 = bv0 ? BQ.d[0u * 2048u + q_col] : 0.0;
    float qm2 = bv1 ? BQ.d[1u * 2048u + q_col] : 0.0;
    float qm1 = bv2 ? BQ.d[2u * 2048u + q_col] : 0.0;

    float cwk0 = 0.0, cwk1 = 0.0, cwk2 = 0.0, cwk3 = 0.0;
    float cwv0 = 0.0, cwv1 = 0.0, cwv2 = 0.0, cwv3 = 0.0;
    float km3 = 0.0, km2 = 0.0, km1 = 0.0;
    float vm3 = 0.0, vm2 = 0.0, vm1 = 0.0;
    float exp_a = 0.0, dtb = 0.0;
    uint k_col_c = hk * 128u + tid;
    uint v_col_c = 2048u + hv * 128u + tid;

    if (pc.is_wy != 0u) {
        F32Buf CWK = F32Buf(pc.conv_kv_bda + uint64_t(k_col_c * 4u) * 4ul);
        F32Buf CWV = F32Buf(pc.conv_kv_bda + uint64_t(v_col_c * 4u) * 4ul);
        cwk0 = CWK.d[0]; cwk1 = CWK.d[1]; cwk2 = CWK.d[2]; cwk3 = CWK.d[3];
        cwv0 = CWV.d[0]; cwv1 = CWV.d[1]; cwv2 = CWV.d[2]; cwv3 = CWV.d[3];
        uint kvb = 3u * 2048u;
        km3 = bv0 ? BQ.d[kvb + 0u * 6144u + k_col_c] : 0.0;
        km2 = bv1 ? BQ.d[kvb + 1u * 6144u + k_col_c] : 0.0;
        km1 = bv2 ? BQ.d[kvb + 2u * 6144u + k_col_c] : 0.0;
        vm3 = bv0 ? BQ.d[kvb + 0u * 6144u + v_col_c] : 0.0;
        vm2 = bv1 ? BQ.d[kvb + 1u * 6144u + v_col_c] : 0.0;
        vm1 = bv2 ? BQ.d[kvb + 2u * 6144u + v_col_c] : 0.0;
        exp_a = exp(F32Buf(pc.a_log_bda).d[hv]);
        dtb   = F32Buf(pc.dt_bias_bda).d[hv];
    }

    F32Buf QD = F32Buf(pc.q_draft_bda);
    F32Buf KVD = F32Buf(pc.kv_draft_bda);
    F32Buf AB = F32Buf(pc.ab_draft_bda);
    for (uint s = 0u; s < 7u; ++s) {
        float q_cur = QD.d[s * 2048u + q_col];
        float qc = cwq3 * q_cur + cwq2 * qm1 + cwq1 * qm2 + cwq0 * qm3;
        float qs = sc_silu(qc);
        float qss = wg_sum4(qs * qs, sg_id);
        s_q[s][tid] = qs * inversesqrt(qss + 1.0e-6);
        qm3 = qm2; qm2 = qm1; qm1 = q_cur;

        if (pc.is_wy != 0u) {
            float k_cur = KVD.d[s * 6144u + k_col_c];
            float v_cur = KVD.d[s * 6144u + v_col_c];
            float kc = cwk3 * k_cur + cwk2 * km1 + cwk1 * km2 + cwk0 * km3;
            float ks = sc_silu(kc);
            float kss = wg_sum4(ks * ks, sg_id);
            s_k[s][tid] = ks * inversesqrt(kss + 1.0e-6);
            float vc = cwv3 * v_cur + cwv2 * vm1 + cwv1 * vm2 + cwv0 * vm3;
            s_v[s][tid] = sc_silu(vc);
            km3 = km2; km2 = km1; km1 = k_cur;
            vm3 = vm2; vm2 = vm1; vm1 = v_cur;
            if (tid == 0u) {
                float a_val = AB.d[s * 32u + hv];
                float b_val = AB.d[7u * 32u + s * 32u + hv];
                float x_sp = a_val + dtb;
                float sp = (x_sp > 20.0) ? x_sp : log(1.0 + exp(x_sp));
                s_g[s]    = -exp_a * sp;
                s_beta[s] = sc_sigmoid(b_val);
            }
        }
    }
    barrier();

    /* Read-only projection r_q = q @ S^T, r_k = k @ S^T where S is [32, 128(v), 128(k)] (K_LAST) */
    if (pc.valid_prev != 0u) {
        F32Vec4Buf S4 = F32Vec4Buf(pc.ssm_bda + uint64_t(hv * 128u * 128u) * 4ul);
        for (uint j = sg_id; j < 128u; j += 4u) {
            vec4 sv = S4.d[j * 32u + lane];
            for (uint s = 0u; s < 7u; ++s) {
                vec4 qv = vec4(s_q[s][lane * 4u], s_q[s][lane * 4u + 1u], s_q[s][lane * 4u + 2u], s_q[s][lane * 4u + 3u]);
                float dq = subgroupAdd(dot(sv, qv));
                if (lane == 0u) s_rq[s][j] = dq;
                if (pc.is_wy != 0u) {
                    vec4 kv = vec4(s_k[s][lane * 4u], s_k[s][lane * 4u + 1u], s_k[s][lane * 4u + 2u], s_k[s][lane * 4u + 3u]);
                    float dk = subgroupAdd(dot(sv, kv));
                    if (lane == 0u) s_rk[s][j] = dk;
                }
            }
        }
    } else {
        for (uint s = 0u; s < 7u; ++s) { s_rq[s][tid] = 0.0; s_rk[s][tid] = 0.0; }
    }
    barrier();

    float out_s[7];
    if (pc.is_wy == 0u) {
        for (uint s = 0u; s < 7u; ++s) out_s[s] = s_rq[s][tid] * SCALE;
    } else {
        /* Compute kk[i][j] and qk[i][j] dot products */
        for (uint i = 0u; i < 7u; ++i) {
            for (uint j = 0u; j <= i; ++j) {
                float dkk = wg_sum4(s_k[i][tid] * s_k[j][tid], sg_id);
                float dqk = wg_sum4(s_q[i][tid] * s_k[j][tid], sg_id) * SCALE;
                if (tid == 0u) { s_kk[i][j] = dkk; s_qk[i][j] = dqk; }
            }
        }
        barrier();
        float cg[7];
        cg[0] = s_g[0];
        for (uint i = 1u; i < 7u; ++i) cg[i] = cg[i - 1u] + s_g[i];
        float exp_cg[7];
        for (uint i = 0u; i < 7u; ++i) {
            exp_cg[i] = exp(cg[i]);
            s_rhs[i][tid] = (s_v[i][tid] - s_rk[i][tid] * exp_cg[i]) * s_beta[i];
        }
        /* Forward solve (I + L) * delta = rhs, where L[i][j] = kk[i][j] * beta[i] * exp(cg[i]-cg[j]) for j<i
         * Exactly equals (I-L)(I+L^2)(I+L^4) * rhs since L is strictly lower-triangular 7x7! */
        for (uint i = 0u; i < 7u; ++i) {
            float acc = s_rhs[i][tid];
            for (uint j = 0u; j < i; ++j) {
                float l_ij = s_kk[i][j] * s_beta[i] * exp(cg[i] - cg[j]);
                acc -= l_ij * s_delta[j][tid];
            }
            s_delta[i][tid] = acc;
        }
        for (uint i = 0u; i < 7u; ++i) {
            float intra = 0.0;
            for (uint j = 0u; j <= i; ++j) {
                float pd = (j < i) ? exp(cg[i] - cg[j]) : 1.0;
                intra += (s_qk[i][j] * pd) * s_delta[j][tid];
            }
            out_s[i] = (s_rq[i][tid] * SCALE) * exp_cg[i] + intra;
        }
    }

    F32Buf NW  = F32Buf(pc.norm_w_bda);
    F32Buf ZIN = F32Buf(pc.z_draft_bda);
    F32Buf OUT = F32Buf(pc.out_bda);
    float nw = NW.d[tid];
    for (uint s = 0u; s < 7u; ++s) {
        float o = out_s[s];
        float ss = wg_sum4(o * o, sg_id);
        float inv_o = inversesqrt(ss / 128.0 + pc.eps);
        float zv = ZIN.d[s * 4096u + hv * 128u + tid];
        OUT.d[s * 4096u + hv * 128u + tid] = o * inv_o * nw * sc_sigmoid(zv);
    }
}
