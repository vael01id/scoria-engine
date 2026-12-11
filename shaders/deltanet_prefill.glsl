#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Streaming M = 1..16 Gated DeltaNet Mode 1 Recurrence for Prefill Phase A (LL6).
 * Uses in-place shared s_vo[16][128] (24.2 KiB LDS total -> 2 WGs/CU on RDNA 2!) and a single
 * vec4 sv register across all M <= 16 tokens (4x fewer S4 DRAM reads/writes, bit-exact with M=1!).
 * Dispatch: gx = 32 (1 WG per V-head, 8 Wave32 subgroups). Wave32 required.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t qkv_in_bda;
    uint64_t qkv_out_bda;
    uint64_t state_bda;
    uint64_t w_conv_or_z;
    uint64_t ba_bda;
    uint64_t ssm_dt_bda;
    uint64_t ssm_a_bda;
    uint64_t ssm_norm_bda;
    uint     M;            /* 1..16 */
    uint     mode;         /* unused (always mode 1) */
    float    eps;          /* 1e-6 */
    uint     n_k_heads;    /* 16 */
    uint64_t ckpt_bda;
    uint64_t ckpt_stride;
    uint     n_save;
    uint     out_q8;       /* 1 = emit BlockQ8_1 directly to qkv_out_bda */
} pc;

shared float s_sg[2][8];
shared vec4  s_q[16][32];
shared vec4  s_k[16][32];
shared float s_vo[16][128]; /* holds s_v on entry, overwritten in-place per (m, j) with s_out */
shared float s_beta[16];
shared float s_decay[16];

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;
    uint h     = gl_WorkGroupID.x;
    uint kh    = h % pc.n_k_heads;
    uint M     = min(pc.M, 16u);

    F32Buf     QKV  = F32Buf(pc.qkv_in_bda);
    F32Vec4Buf S4   = F32Vec4Buf(pc.state_bda);
    F32Buf     Z    = F32Buf(pc.w_conv_or_z);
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

    for (uint m = 0u; m < M; ++m) {
        uint qkv_base = m * CONV_CH;
        if (tid < 32u) {
            uint q_off = qkv_base + kh * 128u + tid * 4u;
            uint k_off = qkv_base + K_OFF + kh * 128u + tid * 4u;
            s_q[m][tid] = vec4(QKV.d[q_off], QKV.d[q_off + 1u], QKV.d[q_off + 2u], QKV.d[q_off + 3u]);
            s_k[m][tid] = vec4(QKV.d[k_off], QKV.d[k_off + 1u], QKV.d[k_off + 2u], QKV.d[k_off + 3u]);
        }
        if (tid < 128u) {
            s_vo[m][tid] = QKV.d[qkv_base + V_OFF + h * 128u + tid];
        }
        if (tid == 0u) {
            float alpha = BA.d[m * 64u + 32u + h];
            s_beta[m]   = sc_sigmoid(BA.d[m * 64u + h]);
            s_decay[m]  = exp(sc_softplus(alpha + dt_bias) * a_val);
        }
    }
    barrier();

    uint h_base = h * 128u * 32u;
    for (uint j = sg_id; j < 128u; j += 8u) {
        uint s_idx = h_base + j * 32u + lane;
        vec4 sv = S4.d[s_idx];
        for (uint m = 0u; m < M; ++m) {
            sv *= s_decay[m];
            vec4  kv      = s_k[m][lane];
            float kv_mem  = subgroupAdd(dot(sv, kv));
            float vj      = s_vo[m][j];
            float delta_j = (vj - kv_mem) * s_beta[m];
            sv += delta_j * kv;
            float out_j   = subgroupAdd(dot(sv, s_q[m][lane])) * SCALE;
            if (lane == 0u) s_vo[m][j] = out_j;
        }
        S4.d[s_idx] = sv;
    }
    barrier();

    float norm_w = (tid < 128u) ? NORM.d[tid] : 0.0;
    for (uint m = 0u; m < M; ++m) {
        uint  sb    = m & 1u;
        float out_j = (tid < 128u) ? s_vo[m][tid] : 0.0;
        float sg_ss = subgroupAdd(out_j * out_j);
        if (subgroupElect()) s_sg[sb][sg_id] = sg_ss;
        barrier();

        if (tid < 128u) {
            float ss      = s_sg[sb][0] + s_sg[sb][1] + s_sg[sb][2] + s_sg[sb][3];
            float inv_rms = inversesqrt(ss / 128.0 + pc.eps);
            uint  o_idx   = m * 4096u + h * 128u + tid;
            uint  z_idx   = m * IN_STRIDE + CONV_CH + h * 128u + tid;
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
                uint out_blk = m * 128u + h * 4u + sg_id;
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
