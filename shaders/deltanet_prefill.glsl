#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Streaming M = 1..512 Gated DeltaNet Prefill Phase A (P3-5 Split-J Single-S4-Pass):
 *   mode = 1 (Split-J Recurrence): 256 WGs (gx=32 V-heads, gy=8 tiles of 16 J-rows, 8 Wave32s/WG).
 *     Loads S4 ONCE per call into 2 named vec4 registers (zero local array indexing!) and
 *     streams Q/K/V in 16-token LDS tiles (17.1 KiB -> 3 WGs/CU), writing F32 out_j to qkv_out_bda.
 *   mode = 2 (RMSNorm * sigmoid(Z) [+ Q8_1]): gx=32 V-heads, gy=ceil(M/2), 2 tokens/WG (4 Wave32s/tok).
 * Bit-exact (0.0000e+00) with deltanet_ckpt.glsl. Wave32 required.
 * (P8-7A note: WY C=16 was benchmarked and reverted: +262 ms slower due to 8x Gram redundancy vs 2.6% dn1 share.)
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t qkv_in_bda;   /* mode 1: F32 [M, 8192]; mode 2: F32 out_j [M, 4096] */
    uint64_t qkv_out_bda;  /* mode 1: F32 out_j [M, 4096]; mode 2: BlockQ8_1 [M, 128] or F32 [M, 4096] */
    uint64_t state_bda;    /* F32Vec4 S4 [32, 128, 32] */
    uint64_t w_conv_or_z;  /* mode 2: merged [M, 12288] (z at +8192) */
    uint64_t ba_bda;
    uint64_t ssm_dt_bda;
    uint64_t ssm_a_bda;
    uint64_t ssm_norm_bda;
    uint     M;            /* 1..64 */
    uint     mode;         /* 1 or 2 */
    float    eps;          /* 1e-6 */
    uint     n_k_heads;    /* 16 */
    uint64_t ckpt_bda;
    uint64_t ckpt_stride;
    uint     n_save;
    uint     out_q8;       /* mode 2: 1 = emit BlockQ8_1 directly to qkv_out_bda */
} pc;

shared vec4  s_q[16][32];
shared vec4  s_k[16][32];
shared float s_vo[16][16]; /* s_v on entry -> overwritten in-place with out_j per (mm, local_j) */
shared float s_beta[16];   /* also reused as s_sg[0..7] in mode == 2 */
shared float s_decay[16];

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;
    uint h     = gl_WorkGroupID.x;

    const uint  CONV_CH   = 8192u;
    const uint  IN_STRIDE = 12288u;
    const uint  K_OFF     = 2048u;
    const uint  V_OFF     = 4096u;
    const float SCALE     = 0.08838834764831844;

    if (pc.mode == 2u) {
        uint local_m = tid >> 7u; /* 0 or 1 */
        uint m       = gl_WorkGroupID.y * 2u + local_m;
        uint c       = tid & 127u;
        uint sg0     = local_m * 4u;

        float out_j = (m < pc.M) ? F32Buf(pc.qkv_in_bda).d[m * 4096u + h * 128u + c] : 0.0;
        float sg_ss = subgroupAdd(out_j * out_j);
        if (subgroupElect()) s_beta[sg_id] = sg_ss;
        barrier();

        if (m >= pc.M) return;

        F32Buf Z    = F32Buf(pc.w_conv_or_z);
        F32Buf NORM = F32Buf(pc.ssm_norm_bda);

        float ss      = s_beta[sg0] + s_beta[sg0 + 1u] + s_beta[sg0 + 2u] + s_beta[sg0 + 3u];
        float inv_rms = inversesqrt(ss / 128.0 + pc.eps);
        uint  o_idx   = m * 4096u + h * 128u + c;
        uint  z_idx   = m * IN_STRIDE + CONV_CH + h * 128u + c;
        float val     = out_j * inv_rms * NORM.d[c] * sc_sigmoid(Z.d[z_idx]);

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
            uint out_blk = m * 128u + h * 4u + (sg_id & 3u);
            if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
            if (lane == 0u) {
                Q8.b[out_blk].d = sc_to_f16_rte(d);
                Q8.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
            }
        } else {
            F32Buf(pc.qkv_out_bda).d[o_idx] = val;
        }
        return;
    }

    /* mode == 1: Split-J (gy=8, 16 rows/WG, 2 rows/subgroup) single-S4-pass recurrence */
    uint kh     = h % pc.n_k_heads;
    uint j_base = gl_WorkGroupID.y * 16u;
    uint M      = pc.M;

    F32Buf     QKV  = F32Buf(pc.qkv_in_bda);
    F32Vec4Buf QKV4 = F32Vec4Buf(pc.qkv_in_bda);
    F32Buf     OUT  = F32Buf(pc.qkv_out_bda);
    F32Vec4Buf S4   = F32Vec4Buf(pc.state_bda);
    F32Buf     BA   = F32Buf(pc.ba_bda);
    F32Buf     DT   = F32Buf(pc.ssm_dt_bda);
    F32Buf     A    = F32Buf(pc.ssm_a_bda);

    float dt_bias = DT.d[h];
    float a_val   = A.d[h];

    uint h_base = h * 128u * 32u;
    uint s0 = h_base + (j_base + sg_id + 0u) * 32u + lane;
    uint s1 = h_base + (j_base + sg_id + 8u) * 32u + lane;

    vec4 sv0 = S4.d[s0];
    vec4 sv1 = S4.d[s1];

    for (uint m0 = 0u; m0 < M; m0 += 16u) {
        uint m_cnt = min(16u, M - m0);
        uint n_qk  = m_cnt * 32u;
        uint n_v   = m_cnt * 16u;
        for (uint idx = tid; idx < n_qk; idx += 256u) {
            uint mm = idx >> 5u;
            uint l  = idx & 31u;
            uint m  = m0 + mm;
            uint qkv4_base = m * (CONV_CH >> 2u);
            s_q[mm][l] = QKV4.d[qkv4_base + kh * 32u + l];
            s_k[mm][l] = QKV4.d[qkv4_base + (K_OFF >> 2u) + kh * 32u + l];
        }
        if (tid < n_v) {
            uint mm = tid >> 4u;
            uint l  = tid & 15u;
            s_vo[mm][l] = QKV.d[(m0 + mm) * CONV_CH + V_OFF + h * 128u + j_base + l];
        }
        if (tid < m_cnt) {
            uint m = m0 + tid;
            float alpha  = BA.d[m * 64u + 32u + h];
            s_beta[tid]  = sc_sigmoid(BA.d[m * 64u + h]);
            s_decay[tid] = exp(sc_softplus(alpha + dt_bias) * a_val);
        }
        barrier();

        for (uint mm = 0u; mm < m_cnt; ++mm) {
            float dec = s_decay[mm];
            float bet = s_beta[mm];
            vec4  kv  = s_k[mm][lane];
            vec4  qv  = s_q[mm][lane];

            sv0 *= dec;
            float d0 = (s_vo[mm][sg_id + 0u] - subgroupAdd(dot(sv0, kv))) * bet;
            sv0 += d0 * kv;
            float o0 = subgroupAdd(dot(sv0, qv)) * SCALE;
            if (lane == 0u) s_vo[mm][sg_id + 0u] = o0;

            sv1 *= dec;
            float d1 = (s_vo[mm][sg_id + 8u] - subgroupAdd(dot(sv1, kv))) * bet;
            sv1 += d1 * kv;
            float o1 = subgroupAdd(dot(sv1, qv)) * SCALE;
            if (lane == 0u) s_vo[mm][sg_id + 8u] = o1;

            uint m = m0 + mm;
            if (m < pc.n_save) {
                F32Vec4Buf CKS4 = F32Vec4Buf(pc.ckpt_bda + uint64_t(m) * pc.ckpt_stride);
                CKS4.d[s0] = sv0;
                CKS4.d[s1] = sv1;
            }
        }
        barrier();

        if (tid < n_v) {
            uint mm = tid >> 4u;
            uint l  = tid & 15u;
            OUT.d[(m0 + mm) * 4096u + h * 128u + j_base + l] = s_vo[mm][l];
        }
        if (m0 + 16u < M) barrier();
    }

    S4.d[s0] = sv0;
    S4.d[s1] = sv1;
}
