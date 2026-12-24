#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Exact DeltaNet conv+SSM burst reject-replay from ckpt_slab[0] (pre-burst state).
 * Reads raw pre-conv qkv[0..8191] + ba[8192..8255] packed at stride 8256 F32 per token.
 * Dispatch: gx = 32 (V-heads), gy = 8 (16 J-rows/WG, 2 rows/subgroup), 256 threads/WG.
 * Matches deltanet_ckpt.glsl / deltanet_prefill.glsl math bit-for-bit. Wave32 required.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t rp_bda;       /* [M, 8256] F32: 0..8191 pre-conv qkv, 8192..8255 ba */
    uint64_t ck_ssm_bda;   /* src SSM [32, 128, 32] vec4 (ckpt_slab[0]) */
    uint64_t dst_ssm_bda;  /* dst SSM [32, 128, 32] vec4 (state_slab) */
    uint64_t ck_conv_bda;  /* src conv [3, 8192] F32 (ckpt_slab[0]) */
    uint64_t dst_conv_bda; /* dst conv [3, 8192] F32 (state_slab) */
    uint64_t w_conv_bda;   /* vec4 conv1d weights [8192] */
    uint64_t ssm_dt_bda;   /* F32 [32] */
    uint64_t ssm_a_bda;    /* F32 [32] */
    uint     M;            /* n_emitted (1..129) */
    float    eps;          /* 1e-6 */
    uint     n_k_heads;    /* 16 */
    uint     pad;
} pc;

shared float s_sg[2][8];
shared vec4  s_k[16][32];
shared float s_v[16][128];
shared float s_beta[16];
shared float s_decay[16];

void main() {
    uint tid     = gl_LocalInvocationID.x;
    uint sg_id   = gl_SubgroupID;
    uint lane    = gl_SubgroupInvocationID;
    uint h       = gl_WorkGroupID.x;
    uint gy      = gl_WorkGroupID.y;
    uint kh      = h % pc.n_k_heads;
    uint half_id = tid >> 7u;      /* 0 or 1 */
    uint local_t = tid & 127u;     /* 0..127 */
    uint sg_base = half_id * 4u;   /* 0 or 4 */
    uint sub_sg  = sg_id & 3u;     /* 0..3 */

    const uint CONV_CH   = 8192u;
    const uint RP_STRIDE = 8256u;
    const uint K_OFF     = 2048u;
    const uint V_OFF     = 4096u;
    const uint BA_OFF    = 8192u;

    F32Buf     RP   = F32Buf(pc.rp_bda);
    F32Buf     CKC  = F32Buf(pc.ck_conv_bda);
    F32Buf     DSTC = F32Buf(pc.dst_conv_bda);
    F32Vec4Buf CW4  = F32Vec4Buf(pc.w_conv_bda);

    float dt_bias = F32Buf(pc.ssm_dt_bda).d[h];
    float a_val   = F32Buf(pc.ssm_a_bda).d[h];

    /* Persistent conv windows per thread across 16-token tiles */
    uint  qc   = half_id * K_OFF + kh * 128u + local_t;
    float qks0 = CKC.d[0u * CONV_CH + qc];
    float qks1 = CKC.d[1u * CONV_CH + qc];
    float qks2 = CKC.d[2u * CONV_CH + qc];
    vec4  qkcw = CW4.d[qc];

    uint  vc  = V_OFF + h * 128u + local_t;
    float vs0 = CKC.d[0u * CONV_CH + vc];
    float vs1 = CKC.d[1u * CONV_CH + vc];
    float vs2 = CKC.d[2u * CONV_CH + vc];
    vec4  vcw = CW4.d[vc];

    uint h_base = h * 128u * 32u;
    uint j0     = gy * 16u + sg_id;
    uint j1     = j0 + 8u;
    uint idx0   = h_base + j0 * 32u + lane;
    uint idx1   = h_base + j1 * 32u + lane;
    vec4 sv0    = F32Vec4Buf(pc.ck_ssm_bda).d[idx0];
    vec4 sv1    = F32Vec4Buf(pc.ck_ssm_bda).d[idx1];

    for (uint m0 = 0u; m0 < pc.M; m0 += 16u) {
        uint tile_m = min(16u, pc.M - m0);

        /* Q (half_id=0) & K (half_id=1) conv + SiLU + L2Norm (keep Q only to save final dst_conv) */
        for (uint mm = 0u; mm < tile_m; ++mm) {
            float s3  = RP.d[(m0 + mm) * RP_STRIDE + qc];
            float val = sc_silu(qkcw.x * qks0 + qkcw.y * qks1 + qkcw.z * qks2 + qkcw.w * s3);
            uint  sb  = mm & 1u;
            float sg_ss = subgroupAdd(val * val);
            if (subgroupElect()) s_sg[sb][sg_id] = sg_ss;
            barrier();
            float ss = s_sg[sb][sg_base] + s_sg[sb][sg_base + 1u]
                     + s_sg[sb][sg_base + 2u] + s_sg[sb][sg_base + 3u];
            val *= inversesqrt(ss + pc.eps);
            float v1 = subgroupShuffleXor(val, 1u);
            float v2 = subgroupShuffleXor(val, 2u);
            float v3 = subgroupShuffleXor(val, 3u);
            if (half_id == 1u && (lane & 3u) == 0u) {
                uint vi = sub_sg * 8u + (lane >> 2u);
                s_k[mm][vi] = vec4(val, v1, v2, v3);
            }
            qks0 = qks1; qks1 = qks2; qks2 = s3;
        }

        /* V[h] conv + SiLU (half_id=0 writes shared s_v) */
        if (half_id == 0u) {
            for (uint mm = 0u; mm < tile_m; ++mm) {
                float s3 = RP.d[(m0 + mm) * RP_STRIDE + vc];
                s_v[mm][local_t] = sc_silu(vcw.x * vs0 + vcw.y * vs1 + vcw.z * vs2 + vcw.w * s3);
                vs0 = vs1; vs1 = vs2; vs2 = s3;
            }
        }
        if (tid < tile_m) {
            uint bbase   = (m0 + tid) * RP_STRIDE + BA_OFF;
            float alpha  = RP.d[bbase + 32u + h];
            s_beta[tid]  = sc_sigmoid(RP.d[bbase + h]);
            s_decay[tid] = exp(sc_softplus(alpha + dt_bias) * a_val);
        }
        barrier();

        /* Exact DeltaNet recurrence over the 16-token tile */
        for (uint mm = 0u; mm < tile_m; ++mm) {
            vec4  kv    = s_k[mm][lane];
            float dec   = s_decay[mm];
            float beta  = s_beta[mm];

            sv0 *= dec;
            float kv0 = subgroupAdd(dot(sv0, kv));
            sv0 += ((s_v[mm][j0] - kv0) * beta) * kv;

            sv1 *= dec;
            float kv1 = subgroupAdd(dot(sv1, kv));
            sv1 += ((s_v[mm][j1] - kv1) * beta) * kv;
        }
        barrier();
    }

    F32Vec4Buf(pc.dst_ssm_bda).d[idx0] = sv0;
    F32Vec4Buf(pc.dst_ssm_bda).d[idx1] = sv1;
    if (gy == 0u) {
        if (h < pc.n_k_heads) {
            DSTC.d[0u * CONV_CH + qc] = qks0;
            DSTC.d[1u * CONV_CH + qc] = qks1;
            DSTC.d[2u * CONV_CH + qc] = qks2;
        }
        if (half_id == 0u) {
            DSTC.d[0u * CONV_CH + vc] = vs0;
            DSTC.d[1u * CONV_CH + vc] = vs1;
            DSTC.d[2u * CONV_CH + vc] = vs2;
        }
    }
}
