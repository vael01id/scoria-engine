#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* 4-stream Hyper-Connections (HC) ops for qwen4exp (M = 1..4, Wave32):
 *   mode = 0: Grouped RMSNorm per stream [M, hc, D] * w_norm[hc, D] (eps = 1e-6)
 *             Dispatch: gx = hc * M
 *   mode = 1: Pre-gated stream mean: out[m, i] = (1/hc) * sum_s xn[m, s, i] * sigmoid(gate[m, s, i])
 *             If c_bda != 0: also quantize out to BlockQ8_1 [M, D/32] at c_bda.
 *             Dispatch: gx = ceil(D / 128), gy = M
 *   mode = 2: Post-combine: out[m, s, i] = residual[m, s, i] + (2 * sigmoid(inject[m, s])) * block_out[m, i]
 *             Dispatch: gx = ceil(D / 128), gy = M
 *   mode = 3: Stream mean: out[m, i] = (1/hc) * sum_s x[m, s, i]
 *             Dispatch: gx = ceil(D / 128), gy = M
 *   mode = 4: Elementwise SiLU (for hc_down lo): out[m, i] = silu(a[m, i])
 *             Dispatch: gx = ceil(D / 128), gy = M
 *   mode = 5: Fused Grouped RMSNorm (res_hc -> out_bda F32) + BlockQ8_1 quantize (-> c_bda)
 *             Dispatch: gx = hc * M
 *   mode = 6: Fused SiLU(a[m*pad + 0..D-1]) -> BlockQ8_1 (c_bda) or F32 (out_bda)
 *             + optional inject extract a[m*pad + D..D+hc-1] -> b_bda (when b_bda != 0)
 *             Dispatch: gx = ceil(D / 128), gy = M
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t c_bda;
    uint64_t out_bda;
    uint     D;
    uint     hc;
    uint     M;
    uint     mode;
    float    eps;
    uint     pad;
} pc;

shared float s_sg[8];

void main() {
    F32Buf A   = F32Buf(pc.a_bda);
    F32Buf B   = F32Buf(pc.b_bda);
    F32Buf C   = F32Buf(pc.c_bda);
    F32Buf OUT = F32Buf(pc.out_bda);

    if (pc.mode == 0u || pc.mode == 5u) {
        uint ms = gl_WorkGroupID.x;
        if (ms >= pc.M * pc.hc) return;
        uint s    = ms % pc.hc;
        uint tid  = gl_LocalInvocationID.x;
        uint base = ms * pc.D;

        float ss = 0.0;
        for (uint i = tid; i < pc.D; i += 128u) {
            float v = A.d[base + i];
            ss += v * v;
        }
        ss = subgroupAdd(ss);
        if (subgroupElect()) s_sg[gl_SubgroupID] = ss;
        barrier();

        float total = 0.0;
        for (uint k = 0u; k < gl_NumSubgroups; ++k) total += s_sg[k];
        float inv_rms = inversesqrt(total / float(pc.D) + pc.eps);

        uint w_base = s * pc.D;
        if (pc.mode == 0u) {
            for (uint i = tid; i < pc.D; i += 128u) {
                float w = (pc.b_bda != 0ul) ? B.d[w_base + i] : 1.0;
                OUT.d[base + i] = A.d[base + i] * inv_rms * w;
            }
            return;
        }

        /* mode == 5: emit both F32 xn (out_bda) and BlockQ8_1 xn_q8 (c_bda) — ZERO loop barriers! */
        BlockQ8_1Buf Q8 = BlockQ8_1Buf(pc.c_bda);
        uint sg   = gl_SubgroupID;
        uint lane = gl_SubgroupInvocationID;
        uint nb_d = pc.D >> 5u;
        uint qi   = (lane & 7u) * 4u;
        for (uint off = 0u; off < pc.D; off += 128u) {
            uint i = off + tid;
            float yv = 0.0;
            if (i < pc.D) {
                float w = (pc.b_bda != 0ul) ? B.d[w_base + i] : 1.0;
                yv = A.d[base + i] * inv_rms * w;
                OUT.d[base + i] = yv;
            }
            float amax  = subgroupMax(abs(yv));
            float d     = amax / 127.0;
            float id    = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q     = clamp(int(round(yv * id)), -127, 127);
            int   sum_q = subgroupAdd(q);
            int   q0    = subgroupShuffle(q, qi);
            int   q1    = subgroupShuffle(q, qi + 1u);
            int   q2    = subgroupShuffle(q, qi + 2u);
            int   q3    = subgroupShuffle(q, qi + 3u);

            uint blk = (off >> 5u) + sg;
            if (blk < nb_d) {
                uint out_blk = ms * nb_d + blk;
                if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
                if (lane == 0u) {
                    Q8.b[out_blk].d = sc_to_f16_rte(d);
                    Q8.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
                }
            }
        }
        return;
    }

    uint tid = gl_LocalInvocationID.x;
    uint i   = gl_GlobalInvocationID.x;
    uint m   = gl_WorkGroupID.y;

    if (pc.mode == 6u) {
        if (m >= pc.M) return;
        uint stride = (pc.pad != 0u) ? pc.pad : pc.D;
        if (pc.b_bda != 0ul && gl_WorkGroupID.x == 0u && tid < pc.hc) {
            B.d[m * pc.hc + tid] = A.d[m * stride + pc.D + tid];
        }
        float v = (i < pc.D) ? sc_silu(A.d[m * stride + i]) : 0.0;
        if (pc.c_bda != 0ul) {
            uint sg   = gl_SubgroupID;
            uint lane = gl_SubgroupInvocationID;
            uint qi   = (lane & 7u) * 4u;
            float amax  = subgroupMax(abs(v));
            float d     = amax / 127.0;
            float id    = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q     = clamp(int(round(v * id)), -127, 127);
            int   sum_q = subgroupAdd(q);
            int   q0    = subgroupShuffle(q, qi);
            int   q1    = subgroupShuffle(q, qi + 1u);
            int   q2    = subgroupShuffle(q, qi + 2u);
            int   q3    = subgroupShuffle(q, qi + 3u);

            uint nb   = pc.D >> 5u;
            uint blk  = gl_WorkGroupID.x * 4u + sg;
            if (blk < nb) {
                BlockQ8_1Buf Q8 = BlockQ8_1Buf(pc.c_bda);
                uint out_blk = m * nb + blk;
                if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
                if (lane == 0u) {
                    Q8.b[out_blk].d = sc_to_f16_rte(d);
                    Q8.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
                }
            }
        } else if (i < pc.D) {
            OUT.d[m * pc.D + i] = v;
        }
        return;
    }

    if (pc.mode == 1u) {
        if (m >= pc.M) return;
        float out_v = 0.0;
        if (i < pc.D) {
            float acc = 0.0;
            uint m_base = m * pc.hc * pc.D;
            for (uint s = 0u; s < pc.hc; ++s) {
                uint idx = m_base + s * pc.D + i;
                acc += A.d[idx] * sc_sigmoid(B.d[idx]);
            }
            out_v = acc / float(pc.hc);
            OUT.d[m * pc.D + i] = out_v;
        }
        if (pc.c_bda != 0ul) {
            uint sg   = gl_SubgroupID;
            uint lane = gl_SubgroupInvocationID;
            uint qi   = (lane & 7u) * 4u;
            float amax  = subgroupMax(abs(out_v));
            float d     = amax / 127.0;
            float id    = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q     = clamp(int(round(out_v * id)), -127, 127);
            int   sum_q = subgroupAdd(q);
            int   q0    = subgroupShuffle(q, qi);
            int   q1    = subgroupShuffle(q, qi + 1u);
            int   q2    = subgroupShuffle(q, qi + 2u);
            int   q3    = subgroupShuffle(q, qi + 3u);

            uint nb   = pc.D >> 5u;
            uint blk  = gl_WorkGroupID.x * 4u + sg;
            if (blk < nb) {
                BlockQ8_1Buf Q8 = BlockQ8_1Buf(pc.c_bda);
                uint out_blk = m * nb + blk;
                if (lane < 8u) Q8.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
                if (lane == 0u) {
                    Q8.b[out_blk].d = sc_to_f16_rte(d);
                    Q8.b[out_blk].s = sc_to_f16_rte(float(sum_q) * d);
                }
            }
        }
        return;
    }

    if (i >= pc.D || m >= pc.M) return;

    if (pc.mode == 2u) {
        float blk    = B.d[m * pc.D + i];
        uint  m_base = m * pc.hc * pc.D;
        uint  i_base = m * pc.hc;
        for (uint s = 0u; s < pc.hc; ++s) {
            float w = 2.0 * sc_sigmoid(C.d[i_base + s]);
            uint idx = m_base + s * pc.D + i;
            OUT.d[idx] = A.d[idx] + w * blk;
        }
    } else if (pc.mode == 3u) {
        float acc = 0.0;
        uint m_base = m * pc.hc * pc.D;
        for (uint s = 0u; s < pc.hc; ++s) {
            acc += A.d[m_base + s * pc.D + i];
        }
        OUT.d[m * pc.D + i] = acc / float(pc.hc);
    } else if (pc.mode == 4u) {
        OUT.d[m * pc.D + i] = sc_silu(A.d[m * pc.D + i]);
    }
}
