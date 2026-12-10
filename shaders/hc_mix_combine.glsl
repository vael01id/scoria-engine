#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* 4-stream Hyper-Connections (HC) ops for qwen4exp (M = 1..4):
 *   mode = 0: Grouped RMSNorm per stream [M, hc, D] * w_norm[hc, D] (eps = 1e-6)
 *             Dispatch: gx = hc * M
 *   mode = 1: Pre-gated stream mean: out[m, i] = (1/hc) * sum_s xn[m, s, i] * sigmoid(gate[m, s, i])
 *             Dispatch: gx = ceil(D / 128), gy = M
 *   mode = 2: Post-combine: out[m, s, i] = residual[m, s, i] + (2 * sigmoid(inject[m, s])) * block_out[m, i]
 *             Dispatch: gx = ceil(D / 128), gy = M
 *   mode = 3: Stream mean: out[m, i] = (1/hc) * sum_s x[m, s, i]
 *             Dispatch: gx = ceil(D / 128), gy = M
 *   mode = 4: Elementwise SiLU (for hc_down lo): out[m, i] = silu(a[m, i])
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

    if (pc.mode == 0u) {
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
        for (uint i = tid; i < pc.D; i += 128u) {
            float w = (pc.b_bda != 0ul) ? B.d[w_base + i] : 1.0;
            OUT.d[base + i] = A.d[base + i] * inv_rms * w;
        }
        return;
    }

    uint i = gl_GlobalInvocationID.x;
    uint m = gl_WorkGroupID.y;
    if (i >= pc.D || m >= pc.M) return;

    if (pc.mode == 1u) {
        float acc = 0.0;
        uint m_base = m * pc.hc * pc.D;
        for (uint s = 0u; s < pc.hc; ++s) {
            uint idx = m_base + s * pc.D + i;
            acc += A.d[idx] * sc_sigmoid(B.d[idx]);
        }
        OUT.d[m * pc.D + i] = acc / float(pc.hc);
    } else if (pc.mode == 2u) {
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
