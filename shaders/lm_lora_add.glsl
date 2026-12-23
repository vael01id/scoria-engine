#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Opt-in target lm_head low-rank LoRA helper (FP16 A[R, K], FP16 B[N, R]).
 * mode 0: compute z[M, R] = scale * (A @ x[M, K]); dispatch (R, M, 1), lsz=128
 * mode 1: add y[M, N] += B @ z[M, R];              dispatch ((N+255)/256, M, 1), lsz=256 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t a_bda;
    uint64_t b_bda;
    uint64_t x_bda;
    uint64_t z_bda;
    uint64_t y_bda;
    uint     N;
    uint     K;
    uint     R;
    uint     M;
    uint     mode;
    float    scale;
} pc;

shared float s_sum[16];

void main() {
    uint tid = gl_LocalInvocationID.x;
    if (pc.mode == 0u) {
        uint r = gl_WorkGroupID.x;
        uint m = gl_WorkGroupID.y;
        if (r >= pc.R || m >= pc.M) return;

        F16Buf A = F16Buf(pc.a_bda);
        F32Buf X = F32Buf(pc.x_bda);
        uint a_row = r * pc.K;
        uint x_row = m * pc.K;
        float acc = 0.0;
        for (uint k = tid; k < pc.K; k += 256u) {
            acc += float(A.d[a_row + k]) * X.d[x_row + k];
        }
        acc = subgroupAdd(acc);
        if (subgroupElect()) s_sum[gl_SubgroupID] = acc;
        barrier();
        if (tid == 0u) {
            float tot = 0.0;
            for (uint s = 0u; s < gl_NumSubgroups; ++s) tot += s_sum[s];
            F32Buf(pc.z_bda).d[m * pc.R + r] = tot * pc.scale;
        }
        return;
    }

    uint n = gl_WorkGroupID.x * 256u + tid;
    uint m = gl_WorkGroupID.y;
    if (n >= pc.N || m >= pc.M) return;

    F16Buf B = F16Buf(pc.b_bda);
    F32Buf Z = F32Buf(pc.z_bda);
    uint b_row = n * pc.R;
    uint z_row = m * pc.R;
    float acc = 0.0;
    for (uint r = 0u; r < pc.R; ++r) {
        acc += float(B.d[b_row + r]) * Z.d[z_row + r];
    }
    F32Buf(pc.y_bda).d[m * pc.N + n] += acc;
}
