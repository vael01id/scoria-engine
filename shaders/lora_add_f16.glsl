#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Opt-in attention low-rank LoRA delta add (FP16 A[R, K], FP16 B[N, R]).
 * mode 0: z[M, R] = scale * (A @ x[M, K]);  dispatch (R, M, 1), lsz=256
 * mode 1: y[M, N] += B @ z[M, R];           dispatch ((N+255)/256, (M+7)/8, 1), lsz=256
 * mode 1 tiles up to 8 rows per thread so B[n, :] is read once per 8 tokens. */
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
    uint m0 = gl_WorkGroupID.y * 8u;
    if (n >= pc.N || m0 >= pc.M) return;

    uint mc = min(8u, pc.M - m0);
    F16Buf B = F16Buf(pc.b_bda);
    F32Buf Z = F32Buf(pc.z_bda);
    F32Buf Y = F32Buf(pc.y_bda);
    uint b_row = n * pc.R;

    if (mc == 1u) {
        float acc = 0.0;
        uint z_row = m0 * pc.R;
        for (uint r = 0u; r < pc.R; ++r) {
            acc += float(B.d[b_row + r]) * Z.d[z_row + r];
        }
        Y.d[m0 * pc.N + n] += acc;
        return;
    }

    float acc[8];
    for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0;
    for (uint r = 0u; r < pc.R; ++r) {
        float bv = float(B.d[b_row + r]);
        for (uint i = 0u; i < mc; ++i) {
            acc[i] += bv * Z.d[(m0 + i) * pc.R + r];
        }
    }
    for (uint i = 0u; i < mc; ++i) {
        Y.d[(m0 + i) * pc.N + n] += acc[i];
    }
}
