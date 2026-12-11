#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Tiled M = 1..16 Q4_K x Q8_1 GEMM for Prefill Phase A (4x fewer backbone DRAM reads!).
 * 1 subgroup (Wave32) per output row, 4 rows/WG; loads each weight subblock ONCE per 16 tokens.
 * Bit-exact with matvec_q4_k.glsl. Dispatch: gx = ceil(N / 4), gy = 1, gz = 1.
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t w_bda; /* BlockQ4_K [N, K/256] */
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;     /* 1..16 */
    uint     accum;
    float    scale;
    uint     pad;
} pc;

void main() {
    uint row = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (row >= pc.N) return;

    BlockQ4_KBuf W  = BlockQ4_KBuf(pc.w_bda);
    U32Vec4Buf   W4 = U32Vec4Buf(pc.w_bda);
    BlockQ8_1Buf X  = BlockQ8_1Buf(pc.x_bda);
    F32Buf       Y  = F32Buf(pc.y_bda);

    uint n_sb   = pc.K >> 5u;
    uint n_blk  = pc.K >> 8u;
    uint w_row0 = row * n_blk;
    uint lane   = gl_SubgroupInvocationID;
    uint sg_sz  = gl_SubgroupSize;
    uint M      = min(pc.M, 16u);

    float acc[16];
    for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0;

    for (uint sb = lane; sb < n_sb; sb += sg_sz) {
        uint blk = w_row0 + (sb >> 3u);
        uint is  = sb & 7u;
        float dw   = float(W.b[blk].d);
        float dmin = float(W.b[blk].dmin);
        uint sc, mn;
        sc_get_scale_min_k4(is, W.b[blk].scales, sc, mn);
        float ds = dw * float(sc);
        float ms = dmin * float(mn);
        uint sh     = (is & 1u) * 4u;
        uint q4_idx = blk * 9u + 1u + (is & 6u);

        uvec4 r0 = (W4.d[q4_idx]      >> sh) & uvec4(0x0F0F0F0Fu);
        uvec4 r1 = (W4.d[q4_idx + 1u] >> sh) & uvec4(0x0F0F0F0Fu);

        for (uint m = 0u; m < M; ++m) {
            BlockQ8_1 xm = X.b[m * n_sb + sb];
            int dm = dotPacked4x8EXT(int(r0.x), int(xm.qs[0])) + dotPacked4x8EXT(int(r0.y), int(xm.qs[1]))
                   + dotPacked4x8EXT(int(r0.z), int(xm.qs[2])) + dotPacked4x8EXT(int(r0.w), int(xm.qs[3]))
                   + dotPacked4x8EXT(int(r1.x), int(xm.qs[4])) + dotPacked4x8EXT(int(r1.y), int(xm.qs[5]))
                   + dotPacked4x8EXT(int(r1.z), int(xm.qs[6])) + dotPacked4x8EXT(int(r1.w), int(xm.qs[7]));
            acc[m] += ds * float(xm.d) * float(dm) - ms * float(xm.s);
        }
    }

    for (uint m = 0u; m < M; ++m) acc[m] = subgroupAdd(acc[m]);

    if (subgroupElect()) {
        float sc = pc.scale;
        if (pc.accum != 0u) {
            for (uint m = 0u; m < M; ++m) Y.d[m * pc.N + row] += acc[m] * sc;
        } else {
            for (uint m = 0u; m < M; ++m) Y.d[m * pc.N + row] = acc[m] * sc;
        }
    }
}
