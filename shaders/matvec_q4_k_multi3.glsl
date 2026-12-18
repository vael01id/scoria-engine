#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* P8-5B: Multi-output Q4_K SoA x Q8_1 GEMV (fuses attn_q + attn_k + attn_v into 1 launch).
 * Shares identical cur_q8 across all 3 QSA projections. Wave32/64.
 * Dispatch: gx = ceil((N0 + N1 + N2) / (128 / subgroup_size)).
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 2) const uint MAX_M = 4u;

int sc_dot_u4_q8(uvec4 r0, uvec4 r1, BlockQ8_1 x) {
    return dotPacked4x8EXT(int(r0.x), int(x.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x.qs[1]))
         + dotPacked4x8EXT(int(r0.z), int(x.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x.qs[3]))
         + dotPacked4x8EXT(int(r1.x), int(x.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x.qs[5]))
         + dotPacked4x8EXT(int(r1.z), int(x.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x.qs[7]));
}

layout(push_constant) uniform Push {
    uint64_t w0_bda;
    uint64_t w1_bda;
    uint64_t w2_bda;
    uint64_t x_bda;
    uint64_t y0_bda;
    uint64_t y1_bda;
    uint64_t y2_bda;
    uint     N0;
    uint     N1;
    uint     N2;
    uint     K;
    uint     M;
    uint     pad;
} pc;

void main() {
    uint grow = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    uint n_tot = pc.N0 + pc.N1 + pc.N2;
    if (grow >= n_tot) return;

    uint64_t w_bda, y_bda;
    uint row, N;
    if (grow < pc.N0) {
        w_bda = pc.w0_bda; y_bda = pc.y0_bda; row = grow; N = pc.N0;
    } else if (grow < pc.N0 + pc.N1) {
        w_bda = pc.w1_bda; y_bda = pc.y1_bda; row = grow - pc.N0; N = pc.N1;
    } else {
        w_bda = pc.w2_bda; y_bda = pc.y2_bda; row = grow - pc.N0 - pc.N1; N = pc.N2;
    }

    U32Vec4Buf      W4 = U32Vec4Buf(w_bda);
    BlockQ8_1Buf    X  = BlockQ8_1Buf(pc.x_bda);
    F32Buf          Y  = F32Buf(y_bda);

    uint n_sb  = pc.K >> 5u;
    uint n_blk = pc.K >> 8u;
    BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(w_bda + uint64_t(N) * uint64_t(n_blk) * 128ul);
    uint w_row0 = row * n_blk;
    uint lane   = gl_SubgroupInvocationID;
    uint sg_sz  = gl_SubgroupSize;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    uint n_pairs = n_sb >> 1u;
    for (uint pair = lane; pair < n_pairs; pair += sg_sz) {
        uint blk = w_row0 + (pair >> 2u);
        uint is0 = (pair & 3u) << 1u;
        uint is1 = is0 | 1u;
        uint sb0 = pair << 1u;
        uint sb1 = sb0 | 1u;

        BlockQ4_KHdr h = WH.b[blk];
        float dw   = float(h.d);
        float dmin = float(h.dmin);
        uint sc0, mn0, sc1, mn1;
        sc_get_scale_min_k4(is0, h.scales, sc0, mn0);
        sc_get_scale_min_k4(is1, h.scales, sc1, mn1);
        float ds0 = dw * float(sc0), ms0 = dmin * float(mn0);
        float ds1 = dw * float(sc1), ms1 = dmin * float(mn1);

        uint q4_idx = blk * 8u + is0;
        uvec4 raw0 = W4.d[q4_idx];
        uvec4 raw1 = W4.d[q4_idx + 1u];
        uvec4 lo0  = raw0 & uvec4(0x0F0F0F0Fu);
        uvec4 lo1  = raw1 & uvec4(0x0F0F0F0Fu);
        uvec4 hi0  = (raw0 >> 4u) & uvec4(0x0F0F0F0Fu);
        uvec4 hi1  = (raw1 >> 4u) & uvec4(0x0F0F0F0Fu);

        BlockQ8_1 xl0 = X.b[sb0];
        BlockQ8_1 xh0 = X.b[sb1];
        acc0 += (ds0 * float(xl0.d) * float(sc_dot_u4_q8(lo0, lo1, xl0)) - ms0 * float(xl0.s))
              + (ds1 * float(xh0.d) * float(sc_dot_u4_q8(hi0, hi1, xh0)) - ms1 * float(xh0.s));

        if (MAX_M > 1u && pc.M > 1u) {
            BlockQ8_1 xl1 = X.b[n_sb + sb0];
            BlockQ8_1 xh1 = X.b[n_sb + sb1];
            acc1 += (ds0 * float(xl1.d) * float(sc_dot_u4_q8(lo0, lo1, xl1)) - ms0 * float(xl1.s))
                  + (ds1 * float(xh1.d) * float(sc_dot_u4_q8(hi0, hi1, xh1)) - ms1 * float(xh1.s));
        }
        if (MAX_M > 2u && pc.M > 2u) {
            BlockQ8_1 xl2 = X.b[2u * n_sb + sb0];
            BlockQ8_1 xh2 = X.b[2u * n_sb + sb1];
            acc2 += (ds0 * float(xl2.d) * float(sc_dot_u4_q8(lo0, lo1, xl2)) - ms0 * float(xl2.s))
                  + (ds1 * float(xh2.d) * float(sc_dot_u4_q8(hi0, hi1, xh2)) - ms1 * float(xh2.s));
        }
        if (MAX_M > 3u && pc.M > 3u) {
            BlockQ8_1 xl3 = X.b[3u * n_sb + sb0];
            BlockQ8_1 xh3 = X.b[3u * n_sb + sb1];
            acc3 += (ds0 * float(xl3.d) * float(sc_dot_u4_q8(lo0, lo1, xl3)) - ms0 * float(xl3.s))
                  + (ds1 * float(xh3.d) * float(sc_dot_u4_q8(hi0, hi1, xh3)) - ms1 * float(xh3.s));
        }
    }

    acc0 = subgroupAdd(acc0);
    if (MAX_M > 1u && pc.M > 1u) acc1 = subgroupAdd(acc1);
    if (MAX_M > 2u && pc.M > 2u) acc2 = subgroupAdd(acc2);
    if (MAX_M > 3u && pc.M > 3u) acc3 = subgroupAdd(acc3);

    if (subgroupElect()) {
        Y.d[row] = acc0;
        if (MAX_M > 1u && pc.M > 1u) Y.d[N + row]      = acc1;
        if (MAX_M > 2u && pc.M > 2u) Y.d[2u * N + row] = acc2;
        if (MAX_M > 3u && pc.M > 3u) Y.d[3u * N + row] = acc3;
    }
}
