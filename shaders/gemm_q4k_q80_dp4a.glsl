#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
#include "common_bda.glsl"

/* High-TOPS Wave32 INT8-dp4a Prefill GEMM for Q8_0_SOA / Q4_K_SOA / Q8_0 interleaved.
 * TN=64, TM=64, KS=128 (4 subblocks/barrier, 21 KiB LDS -> 3 WGs/CU on RDNA2, 0 bank conflict).
 * 16 outputs/lane (4N x 4M) -> zero VGPR spill, 2.0-2.16x faster on Q8_0, 1.19-1.54x faster on Q4_K.
 * Requires K % 128 == 0, 16B-aligned x_bda (BlockQ8_1).
 * Dispatch: gx = ceil(N / 64), gy = ceil(M / 64), gz = 1.
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint OP = 1u; /* 0=Q8_0_SOA, 1=Q4_K_SOA, 2=Q8_0_INT, 3=Q4_K_INT */

layout(push_constant) uniform Push {
    uint64_t w_bda;
    uint64_t x_bda; /* BlockQ8_1 [M, K/32] */
    uint64_t y_bda; /* F32 [M, N] */
    uint     N;
    uint     K;
    uint     M;
    uint     accum;
    float    scale;
    uint     pad;   /* SOA header offset param matching cmd_matvec_rows */
} pc;

const uint TM = 64u, TN = 64u, SB_STEP = 4u, KS_P = 36u; /* 4 * (8 + 1) = 36 u32/row */

shared uint  Wp[TN * KS_P]; /* 9,216 B */
shared uint  Ap[TM * KS_P]; /* 9,216 B */
shared float Wd[TN * 4u];   /* 1,024 B */
shared float Wm[TN * 4u];   /* 1,024 B */
shared float Ad[TM * 4u];   /*   512 B */
shared float As[TM * 4u];   /*   512 B */

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg    = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;
    uint sgN   = sg & 1u;
    uint sgM   = sg >> 1u;
    uint cBase = sgN * 32u + (lane & 7u) * 2u;
    uint tBase = sgM * 16u + (lane >> 3u) * 4u;

    uint n0 = gl_WorkGroupID.x * TN;
    uint m0 = gl_WorkGroupID.y * TM;
    if (n0 >= pc.N || m0 >= pc.M) return;
    uint nt = min(TN, pc.N - n0);
    uint mt = min(TM, pc.M - m0);
    uint n_sb  = pc.K >> 5u;
    uint n_blk = pc.K >> 8u;

    float facc[4][4];
    [[unroll]] for (uint m = 0u; m < 4u; ++m)
        [[unroll]] for (uint n = 0u; n < 4u; ++n)
            facc[m][n] = 0.0;

    U32Vec4Buf      W4  = U32Vec4Buf(pc.w_bda);
    BlockQ4_KHdrBuf WH  = BlockQ4_KHdrBuf(pc.w_bda + uint64_t(pc.pad) * uint64_t(n_blk) * 16ul);
    BlockQ4_KBuf    WKI = BlockQ4_KBuf(pc.w_bda);
    U32Buf          XU  = U32Buf(pc.x_bda);
    F16Buf          W8D = F16Buf(pc.w_bda + uint64_t(pc.pad) * uint64_t(n_sb) * 2ul);
    BlockQ8_0Buf    W8I = BlockQ8_0Buf(pc.w_bda);

    uint l_row = tid >> 2u;
    uint l_sb  = tid & 3u;
    uint r_g   = n0 + min(l_row, nt - 1u);
    bool ok_r  = (l_row < nt);
    bool ok_m  = (l_row < mt);

    for (uint sb0 = 0u; sb0 < n_sb; sb0 += SB_STEP) {
        if (sb0 > 0u) barrier();
        uint dst = l_row * KS_P + l_sb * 9u;
        if (ok_r) {
            if (OP == 1u || OP == 3u) {
                uint cur_sb = sb0 + l_sb;
                uint blk = cur_sb >> 3u;
                uint is  = cur_sb & 7u;
                uint qp  = is >> 1u;
                if (OP == 1u) {
                    uint qbase = (r_g * n_blk + blk) * 8u + qp * 2u;
                    uvec4 q0 = W4.d[qbase];
                    uvec4 q1 = W4.d[qbase + 1u];
                    if ((is & 1u) == 0u) { q0 &= uvec4(0x0F0F0F0Fu); q1 &= uvec4(0x0F0F0F0Fu); }
                    else                 { q0 = (q0 >> 4u) & uvec4(0x0F0F0F0Fu); q1 = (q1 >> 4u) & uvec4(0x0F0F0F0Fu); }
                    Wp[dst+0u]=q0.x; Wp[dst+1u]=q0.y; Wp[dst+2u]=q0.z; Wp[dst+3u]=q0.w;
                    Wp[dst+4u]=q1.x; Wp[dst+5u]=q1.y; Wp[dst+6u]=q1.z; Wp[dst+7u]=q1.w;
                    BlockQ4_KHdr h = WH.b[r_g * n_blk + blk];
                    uint sc, mn; sc_get_scale_min_k4(is, h.scales, sc, mn);
                    Wd[l_row * 4u + l_sb] = float(h.d) * float(sc);
                    Wm[l_row * 4u + l_sb] = float(h.dmin) * float(mn);
                } else {
                    uint qb = r_g * n_blk + blk;
                    uint qs_off = qp * 8u;
                    uint sh = (is & 1u) * 4u;
                    [[unroll]] for (uint k = 0u; k < 8u; ++k) Wp[dst + k] = (WKI.b[qb].qs[qs_off + k] >> sh) & 0x0F0F0F0Fu;
                    uint sc, mn; sc_get_scale_min_k4(is, WKI.b[qb].scales, sc, mn);
                    Wd[l_row * 4u + l_sb] = float(WKI.b[qb].d) * float(sc);
                    Wm[l_row * 4u + l_sb] = float(WKI.b[qb].dmin) * float(mn);
                }
            } else if (OP == 0u) {
                uint idx = r_g * n_sb + sb0 + l_sb;
                uvec4 q0 = W4.d[idx * 2u];
                uvec4 q1 = W4.d[idx * 2u + 1u];
                Wp[dst+0u]=q0.x; Wp[dst+1u]=q0.y; Wp[dst+2u]=q0.z; Wp[dst+3u]=q0.w;
                Wp[dst+4u]=q1.x; Wp[dst+5u]=q1.y; Wp[dst+6u]=q1.z; Wp[dst+7u]=q1.w;
                Wd[l_row * 4u + l_sb] = float(W8D.d[idx]);
            } else {
                uint idx = r_g * n_sb + sb0 + l_sb;
                BlockQ8_0 w = W8I.b[idx];
                [[unroll]] for (uint k = 0u; k < 8u; ++k) Wp[dst + k] = uint(w.qs[k * 2u]) | (uint(w.qs[k * 2u + 1u]) << 16u);
                Wd[l_row * 4u + l_sb] = float(w.d);
            }
        } else {
            [[unroll]] for (uint k = 0u; k < 8u; ++k) Wp[dst + k] = 0u;
            Wd[l_row * 4u + l_sb] = 0.0;
            if (OP == 1u || OP == 3u) Wm[l_row * 4u + l_sb] = 0.0;
        }
        if (ok_m) {
            uint bu = ((m0 + l_row) * n_sb + sb0 + l_sb) * 9u;
            vec2 ds = unpackHalf2x16(XU.d[bu]);
            Ad[l_row * 4u + l_sb] = ds.x;
            if (OP == 1u || OP == 3u) As[l_row * 4u + l_sb] = ds.y;
            [[unroll]] for (uint k = 0u; k < 8u; ++k) Ap[dst + k] = XU.d[bu + 1u + k];
        } else {
            [[unroll]] for (uint k = 0u; k < 8u; ++k) Ap[dst + k] = 0u;
            Ad[l_row * 4u + l_sb] = 0.0;
            if (OP == 1u || OP == 3u) As[l_row * 4u + l_sb] = 0.0;
        }
        barrier();

        [[unroll]] for (uint sb = 0u; sb < SB_STEP; ++sb) {
            uint kb = sb * 9u;
            int a[4][4];
            [[unroll]] for (uint m = 0u; m < 4u; ++m)
                [[unroll]] for (uint n = 0u; n < 4u; ++n)
                    a[m][n] = 0;
            [[unroll]] for (uint kk = 0u; kk < 8u; ++kk) {
                int w0 = int(Wp[(cBase+ 0u)*KS_P + kb + kk]);
                int w1 = int(Wp[(cBase+ 1u)*KS_P + kb + kk]);
                int w2 = int(Wp[(cBase+16u)*KS_P + kb + kk]);
                int w3 = int(Wp[(cBase+17u)*KS_P + kb + kk]);
                int x0 = int(Ap[(tBase+0u)*KS_P + kb + kk]);
                int x1 = int(Ap[(tBase+1u)*KS_P + kb + kk]);
                int x2 = int(Ap[(tBase+2u)*KS_P + kb + kk]);
                int x3 = int(Ap[(tBase+3u)*KS_P + kb + kk]);
                a[0][0]+=dotPacked4x8EXT(x0,w0); a[0][1]+=dotPacked4x8EXT(x0,w1); a[0][2]+=dotPacked4x8EXT(x0,w2); a[0][3]+=dotPacked4x8EXT(x0,w3);
                a[1][0]+=dotPacked4x8EXT(x1,w0); a[1][1]+=dotPacked4x8EXT(x1,w1); a[1][2]+=dotPacked4x8EXT(x1,w2); a[1][3]+=dotPacked4x8EXT(x1,w3);
                a[2][0]+=dotPacked4x8EXT(x2,w0); a[2][1]+=dotPacked4x8EXT(x2,w1); a[2][2]+=dotPacked4x8EXT(x2,w2); a[2][3]+=dotPacked4x8EXT(x2,w3);
                a[3][0]+=dotPacked4x8EXT(x3,w0); a[3][1]+=dotPacked4x8EXT(x3,w1); a[3][2]+=dotPacked4x8EXT(x3,w2); a[3][3]+=dotPacked4x8EXT(x3,w3);
            }
            float wd[4] = float[4](Wd[(cBase+0u)*4u+sb], Wd[(cBase+1u)*4u+sb], Wd[(cBase+16u)*4u+sb], Wd[(cBase+17u)*4u+sb]);
            float wm[4] = float[4](0.0, 0.0, 0.0, 0.0);
            if (OP == 1u || OP == 3u) {
                wm[0] = Wm[(cBase+0u)*4u+sb]; wm[1] = Wm[(cBase+1u)*4u+sb];
                wm[2] = Wm[(cBase+16u)*4u+sb]; wm[3] = Wm[(cBase+17u)*4u+sb];
            }
            [[unroll]] for (uint m = 0u; m < 4u; ++m) {
                float ad = Ad[(tBase+m)*4u+sb];
                float as = (OP == 1u || OP == 3u) ? As[(tBase+m)*4u+sb] : 0.0;
                [[unroll]] for (uint n = 0u; n < 4u; ++n) {
                    if (OP == 1u || OP == 3u) facc[m][n] += wd[n]*ad*float(a[m][n]) - wm[n]*as;
                    else                      facc[m][n] += wd[n]*ad*float(a[m][n]);
                }
            }
        }
    }

    F32Buf Y = F32Buf(pc.y_bda);
    float sc = pc.scale;
    [[unroll]] for (uint m = 0u; m < 4u; ++m) {
        uint mr = tBase + m;
        if (mr < mt) {
            uint gm = m0 + mr;
            uint c0 = n0 + cBase;
            uint c1 = c0 + 16u;
            if (cBase < nt) {
                if (pc.accum != 0u) Y.d[gm*pc.N + c0] += facc[m][0]*sc;
                else                Y.d[gm*pc.N + c0]  = facc[m][0]*sc;
            }
            if (cBase + 1u < nt) {
                if (pc.accum != 0u) Y.d[gm*pc.N + c0 + 1u] += facc[m][1]*sc;
                else                Y.d[gm*pc.N + c0 + 1u]  = facc[m][1]*sc;
            }
            if (cBase + 16u < nt) {
                if (pc.accum != 0u) Y.d[gm*pc.N + c1] += facc[m][2]*sc;
                else                Y.d[gm*pc.N + c1]  = facc[m][2]*sc;
            }
            if (cBase + 17u < nt) {
                if (pc.accum != 0u) Y.d[gm*pc.N + c1 + 1u] += facc[m][3]*sc;
                else                Y.d[gm*pc.N + c1 + 1u]  = facc[m][3]*sc;
            }
        }
    }
}
