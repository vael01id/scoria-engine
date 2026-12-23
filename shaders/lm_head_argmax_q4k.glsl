#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Fused Greedy LM Head (Q4_K / Q5_K x Q8_1, AoS or 64B-aligned SOA) + Inline Top-3 Argmax Stage 1.
 * Eliminates the 2 MB HOST_CACHED rb_logits write + readback bounce.
 * Dispatch: gx = 256, gy = 1, gz = 1, local_size_x = 256 (4xWave64 or 8xWave32).
 * Outputs partial (val, idx)[M, 256, 3] directly into bda_argmax_val / bda_argmax_idx
 * for argmax_vocab.glsl mode 1 (1 WG -> rb_argmax[M, 3]). */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 2) const uint MAX_M   = 4u;
layout(constant_id = 3) const uint SOA_Q4K = 0u;
layout(constant_id = 4) const uint LM_TYPE  = 0u; /* 0u = Q4_K, 1u = Q5_K */
layout(constant_id = 5) const uint USE_LORA = 0u;

layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer LmLoraDescBuf {
    uint64_t b_bda;
    uint64_t z_bda;
    uint     r;
    uint     pad;
};

int sc_dot_u4_q8(uvec4 r0, uvec4 r1, BlockQ8_1 x) {
    return dotPacked4x8EXT(int(r0.x), int(x.qs[0])) + dotPacked4x8EXT(int(r0.y), int(x.qs[1]))
         + dotPacked4x8EXT(int(r0.z), int(x.qs[2])) + dotPacked4x8EXT(int(r0.w), int(x.qs[3]))
         + dotPacked4x8EXT(int(r1.x), int(x.qs[4])) + dotPacked4x8EXT(int(r1.y), int(x.qs[5]))
         + dotPacked4x8EXT(int(r1.z), int(x.qs[6])) + dotPacked4x8EXT(int(r1.w), int(x.qs[7]));
}

layout(push_constant) uniform Push {
    uint64_t w_bda;    /* BlockQ4_K [N, K/256] */
    uint64_t x_bda;    /* BlockQ8_1 [M, K/32] */
    uint64_t pval_bda; /* F32 [M, 256, 3] */
    uint64_t pidx_bda; /* U32 [M, 256, 3] */
    uint64_t dval_bda; /* optional F32 [4] draft logit output (0 = skip) */
    uint     N;        /* full vocab_size (for SOA header offset) */
    uint     K;        /* hidden_size */
    uint     M;        /* 1..4 */
    uint     r0_len;   /* range 0: [0 .. r0_len) */
    uint     r1_start; /* range 1 start */
    uint     r1_len;   /* range 1 len (0 or 40) */
    int      d0;       /* draft token IDs for m=0..3 (-1 = skip) */
    int      d1;
    int      d2;
    int      d3;
    uint64_t lora_desc_bda;
} pc;

shared float s_v[4][16][3];
shared uint  s_i[4][16][3];

void main() {
    BlockQ4_KBuf W  = BlockQ4_KBuf(pc.w_bda);
    BlockQ5_KBuf W5 = BlockQ5_KBuf(pc.w_bda);
    U32Vec4Buf   W4 = U32Vec4Buf(pc.w_bda);
    BlockQ8_1Buf X  = BlockQ8_1Buf(pc.x_bda);

    uint n_sb   = pc.K >> 5u;
    uint n_blk  = pc.K >> 8u;
    BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(pc.w_bda + uint64_t(pc.N) * uint64_t(n_blk) * 128ul);

    uint lane        = gl_SubgroupInvocationID;
    uint sg_sz       = gl_SubgroupSize;
    uint sg_id       = gl_SubgroupID;
    uint num_sg      = gl_NumSubgroups;
    uint total_rows  = pc.r0_len + pc.r1_len;
    uint rows_per_wg = (total_rows + 255u) >> 8u;
    uint wg_start    = gl_WorkGroupID.x * rows_per_wg;
    uint wg_end      = min(wg_start + rows_per_wg, total_rows);
    uint n_pairs     = n_sb >> 1u;

    ScTop3 b0 = sc_top3_init();
    ScTop3 b1 = sc_top3_init();
    ScTop3 b2 = sc_top3_init();
    ScTop3 b3 = sc_top3_init();

    uint     lora_r = 0u;
    uint64_t lora_b = 0ul;
    uint64_t lora_z = 0ul;
    if (USE_LORA != 0u && pc.lora_desc_bda != 0ul) {
        LmLoraDescBuf ld = LmLoraDescBuf(pc.lora_desc_bda);
        lora_b = ld.b_bda;
        lora_z = ld.z_bda;
        lora_r = ld.r;
    }

    for (uint idx = wg_start + sg_id; idx < wg_end; idx += num_sg) {
        uint row    = (idx < pc.r0_len) ? idx : (pc.r1_start + (idx - pc.r0_len));
        uint w_row0 = row * n_blk;

        float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
        for (uint pair = lane; pair < n_pairs; pair += sg_sz) {
            uint blk = w_row0 + (pair >> 2u);
            uint is0 = (pair & 3u) << 1u;
            uint is1 = is0 | 1u;
            uint sb0 = pair << 1u;
            uint sb1 = sb0 | 1u;
            float dw, dmin;
            uint sc0, mn0, sc1, mn1;
            uvec4 lo0, lo1, hi0, hi1;
            if (LM_TYPE == 1u) {
                dw   = float(W5.b[blk].d);
                dmin = float(W5.b[blk].dmin);
                sc_get_scale_min_k4(is0, W5.b[blk].scales, sc0, mn0);
                sc_get_scale_min_k4(is1, W5.b[blk].scales, sc1, mn1);
                uint h4_idx = blk * 11u + 1u;
                uint q4_idx = blk * 11u + 3u + is0;
                uvec4 qh0 = W4.d[h4_idx];
                uvec4 qh1 = W4.d[h4_idx + 1u];
                uvec4 qs0 = W4.d[q4_idx];
                uvec4 qs1 = W4.d[q4_idx + 1u];
                lo0 = (qs0 & uvec4(0x0F0F0F0Fu)) | (((qh0 >> is0) & uvec4(0x01010101u)) << 4u);
                lo1 = (qs1 & uvec4(0x0F0F0F0Fu)) | (((qh1 >> is0) & uvec4(0x01010101u)) << 4u);
                hi0 = ((qs0 >> 4u) & uvec4(0x0F0F0F0Fu)) | (((qh0 >> is1) & uvec4(0x01010101u)) << 4u);
                hi1 = ((qs1 >> 4u) & uvec4(0x0F0F0F0Fu)) | (((qh1 >> is1) & uvec4(0x01010101u)) << 4u);
            } else {
                uint q4_idx;
                if (SOA_Q4K != 0u) {
                    BlockQ4_KHdr h = WH.b[blk];
                    dw   = float(h.d);
                    dmin = float(h.dmin);
                    sc_get_scale_min_k4(is0, h.scales, sc0, mn0);
                    sc_get_scale_min_k4(is1, h.scales, sc1, mn1);
                    q4_idx = blk * 8u + is0;
                } else {
                    dw   = float(W.b[blk].d);
                    dmin = float(W.b[blk].dmin);
                    sc_get_scale_min_k4(is0, W.b[blk].scales, sc0, mn0);
                    sc_get_scale_min_k4(is1, W.b[blk].scales, sc1, mn1);
                    q4_idx = blk * 9u + 1u + is0;
                }
                uvec4 raw0 = W4.d[q4_idx];
                uvec4 raw1 = W4.d[q4_idx + 1u];
                lo0  = raw0 & uvec4(0x0F0F0F0Fu);
                lo1  = raw1 & uvec4(0x0F0F0F0Fu);
                hi0  = (raw0 >> 4u) & uvec4(0x0F0F0F0Fu);
                hi1  = (raw1 >> 4u) & uvec4(0x0F0F0F0Fu);
            }
            float ds0 = dw * float(sc0), ms0 = dmin * float(mn0);
            float ds1 = dw * float(sc1), ms1 = dmin * float(mn1);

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

        if (USE_LORA != 0u && lora_r != 0u) {
            F16Buf LB = F16Buf(lora_b);
            F32Buf LZ = F32Buf(lora_z);
            uint b_row = row * lora_r;
            for (uint r = lane; r < lora_r; r += sg_sz) {
                float bv = float(LB.d[b_row + r]);
                acc0 += bv * LZ.d[r];
                if (MAX_M > 1u && pc.M > 1u) acc1 += bv * LZ.d[lora_r + r];
                if (MAX_M > 2u && pc.M > 2u) acc2 += bv * LZ.d[2u * lora_r + r];
                if (MAX_M > 3u && pc.M > 3u) acc3 += bv * LZ.d[3u * lora_r + r];
            }
        }

        acc0 = subgroupAdd(acc0);
        sc_top3_insert(b0, acc0, row);

        if (MAX_M > 1u && pc.M > 1u) {
            acc1 = subgroupAdd(acc1);
            sc_top3_insert(b1, acc1, row);
        }
        if (MAX_M > 2u && pc.M > 2u) {
            acc2 = subgroupAdd(acc2);
            sc_top3_insert(b2, acc2, row);
        }
        if (MAX_M > 3u && pc.M > 3u) {
            acc3 = subgroupAdd(acc3);
            sc_top3_insert(b3, acc3, row);
        }
        if (pc.dval_bda != 0ul) {
            if (int(row) == pc.d0 && subgroupElect()) F32Buf(pc.dval_bda).d[0] = acc0;
            if (MAX_M > 1u && pc.M > 1u && int(row) == pc.d1 && subgroupElect()) F32Buf(pc.dval_bda).d[1] = acc1;
            if (MAX_M > 2u && pc.M > 2u && int(row) == pc.d2 && subgroupElect()) F32Buf(pc.dval_bda).d[2] = acc2;
            if (MAX_M > 3u && pc.M > 3u && int(row) == pc.d3 && subgroupElect()) F32Buf(pc.dval_bda).d[3] = acc3;
        }
    }

    if (subgroupElect()) {
        s_v[0][sg_id][0] = b0.v0; s_v[0][sg_id][1] = b0.v1; s_v[0][sg_id][2] = b0.v2;
        s_i[0][sg_id][0] = b0.i0; s_i[0][sg_id][1] = b0.i1; s_i[0][sg_id][2] = b0.i2;
        if (MAX_M > 1u && pc.M > 1u) {
            s_v[1][sg_id][0] = b1.v0; s_v[1][sg_id][1] = b1.v1; s_v[1][sg_id][2] = b1.v2;
            s_i[1][sg_id][0] = b1.i0; s_i[1][sg_id][1] = b1.i1; s_i[1][sg_id][2] = b1.i2;
        }
        if (MAX_M > 2u && pc.M > 2u) {
            s_v[2][sg_id][0] = b2.v0; s_v[2][sg_id][1] = b2.v1; s_v[2][sg_id][2] = b2.v2;
            s_i[2][sg_id][0] = b2.i0; s_i[2][sg_id][1] = b2.i1; s_i[2][sg_id][2] = b2.i2;
        }
        if (MAX_M > 3u && pc.M > 3u) {
            s_v[3][sg_id][0] = b3.v0; s_v[3][sg_id][1] = b3.v1; s_v[3][sg_id][2] = b3.v2;
            s_i[3][sg_id][0] = b3.i0; s_i[3][sg_id][1] = b3.i1; s_i[3][sg_id][2] = b3.i2;
        }
    }
    barrier();

    uint tid = gl_LocalInvocationID.x;
    if (tid < pc.M) {
        ScTop3 win = sc_top3_init();
        for (uint k = 0u; k < num_sg; ++k) {
            sc_top3_insert(win, s_v[tid][k][0], s_i[tid][k][0]);
            sc_top3_insert(win, s_v[tid][k][1], s_i[tid][k][1]);
            sc_top3_insert(win, s_v[tid][k][2], s_i[tid][k][2]);
        }
        uint o = (tid * 256u + gl_WorkGroupID.x) * 3u;
        F32Buf(pc.pval_bda).d[o + 0u] = win.v0;
        F32Buf(pc.pval_bda).d[o + 1u] = win.v1;
        F32Buf(pc.pval_bda).d[o + 2u] = win.v2;
        U32Buf(pc.pidx_bda).d[o + 0u] = win.i0;
        U32Buf(pc.pidx_bda).d[o + 1u] = win.i1;
        U32Buf(pc.pidx_bda).d[o + 2u] = win.i2;
    }
}
