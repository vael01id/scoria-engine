#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DSpine2 sparse gather-dot & single-row dequant over target output.weight.
 *   LM_TYPE spec const 0: 0 = Q4_K, 1 = Q4_K_SOA, 2 = Q5_K, 3 = Q8_0, 4 = Q8_0_SOA
 *   mode = 0: out[row_n, k_i] = dot(x[row_n] + (has_x2 ? x2[row_n] : 0), W[ids[row_n, k_i]])
 *   mode = 1: dequant single row W[ids[0]] -> out[0..D-1] F32 (gx = 1, D = 2048)
 *   mode = 2: shared-weight multi-row gather-dot (gx = ceil(K_cnt/4), gy = 1, flags = N_rows <= 7)
 *             loads each W[ids[k_i]] row ONCE and dots against x[0..N_rows-1] from L1 cache
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint LM_TYPE = 0u;

layout(push_constant) uniform Push {
    uint64_t w_bda;
    uint64_t x_bda;      /* F32 [N_rows, D] */
    uint64_t x2_bda;     /* optional F32 [N_rows, D] (0 = none) */
    uint64_t ids_bda;    /* I32 [N_rows, K_cnt] (or [K_cnt] when ids_shared != 0) */
    uint64_t mask_bda;   /* optional U32 [N_rows, K_cnt] (0 = unmasked) */
    uint64_t out_bda;    /* F32 [N_rows, K_cnt] (or F32 [D] in mode=1) */
    uint     mode;
    uint     D;          /* 2048 */
    uint     K_cnt;
    uint     lm_vocab;   /* needed for Q4_K_SOA header offset */
    uint     flags;      /* bit0: ids_shared (use ids[0..K_cnt-1] for all rows) */
    float    neg_fill;   /* e.g. -1e9 */
} pc;

shared float s_x[2048];

float deq_and_dot_q4k_row(uint64_t w_bda, uint row, uint D, uint tid, bool soa, uint lm_vocab) {
    uint n_blk = D >> 8u;
    float acc = 0.0;
    if (!soa) {
        BlockQ4_KBuf W = BlockQ4_KBuf(w_bda);
        for (uint e = tid; e < D; e += 128u) {
            uint b = e >> 8u;
            uint r = e & 255u;
            uint is = r >> 5u;
            uint jg = is >> 1u;
            uint hi = is & 1u;
            uint l  = r & 31u;
            BlockQ4_K blk = W.b[row * n_blk + b];
            uint sc, mn;
            sc_get_scale_min_k4(is, blk.scales, sc, mn);
            uint qw = blk.qs[jg * 8u + (l >> 2u)];
            uint nib = (qw >> ((l & 3u) * 8u + hi * 4u)) & 0xFu;
            float wv = float(blk.d) * float(sc) * float(nib) - float(blk.dmin) * float(mn);
            acc += wv * s_x[e];
        }
    } else {
        U32Buf Wq = U32Buf(w_bda);
        BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(w_bda + uint64_t(lm_vocab) * uint64_t(n_blk) * 128ul);
        for (uint e = tid; e < D; e += 128u) {
            uint b = e >> 8u;
            uint r = e & 255u;
            uint is = r >> 5u;
            uint jg = is >> 1u;
            uint hi = is & 1u;
            uint l  = r & 31u;
            uint bidx = row * n_blk + b;
            BlockQ4_KHdr hdr = WH.b[bidx];
            uint sc, mn;
            sc_get_scale_min_k4(is, hdr.scales, sc, mn);
            uint qw = Wq.d[bidx * 32u + jg * 8u + (l >> 2u)];
            uint nib = (qw >> ((l & 3u) * 8u + hi * 4u)) & 0xFu;
            float wv = float(hdr.d) * float(sc) * float(nib) - float(hdr.dmin) * float(mn);
            acc += wv * s_x[e];
        }
    }
    return acc;
}

void deq_row_out(uint64_t w_bda, uint row, uint D, uint tid, uint lm_vocab, F32Buf OUT) {
    uint n_blk = D >> 8u;
    if (LM_TYPE == 0u) {
        BlockQ4_KBuf W = BlockQ4_KBuf(w_bda);
        for (uint e = tid; e < D; e += 128u) {
            uint b = e >> 8u, r = e & 255u, is = r >> 5u, jg = is >> 1u, hi = is & 1u, l = r & 31u;
            BlockQ4_K blk = W.b[row * n_blk + b];
            uint sc, mn; sc_get_scale_min_k4(is, blk.scales, sc, mn);
            uint qw = blk.qs[jg * 8u + (l >> 2u)];
            uint nib = (qw >> ((l & 3u) * 8u + hi * 4u)) & 0xFu;
            OUT.d[e] = float(blk.d) * float(sc) * float(nib) - float(blk.dmin) * float(mn);
        }
    } else if (LM_TYPE == 1u) {
        U32Buf Wq = U32Buf(w_bda);
        BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(w_bda + uint64_t(lm_vocab) * uint64_t(n_blk) * 128ul);
        for (uint e = tid; e < D; e += 128u) {
            uint b = e >> 8u, r = e & 255u, is = r >> 5u, jg = is >> 1u, hi = is & 1u, l = r & 31u;
            uint bidx = row * n_blk + b;
            BlockQ4_KHdr hdr = WH.b[bidx];
            uint sc, mn; sc_get_scale_min_k4(is, hdr.scales, sc, mn);
            uint qw = Wq.d[bidx * 32u + jg * 8u + (l >> 2u)];
            uint nib = (qw >> ((l & 3u) * 8u + hi * 4u)) & 0xFu;
            OUT.d[e] = float(hdr.d) * float(sc) * float(nib) - float(hdr.dmin) * float(mn);
        }
    } else if (LM_TYPE == 2u) {
        BlockQ5_KBuf W5 = BlockQ5_KBuf(w_bda);
        for (uint e = tid; e < D; e += 128u) {
            uint b = e >> 8u, r = e & 255u, is = r >> 5u, jg = is >> 1u, hi = is & 1u, l = r & 31u;
            BlockQ5_K blk = W5.b[row * n_blk + b];
            uint sc, mn; sc_get_scale_min_k4(is, blk.scales, sc, mn);
            uint qw = blk.qs[jg * 8u + (l >> 2u)];
            uint nib = (qw >> ((l & 3u) * 8u + hi * 4u)) & 0xFu;
            uint qhw = blk.qh[l >> 2u];
            uint hbit = ((qhw >> ((l & 3u) * 8u + is)) & 1u) << 4u;
            OUT.d[e] = float(blk.d) * float(sc) * float(nib | hbit) - float(blk.dmin) * float(mn);
        }
    } else if (LM_TYPE == 4u) {
        uint nb = D >> 5u;
        I32Buf WQS = I32Buf(w_bda + uint64_t(row) * uint64_t(nb) * 32ul);
        F16Buf WD  = F16Buf(w_bda + (uint64_t(lm_vocab) + uint64_t(row)) * uint64_t(nb) * 2ul + (uint64_t(lm_vocab) * uint64_t(nb) * 30ul));
        for (uint e = tid; e < D; e += 128u) {
            uint b = e >> 5u, off = e & 31u;
            int qw = WQS.d[b * 8u + (off >> 2u)];
            int qv = bitfieldExtract(qw, int((off & 3u) * 8u), 8);
            OUT.d[e] = float(WD.d[b]) * float(qv);
        }
    } else {
        uint nb = D >> 5u;
        BlockQ8_0Buf W8 = BlockQ8_0Buf(w_bda);
        for (uint e = tid; e < D; e += 128u) {
            BlockQ8_0 blk = W8.b[row * nb + (e >> 5u)];
            uint off = e & 31u;
            int qv = bitfieldExtract(int(uint(blk.qs[off >> 1u])), int((off & 1u) * 8u), 8);
            OUT.d[e] = float(blk.d) * float(qv);
        }
    }
}

float dot_row_with_sx(uint64_t w_bda, uint row, uint D, uint lane, uint sg_sz, uint lm_vocab) {
    uint n_blk = D >> 8u;
    float acc = 0.0;
    if (LM_TYPE == 0u || LM_TYPE == 1u) {
        bool soa = (LM_TYPE == 1u);
        BlockQ4_KBuf    W  = BlockQ4_KBuf(w_bda);
        U32Buf          Wq = U32Buf(w_bda);
        BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(w_bda + uint64_t(lm_vocab) * uint64_t(n_blk) * 128ul);
        /* 1 lane handles 2x4 = 8 bytes (1 nibble pair) across superblocks */
        for (uint b = 0u; b < n_blk; ++b) {
            uint bidx = row * n_blk + b;
            float dw, dmin;
            uint8_t scales[12];
            if (!soa) {
                dw = float(W.b[bidx].d); dmin = float(W.b[bidx].dmin);
                scales = W.b[bidx].scales;
            } else {
                dw = float(WH.b[bidx].d); dmin = float(WH.b[bidx].dmin);
                scales = WH.b[bidx].scales;
            }
            for (uint p = lane; p < 32u; p += sg_sz) {
                uint jg = p >> 3u;     /* 0..3 */
                uint u  = p & 7u;      /* 0..7 uint32 words in qs */
                uint qw = soa ? Wq.d[bidx * 32u + p] : W.b[bidx].qs[p];
                uint sc0, mn0, sc1, mn1;
                sc_get_scale_min_k4(2u * jg,      scales, sc0, mn0);
                sc_get_scale_min_k4(2u * jg + 1u, scales, sc1, mn1);
                float ds0 = dw * float(sc0), ms0 = dmin * float(mn0);
                float ds1 = dw * float(sc1), ms1 = dmin * float(mn1);
                uint e0 = b * 256u + jg * 64u + u * 4u;
                uint e1 = e0 + 32u;
                for (uint c = 0u; c < 4u; ++c) {
                    uint byte_v = (qw >> (c * 8u)) & 0xFFu;
                    acc += (ds0 * float(byte_v & 0xFu) - ms0) * s_x[e0 + c];
                    acc += (ds1 * float(byte_v >> 4u)  - ms1) * s_x[e1 + c];
                }
            }
        }
    } else if (LM_TYPE == 2u) {
        BlockQ5_KBuf W5 = BlockQ5_KBuf(w_bda);
        for (uint b = 0u; b < n_blk; ++b) {
            BlockQ5_K blk = W5.b[row * n_blk + b];
            float dw = float(blk.d), dmin = float(blk.dmin);
            for (uint p = lane; p < 32u; p += sg_sz) {
                uint jg = p >> 3u, u = p & 7u;
                uint qw = blk.qs[p];
                uint qhw = blk.qh[u];
                uint sc0, mn0, sc1, mn1;
                sc_get_scale_min_k4(2u * jg,      blk.scales, sc0, mn0);
                sc_get_scale_min_k4(2u * jg + 1u, blk.scales, sc1, mn1);
                float ds0 = dw * float(sc0), ms0 = dmin * float(mn0);
                float ds1 = dw * float(sc1), ms1 = dmin * float(mn1);
                uint e0 = b * 256u + jg * 64u + u * 4u;
                uint e1 = e0 + 32u;
                for (uint c = 0u; c < 4u; ++c) {
                    uint byte_v = (qw >> (c * 8u)) & 0xFFu;
                    uint hb0 = ((qhw >> (c * 8u + 2u * jg))      & 1u) << 4u;
                    uint hb1 = ((qhw >> (c * 8u + 2u * jg + 1u)) & 1u) << 4u;
                    acc += (ds0 * float((byte_v & 0xFu) | hb0) - ms0) * s_x[e0 + c];
                    acc += (ds1 * float((byte_v >> 4u)  | hb1) - ms1) * s_x[e1 + c];
                }
            }
        }
    } else if (LM_TYPE == 4u) {
        uint nb = D >> 5u;
        I32Buf WQS = I32Buf(w_bda + uint64_t(row) * uint64_t(nb) * 32ul);
        F16Buf WD  = F16Buf(w_bda + uint64_t(lm_vocab) * uint64_t(nb) * 32ul + uint64_t(row) * uint64_t(nb) * 2ul);
        for (uint e = lane; e < D; e += sg_sz) {
            uint b = e >> 5u, off = e & 31u;
            int qw = WQS.d[b * 8u + (off >> 2u)];
            int qv = bitfieldExtract(qw, int((off & 3u) * 8u), 8);
            acc += float(WD.d[b]) * float(qv) * s_x[e];
        }
    } else {
        uint nb = D >> 5u;
        BlockQ8_0Buf W8 = BlockQ8_0Buf(w_bda);
        for (uint e = lane; e < D; e += sg_sz) {
            BlockQ8_0 blk = W8.b[row * nb + (e >> 5u)];
            uint off = e & 31u;
            int qv = bitfieldExtract(int(uint(blk.qs[off >> 1u])), int((off & 1u) * 8u), 8);
            acc += float(blk.d) * float(qv) * s_x[e];
        }
    }
    return subgroupAdd(acc);
}

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;
    uint sg_sz = gl_SubgroupSize;

    if (pc.mode == 1u) {
        int raw_id = I32Buf(pc.ids_bda).d[0];
        uint row = uint(clamp(raw_id, 0, int(pc.lm_vocab) - 1));
        deq_row_out(pc.w_bda, row, pc.D, tid, pc.lm_vocab, F32Buf(pc.out_bda));
        return;
    }

    if (pc.mode == 2u) {
        uint k_i = gl_WorkGroupID.x * gl_NumSubgroups + sg_id;
        if (k_i >= pc.K_cnt) return;
        uint n_rows = min(pc.flags, 7u);
        int raw_id = I32Buf(pc.ids_bda).d[k_i];
        uint tok = uint(clamp(raw_id, 0, int(pc.lm_vocab) - 1));
        uint n_blk = pc.D >> 8u;
        F32Buf X = F32Buf(pc.x_bda);
        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0, a6 = 0.0;
        if (LM_TYPE == 0u || LM_TYPE == 1u) {
            bool soa = (LM_TYPE == 1u);
            BlockQ4_KBuf    W  = BlockQ4_KBuf(pc.w_bda);
            U32Buf          Wq = U32Buf(pc.w_bda);
            BlockQ4_KHdrBuf WH = BlockQ4_KHdrBuf(pc.w_bda + uint64_t(pc.lm_vocab) * uint64_t(n_blk) * 128ul);
            for (uint b = 0u; b < n_blk; ++b) {
                uint bidx = tok * n_blk + b;
                float dw, dmin;
                uint8_t scales[12];
                if (!soa) { dw = float(W.b[bidx].d); dmin = float(W.b[bidx].dmin); scales = W.b[bidx].scales; }
                else      { dw = float(WH.b[bidx].d); dmin = float(WH.b[bidx].dmin); scales = WH.b[bidx].scales; }
                for (uint p = lane; p < 32u; p += sg_sz) {
                    uint jg = p >> 3u, u = p & 7u;
                    uint qw = soa ? Wq.d[bidx * 32u + p] : W.b[bidx].qs[p];
                    uint sc0, mn0, sc1, mn1;
                    sc_get_scale_min_k4(2u * jg,      scales, sc0, mn0);
                    sc_get_scale_min_k4(2u * jg + 1u, scales, sc1, mn1);
                    float ds0 = dw * float(sc0), ms0 = dmin * float(mn0);
                    float ds1 = dw * float(sc1), ms1 = dmin * float(mn1);
                    uint e0 = b * 256u + jg * 64u + u * 4u, e1 = e0 + 32u;
                    for (uint c = 0u; c < 4u; ++c) {
                        uint bv = (qw >> (c * 8u)) & 0xFFu;
                        float w0 = ds0 * float(bv & 0xFu) - ms0;
                        float w1 = ds1 * float(bv >> 4u)  - ms1;
                        uint i0 = e0 + c, i1 = e1 + c;
                        a0 += w0 * X.d[0u * pc.D + i0] + w1 * X.d[0u * pc.D + i1];
                        if (n_rows > 1u) a1 += w0 * X.d[1u * pc.D + i0] + w1 * X.d[1u * pc.D + i1];
                        if (n_rows > 2u) a2 += w0 * X.d[2u * pc.D + i0] + w1 * X.d[2u * pc.D + i1];
                        if (n_rows > 3u) a3 += w0 * X.d[3u * pc.D + i0] + w1 * X.d[3u * pc.D + i1];
                        if (n_rows > 4u) a4 += w0 * X.d[4u * pc.D + i0] + w1 * X.d[4u * pc.D + i1];
                        if (n_rows > 5u) a5 += w0 * X.d[5u * pc.D + i0] + w1 * X.d[5u * pc.D + i1];
                        if (n_rows > 6u) a6 += w0 * X.d[6u * pc.D + i0] + w1 * X.d[6u * pc.D + i1];
                    }
                }
            }
        } else if (LM_TYPE == 2u) {
            BlockQ5_KBuf W5 = BlockQ5_KBuf(pc.w_bda);
            for (uint b = 0u; b < n_blk; ++b) {
                BlockQ5_K blk = W5.b[tok * n_blk + b];
                float dw = float(blk.d), dmin = float(blk.dmin);
                for (uint p = lane; p < 32u; p += sg_sz) {
                    uint jg = p >> 3u, u = p & 7u;
                    uint qw = blk.qs[p], qhw = blk.qh[u];
                    uint sc0, mn0, sc1, mn1;
                    sc_get_scale_min_k4(2u * jg,      blk.scales, sc0, mn0);
                    sc_get_scale_min_k4(2u * jg + 1u, blk.scales, sc1, mn1);
                    float ds0 = dw * float(sc0), ms0 = dmin * float(mn0);
                    float ds1 = dw * float(sc1), ms1 = dmin * float(mn1);
                    uint e0 = b * 256u + jg * 64u + u * 4u, e1 = e0 + 32u;
                    for (uint c = 0u; c < 4u; ++c) {
                        uint bv = (qw >> (c * 8u)) & 0xFFu;
                        uint hb0 = ((qhw >> (c * 8u + 2u * jg))      & 1u) << 4u;
                        uint hb1 = ((qhw >> (c * 8u + 2u * jg + 1u)) & 1u) << 4u;
                        float w0 = ds0 * float((bv & 0xFu) | hb0) - ms0;
                        float w1 = ds1 * float((bv >> 4u)  | hb1) - ms1;
                        uint i0 = e0 + c, i1 = e1 + c;
                        a0 += w0 * X.d[0u * pc.D + i0] + w1 * X.d[0u * pc.D + i1];
                        if (n_rows > 1u) a1 += w0 * X.d[1u * pc.D + i0] + w1 * X.d[1u * pc.D + i1];
                        if (n_rows > 2u) a2 += w0 * X.d[2u * pc.D + i0] + w1 * X.d[2u * pc.D + i1];
                        if (n_rows > 3u) a3 += w0 * X.d[3u * pc.D + i0] + w1 * X.d[3u * pc.D + i1];
                        if (n_rows > 4u) a4 += w0 * X.d[4u * pc.D + i0] + w1 * X.d[4u * pc.D + i1];
                        if (n_rows > 5u) a5 += w0 * X.d[5u * pc.D + i0] + w1 * X.d[5u * pc.D + i1];
                        if (n_rows > 6u) a6 += w0 * X.d[6u * pc.D + i0] + w1 * X.d[6u * pc.D + i1];
                    }
                }
            }
        } else if (LM_TYPE == 4u) {
            uint nb = pc.D >> 5u;
            I32Buf WQS = I32Buf(pc.w_bda + uint64_t(tok) * uint64_t(nb) * 32ul);
            F16Buf WD  = F16Buf(pc.w_bda + uint64_t(pc.lm_vocab) * uint64_t(nb) * 32ul + uint64_t(tok) * uint64_t(nb) * 2ul);
            for (uint e = lane; e < pc.D; e += sg_sz) {
                uint b = e >> 5u, off = e & 31u;
                float wv = float(WD.d[b]) * float(bitfieldExtract(WQS.d[b * 8u + (off >> 2u)], int((off & 3u) * 8u), 8));
                a0 += wv * X.d[0u * pc.D + e];
                if (n_rows > 1u) a1 += wv * X.d[1u * pc.D + e];
                if (n_rows > 2u) a2 += wv * X.d[2u * pc.D + e];
                if (n_rows > 3u) a3 += wv * X.d[3u * pc.D + e];
                if (n_rows > 4u) a4 += wv * X.d[4u * pc.D + e];
                if (n_rows > 5u) a5 += wv * X.d[5u * pc.D + e];
                if (n_rows > 6u) a6 += wv * X.d[6u * pc.D + e];
            }
        } else {
            uint nb = pc.D >> 5u;
            BlockQ8_0Buf W8 = BlockQ8_0Buf(pc.w_bda);
            for (uint e = lane; e < pc.D; e += sg_sz) {
                BlockQ8_0 blk = W8.b[tok * nb + (e >> 5u)];
                uint off = e & 31u;
                float wv = float(blk.d) * float(bitfieldExtract(int(uint(blk.qs[off >> 1u])), int((off & 1u) * 8u), 8));
                a0 += wv * X.d[0u * pc.D + e];
                if (n_rows > 1u) a1 += wv * X.d[1u * pc.D + e];
                if (n_rows > 2u) a2 += wv * X.d[2u * pc.D + e];
                if (n_rows > 3u) a3 += wv * X.d[3u * pc.D + e];
                if (n_rows > 4u) a4 += wv * X.d[4u * pc.D + e];
                if (n_rows > 5u) a5 += wv * X.d[5u * pc.D + e];
                if (n_rows > 6u) a6 += wv * X.d[6u * pc.D + e];
            }
        }
        a0 = subgroupAdd(a0);
        if (n_rows > 1u) a1 = subgroupAdd(a1);
        if (n_rows > 2u) a2 = subgroupAdd(a2);
        if (n_rows > 3u) a3 = subgroupAdd(a3);
        if (n_rows > 4u) a4 = subgroupAdd(a4);
        if (n_rows > 5u) a5 = subgroupAdd(a5);
        if (n_rows > 6u) a6 = subgroupAdd(a6);
        if (lane == 0u) {
            F32Buf OUT = F32Buf(pc.out_bda);
            OUT.d[0u * pc.K_cnt + k_i] = a0;
            if (n_rows > 1u) OUT.d[1u * pc.K_cnt + k_i] = a1;
            if (n_rows > 2u) OUT.d[2u * pc.K_cnt + k_i] = a2;
            if (n_rows > 3u) OUT.d[3u * pc.K_cnt + k_i] = a3;
            if (n_rows > 4u) OUT.d[4u * pc.K_cnt + k_i] = a4;
            if (n_rows > 5u) OUT.d[5u * pc.K_cnt + k_i] = a5;
            if (n_rows > 6u) OUT.d[6u * pc.K_cnt + k_i] = a6;
        }
        return;
    }

    uint row_n = gl_WorkGroupID.y;
    uint k_i   = gl_WorkGroupID.x * gl_NumSubgroups + sg_id;
    F32Buf X   = F32Buf(pc.x_bda + uint64_t(row_n * pc.D) * 4ul);
    bool has_x2 = (pc.x2_bda != 0ul);
    F32Buf X2  = F32Buf(has_x2 ? (pc.x2_bda + uint64_t(row_n * pc.D) * 4ul) : pc.x_bda);
    for (uint i = tid; i < pc.D; i += 128u) {
        s_x[i] = has_x2 ? (X.d[i] + X2.d[i]) : X.d[i];
    }
    barrier();

    if (k_i >= pc.K_cnt) return;
    uint id_idx = ((pc.flags & 1u) != 0u) ? k_i : (row_n * pc.K_cnt + k_i);
    int raw_id = I32Buf(pc.ids_bda).d[id_idx];
    uint tok = uint(clamp(raw_id, 0, int(pc.lm_vocab) - 1));
    float val = dot_row_with_sx(pc.w_bda, tok, pc.D, lane, sg_sz, pc.lm_vocab);
    if (lane == 0u) {
        if (pc.mask_bda != 0ul && U32Buf(pc.mask_bda).d[row_n * pc.K_cnt + k_i] == 0u) {
            val = pc.neg_fill;
        }
        F32Buf(pc.out_bda).d[row_n * pc.K_cnt + k_i] = val;
    }
}
