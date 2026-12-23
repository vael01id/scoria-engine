#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Fused Stochastic LM Head (Q4_K / Q5_K x Q8_1, AoS or 64B-aligned SOA)
 * with inline penalty bitset, online softmax (max_z, sum_exp), draft logit capture,
 * and Stage-1 Top-32 extraction.
 * Dispatch: gx = 256, gy = 1, gz = 1, local_size_x = 256 (8xWave32 or 4xWave64).
 * Outputs sorted partial Top-32 (pval[M,256,32], pidx[M,256,32]) and
 * partial online softmax vec2(max_z, sum_exp) in pmzd[M,256,2] for topk_vocab_reduce mode 1. */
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

float sc_apply_pen(float v, float rp, float pp) {
    if (rp > 1.0) v = (v > 0.0) ? (v / rp) : (v * rp);
    if (pp > 0.0) v -= pp;
    return v;
}

void sc_online_sm_add(inout float m_loc, inout float d_loc, float v, float inv_temp) {
    if (inv_temp <= 0.0) return;
    float z = v * inv_temp;
    if (d_loc == 0.0) {
        m_loc = z;
        d_loc = 1.0;
    } else if (z > m_loc) {
        d_loc = d_loc * exp(m_loc - z) + 1.0;
        m_loc = z;
    } else if (z > m_loc - 21.0) {
        d_loc += exp(z - m_loc);
    }
}

void sc_sg_top32_insert(
    inout float kv,
    inout uint  ki,
    inout float min_v,
    inout uint  min_i,
    inout uint  min_lane,
    float       v,
    uint        idx,
    uint        lane
) {
    if ((v != v) || isinf(v)) return;
    if (!sc_argmax_better(v, idx, min_v, min_i)) return;
    if (lane == min_lane) {
        kv = v;
        ki = idx;
    }
    float slot_v = (lane < 32u) ? ((ki == 0xFFFFFFFFu) ? -3.402823466e+38 : kv) : 3.402823466e+38;
    float new_min_v = subgroupMin(slot_v);
    uint  new_max_i = subgroupMax((lane < 32u && slot_v == new_min_v) ? ki : 0u);
    uvec4 mask      = subgroupBallot(lane < 32u && slot_v == new_min_v && ki == new_max_i);
    min_lane = subgroupBallotFindLSB(mask);
    min_v    = new_min_v;
    min_i    = new_max_i;
}

layout(push_constant) uniform Push {
    uint64_t w_bda;
    uint64_t x_bda;
    uint64_t pval_bda;
    uint64_t pidx_bda;
    uint64_t pmzd_bda;
    uint64_t pen_bits_bda;
    uint64_t dval_bda;
    uint     N;
    uint     K;
    uint     M;
    uint     r0_len;
    uint     r1_start;
    uint     r1_len;
    float    inv_temp;
    float    repeat_penalty;
    float    presence_penalty;
    int      pe0;
    int      pe1;
    int      pe2;
    int      d0;
    int      d1;
    int      d2;
    int      d3;
    uint64_t lora_desc_bda;
} pc;

shared float s_v[256];
shared uint  s_i[256];
shared float s_mz[16];
shared float s_dz[16];

void wg_emit_m(uint m, uint tid, uint sg_id, uint num_sg, uint lane, float m_loc, float d_loc, float kv, uint ki) {
    if (subgroupElect()) {
        s_mz[sg_id] = m_loc;
        s_dz[sg_id] = d_loc;
    }
    if (lane < 32u) {
        uint slot = sg_id * 32u + lane;
        s_v[slot] = kv;
        s_i[slot] = ki;
    }
    if (tid >= num_sg * 32u) {
        s_v[tid] = -3.402823466e+38;
        s_i[tid] = 0xFFFFFFFFu;
    }
    barrier();

    if (tid == 0u) {
        float gm = -3.402823466e+38;
        float gd = 0.0;
        for (uint k = 0u; k < num_sg; ++k) {
            float bm = s_mz[k];
            float bd = s_dz[k];
            if (bd > 0.0) {
                if (gd == 0.0) {
                    gm = bm; gd = bd;
                } else if (bm > gm) {
                    gd = gd * exp(gm - bm) + bd;
                    gm = bm;
                } else {
                    gd += bd * exp(bm - gm);
                }
            }
        }
        uint mo = (m * 256u + gl_WorkGroupID.x) * 2u;
        F32Buf(pc.pmzd_bda).d[mo + 0u] = gm;
        F32Buf(pc.pmzd_bda).d[mo + 1u] = gd;
    }

    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool  asc      = ((tid & k) != 0u);
                float va       = s_v[tid]; uint ia = s_i[tid];
                float vb       = s_v[ixj]; uint ib = s_i[ixj];
                bool  a_better = sc_argmax_better(va, ia, vb, ib);
                if (asc == a_better) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            barrier();
        }
    }

    if (tid < 32u) {
        uint o = (m * 256u + gl_WorkGroupID.x) * 32u + tid;
        F32Buf(pc.pval_bda).d[o] = s_v[tid];
        U32Buf(pc.pidx_bda).d[o] = s_i[tid];
    }
    barrier();
}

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

    float kv0 = -3.402823466e+38, kv1 = -3.402823466e+38, kv2 = -3.402823466e+38, kv3 = -3.402823466e+38;
    uint  ki0 = 0xFFFFFFFFu,      ki1 = 0xFFFFFFFFu,      ki2 = 0xFFFFFFFFu,      ki3 = 0xFFFFFFFFu;
    float mv0 = -3.402823466e+38, mv1 = -3.402823466e+38, mv2 = -3.402823466e+38, mv3 = -3.402823466e+38;
    uint  mi0 = 0xFFFFFFFFu,      mi1 = 0xFFFFFFFFu,      mi2 = 0xFFFFFFFFu,      mi3 = 0xFFFFFFFFu;
    uint  ml0 = 0u,               ml1 = 0u,               ml2 = 0u,               ml3 = 0u;
    float m0  = -3.402823466e+38, m1  = -3.402823466e+38, m2  = -3.402823466e+38, m3  = -3.402823466e+38;
    float d0s = 0.0,              d1s = 0.0,              d2s = 0.0,              d3s = 0.0;

    bool has_pen = (pc.repeat_penalty > 1.0 || pc.presence_penalty > 0.0);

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

        bool base_pen = false;
        if (has_pen && pc.pen_bits_bda != 0ul) {
            base_pen = ((U32Buf(pc.pen_bits_bda).d[row >> 5u] & (1u << (row & 31u))) != 0u);
        }
        bool fin_row = true;

        acc0 = subgroupAdd(acc0);
        if (has_pen && base_pen) acc0 = sc_apply_pen(acc0, pc.repeat_penalty, pc.presence_penalty);
        fin_row = !(acc0 != acc0) && !isinf(acc0);
        if (fin_row && subgroupElect()) sc_online_sm_add(m0, d0s, acc0, pc.inv_temp);
        sc_sg_top32_insert(kv0, ki0, mv0, mi0, ml0, acc0, row, lane);

        if (MAX_M > 1u && pc.M > 1u) {
            acc1 = subgroupAdd(acc1);
            if (has_pen && (base_pen || int(row) == pc.pe0)) {
                acc1 = sc_apply_pen(acc1, pc.repeat_penalty, pc.presence_penalty);
            }
            fin_row = !(acc1 != acc1) && !isinf(acc1);
            if (fin_row && subgroupElect()) sc_online_sm_add(m1, d1s, acc1, pc.inv_temp);
            sc_sg_top32_insert(kv1, ki1, mv1, mi1, ml1, acc1, row, lane);
        }
        if (MAX_M > 2u && pc.M > 2u) {
            acc2 = subgroupAdd(acc2);
            if (has_pen && (base_pen || int(row) == pc.pe0 || int(row) == pc.pe1)) {
                acc2 = sc_apply_pen(acc2, pc.repeat_penalty, pc.presence_penalty);
            }
            fin_row = !(acc2 != acc2) && !isinf(acc2);
            if (fin_row && subgroupElect()) sc_online_sm_add(m2, d2s, acc2, pc.inv_temp);
            sc_sg_top32_insert(kv2, ki2, mv2, mi2, ml2, acc2, row, lane);
        }
        if (MAX_M > 3u && pc.M > 3u) {
            acc3 = subgroupAdd(acc3);
            if (has_pen && (base_pen || int(row) == pc.pe0 || int(row) == pc.pe1 || int(row) == pc.pe2)) {
                acc3 = sc_apply_pen(acc3, pc.repeat_penalty, pc.presence_penalty);
            }
            fin_row = !(acc3 != acc3) && !isinf(acc3);
            if (fin_row && subgroupElect()) sc_online_sm_add(m3, d3s, acc3, pc.inv_temp);
            sc_sg_top32_insert(kv3, ki3, mv3, mi3, ml3, acc3, row, lane);
        }

        if (pc.dval_bda != 0ul) {
            if (int(row) == pc.d0 && subgroupElect()) F32Buf(pc.dval_bda).d[0] = acc0;
            if (MAX_M > 1u && pc.M > 1u && int(row) == pc.d1 && subgroupElect()) F32Buf(pc.dval_bda).d[1] = acc1;
            if (MAX_M > 2u && pc.M > 2u && int(row) == pc.d2 && subgroupElect()) F32Buf(pc.dval_bda).d[2] = acc2;
            if (MAX_M > 3u && pc.M > 3u && int(row) == pc.d3 && subgroupElect()) F32Buf(pc.dval_bda).d[3] = acc3;
        }
    }

    uint tid = gl_LocalInvocationID.x;
    wg_emit_m(0u, tid, sg_id, num_sg, lane, m0, d0s, kv0, ki0);
    if (MAX_M > 1u && pc.M > 1u) wg_emit_m(1u, tid, sg_id, num_sg, lane, m1, d1s, kv1, ki1);
    if (MAX_M > 2u && pc.M > 2u) wg_emit_m(2u, tid, sg_id, num_sg, lane, m2, d2s, kv2, ki2);
    if (MAX_M > 3u && pc.M > 3u) wg_emit_m(3u, tid, sg_id, num_sg, lane, m3, d3s, kv3, ki3);
}
