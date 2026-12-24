#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DSpine2 Zero-Copy QSA Reader (16Q / 2KV, head_dim=256, partial RoPE=64, sink_logits, qsa_stats).
 * Reads target QSA KV pool (k_tbl_bda / v_tbl_bda, 4096 tok chunks) strictly read-only.
 *   KV_MODE = 0: F16 target KV
 *   KV_MODE = 1: 16B-aligned SoA Q8_0 target KV
 *   mode = 0: qsa_qkv_exact_prep (gx = 7 * 18: 0..15 Q heads, 16..17 KV heads)
 *   mode = 1: qsa_attend_combine_sink_gate (gx = 16, gy = 7)
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint KV_MODE = 0u;

layout(push_constant) uniform Push {
    uint64_t q_raw_bda;    /* F32 [7, 16 * 512] (each head: q[256] | gate[256]) */
    uint64_t k_raw_bda;    /* F32 [7, 2 * 256] */
    uint64_t v_raw_bda;    /* F32 [7, 2 * 256] */
    uint64_t q_norm_bda;   /* F32 [256] (already 1+w) */
    uint64_t k_norm_bda;   /* F32 [256] (already 1+w) */
    uint64_t q_scale_bda;  /* F32 [16, 256] (already 1+w) */
    uint64_t inv_freq_bda; /* F32 [32] */
    uint64_t q_grp_bda;    /* F32 [7, 16, 256] */
    uint64_t k_blk_bda;    /* F32 [7, 2, 256] */
    uint64_t v_blk_bda;    /* F32 [7, 2, 256] */
    uint64_t k_tbl_bda;    /* target U64 chunk table */
    uint64_t v_tbl_bda;
    uint64_t sel_cells_bda;/* optional U32 [max_sel] (0 = dense 0..anc_pos-1) */
    uint64_t sel_cnts_bda; /* optional U32 [1] */
    uint64_t sink_bda;     /* F32 [16] */
    uint64_t ao_out_bda;   /* F32 [7, 16 * 256] */
    uint64_t stats_out_bda;/* F32 [7, 32] */
    uint     mode;
    uint     anc_pos;
    uint     n_hq;         /* 16 */
    uint     n_hkv;        /* 2 */
    float    eps;
} pc;

struct KvHeadQ8SoA {
    float16_t d[8];
    uvec2     qs[32];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer KvHeadQ8SoABuf {
    KvHeadQ8SoA h[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64Buf {
    uint64_t d[];
};

void load_kv8_f16(uint64_t tbl_bda, uint cell, uint kv_h, uint lane, out vec4 lo, out vec4 hi) {
    U32Vec4Buf B4 = U32Vec4Buf(U64Buf(tbl_bda).d[cell >> 12u]);
    uvec4 pk = B4.d[((cell & 4095u) * pc.n_hkv + kv_h) * 32u + lane];
    lo = vec4(unpackHalf2x16(pk.x), unpackHalf2x16(pk.y));
    hi = vec4(unpackHalf2x16(pk.z), unpackHalf2x16(pk.w));
}

void load_kv8_q8(uint64_t tbl_bda, uint cell, uint kv_h, uint lane, out vec4 lo, out vec4 hi) {
    KvHeadQ8SoABuf H = KvHeadQ8SoABuf(U64Buf(tbl_bda).d[cell >> 12u]);
    uint idx = (cell & 4095u) * pc.n_hkv + kv_h;
    float d  = float(H.h[idx].d[lane >> 2u]);
    uvec2 pk = H.h[idx].qs[lane];
    lo = vec4(
        float(bitfieldExtract(int(pk.x),  0, 8)),
        float(bitfieldExtract(int(pk.x),  8, 8)),
        float(bitfieldExtract(int(pk.x), 16, 8)),
        float(bitfieldExtract(int(pk.x), 24, 8))
    ) * d;
    hi = vec4(
        float(bitfieldExtract(int(pk.y),  0, 8)),
        float(bitfieldExtract(int(pk.y),  8, 8)),
        float(bitfieldExtract(int(pk.y), 16, 8)),
        float(bitfieldExtract(int(pk.y), 24, 8))
    ) * d;
}

shared float s_sg[4];
shared float s_m[4];
shared float s_l[4];
shared float s_q[256];
shared vec4  s_acc_lo[4][32];
shared vec4  s_acc_hi[4][32];

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;

    if (pc.mode == 0u) {
        /* gx = 7 * (n_hq + n_hkv) */
        uint hid = gl_WorkGroupID.x % (pc.n_hq + pc.n_hkv);
        uint s   = gl_WorkGroupID.x / (pc.n_hq + pc.n_hkv);
        float pos = float(pc.anc_pos + s);
        F32Buf INVF = F32Buf(pc.inv_freq_bda);

        uint d0 = tid;
        uint d1 = tid + 128u;
        if (hid < pc.n_hq) {
            F32Buf QR = F32Buf(pc.q_raw_bda + uint64_t((s * pc.n_hq + hid) * 512u) * 4ul);
            F32Buf QN = F32Buf(pc.q_norm_bda);
            F32Buf QS = F32Buf(pc.q_scale_bda + uint64_t(hid * 256u) * 4ul);
            F32Buf QO = F32Buf(pc.q_grp_bda + uint64_t((s * pc.n_hq + hid) * 256u) * 4ul);
            float v0 = QR.d[d0], v1 = QR.d[d1];
            float ss = subgroupAdd(v0 * v0 + v1 * v1);
            if (subgroupElect()) s_sg[sg_id] = ss;
            barrier();
            float inv = inversesqrt((s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]) / 256.0 + pc.eps);
            s_q[d0] = v0 * inv * QN.d[d0];
            s_q[d1] = v1 * inv * QN.d[d1];
            barrier();
            if (tid < 32u) {
                float ang = pos * INVF.d[tid];
                float c = cos(ang), sn = sin(ang);
                float x1 = s_q[tid], x2 = s_q[tid + 32u];
                QO.d[tid]       = (x1 * c - x2 * sn) * QS.d[tid];
                QO.d[tid + 32u] = (x2 * c + x1 * sn) * QS.d[tid + 32u];
            } else if (tid >= 64u) {
                QO.d[d0] = s_q[d0] * QS.d[d0];
            }
            QO.d[d1] = s_q[d1] * QS.d[d1];
        } else {
            uint kvh = hid - pc.n_hq;
            F32Buf KR = F32Buf(pc.k_raw_bda + uint64_t((s * pc.n_hkv + kvh) * 256u) * 4ul);
            F32Buf VR = F32Buf(pc.v_raw_bda + uint64_t((s * pc.n_hkv + kvh) * 256u) * 4ul);
            F32Buf KN = F32Buf(pc.k_norm_bda);
            F32Buf KO = F32Buf(pc.k_blk_bda + uint64_t((s * pc.n_hkv + kvh) * 256u) * 4ul);
            F32Buf VO = F32Buf(pc.v_blk_bda + uint64_t((s * pc.n_hkv + kvh) * 256u) * 4ul);
            float v0 = KR.d[d0], v1 = KR.d[d1];
            float ss = subgroupAdd(v0 * v0 + v1 * v1);
            if (subgroupElect()) s_sg[sg_id] = ss;
            barrier();
            float inv = inversesqrt((s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]) / 256.0 + pc.eps);
            s_q[d0] = v0 * inv * KN.d[d0];
            s_q[d1] = v1 * inv * KN.d[d1];
            barrier();
            if (tid < 32u) {
                float ang = pos * INVF.d[tid];
                float c = cos(ang), sn = sin(ang);
                float x1 = s_q[tid], x2 = s_q[tid + 32u];
                KO.d[tid]       = x1 * c - x2 * sn;
                KO.d[tid + 32u] = x2 * c + x1 * sn;
            } else if (tid >= 64u) {
                KO.d[d0] = s_q[d0];
            }
            KO.d[d1] = s_q[d1];
            VO.d[d0] = VR.d[d0];
            VO.d[d1] = VR.d[d1];
        }
        return;
    }

    /* mode == 1: attend target KV + causal 7x7 in-block + sink_logits + sigmoid(gate) */
    uint qh = gl_WorkGroupID.x;
    uint s  = gl_WorkGroupID.y;
    if (qh >= pc.n_hq) return;
    uint kvh = qh / (pc.n_hq / pc.n_hkv);
    const float SCALE = 0.0625; /* 1 / sqrt(256) */

    F32Vec4Buf Q4  = F32Vec4Buf(pc.q_grp_bda + uint64_t((s * pc.n_hq + qh) * 256u) * 4ul);
    vec4 q_lo = Q4.d[2u * lane];
    vec4 q_hi = Q4.d[2u * lane + 1u];

    uint n_pre = pc.anc_pos;
    bool use_sel = (pc.sel_cells_bda != 0ul);
    if (use_sel && pc.sel_cnts_bda != 0ul) n_pre = U32Buf(pc.sel_cnts_bda).d[0];
    U32Buf SEL = U32Buf(pc.sel_cells_bda);

    float m_val = -3.402823466e+38;
    float l_sum = 0.0;
    vec4 acc_lo = vec4(0.0);
    vec4 acc_hi = vec4(0.0);

    for (uint ci = sg_id; ci < n_pre; ci += 4u) {
        uint cell = use_sel ? SEL.d[ci] : ci;
        vec4 k_lo, k_hi, v_lo, v_hi;
        if (KV_MODE == 0u) {
            load_kv8_f16(pc.k_tbl_bda, cell, kvh, lane, k_lo, k_hi);
            load_kv8_f16(pc.v_tbl_bda, cell, kvh, lane, v_lo, v_hi);
        } else {
            load_kv8_q8(pc.k_tbl_bda, cell, kvh, lane, k_lo, k_hi);
            load_kv8_q8(pc.v_tbl_bda, cell, kvh, lane, v_lo, v_hi);
        }
        float sc = subgroupAdd(dot(q_lo, k_lo) + dot(q_hi, k_hi)) * SCALE;
        float m_new = max(m_val, sc);
        float a0 = exp(m_val - m_new);
        float pj = exp(sc - m_new);
        acc_lo = acc_lo * a0 + pj * v_lo;
        acc_hi = acc_hi * a0 + pj * v_hi;
        l_sum  = l_sum * a0 + pj;
        m_val  = m_new;
    }

    s_acc_lo[sg_id][lane] = acc_lo;
    s_acc_hi[sg_id][lane] = acc_hi;
    if (lane == 0u) { s_m[sg_id] = m_val; s_l[sg_id] = l_sum; }
    barrier();

    if (sg_id != 0u) return;

    float m_pre = -3.402823466e+38;
    float l_pre = 0.0;
    vec4 o_pre_lo = vec4(0.0);
    vec4 o_pre_hi = vec4(0.0);
    for (uint g = 0u; g < 4u; ++g) {
        if (s_l[g] > 0.0) {
            float mg = s_m[g];
            float mn = max(m_pre, mg);
            float a0 = exp(m_pre - mn);
            float a1 = exp(mg - mn);
            o_pre_lo = o_pre_lo * a0 + s_acc_lo[g][lane] * a1;
            o_pre_hi = o_pre_hi * a0 + s_acc_hi[g][lane] * a1;
            l_pre = l_pre * a0 + s_l[g] * a1;
            m_pre = mn;
        }
    }
    float lse_pre = -1.0e30;
    if (l_pre > 0.0) {
        o_pre_lo /= l_pre;
        o_pre_hi /= l_pre;
        lse_pre = m_pre + log(l_pre);
    }

    /* Causal in-block attention j = 0..s */
    float m_blk = -3.402823466e+38;
    float l_blk = 0.0;
    vec4 o_blk_lo = vec4(0.0);
    vec4 o_blk_hi = vec4(0.0);
    for (uint j = 0u; j <= s; ++j) {
        F32Vec4Buf KB4 = F32Vec4Buf(pc.k_blk_bda + uint64_t((j * pc.n_hkv + kvh) * 256u) * 4ul);
        F32Vec4Buf VB4 = F32Vec4Buf(pc.v_blk_bda + uint64_t((j * pc.n_hkv + kvh) * 256u) * 4ul);
        vec4 kj_lo = KB4.d[2u * lane], kj_hi = KB4.d[2u * lane + 1u];
        vec4 vj_lo = VB4.d[2u * lane], vj_hi = VB4.d[2u * lane + 1u];
        float sc = subgroupAdd(dot(q_lo, kj_lo) + dot(q_hi, kj_hi)) * SCALE;
        float mn = max(m_blk, sc);
        float a0 = exp(m_blk - mn);
        float pj = exp(sc - mn);
        o_blk_lo = o_blk_lo * a0 + pj * vj_lo;
        o_blk_hi = o_blk_hi * a0 + pj * vj_hi;
        l_blk = l_blk * a0 + pj;
        m_blk = mn;
    }
    o_blk_lo /= l_blk;
    o_blk_hi /= l_blk;
    float lse_blk = m_blk + log(l_blk);

    float s_sink = F32Buf(pc.sink_bda).d[qh];
    float m_kv   = max(lse_pre, lse_blk);
    float lse_kv = (lse_pre > -1.0e20) ? (m_kv + log(exp(lse_pre - m_kv) + exp(lse_blk - m_kv))) : lse_blk;
    float p_sink = sc_sigmoid(s_sink - lse_kv);
    float m_all  = max(lse_kv, s_sink);
    float lse_all = m_all + log(exp(lse_kv - m_all) + exp(s_sink - m_all));
    float w_pre  = (lse_pre > -1.0e20) ? exp(lse_pre - lse_all) : 0.0;
    float w_blk  = exp(lse_blk - lse_all);

    F32Vec4Buf G4 = F32Vec4Buf(pc.q_raw_bda + uint64_t((s * pc.n_hq + qh) * 512u + 256u) * 4ul);
    vec4 g_lo = vec4(sc_sigmoid(G4.d[2u * lane].x), sc_sigmoid(G4.d[2u * lane].y), sc_sigmoid(G4.d[2u * lane].z), sc_sigmoid(G4.d[2u * lane].w));
    vec4 g_hi = vec4(sc_sigmoid(G4.d[2u * lane + 1u].x), sc_sigmoid(G4.d[2u * lane + 1u].y), sc_sigmoid(G4.d[2u * lane + 1u].z), sc_sigmoid(G4.d[2u * lane + 1u].w));

    F32Vec4Buf AO4 = F32Vec4Buf(pc.ao_out_bda + uint64_t((s * pc.n_hq + qh) * 256u) * 4ul);
    AO4.d[2u * lane]      = (w_pre * o_pre_lo + w_blk * o_blk_lo) * g_lo;
    AO4.d[2u * lane + 1u] = (w_pre * o_pre_hi + w_blk * o_blk_hi) * g_hi;

    if (lane == 0u) {
        F32Buf ST = F32Buf(pc.stats_out_bda + uint64_t(s * 2u * pc.n_hq) * 4ul);
        ST.d[qh]           = p_sink;
        ST.d[pc.n_hq + qh] = 2.0 * sc_sigmoid(0.2 * lse_kv) - 1.0;
    }
}
