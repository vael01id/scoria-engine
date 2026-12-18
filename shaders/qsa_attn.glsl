#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Sparse GQA Attention (16 Q heads, 2 KV heads, d = 256) over selected <= 2051 KV cells + * sigmoid(gate).
 * Supports M = 1..4 tokens, F16 (KV_MODE=0) / Q8_0 (KV_MODE=1), and P1 GQA-Grouped Flash-Decoding + Split-K:
 *   QSA_MODE = 0: Legacy 1 Q-head/WG (gx = n_heads_q, gy = M, gz = 1)
 *   QSA_MODE = 1: GQA-Grouped Flash-Decoding Pass 1 (gx = n_heads_kv, gy = M, gz = n_splits) -> 8x less KV BW!
 *   QSA_MODE = 2: Flash-Decoding Split-K Combine Pass 2 (gx = n_heads_q, gy = M, gz = 1)
 */
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint KV_MODE  = 0u; /* 0 = F16, 1 = Q8_0 */
layout(constant_id = 1) const uint QSA_MODE = 0u; /* 0 = legacy, 1 = GQA Flash-Dec, 2 = Split-K combine */

layout(push_constant) uniform Push {
    uint64_t q_bda;          /* F32 Q [M, n_heads_q, q_head_stride] */
    uint64_t gate_bda;       /* optional F32 gate [M, n_heads_q, gate_head_stride] (0 = skip sigmoid gate) */
    uint64_t k_cache_bda;    /* F16/Q8_0 K cache (or split_o BDA in QSA_MODE=2) */
    uint64_t v_cache_bda;    /* F16/Q8_0 V cache */
    uint64_t sel_cells_bda;  /* U32 [M, max_sel] (0 = dense 0..sel_count-1) */
    uint64_t sel_counts_bda; /* U32 [M] (0 = use dense_len) */
    uint64_t out_bda;        /* F32 [M, n_heads_q, 256] (or split_o BDA when QSA_MODE=1 & gz>1) */
    uint     n_heads_q;      /* 16 */
    uint     n_heads_kv;     /* 2 */
    uint     max_sel;        /* 2051 */
    uint     dense_len;      /* fallback count if sel_counts_bda == 0 (or n_splits in QSA_MODE=2) */
    uint     q_head_stride;  /* 256 (contiguous) or 512 (interleaved Q|gate) */
    uint     gate_head_stride; /* 256 or 512 */
    float    scale;          /* 1 / sqrt(256) = 0.0625 */
} pc;

const uint64_t SPLIT_ML_OFF = 1572864ul; /* 6 * 16 * 16 * 256 * 4 B = 1.5 MiB (SC_MAX_BATCH_GPU=6) */

shared float s_m1;
shared float s_l1;
shared vec4  s_acc_lo[32];
shared vec4  s_acc_hi[32];

struct BlockQ8_0V4 {
    float16_t d;
    u16vec4   qs[4];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) buffer BlockQ8_0V4Buf {
    BlockQ8_0V4 b[];
};

void load_kv8(uint64_t cache_bda, uint cell, uint kv_h, uint lane, out vec4 lo, out vec4 hi) {
    if (KV_MODE == 0u) {
        /* 1x 128-bit uvec4 load + unpackHalf2x16 -> 8 FP16 elements per lane */
        U32Vec4Buf B4 = U32Vec4Buf(cache_bda);
        uvec4 pk = B4.d[(cell * pc.n_heads_kv + kv_h) * 32u + lane];
        lo = vec4(unpackHalf2x16(pk.x), unpackHalf2x16(pk.y));
        hi = vec4(unpackHalf2x16(pk.z), unpackHalf2x16(pk.w));
    } else {
        /* 4 lanes per BlockQ8_0 (32 int8s): 1x u16vec4 + 1x f16 scale load per 8 elements */
        BlockQ8_0V4Buf B = BlockQ8_0V4Buf(cache_bda);
        uint blk  = (cell * pc.n_heads_kv + kv_h) * 8u + (lane >> 2u);
        float d   = float(B.b[blk].d);
        u16vec4 q = B.b[blk].qs[lane & 3u];
        uint w0   = uint(q.x) | (uint(q.y) << 16u);
        uint w1   = uint(q.z) | (uint(q.w) << 16u);
        lo = vec4(
            float(bitfieldExtract(int(w0),  0, 8)),
            float(bitfieldExtract(int(w0),  8, 8)),
            float(bitfieldExtract(int(w0), 16, 8)),
            float(bitfieldExtract(int(w0), 24, 8))
        ) * d;
        hi = vec4(
            float(bitfieldExtract(int(w1),  0, 8)),
            float(bitfieldExtract(int(w1),  8, 8)),
            float(bitfieldExtract(int(w1), 16, 8)),
            float(bitfieldExtract(int(w1), 24, 8))
        ) * d;
    }
}

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;

    if (QSA_MODE == 2u) {
        /* Flash-Decoding Split-K Combine (gx = n_heads_q, gy = M, gz = 1) */
        uint qh = gl_WorkGroupID.x;
        uint m  = gl_WorkGroupID.y;
        if (qh >= pc.n_heads_q) return;

        uint n_splits = pc.dense_len;
        F32Vec4Buf SO4 = F32Vec4Buf(pc.k_cache_bda);
        F32Buf     SML = F32Buf(pc.k_cache_bda + SPLIT_ML_OFF);
        uint base_sp   = (m * pc.n_heads_q + qh) * n_splits;

        float m_glob = -3.402823466e+38;
        for (uint sp = 0u; sp < n_splits; ++sp) {
            float ls = SML.d[(base_sp + sp) * 2u + 1u];
            if (ls > 0.0) m_glob = max(m_glob, SML.d[(base_sp + sp) * 2u]);
        }

        float l_glob = 0.0;
        vec4  acc4   = vec4(0.0);
        for (uint sp = 0u; sp < n_splits; ++sp) {
            float ms = SML.d[(base_sp + sp) * 2u];
            float ls = SML.d[(base_sp + sp) * 2u + 1u];
            if (ls > 0.0) {
                float w = exp(ms - m_glob);
                l_glob += ls * w;
                acc4   += SO4.d[(base_sp + sp) * 64u + tid] * w;
            }
        }
        vec4 out4 = (l_glob > 0.0) ? (acc4 / l_glob) : vec4(0.0);

        if (pc.gate_bda != 0ul) {
            F32Vec4Buf G4 = F32Vec4Buf(pc.gate_bda);
            uint g_idx = ((m * pc.n_heads_q + qh) * pc.gate_head_stride >> 2u) + tid;
            vec4 g = G4.d[g_idx];
            out4 *= vec4(sc_sigmoid(g.x), sc_sigmoid(g.y), sc_sigmoid(g.z), sc_sigmoid(g.w));
        }
        F32Vec4Buf OUT4 = F32Vec4Buf(pc.out_bda);
        OUT4.d[(m * pc.n_heads_q + qh) * 64u + tid] = out4;
        return;
    }

    if (QSA_MODE == 1u) {
        /* P6-1 Zero-Barrier Wave32 GQA Flash-Decoding Pass 1:
         * 2x Wave32/WG: sg0 owns Q-heads [0..gqa/2-1], sg1 owns Q-heads [gqa/2..gqa-1].
         * Each lane holds 8 dims (2x vec4) -> pure DPP subgroupAdd(), ZERO LDS barriers! */
        uint kv_h     = gl_WorkGroupID.x;
        uint m        = gl_WorkGroupID.y;
        uint sp       = gl_WorkGroupID.z;
        uint n_splits = gl_NumWorkGroups.z;
        if (kv_h >= pc.n_heads_kv) return;

        uint gqa      = pc.n_heads_q / pc.n_heads_kv; /* 8 on Qwen4 */
        uint gqa_half = (gqa + 1u) >> 1u;             /* 4 per Wave32 */
        uint g_off    = sg_id * gqa_half;
        uint g_cnt    = (g_off < gqa) ? min(gqa_half, gqa - g_off) : 0u;
        uint qh0      = kv_h * gqa + g_off;
        uint q_str4   = pc.q_head_stride >> 2u;

        F32Vec4Buf Q4 = F32Vec4Buf(pc.q_bda);
        vec4  q_lo[4], q_hi[4];
        vec4  acc_lo[4], acc_hi[4];
        float m_cur[4], l_cur[4];
        for (uint g = 0u; g < 4u; ++g) {
            if (g < g_cnt) {
                uint q_idx = (m * pc.n_heads_q + qh0 + g) * q_str4 + lane * 2u;
                q_lo[g] = Q4.d[q_idx];
                q_hi[g] = Q4.d[q_idx + 1u];
            } else {
                q_lo[g] = vec4(0.0);
                q_hi[g] = vec4(0.0);
            }
            m_cur[g]  = -3.402823466e+38;
            l_cur[g]  = 0.0;
            acc_lo[g] = vec4(0.0);
            acc_hi[g] = vec4(0.0);
        }

        uint n_sel   = (pc.sel_counts_bda != 0ul) ? U32Buf(pc.sel_counts_bda).d[m] : pc.dense_len;
        uint i_start = 0u;
        uint i_end   = n_sel;
        if (n_splits > 1u) {
            if (n_sel < 128u) {
                i_start = 0u;
                i_end   = (sp == 0u) ? n_sel : 0u;
            } else {
                uint chunk = (n_sel + n_splits - 1u) / n_splits;
                i_start = sp * chunk;
                i_end   = min(i_start + chunk, n_sel);
            }
        }

        U32Buf SEL    = U32Buf(pc.sel_cells_bda);
        uint sel_base = m * pc.max_sel;
        const float LOG2E = 1.4426950408889634;
        const float LN2   = 0.6931471805599453;
        float scale2 = pc.scale * LOG2E;

        for (uint i = i_start; i < i_end; ++i) {
            uint cell = (pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
            vec4 k_lo, k_hi, v_lo, v_hi;
            load_kv8(pc.k_cache_bda, cell, kv_h, lane, k_lo, k_hi);
            load_kv8(pc.v_cache_bda, cell, kv_h, lane, v_lo, v_hi);

            for (uint g = 0u; g < 4u; ++g) {
                if (g >= g_cnt) break;
                float score = subgroupAdd(dot(q_lo[g], k_lo) + dot(q_hi[g], k_hi)) * scale2;
                float m_new = max(m_cur[g], score);
                float alpha = (l_cur[g] > 0.0) ? exp2(m_cur[g] - m_new) : 0.0;
                float p     = exp2(score - m_new);
                l_cur[g]    = l_cur[g] * alpha + p;
                acc_lo[g]   = acc_lo[g] * alpha + p * v_lo;
                acc_hi[g]   = acc_hi[g] * alpha + p * v_hi;
                m_cur[g]    = m_new;
            }
        }

        if (n_splits > 1u) {
            F32Vec4Buf SO4 = F32Vec4Buf(pc.out_bda);
            F32Buf     SML = F32Buf(pc.out_bda + SPLIT_ML_OFF);
            for (uint g = 0u; g < 4u; ++g) {
                if (g >= g_cnt) break;
                uint slot = (m * pc.n_heads_q + qh0 + g) * n_splits + sp;
                SO4.d[slot * 64u + lane * 2u]      = acc_lo[g];
                SO4.d[slot * 64u + lane * 2u + 1u] = acc_hi[g];
                if (lane == 0u) {
                    SML.d[slot * 2u]      = (l_cur[g] > 0.0) ? (m_cur[g] * LN2) : m_cur[g];
                    SML.d[slot * 2u + 1u] = l_cur[g];
                }
            }
        } else {
            F32Vec4Buf OUT4 = F32Vec4Buf(pc.out_bda);
            F32Vec4Buf G4   = F32Vec4Buf(pc.gate_bda);
            uint g_str4 = pc.gate_head_stride >> 2u;
            for (uint g = 0u; g < 4u; ++g) {
                if (g >= g_cnt) break;
                float inv_l = (l_cur[g] > 0.0) ? (1.0 / l_cur[g]) : 0.0;
                vec4 out_lo = acc_lo[g] * inv_l;
                vec4 out_hi = acc_hi[g] * inv_l;
                if (pc.gate_bda != 0ul) {
                    uint g_idx = (m * pc.n_heads_q + qh0 + g) * g_str4 + lane * 2u;
                    vec4 gl = G4.d[g_idx];
                    vec4 gh = G4.d[g_idx + 1u];
                    out_lo *= vec4(sc_sigmoid(gl.x), sc_sigmoid(gl.y), sc_sigmoid(gl.z), sc_sigmoid(gl.w));
                    out_hi *= vec4(sc_sigmoid(gh.x), sc_sigmoid(gh.y), sc_sigmoid(gh.z), sc_sigmoid(gh.w));
                }
                uint o_idx = (m * pc.n_heads_q + qh0 + g) * 64u + lane * 2u;
                OUT4.d[o_idx]      = out_lo;
                OUT4.d[o_idx + 1u] = out_hi;
            }
        }
        return;
    }

    /* QSA_MODE == 0: P6-1 Zero-Barrier Wave32 1 Q-head/WG (sg0 = even cells, sg1 = odd cells, 1 merge at end) */
    uint qh = gl_WorkGroupID.x;
    uint m  = gl_WorkGroupID.y;
    if (qh >= pc.n_heads_q) return;

    uint kv_h   = qh / (pc.n_heads_q / pc.n_heads_kv);
    uint q_idx  = (m * pc.n_heads_q + qh) * (pc.q_head_stride >> 2u) + lane * 2u;
    F32Vec4Buf Q4 = F32Vec4Buf(pc.q_bda);
    vec4 q_lo = Q4.d[q_idx];
    vec4 q_hi = Q4.d[q_idx + 1u];

    uint n_sel    = (pc.sel_counts_bda != 0ul) ? U32Buf(pc.sel_counts_bda).d[m] : pc.dense_len;
    U32Buf SEL    = U32Buf(pc.sel_cells_bda);
    uint sel_base = m * pc.max_sel;

    float m_cur  = -3.402823466e+38;
    float l_cur  = 0.0;
    vec4  acc_lo = vec4(0.0);
    vec4  acc_hi = vec4(0.0);

    for (uint i = sg_id; i < n_sel; i += 2u) {
        uint cell = (pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
        vec4 k_lo, k_hi, v_lo, v_hi;
        load_kv8(pc.k_cache_bda, cell, kv_h, lane, k_lo, k_hi);
        load_kv8(pc.v_cache_bda, cell, kv_h, lane, v_lo, v_hi);

        float score = subgroupAdd(dot(q_lo, k_lo) + dot(q_hi, k_hi)) * pc.scale;
        float m_new = max(m_cur, score);
        float alpha = (l_cur > 0.0) ? exp(m_cur - m_new) : 0.0;
        float p     = exp(score - m_new);
        l_cur       = l_cur * alpha + p;
        acc_lo      = acc_lo * alpha + p * v_lo;
        acc_hi      = acc_hi * alpha + p * v_hi;
        m_cur       = m_new;
    }

    if (sg_id == 1u) {
        s_acc_lo[lane] = acc_lo;
        s_acc_hi[lane] = acc_hi;
        if (lane == 0u) { s_m1 = m_cur; s_l1 = l_cur; }
    }
    barrier();

    if (sg_id == 0u) {
        if (s_l1 > 0.0) {
            if (l_cur > 0.0) {
                float m_glob = max(m_cur, s_m1);
                float w0 = exp(m_cur - m_glob);
                float w1 = exp(s_m1  - m_glob);
                acc_lo = acc_lo * w0 + s_acc_lo[lane] * w1;
                acc_hi = acc_hi * w0 + s_acc_hi[lane] * w1;
                l_cur  = l_cur * w0 + s_l1 * w1;
            } else {
                acc_lo = s_acc_lo[lane];
                acc_hi = s_acc_hi[lane];
                l_cur  = s_l1;
            }
        }
        float inv_l = (l_cur > 0.0) ? (1.0 / l_cur) : 0.0;
        vec4 out_lo = acc_lo * inv_l;
        vec4 out_hi = acc_hi * inv_l;

        if (pc.gate_bda != 0ul) {
            F32Vec4Buf G4 = F32Vec4Buf(pc.gate_bda);
            uint g_idx = (m * pc.n_heads_q + qh) * (pc.gate_head_stride >> 2u) + lane * 2u;
            vec4 gl = G4.d[g_idx];
            vec4 gh = G4.d[g_idx + 1u];
            out_lo *= vec4(sc_sigmoid(gl.x), sc_sigmoid(gl.y), sc_sigmoid(gl.z), sc_sigmoid(gl.w));
            out_hi *= vec4(sc_sigmoid(gh.x), sc_sigmoid(gh.y), sc_sigmoid(gh.z), sc_sigmoid(gh.w));
        }
        F32Vec4Buf OUT4 = F32Vec4Buf(pc.out_bda);
        uint o_idx = (m * pc.n_heads_q + qh) * 64u + lane * 2u;
        OUT4.d[o_idx]      = out_lo;
        OUT4.d[o_idx + 1u] = out_hi;
    }
}
