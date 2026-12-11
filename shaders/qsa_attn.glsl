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

shared float s_sg[4];

float wg_sum_64(float v) {
    float sg = subgroupAdd(v);
    if (gl_NumSubgroups == 1u) return sg;
    if (subgroupElect()) s_sg[gl_SubgroupID] = sg;
    barrier();
    float tot = s_sg[0] + s_sg[1];
    barrier();
    return tot;
}

vec4 load_kv4(uint64_t cache_bda, uint cell, uint kv_h, uint tid) {
    if (KV_MODE == 0u) {
        /* 1x 64-bit uvec2 load + unpackHalf2x16 (replaces 4x scalar float16_t loads!) */
        U32Vec2Buf B2 = U32Vec2Buf(cache_bda);
        uvec2 pk = B2.d[(cell * pc.n_heads_kv + kv_h) * 64u + tid];
        return vec4(unpackHalf2x16(pk.x), unpackHalf2x16(pk.y));
    } else {
        BlockQ8_0Buf B = BlockQ8_0Buf(cache_bda);
        uint blk = (cell * pc.n_heads_kv + kv_h) * 8u + (tid >> 3u);
        uint u   = tid & 7u;
        float d  = float(B.b[blk].d);
        uint w   = uint(B.b[blk].qs[2u * u]) | (uint(B.b[blk].qs[2u * u + 1u]) << 16u);
        return vec4(
            float(bitfieldExtract(int(w),  0, 8)),
            float(bitfieldExtract(int(w),  8, 8)),
            float(bitfieldExtract(int(w), 16, 8)),
            float(bitfieldExtract(int(w), 24, 8))
        ) * d;
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x;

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
        /* GQA-Grouped Flash-Decoding Pass 1 (gx = n_heads_kv, gy = M, gz = n_splits): 8 Q-heads share 1 K/V load! */
        uint kv_h     = gl_WorkGroupID.x;
        uint m        = gl_WorkGroupID.y;
        uint sp       = gl_WorkGroupID.z;
        uint n_splits = gl_NumWorkGroups.z;
        if (kv_h >= pc.n_heads_kv) return;

        uint gqa = pc.n_heads_q / pc.n_heads_kv; /* 8 on Qwen4 */
        uint qh0 = kv_h * gqa;

        F32Vec4Buf Q4 = F32Vec4Buf(pc.q_bda);
        vec4  q4[8];
        float m_cur[8];
        float l_cur[8];
        vec4  acc4[8];
        for (uint g = 0u; g < 8u; ++g) {
            if (g < gqa) {
                uint q_idx = ((m * pc.n_heads_q + qh0 + g) * pc.q_head_stride >> 2u) + tid;
                q4[g] = Q4.d[q_idx];
            } else {
                q4[g] = vec4(0.0);
            }
            m_cur[g] = -3.402823466e+38;
            l_cur[g] = 0.0;
            acc4[g]  = vec4(0.0);
        }

        uint n_sel = (pc.sel_counts_bda != 0ul) ? U32Buf(pc.sel_counts_bda).d[m] : pc.dense_len;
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

        U32Buf SEL = U32Buf(pc.sel_cells_bda);
        uint sel_base = m * pc.max_sel;

        for (uint i = i_start; i < i_end; ++i) {
            uint cell = (pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
            vec4 k4   = load_kv4(pc.k_cache_bda, cell, kv_h, tid);
            vec4 v4   = load_kv4(pc.v_cache_bda, cell, kv_h, tid);

            for (uint g = 0u; g < 8u; ++g) {
                if (g >= gqa) break;
                float score = wg_sum_64(dot(q4[g], k4)) * pc.scale;
                float m_new = max(m_cur[g], score);
                float alpha = (l_cur[g] > 0.0) ? exp(m_cur[g] - m_new) : 0.0;
                float p     = exp(score - m_new);
                l_cur[g]    = l_cur[g] * alpha + p;
                acc4[g]     = acc4[g] * alpha + p * v4;
                m_cur[g]    = m_new;
            }
        }

        if (n_splits > 1u) {
            F32Vec4Buf SO4 = F32Vec4Buf(pc.out_bda);
            F32Buf     SML = F32Buf(pc.out_bda + SPLIT_ML_OFF);
            for (uint g = 0u; g < 8u; ++g) {
                if (g >= gqa) break;
                uint slot = (m * pc.n_heads_q + qh0 + g) * n_splits + sp;
                SO4.d[slot * 64u + tid] = acc4[g];
                if (tid == 0u) {
                    SML.d[slot * 2u]      = m_cur[g];
                    SML.d[slot * 2u + 1u] = l_cur[g];
                }
            }
        } else {
            F32Vec4Buf OUT4 = F32Vec4Buf(pc.out_bda);
            F32Vec4Buf G4   = F32Vec4Buf(pc.gate_bda);
            for (uint g = 0u; g < 8u; ++g) {
                if (g >= gqa) break;
                vec4 out4 = (l_cur[g] > 0.0) ? (acc4[g] / l_cur[g]) : vec4(0.0);
                if (pc.gate_bda != 0ul) {
                    uint g_idx = ((m * pc.n_heads_q + qh0 + g) * pc.gate_head_stride >> 2u) + tid;
                    vec4 gv = G4.d[g_idx];
                    out4 *= vec4(sc_sigmoid(gv.x), sc_sigmoid(gv.y), sc_sigmoid(gv.z), sc_sigmoid(gv.w));
                }
                OUT4.d[(m * pc.n_heads_q + qh0 + g) * 64u + tid] = out4;
            }
        }
        return;
    }

    /* QSA_MODE == 0: Legacy 1 Q-head/WG path */
    uint qh = gl_WorkGroupID.x;
    uint m  = gl_WorkGroupID.y;
    if (qh >= pc.n_heads_q) return;

    uint kv_h = qh / (pc.n_heads_q / pc.n_heads_kv);

    F32Buf Q   = F32Buf(pc.q_bda);
    F32Buf OUT = F32Buf(pc.out_bda);

    uint q_off = (m * pc.n_heads_q + qh) * pc.q_head_stride + tid * 4u;
    vec4 q4 = vec4(Q.d[q_off], Q.d[q_off + 1u], Q.d[q_off + 2u], Q.d[q_off + 3u]);

    uint n_sel = (pc.sel_counts_bda != 0ul) ? U32Buf(pc.sel_counts_bda).d[m] : pc.dense_len;
    U32Buf SEL = U32Buf(pc.sel_cells_bda);
    uint sel_base = m * pc.max_sel;

    float m_cur = -3.402823466e+38;
    float l_cur = 0.0;
    vec4  acc4  = vec4(0.0);

    for (uint i = 0u; i < n_sel; ++i) {
        uint cell = (pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
        vec4 k4 = load_kv4(pc.k_cache_bda, cell, kv_h, tid);
        vec4 v4 = load_kv4(pc.v_cache_bda, cell, kv_h, tid);

        float score = wg_sum_64(dot(q4, k4)) * pc.scale;
        float m_new = max(m_cur, score);
        float alpha = (l_cur > 0.0) ? exp(m_cur - m_new) : 0.0;
        float p     = exp(score - m_new);
        l_cur       = l_cur * alpha + p;
        acc4        = acc4 * alpha + p * v4;
        m_cur       = m_new;
    }

    vec4 out4 = (l_cur > 0.0) ? (acc4 / l_cur) : vec4(0.0);

    if (pc.gate_bda != 0ul) {
        F32Buf G = F32Buf(pc.gate_bda);
        uint g_off = (m * pc.n_heads_q + qh) * pc.gate_head_stride + tid * 4u;
        vec4 g4 = vec4(
            sc_sigmoid(G.d[g_off]),
            sc_sigmoid(G.d[g_off + 1u]),
            sc_sigmoid(G.d[g_off + 2u]),
            sc_sigmoid(G.d[g_off + 3u])
        );
        out4 *= g4;
    }

    uint o_off = (m * pc.n_heads_q + qh) * 256u + tid * 4u;
    OUT.d[o_off + 0u] = out4.x;
    OUT.d[o_off + 1u] = out4.y;
    OUT.d[o_off + 2u] = out4.z;
    OUT.d[o_off + 3u] = out4.w;
}
