#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Sparse GQA Attention (16 Q heads, 2 KV heads, d = 256) over selected <= 2051 KV cells + * sigmoid(gate).
 * Supports M = 1..4 tokens and both F16 (KV_MODE=0) and Q8_0 (KV_MODE=1) KV caches!
 * Dispatch: gx = n_heads_q (16), gy = M (1..4), gz = 1. Works cleanly with Wave32 or Wave64. */
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint KV_MODE = 0u; /* 0 = F16, 1 = Q8_0 */

layout(push_constant) uniform Push {
    uint64_t q_bda;          /* F32 Q [M, n_heads_q, q_head_stride] */
    uint64_t gate_bda;       /* optional F32 gate [M, n_heads_q, gate_head_stride] (0 = skip sigmoid gate) */
    uint64_t k_cache_bda;    /* F16 [n_kv, n_heads_kv, 256] or BlockQ8_0 [n_kv, n_heads_kv, 8] */
    uint64_t v_cache_bda;    /* F16 [n_kv, n_heads_kv, 256] or BlockQ8_0 [n_kv, n_heads_kv, 8] */
    uint64_t sel_cells_bda;  /* U32 [M, max_sel] (0 = dense 0..sel_count-1) */
    uint64_t sel_counts_bda; /* U32 [M] (0 = use dense_len) */
    uint64_t out_bda;        /* F32 [M, n_heads_q, 256] */
    uint     n_heads_q;      /* 16 */
    uint     n_heads_kv;     /* 2 */
    uint     max_sel;        /* 2051 */
    uint     dense_len;      /* fallback count if sel_counts_bda == 0 */
    uint     q_head_stride;  /* 256 (contiguous) or 512 (interleaved Q|gate) */
    uint     gate_head_stride; /* 256 or 512 */
    float    scale;          /* 1 / sqrt(256) = 0.0625 */
} pc;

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
        F16Buf B = F16Buf(cache_bda);
        uint off = (cell * pc.n_heads_kv + kv_h) * 256u + tid * 4u;
        return vec4(float(B.d[off]), float(B.d[off + 1u]), float(B.d[off + 2u]), float(B.d[off + 3u]));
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
    uint qh  = gl_WorkGroupID.x;
    uint m   = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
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
