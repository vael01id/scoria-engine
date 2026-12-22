#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Sparse GQA Attention (16 Q heads, 2 KV heads, d = 256) over selected <= 2051 KV cells + * sigmoid(gate).
 * Supports M = 1..4 tokens, F16 (KV_MODE=0) / 16B-aligned SoA Q8_0 (KV_MODE=1), and GQA-Grouped Flash-Decoding + Split-K:
 *   QSA_MODE = 0: 1 Q-head/WG, 4x Wave32 cell-striped (gx = n_heads_q, gy = M, gz = 1)
 *   QSA_MODE = 1: GQA-Grouped Flash-Decoding Pass 1, 4x Wave32 (2 Q-heads/Wave32, zero arrays, ~50 VGPRs, 4+ waves/SIMD!)
 *   QSA_MODE = 2: Flash-Decoding Split-K Combine Pass 2 (gx = n_heads_q, gy = M, gz = 1)
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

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

/* 16B-aligned Coalesced SoA Q8_0 KV Head (272 B = 17 x 16B: 1x global_load_dwordx2 per lane!) */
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
    uvec4 pk = B4.d[((cell & 4095u) * pc.n_heads_kv + kv_h) * 32u + lane];
    lo = vec4(unpackHalf2x16(pk.x), unpackHalf2x16(pk.y));
    hi = vec4(unpackHalf2x16(pk.z), unpackHalf2x16(pk.w));
}

void load_kv8_q8_raw(uint64_t tbl_bda, uint cell, uint kv_h, uint lane, out uvec2 pk, out float d) {
    KvHeadQ8SoABuf H = KvHeadQ8SoABuf(U64Buf(tbl_bda).d[cell >> 12u]);
    uint idx = (cell & 4095u) * pc.n_heads_kv + kv_h;
    d  = float(H.h[idx].d[lane >> 2u]);
    pk = H.h[idx].qs[lane];
}

void unpack_i8x8(uvec2 pk, out vec4 lo, out vec4 hi) {
    lo = vec4(
        float(bitfieldExtract(int(pk.x),  0, 8)),
        float(bitfieldExtract(int(pk.x),  8, 8)),
        float(bitfieldExtract(int(pk.x), 16, 8)),
        float(bitfieldExtract(int(pk.x), 24, 8))
    );
    hi = vec4(
        float(bitfieldExtract(int(pk.y),  0, 8)),
        float(bitfieldExtract(int(pk.y),  8, 8)),
        float(bitfieldExtract(int(pk.y), 16, 8)),
        float(bitfieldExtract(int(pk.y), 24, 8))
    );
}

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;
    uint lane  = gl_SubgroupInvocationID;

    if (QSA_MODE == 2u) {
        /* Flash-Decoding Split-K Combine (gx = n_heads_q, gy = M, gz = 1) */
        uint qh = gl_WorkGroupID.x;
        uint m  = gl_WorkGroupID.y;
        if (qh >= pc.n_heads_q || tid >= 64u) return;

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
        /* P6-2 High-Occupancy 4x Wave32 GQA Flash-Decoding Pass 1 (ZERO local arrays, ~50 VGPRs!):
         * 4x Wave32/WG share L0/L1 K/V cache lines; each Wave32 owns 2 Q-heads (8 dims/lane).
         * Pure DPP subgroupAdd(), ZERO LDS barriers, ZERO VGPR scratch spill! */
        uint kv_h     = gl_WorkGroupID.x;
        uint m        = gl_WorkGroupID.y;
        uint sp       = gl_WorkGroupID.z;
        uint n_splits = gl_NumWorkGroups.z;
        if (kv_h >= pc.n_heads_kv) return;

        uint gqa    = pc.n_heads_q / pc.n_heads_kv; /* 8 on Qwen4 */
        uint g0     = sg_id * 2u;
        uint g1     = g0 + 1u;
        bool has0   = (g0 < gqa);
        bool has1   = (g1 < gqa);
        uint qh0    = kv_h * gqa + g0;
        uint q_str4 = pc.q_head_stride >> 2u;

        const float LOG2E = 1.4426950408889634;
        const float LN2   = 0.6931471805599453;
        float scale2 = pc.scale * LOG2E;

        F32Vec4Buf Q4 = F32Vec4Buf(pc.q_bda);
        vec4 q0_lo = vec4(0.0), q0_hi = vec4(0.0);
        vec4 q1_lo = vec4(0.0), q1_hi = vec4(0.0);
        if (has0) {
            uint qi0 = (m * pc.n_heads_q + qh0) * q_str4 + lane * 2u;
            q0_lo = Q4.d[qi0];
            q0_hi = Q4.d[qi0 + 1u];
        }
        if (has1) {
            uint qi1 = (m * pc.n_heads_q + qh0 + 1u) * q_str4 + lane * 2u;
            q1_lo = Q4.d[qi1];
            q1_hi = Q4.d[qi1 + 1u];
        }

        vec4  a0_lo = vec4(0.0), a0_hi = vec4(0.0);
        vec4  a1_lo = vec4(0.0), a1_hi = vec4(0.0);
        float m0 = -3.402823466e+38, l0 = 0.0;
        float m1 = -3.402823466e+38, l1 = 0.0;

        bool tree_mode = (pc.max_sel == 0x80000000u) && (pc.sel_counts_bda == 0ul);
        uint tree_mask = tree_mode ? uint((pc.sel_cells_bda >> (m * 8u)) & 0xFFul) : 0xFFu;
        uint n_sel     = tree_mode ? (pc.dense_len + gl_NumWorkGroups.y)
                       : ((pc.sel_counts_bda != 0ul) ? U32Buf(pc.sel_counts_bda).d[m]
                       : ((pc.max_sel == 0u) ? (pc.dense_len + m) : pc.dense_len));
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

        if (KV_MODE == 1u) {
            for (uint i = i_start; i < i_end; ++i) {
                if (tree_mode && i >= pc.dense_len && (((tree_mask >> (i - pc.dense_len)) & 1u) == 0u)) continue;
                uint cell = (!tree_mode && pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
                uvec2 qk, qv;
                float dk, dv;
                load_kv8_q8_raw(pc.k_cache_bda, cell, kv_h, lane, qk, dk);
                load_kv8_q8_raw(pc.v_cache_bda, cell, kv_h, lane, qv, dv);

                vec4 kv_lo, kv_hi;
                unpack_i8x8(qk, kv_lo, kv_hi);
                float s0 = subgroupAdd((dot(q0_lo, kv_lo) + dot(q0_hi, kv_hi)) * dk) * scale2;
                float s1 = subgroupAdd((dot(q1_lo, kv_lo) + dot(q1_hi, kv_hi)) * dk) * scale2;

                unpack_i8x8(qv, kv_lo, kv_hi);

                float mn0 = max(m0, s0);
                float al0 = (l0 > 0.0) ? exp2(m0 - mn0) : 0.0;
                float p0  = exp2(s0 - mn0);
                float pv0 = p0 * dv;
                l0    = l0 * al0 + p0;
                a0_lo = a0_lo * al0 + pv0 * kv_lo;
                a0_hi = a0_hi * al0 + pv0 * kv_hi;
                m0    = mn0;

                float mn1 = max(m1, s1);
                float al1 = (l1 > 0.0) ? exp2(m1 - mn1) : 0.0;
                float p1  = exp2(s1 - mn1);
                float pv1 = p1 * dv;
                l1    = l1 * al1 + p1;
                a1_lo = a1_lo * al1 + pv1 * kv_lo;
                a1_hi = a1_hi * al1 + pv1 * kv_hi;
                m1    = mn1;
            }
        } else {
            for (uint i = i_start; i < i_end; ++i) {
                if (tree_mode && i >= pc.dense_len && (((tree_mask >> (i - pc.dense_len)) & 1u) == 0u)) continue;
                uint cell = (!tree_mode && pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
                vec4 k_lo, k_hi, v_lo, v_hi;
                load_kv8_f16(pc.k_cache_bda, cell, kv_h, lane, k_lo, k_hi);
                load_kv8_f16(pc.v_cache_bda, cell, kv_h, lane, v_lo, v_hi);

                float s0  = subgroupAdd(dot(q0_lo, k_lo) + dot(q0_hi, k_hi)) * scale2;
                float mn0 = max(m0, s0);
                float al0 = (l0 > 0.0) ? exp2(m0 - mn0) : 0.0;
                float p0  = exp2(s0 - mn0);
                l0    = l0 * al0 + p0;
                a0_lo = a0_lo * al0 + p0 * v_lo;
                a0_hi = a0_hi * al0 + p0 * v_hi;
                m0    = mn0;

                float s1  = subgroupAdd(dot(q1_lo, k_lo) + dot(q1_hi, k_hi)) * scale2;
                float mn1 = max(m1, s1);
                float al1 = (l1 > 0.0) ? exp2(m1 - mn1) : 0.0;
                float p1  = exp2(s1 - mn1);
                l1    = l1 * al1 + p1;
                a1_lo = a1_lo * al1 + p1 * v_lo;
                a1_hi = a1_hi * al1 + p1 * v_hi;
                m1    = mn1;
            }
        }

        if (n_splits > 1u) {
            F32Vec4Buf SO4 = F32Vec4Buf(pc.out_bda);
            F32Buf     SML = F32Buf(pc.out_bda + SPLIT_ML_OFF);
            if (has0) {
                uint slot0 = (m * pc.n_heads_q + qh0) * n_splits + sp;
                SO4.d[slot0 * 64u + lane * 2u]      = a0_lo;
                SO4.d[slot0 * 64u + lane * 2u + 1u] = a0_hi;
                if (lane == 0u) {
                    SML.d[slot0 * 2u]      = (l0 > 0.0) ? (m0 * LN2) : m0;
                    SML.d[slot0 * 2u + 1u] = l0;
                }
            }
            if (has1) {
                uint slot1 = (m * pc.n_heads_q + qh0 + 1u) * n_splits + sp;
                SO4.d[slot1 * 64u + lane * 2u]      = a1_lo;
                SO4.d[slot1 * 64u + lane * 2u + 1u] = a1_hi;
                if (lane == 0u) {
                    SML.d[slot1 * 2u]      = (l1 > 0.0) ? (m1 * LN2) : m1;
                    SML.d[slot1 * 2u + 1u] = l1;
                }
            }
        } else {
            F32Vec4Buf OUT4 = F32Vec4Buf(pc.out_bda);
            F32Vec4Buf G4   = F32Vec4Buf(pc.gate_bda);
            uint g_str4 = pc.gate_head_stride >> 2u;
            if (has0) {
                float inv0 = (l0 > 0.0) ? (1.0 / l0) : 0.0;
                vec4 o0_lo = a0_lo * inv0;
                vec4 o0_hi = a0_hi * inv0;
                if (pc.gate_bda != 0ul) {
                    uint gi0 = (m * pc.n_heads_q + qh0) * g_str4 + lane * 2u;
                    vec4 gl = G4.d[gi0], gh = G4.d[gi0 + 1u];
                    o0_lo *= vec4(sc_sigmoid(gl.x), sc_sigmoid(gl.y), sc_sigmoid(gl.z), sc_sigmoid(gl.w));
                    o0_hi *= vec4(sc_sigmoid(gh.x), sc_sigmoid(gh.y), sc_sigmoid(gh.z), sc_sigmoid(gh.w));
                }
                uint oi0 = (m * pc.n_heads_q + qh0) * 64u + lane * 2u;
                OUT4.d[oi0] = o0_lo; OUT4.d[oi0 + 1u] = o0_hi;
            }
            if (has1) {
                float inv1 = (l1 > 0.0) ? (1.0 / l1) : 0.0;
                vec4 o1_lo = a1_lo * inv1;
                vec4 o1_hi = a1_hi * inv1;
                if (pc.gate_bda != 0ul) {
                    uint gi1 = (m * pc.n_heads_q + qh0 + 1u) * g_str4 + lane * 2u;
                    vec4 gl = G4.d[gi1], gh = G4.d[gi1 + 1u];
                    o1_lo *= vec4(sc_sigmoid(gl.x), sc_sigmoid(gl.y), sc_sigmoid(gl.z), sc_sigmoid(gl.w));
                    o1_hi *= vec4(sc_sigmoid(gh.x), sc_sigmoid(gh.y), sc_sigmoid(gh.z), sc_sigmoid(gh.w));
                }
                uint oi1 = (m * pc.n_heads_q + qh0 + 1u) * 64u + lane * 2u;
                OUT4.d[oi1] = o1_lo; OUT4.d[oi1 + 1u] = o1_hi;
            }
        }
        return;
    }

    /* QSA_MODE == 0: 2x Wave32 1 Q-head/WG (bit-exact reduction order with baseline, 16B SoA Q8_0 KV) */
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

    if (sg_id < 2u) {
        if (KV_MODE == 1u) {
            for (uint i = sg_id; i < n_sel; i += 2u) {
                uint cell = (pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
                uvec2 qk, qv;
                float dk, dv;
                load_kv8_q8_raw(pc.k_cache_bda, cell, kv_h, lane, qk, dk);
                load_kv8_q8_raw(pc.v_cache_bda, cell, kv_h, lane, qv, dv);

                vec4 k_lo, k_hi, v_lo, v_hi;
                unpack_i8x8(qk, k_lo, k_hi);
                k_lo *= dk; k_hi *= dk;
                unpack_i8x8(qv, v_lo, v_hi);
                v_lo *= dv; v_hi *= dv;

                float score = subgroupAdd(dot(q_lo, k_lo) + dot(q_hi, k_hi)) * pc.scale;
                float m_new = max(m_cur, score);
                float alpha = (l_cur > 0.0) ? exp(m_cur - m_new) : 0.0;
                float p     = exp(score - m_new);
                l_cur       = l_cur * alpha + p;
                acc_lo      = acc_lo * alpha + p * v_lo;
                acc_hi      = acc_hi * alpha + p * v_hi;
                m_cur       = m_new;
            }
        } else {
            for (uint i = sg_id; i < n_sel; i += 2u) {
                uint cell = (pc.sel_cells_bda != 0ul) ? SEL.d[sel_base + i] : i;
                vec4 k_lo, k_hi, v_lo, v_hi;
                load_kv8_f16(pc.k_cache_bda, cell, kv_h, lane, k_lo, k_hi);
                load_kv8_f16(pc.v_cache_bda, cell, kv_h, lane, v_lo, v_hi);

                float score = subgroupAdd(dot(q_lo, k_lo) + dot(q_hi, k_hi)) * pc.scale;
                float m_new = max(m_cur, score);
                float alpha = (l_cur > 0.0) ? exp(m_cur - m_new) : 0.0;
                float p     = exp(score - m_new);
                l_cur       = l_cur * alpha + p;
                acc_lo      = acc_lo * alpha + p * v_lo;
                acc_hi      = acc_hi * alpha + p * v_hi;
                m_cur       = m_new;
            }
        }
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
                l_cur  = l_cur  * w0 + s_l1 * w1;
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
