#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DFlash2 QK-norm + NeoX RoPE + sliding-window F16 KV ring & causal GQA attention.
 * Requires head_dim == 128 (matches Qwen4-35B-A3B-Dflash2: 16Q / 2KV / head_dim=128).
 *   mode = 0: Per-head RMSNorm + full NeoX RoPE (+ optional F16 KV cache ring write)
 *             in_bda:       F32 [M, n_heads, 128]
 *             aux0_bda:     F32 norm weight [128]
 *             aux1_bda:     F32 inv_freq [64] (precomputed in FP64 on host)
 *             out_bda:      F32 [M, n_heads, 128] (may be 0 when writing cache only)
 *             kv_cache_bda: F16 [window, n_heads, 128] (optional, 0 = skip)
 *             Dispatch: gx = n_heads, gy = M, gz = 1
 *   mode = 1: Store V F32 [M, n_kv, 128] into F16 ring cache [window, n_kv, 128]
 *             Dispatch: gx = n_kv, gy = M, gz = 1
 *   mode = 2: Causal sliding-window GQA attention over [cache | block_kv]
 *             in_bda:       F32 Q [M, n_q, 128]
 *             aux0_bda:     F32 K_blk [M, n_kv, 128]
 *             aux1_bda:     F32 V_blk [M, n_kv, 128]
 *             kv_cache_bda: F16 K_cache [window, n_kv, 128]
 *             vc_cache_bda: F16 V_cache [window, n_kv, 128]
 *             out_bda:      F32 O [M, n_q, 128]
 *             Dispatch: gx = n_q, gy = M, gz = 1
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t in_bda;
    uint64_t aux0_bda;
    uint64_t aux1_bda;
    uint64_t out_bda;
    uint64_t kv_cache_bda;
    uint64_t vc_cache_bda;
    uint     n_q;
    uint     n_kv;
    uint     head_dim; /* 128 */
    uint     window;   /* 2048 */
    uint     M;
    uint     pos0;
    uint     mode;     /* 0, 1, 2 */
    float    eps;      /* 1e-6 */
    float    scale;    /* 1 / sqrt(128) */
    uint     pad;
} pc;

shared float s_sg[8];
shared float s_head[128];

float wg_sum_128(float v) {
    float sg = subgroupAdd(v);
    if (subgroupElect()) s_sg[gl_SubgroupID] = sg;
    barrier();
    float tot = 0.0;
    for (uint k = 0u; k < gl_NumSubgroups; ++k) {
        tot += s_sg[k];
    }
    barrier();
    return tot;
}

void cw_sincos(float ang, out float out_c, out float out_s) {
    float k = round(ang * 0.15915494309189533577);
    float r = fma(-k, 6.28125, ang);
    r       = fma(-k, 0.0019352436065673828, r);
    r       = fma(-k, 6.35730190941e-8, r);
    out_c   = cos(r);
    out_s   = sin(r);
}

void main() {
    uint h   = gl_WorkGroupID.x;
    uint m   = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint D_h = pc.head_dim;
    if (m >= pc.M || tid >= D_h) return;

    if (pc.mode == 0u) {
        uint n_heads = pc.n_q;
        if (h >= n_heads) return;
        F32Buf IN  = F32Buf(pc.in_bda);
        F32Buf W   = F32Buf(pc.aux0_bda);
        F32Buf IFQ = F32Buf(pc.aux1_bda);

        uint base = (m * n_heads + h) * D_h;
        float v = IN.d[base + tid];
        float inv_rms = inversesqrt(wg_sum_128(v * v) / float(D_h) + pc.eps);
        s_head[tid] = v * inv_rms * W.d[tid];
        barrier();

        uint half_d = D_h >> 1u;
        uint pos = pc.pos0 + m;
        float out_v;
        if (tid < half_d) {
            float c, s;
            cw_sincos(float(pos) * IFQ.d[tid], c, s);
            out_v = s_head[tid] * c - s_head[tid + half_d] * s;
        } else {
            uint ic = tid - half_d;
            float c, s;
            cw_sincos(float(pos) * IFQ.d[ic], c, s);
            out_v = s_head[tid] * c + s_head[ic] * s;
        }

        if (pc.out_bda != 0ul) {
            F32Buf(pc.out_bda).d[base + tid] = out_v;
        }
        if (pc.kv_cache_bda != 0ul) {
            uint slot = pos % pc.window;
            uint c_idx = (slot * n_heads + h) * D_h + tid;
            F16Buf(pc.kv_cache_bda).d[c_idx] = sc_to_f16_rte(out_v);
        }
        return;
    }

    if (pc.mode == 1u) {
        if (h >= pc.n_kv) return;
        uint pos = pc.pos0 + m;
        uint slot = pos % pc.window;
        uint src_idx = (m * pc.n_kv + h) * D_h + tid;
        uint dst_idx = (slot * pc.n_kv + h) * D_h + tid;
        F16Buf(pc.kv_cache_bda).d[dst_idx] = sc_to_f16_rte(F32Buf(pc.in_bda).d[src_idx]);
        return;
    }

    /* mode == 2: Causal sliding-window GQA attention */
    if (h >= pc.n_q) return;
    F32Buf Q  = F32Buf(pc.in_bda);
    F32Buf KB = F32Buf(pc.aux0_bda);
    F32Buf VB = F32Buf(pc.aux1_bda);
    F16Buf KC = F16Buf(pc.kv_cache_bda);
    F16Buf VC = F16Buf(pc.vc_cache_bda);
    F32Buf O  = F32Buf(pc.out_bda);

    uint kv_h  = h / (pc.n_q / pc.n_kv);
    uint q_pos = pc.pos0 + m;
    uint k_beg = (q_pos + 1u > pc.window) ? (q_pos + 1u - pc.window) : 0u;

    float q_val = Q.d[(m * pc.n_q + h) * D_h + tid];
    float m_run = -3.402823466e+38;
    float l_run = 0.0;
    float o_acc = 0.0;

    for (uint kp = k_beg; kp <= q_pos; ++kp) {
        float k_val;
        float v_val;
        if (kp < pc.pos0) {
            uint slot = kp % pc.window;
            uint c_idx = (slot * pc.n_kv + kv_h) * D_h + tid;
            k_val = float(KC.d[c_idx]);
            v_val = float(VC.d[c_idx]);
        } else {
            uint bm = kp - pc.pos0;
            uint b_idx = (bm * pc.n_kv + kv_h) * D_h + tid;
            k_val = KB.d[b_idx];
            v_val = VB.d[b_idx];
        }
        float score = wg_sum_128(q_val * k_val) * pc.scale;
        float m_new = max(m_run, score);
        float alpha = exp(m_run - m_new);
        float p     = exp(score - m_new);
        o_acc = o_acc * alpha + p * v_val;
        l_run = l_run * alpha + p;
        m_run = m_new;
    }

    O.d[(m * pc.n_q + h) * D_h + tid] = (l_run > 0.0) ? (o_acc / l_run) : 0.0;
}
