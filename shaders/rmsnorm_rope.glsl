#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* General RMSNorm + IMRoPE utility (M = 1..4):
 *   flags bit 0 (1): apply RMSNorm (eps, optional weight w_bda)
 *   flags bit 1 (2): apply IMRoPE (rope_dim, NeoX half-split, interleaved [sec0, sec1, sec2], theta_base)
 * Supports arbitrary head_dim (<= 4096), strided input (e.g. interleaved [Q_256 | gate_256] stride=512).
 * Dispatch: gx = n_heads, gy = M, gz = 1. */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t in_bda;          /* F32 [M, n_heads, in_stride] */
    uint64_t w_bda;           /* optional F32 [head_dim] (0 = unit scale) */
    uint64_t out_bda;         /* F32 [M, n_heads, out_stride] */
    uint64_t pos_bda;         /* optional I32 [M] (0 = use pos0 + m) */
    uint     n_heads;
    uint     head_dim;
    uint     in_stride;       /* >= head_dim */
    uint     out_stride;      /* >= head_dim */
    uint     M;               /* 1..4 */
    uint     flags;           /* bit0=rmsnorm, bit1=imrope */
    float    eps;             /* 1e-6 */
    float    theta_base;      /* 1e7 */
    uint     rope_dim;        /* 64 */
    int      pos0;            /* fallback base position when pos_bda == 0 */
    uint     sec0;            /* 11 */
    uint     sec1;            /* 11 */
    uint     sec2;            /* 10 */
    uint     pad;
} pc;

shared float s_sg[8];
shared float s_rope[256]; /* holds up to 256 rotated dims when applying in-place or strided IMRoPE */

float wg_sum_128(float v) {
    float sg = subgroupAdd(v);
    if (subgroupElect()) s_sg[gl_SubgroupID] = sg;
    barrier();
    float tot = 0.0;
    for (uint k = 0u; k < gl_NumSubgroups; ++k) tot += s_sg[k];
    barrier();
    return tot;
}

void main() {
    uint h   = gl_WorkGroupID.x;
    uint m   = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    if (h >= pc.n_heads || m >= pc.M) return;

    F32Buf IN  = F32Buf(pc.in_bda);
    F32Buf W   = F32Buf(pc.w_bda);
    F32Buf OUT = F32Buf(pc.out_bda);

    uint in_base  = (m * pc.n_heads + h) * pc.in_stride;
    uint out_base = (m * pc.n_heads + h) * pc.out_stride;

    float inv_rms = 1.0;
    if ((pc.flags & 1u) != 0u) {
        float ss = 0.0;
        for (uint i = tid; i < pc.head_dim; i += 128u) {
            float v = IN.d[in_base + i];
            ss += v * v;
        }
        inv_rms = inversesqrt(wg_sum_128(ss) / float(pc.head_dim) + pc.eps);
    }

    bool do_norm = (pc.flags & 1u) != 0u;
    bool do_rope = (pc.flags & 2u) != 0u;

    if (!do_rope) {
        for (uint i = tid; i < pc.head_dim; i += 128u) {
            float v = IN.d[in_base + i];
            if (do_norm) {
                float w = (pc.w_bda != 0ul) ? W.d[i] : 1.0;
                v = v * inv_rms * w;
            }
            OUT.d[out_base + i] = v;
        }
        return;
    }

    /* Stage [0..rope_dim-1] through LDS so in-place (in_bda == out_bda) is 100% safe */
    for (uint i = tid; i < pc.rope_dim; i += 128u) {
        float v = IN.d[in_base + i];
        if (do_norm) {
            float w = (pc.w_bda != 0ul) ? W.d[i] : 1.0;
            v = v * inv_rms * w;
        }
        s_rope[i] = v;
    }
    barrier();

    int  pos    = (pc.pos_bda != 0ul) ? I32Buf(pc.pos_bda).d[m] : (pc.pos0 + int(m));
    uint half_r = pc.rope_dim >> 1u;
    for (uint ic = tid; ic < half_r; ic += 128u) {
        float c, s;
        sc_imrope_sincos(ic, pc.rope_dim, pc.theta_base, pos, pos, pos, pc.sec0, pc.sec1, pc.sec2, c, s);
        float x0  = s_rope[ic];
        float x1  = s_rope[ic + half_r];
        OUT.d[out_base + ic]          = x0 * c - x1 * s;
        OUT.d[out_base + ic + half_r] = x0 * s + x1 * c;
    }

    /* Copy unrotated tail [rope_dim .. head_dim-1] */
    for (uint i = pc.rope_dim + tid; i < pc.head_dim; i += 128u) {
        float v = IN.d[in_base + i];
        if (do_norm) {
            float w = (pc.w_bda != 0ul) ? W.d[i] : 1.0;
            v = v * inv_rms * w;
        }
        OUT.d[out_base + i] = v;
    }
}
