#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* blk.1 PLE / Engram compute shader (M = 1..4):
 *   mode = 0 (DEQUANT_Q4_1): Dequantize M*16 Q4_1 rows (80B = 4 blocks = 128 elems each) -> F32 emb[M, 2048]
 *             Dispatch: gx = 16, gy = M (optional byte_offs_bda for padded direct I/O slots)
 *   mode = 1 (GATE_NORM_VALUE): Grouped RMSNorm on key & hidden -> per-stream dot/sqrt(2048) ->
 *             signed-sqrt sigmoid gate -> gated[M,4,2048] = value * gate -> grouped RMSNorm -> norm_conv[M,4,2048]
 *             Dispatch: gx = 4 (streams), gy = M
 *   mode = 2 (DILATED_CONV_SILU_ADD): Dilated causal depthwise Conv1D (k=4, dil=3, hist=9) + SiLU +
 *             out = hidden + gated + conv_out, updates conv_hist[9, 8192] in-place!
 *             Dispatch: gx = 64 (8192 channels / 128)
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t a_bda; /* m0: q4_1_rows; m1: key[M,4,2048]; m2: norm_conv[M,8192] */
    uint64_t b_bda; /* m0: out_emb[M,2048]; m1: value[M,2048]; m2: conv_hist[9,8192] */
    uint64_t c_bda; /* m0: optional row_byte_offs[M*16]; m1: hidden[M,4,2048]; m2: conv_w[8192,4] */
    uint64_t d_bda; /* m1: w_norm_key[4,2048]; m2: hidden[M,8192] */
    uint64_t e_bda; /* m1: w_norm_query[4,2048]; m2: gated[M,8192] */
    uint64_t f_bda; /* m1: w_norm_conv[4,2048]; m2: out[M,8192] */
    uint64_t g_bda; /* m1: gated_out[M,4,2048] */
    uint64_t h_bda; /* m1: norm_conv_out[M,4,2048] */
    uint     M;     /* 1..4 */
    uint     mode;  /* 0..2 */
    float    eps;   /* 1e-6 */
    uint     D;     /* 2048 */
} pc;

shared float s_sg[8];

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
    uint tid = gl_LocalInvocationID.x;

    if (pc.mode == 0u) {
        uint h = gl_WorkGroupID.x; /* 0..15 */
        uint m = gl_WorkGroupID.y; /* 0..M-1 */
        if (h >= 16u || m >= pc.M) return;

        uint row_idx = m * 16u + h;
        uint64_t row_bda = pc.a_bda + uint64_t(row_idx) * 80ul;
        if (pc.c_bda != 0ul) {
            row_bda = pc.a_bda + uint64_t(U32Buf(pc.c_bda).d[row_idx]);
        }

        BlockQ4_1Buf RB = BlockQ4_1Buf(row_bda);
        F32Buf       O  = F32Buf(pc.b_bda);

        uint b_idx = tid >> 5u;       /* 0..3 */
        uint elem  = tid & 31u;       /* 0..31 */
        uint j     = elem & 15u;      /* 0..15 */
        uint hi    = elem >> 4u;      /* 0 = low nibble (0..15), 1 = high nibble (16..31) */
        BlockQ4_1 blk = RB.b[b_idx];
        uint qword = blk.qs[j >> 2u];
        uint qbyte = (qword >> (8u * (j & 3u))) & 0xFFu;
        uint nib   = (hi == 0u) ? (qbyte & 0xFu) : (qbyte >> 4u);
        O.d[m * 2048u + h * 128u + tid] = float(blk.d) * float(nib) + float(blk.m);
        return;
    }

    if (pc.mode == 1u) {
        uint s = gl_WorkGroupID.x; /* 0..3 */
        uint m = gl_WorkGroupID.y; /* 0..M-1 */
        if (s >= 4u || m >= pc.M) return;

        F32Buf KEY   = F32Buf(pc.a_bda);
        F32Buf VAL   = F32Buf(pc.b_bda);
        F32Buf HID   = F32Buf(pc.c_bda);
        F32Buf WK    = F32Buf(pc.d_bda);
        F32Buf WQ    = F32Buf(pc.e_bda);
        F32Buf WC    = F32Buf(pc.f_bda);
        F32Buf GOUT  = F32Buf(pc.g_bda);
        F32Buf NCOUT = F32Buf(pc.h_bda);

        uint base   = (m * 4u + s) * pc.D;
        uint w_base = s * pc.D;
        uint v_base = m * pc.D;

        float ss_k = 0.0, ss_q = 0.0;
        for (uint i = tid; i < pc.D; i += 128u) {
            float kv = KEY.d[base + i];
            float qv = HID.d[base + i];
            ss_k += kv * kv;
            ss_q += qv * qv;
        }
        float inv_k = inversesqrt(wg_sum_128(ss_k) / float(pc.D) + pc.eps);
        float inv_q = inversesqrt(wg_sum_128(ss_q) / float(pc.D) + pc.eps);

        float dot_kq = 0.0;
        for (uint i = tid; i < pc.D; i += 128u) {
            float kn = KEY.d[base + i] * inv_k * WK.d[w_base + i];
            float qn = HID.d[base + i] * inv_q * WQ.d[w_base + i];
            dot_kq += kn * qn;
        }
        float s_val = wg_sum_128(dot_kq) * inversesqrt(float(pc.D));
        float mag   = sqrt(max(abs(s_val), 1e-6));
        float gate  = sc_sigmoid(sign(s_val) * mag);

        float ss_g = 0.0;
        for (uint i = tid; i < pc.D; i += 128u) {
            float gv = VAL.d[v_base + i] * gate;
            GOUT.d[base + i] = gv;
            ss_g += gv * gv;
        }
        float inv_g = inversesqrt(wg_sum_128(ss_g) / float(pc.D) + pc.eps);
        for (uint i = tid; i < pc.D; i += 128u) {
            NCOUT.d[base + i] = GOUT.d[base + i] * inv_g * WC.d[w_base + i];
        }
        return;
    }

    /* mode == 2: Dilated causal depthwise Conv1D (k=4, dil=3, hist=9) + SiLU + residual add */
    const uint HC_DIM = 4u * pc.D;
    uint c = gl_GlobalInvocationID.x;
    if (c >= HC_DIM) return;

    F32Buf NC   = F32Buf(pc.a_bda);
    F32Buf HIST = F32Buf(pc.b_bda);
    F32Buf CW   = F32Buf(pc.c_bda);
    F32Buf HID  = F32Buf(pc.d_bda);
    F32Buf GAT  = F32Buf(pc.e_bda);
    F32Buf OUT  = F32Buf(pc.f_bda);

    /* 9 history taps + up to 4 current tokens = 13 elements */
    float seq[13];
    for (uint t = 0u; t < 9u; ++t) seq[t] = HIST.d[t * HC_DIM + c];
    for (uint m = 0u; m < pc.M; ++m) seq[9u + m] = NC.d[m * HC_DIM + c];

    float w0 = CW.d[c * 4u + 0u];
    float w1 = CW.d[c * 4u + 1u];
    float w2 = CW.d[c * 4u + 2u];
    float w3 = CW.d[c * 4u + 3u];

    for (uint m = 0u; m < pc.M; ++m) {
        float y = w0 * seq[m] + w1 * seq[m + 3u] + w2 * seq[m + 6u] + w3 * seq[m + 9u];
        uint idx = m * HC_DIM + c;
        OUT.d[idx] = HID.d[idx] + GAT.d[idx] + sc_silu(y);
    }

    for (uint t = 0u; t < 9u; ++t) {
        HIST.d[t * HC_DIM + c] = seq[pc.M + t];
    }
}
