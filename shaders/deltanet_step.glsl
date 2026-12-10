#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Gated DeltaNet (30 recurrent layers in qwen4exp, M = 1..4 sequential tokens):
 *   mode = 0 (CONV_SILU_L2NORM):
 *     Dispatch: gx = 64 (1 WG of 128 threads = 1 head of 128: WGs 0..15=Q, 16..31=K, 32..63=V).
 *     Causal Conv1D (k=4) over conv_state[3, 8192] + qkv_in[M, 8192] -> SiLU -> L2-norm on Q & K -> qkv_out[M, 8192],
 *     and updates conv_state[3, 8192] in-place!
 *   mode = 1 (RECURRENCE_GATED_NORM):
 *     Dispatch: gx = 32 (1 WG of 128 threads = 1 V-head h in [0..31]; kh = h % 16 exact llama.cpp mapping!).
 *     Runs S[32][128][128] F32 recurrence for m=0..M-1 + RMSNorm(out, ssm_norm, eps) * sigmoid(z[m, h, j]).
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t qkv_in_bda;     /* mode 0: qkv_in[M, 8192];  mode 1: qkv_conv[M, 8192] */
    uint64_t qkv_out_bda;    /* mode 0: qkv_conv[M, 8192]; mode 1: final_out[M, 4096] */
    uint64_t state_bda;      /* mode 0: conv_state[3, 8192]; mode 1: ssm_state[32, 128, 128] */
    uint64_t w_conv_or_z;    /* mode 0: conv_w[8192, 4];  mode 1: z[M, 4096] */
    uint64_t ba_bda;         /* mode 1: beta_alpha[M, 64] (beta[0..31], alpha[32..63]) */
    uint64_t ssm_dt_bda;     /* mode 1: ssm_dt[32] */
    uint64_t ssm_a_bda;      /* mode 1: ssm_a[32] (already -exp(A_log)) */
    uint64_t ssm_norm_bda;   /* mode 1: ssm_norm[128] */
    uint     M;              /* 1..4 */
    uint     mode;           /* 0 or 1 */
    float    eps;            /* 1e-6 */
    uint     n_k_heads;      /* 16 */
} pc;

shared float s_sg[8];
shared vec4  s_q[32];
shared vec4  s_k[32];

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
        const uint CONV_CH = 8192u;
        uint head = gl_WorkGroupID.x;
        uint c    = head * 128u + tid;
        if (c >= CONV_CH) return;

        F32Buf QKV_IN  = F32Buf(pc.qkv_in_bda);
        F32Buf QKV_OUT = F32Buf(pc.qkv_out_bda);
        F32Buf CSTATE  = F32Buf(pc.state_bda);
        F32Buf CW      = F32Buf(pc.w_conv_or_z);

        /* Load 3 history taps + up to 4 new inputs into registers */
        float seq[7];
        seq[0] = CSTATE.d[0u * CONV_CH + c];
        seq[1] = CSTATE.d[1u * CONV_CH + c];
        seq[2] = CSTATE.d[2u * CONV_CH + c];
        for (uint m = 0u; m < pc.M; ++m) {
            seq[3u + m] = QKV_IN.d[m * CONV_CH + c];
        }

        float w0 = CW.d[c * 4u + 0u];
        float w1 = CW.d[c * 4u + 1u];
        float w2 = CW.d[c * 4u + 2u];
        float w3 = CW.d[c * 4u + 3u];

        bool is_qk = (head < 2u * pc.n_k_heads);

        for (uint m = 0u; m < pc.M; ++m) {
            float cv  = w0 * seq[m] + w1 * seq[m + 1u] + w2 * seq[m + 2u] + w3 * seq[m + 3u];
            float val = sc_silu(cv);
            if (is_qk) {
                float ss = wg_sum_128(val * val);
                val *= inversesqrt(ss + pc.eps);
            }
            QKV_OUT.d[m * CONV_CH + c] = val;
        }

        /* Shift and persist last 3 raw pre-conv samples */
        CSTATE.d[0u * CONV_CH + c] = seq[pc.M + 0u];
        CSTATE.d[1u * CONV_CH + c] = seq[pc.M + 1u];
        CSTATE.d[2u * CONV_CH + c] = seq[pc.M + 2u];
        return;
    }

    /* mode == 1: State recurrence + RMSNorm(out, ssm_norm) * sigmoid(z) */
    uint h  = gl_WorkGroupID.x; /* 0..31 */
    uint kh = h % pc.n_k_heads; /* exact llama.cpp: iv1 % neq1 */
    uint j  = tid;              /* 0..127: output/value row of state S[h, j, 0..127] */

    F32Buf     QKV  = F32Buf(pc.qkv_in_bda);
    F32Buf     OUT  = F32Buf(pc.qkv_out_bda);
    F32Vec4Buf S4   = F32Vec4Buf(pc.state_bda);
    F32Buf     Z    = F32Buf(pc.w_conv_or_z);
    F32Buf     BA   = F32Buf(pc.ba_bda);
    F32Buf     DT   = F32Buf(pc.ssm_dt_bda);
    F32Buf     A    = F32Buf(pc.ssm_a_bda);
    F32Buf     NORM = F32Buf(pc.ssm_norm_bda);

    const uint CONV_CH = 8192u;
    const uint V_OFF   = 4096u; /* 16*128 (Q) + 16*128 (K) */
    const uint K_OFF   = 2048u; /* 16*128 (Q) */
    const float SCALE  = 0.08838834764831844; /* 1 / sqrt(128) */

    float norm_w  = NORM.d[j];
    float dt_bias = DT.d[h];
    float a_val   = A.d[h];
    uint  s_row4  = (h * 128u + j) * 32u;

    for (uint m = 0u; m < pc.M; ++m) {
        uint qkv_base = m * CONV_CH;
        if (tid < 32u) {
            uint q_off = qkv_base + kh * 128u + tid * 4u;
            uint k_off = qkv_base + K_OFF + kh * 128u + tid * 4u;
            s_q[tid] = vec4(QKV.d[q_off], QKV.d[q_off + 1u], QKV.d[q_off + 2u], QKV.d[q_off + 3u]);
            s_k[tid] = vec4(QKV.d[k_off], QKV.d[k_off + 1u], QKV.d[k_off + 2u], QKV.d[k_off + 3u]);
        }
        barrier();

        float beta  = sc_sigmoid(BA.d[m * 64u + h]);
        float alpha = BA.d[m * 64u + 32u + h];
        float g     = sc_softplus(alpha + dt_bias) * a_val;
        float decay = exp(g);
        float vj    = QKV.d[qkv_base + V_OFF + h * 128u + j];

        /* Pass 1: decay S and compute kv_mem[j] = dot(S[h, j, :], k) */
        float kv_mem = 0.0;
        for (uint i4 = 0u; i4 < 32u; ++i4) {
            vec4 sv = S4.d[s_row4 + i4] * decay;
            S4.d[s_row4 + i4] = sv;
            kv_mem += dot(sv, s_k[i4]);
        }
        float delta_j = (vj - kv_mem) * beta;

        /* Pass 2: S[h, j, :] += delta_j * k and out[j] = dot(S[h, j, :], q) * scale */
        float out_j = 0.0;
        for (uint i4 = 0u; i4 < 32u; ++i4) {
            vec4 sv = S4.d[s_row4 + i4] + delta_j * s_k[i4];
            S4.d[s_row4 + i4] = sv;
            out_j += dot(sv, s_q[i4]);
        }
        out_j *= SCALE;

        float ss      = wg_sum_128(out_j * out_j);
        float inv_rms = inversesqrt(ss / 128.0 + pc.eps);
        uint  o_idx   = m * 4096u + h * 128u + j;
        OUT.d[o_idx]  = out_j * inv_rms * norm_w * sc_sigmoid(Z.d[o_idx]);
    }
}
