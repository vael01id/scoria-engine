#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DFlash2 intra-block 2-tap grouped dynamic convolution & lightweight elementwise ops.
 *   mode = 0: RMSNorm (flags bit0=1: res += x before norm, writes updated res & normed out)
 *             Dispatch: gx = M, gy = 1, gz = 1
 *   mode = 1: DFlashGroupedConv (causal within block_size; side = flags & 1u)
 *             delta layout: [M, 2, taps, num_groups] (raw kernel_projection output)
 *             base  layout: [2, taps, H]
 *             Dispatch: gx = M, gy = 1, gz = 1
 *   mode = 2: SwiGLU (out[i] = silu(x[i]) * res[i])
 *             Dispatch: gx = ceil(H / 256), gy = 1, gz = 1   (H = total element count)
 *   mode = 3: Residual Add (out[i] = x[i] + res[i])
 *             Dispatch: gx = ceil(H / 256), gy = 1, gz = 1   (H = total element count)
 *   mode = 4: Gather planar taps [taps, stride_toks, H] -> interleaved [M, taps * H]
 *             group_size = stride_toks
 *             Dispatch: gx = ceil((M * taps * H) / 256), gy = 1, gz = 1
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t x_bda;      /* mode 0,1: input [M, H]; mode 2: gate [H]; mode 3: a [H] */
    uint64_t res_bda;    /* mode 0: residual [M, H]; mode 1: delta [M, 2*taps*G]; mode 2: up [H]; mode 3: b [H] */
    uint64_t w_bda;      /* mode 0: norm weight [H]; mode 1: base_kernel [2, taps, H] */
    uint64_t out_bda;    /* output F32 */
    uint     M;
    uint     H;          /* hidden_size (mode 0,1) or total elems (mode 2,3) */
    uint     block_size; /* mode 1: 8 */
    uint     taps;       /* mode 1: 2 */
    uint     group_size; /* mode 1: 16 */
    uint     mode;       /* 0..3 */
    uint     flags;      /* mode 0: bit0=add_res; mode 1: side (0 or 1) */
    float    eps;        /* mode 0: 1e-6 */
} pc;

shared float s_sg[16];

float wg_sum_256(float v) {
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

void main() {
    uint tid = gl_LocalInvocationID.x;
    F32Buf X   = F32Buf(pc.x_bda);
    F32Buf RES = F32Buf(pc.res_bda);
    F32Buf W   = F32Buf(pc.w_bda);
    F32Buf OUT = F32Buf(pc.out_bda);

    if (pc.mode == 0u) {
        uint m = gl_WorkGroupID.x;
        if (m >= pc.M) return;
        uint base = m * pc.H;
        bool add_res = (pc.flags & 1u) != 0u;
        float ss = 0.0;
        for (uint c = tid; c < pc.H; c += 256u) {
            float v = X.d[base + c];
            if (add_res) {
                v += RES.d[base + c];
                RES.d[base + c] = v;
            }
            ss += v * v;
        }
        float inv_rms = inversesqrt(wg_sum_256(ss) / float(pc.H) + pc.eps);
        for (uint c = tid; c < pc.H; c += 256u) {
            float v = add_res ? RES.d[base + c] : X.d[base + c];
            OUT.d[base + c] = v * inv_rms * W.d[c];
        }
        return;
    }

    if (pc.mode == 1u) {
        uint m = gl_WorkGroupID.x;
        if (m >= pc.M) return;
        uint num_groups = pc.H / pc.group_size;
        uint side       = pc.flags & 1u;
        uint pos_in_blk = m % pc.block_size;
        uint d_row_base = (m * 2u + side) * pc.taps * num_groups;
        uint b_side_off = side * pc.taps * pc.H;
        uint out_base   = m * pc.H;

        for (uint c = tid; c < pc.H; c += 256u) {
            uint g = c / pc.group_size;
            float acc = 0.0;
            for (uint tap = 0u; tap < pc.taps; ++tap) {
                if (pos_in_blk >= tap) {
                    float d = RES.d[d_row_base + tap * num_groups + g];
                    float b = W.d[b_side_off + tap * pc.H + c];
                    acc += (b + d) * X.d[(m - tap) * pc.H + c];
                }
            }
            OUT.d[out_base + c] = acc;
        }
        return;
    }

    uint idx = gl_WorkGroupID.x * 256u + tid;
    if (pc.mode == 4u) {
        uint total = pc.M * pc.taps * pc.H;
        if (idx >= total) return;
        uint stride_toks = pc.group_size;
        uint d   = idx % pc.H;
        uint tmp = idx / pc.H;
        uint t   = tmp % pc.taps;
        uint m   = tmp / pc.taps;
        OUT.d[idx] = X.d[(t * stride_toks + m) * pc.H + d];
        return;
    }

    if (idx >= pc.H) return;

    if (pc.mode == 2u) {
        float g = X.d[idx];
        float u = RES.d[idx];
        OUT.d[idx] = (g / (1.0 + exp(-clamp(g, -88.0, 88.0)))) * u;
    } else if (pc.mode == 3u) {
        OUT.d[idx] = X.d[idx] + RES.d[idx];
    }
}
