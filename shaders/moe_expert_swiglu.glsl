#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* Routed expert SwiGLU shader supporting all 3 AD-IQ4_XS expert classes and M = 1..4:
 *   EXP_CLASS = 0: Class A (L3..32)        gate=IQ4_XS, up=IQ4_XS, down=Q4_K
 *   EXP_CLASS = 1: Class B (L0..2, L33..39) gate=Q5_K,  up=Q5_K,   down=Q5_K
 *   EXP_CLASS = 2: Class C (L40 MTP)        gate=Q8_0,  up=Q8_0,   down=Q8_0
 *
 *   STAGE = 0: Multi-WG fused gate+up -> SiLU(gate)*up -> F32 inter[M, ff_dim]
 *              Dispatch: gx = ceil(ff_dim / (128 / sg)), gy = 1, gz = 1
 *   STAGE = 1: Multi-WG down projection (inter_q8_1 -> weighted out[M, hidden])
 *              Dispatch: gx = ceil(hidden / (128 / sg)), gy = 1, gz = 1
 *   STAGE = 2: Single-pass fully fused gate+up+SiLU -> LDS Q8_1 -> down -> weighted out[M, hidden]
 *              Dispatch: gx = 1 (or n_experts when desc_bda != 0), Wave32 required!
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint EXP_CLASS = 0u;
layout(constant_id = 1) const uint STAGE     = 2u;

layout(push_constant) uniform Push {
    uint64_t gate_bda;   /* W_gate [ff_dim, hidden] */
    uint64_t up_bda;     /* W_up   [ff_dim, hidden] */
    uint64_t down_bda;   /* W_down [hidden, ff_dim] */
    uint64_t x_q8_bda;   /* Stage 0/2: X_q8_1 [M, hidden/32]; Stage 1: inter_q8_1 [M, ff_dim/32] */
    uint64_t out_bda;    /* Stage 0: F32 inter[M, ff_dim]; Stage 1/2: F32 out[M, hidden] */
    uint     hidden;     /* 2048 */
    uint     ff_dim;     /* 512 */
    uint     M;          /* 1..4 */
    uint     accum;      /* 0 = overwrite out, 1 = add to out */
    float    rw0;        /* per-token router weights (scalar to avoid std430 vec4 16B pad) */
    float    rw1;
    float    rw2;
    float    rw3;
} pc;

/* LDS for STAGE == 2 (ff_dim <= 512, M <= 4): 4*512*4 + 4*16*36 + 4*32*4 = 11,008 B << 32 KiB */
shared float     s_h[4][512];
shared BlockQ8_1 s_hq[4][16];
shared int       s_qtmp[4][32];

float dot_gate_up_sub(uint64_t w_bda, uint row, uint sb, uint n_blk, BlockQ8_1 x) {
    if (EXP_CLASS == 0u) {
        return sc_dot_iq4_xs_sub_q8_1(BlockIQ4_XSBuf(w_bda), row * n_blk + (sb >> 3u), sb & 7u, x);
    } else if (EXP_CLASS == 1u) {
        return sc_dot_q5_k_sub_q8_1(BlockQ5_KBuf(w_bda), row * n_blk + (sb >> 3u), sb & 7u, x);
    } else {
        uint nb32 = n_blk << 3u;
        return sc_dot_q8_0_q8_1(BlockQ8_0Buf(w_bda).b[row * nb32 + sb], x);
    }
}

float dot_down_sub(uint64_t w_bda, uint row, uint sb, uint n_blk, BlockQ8_1 x) {
    if (EXP_CLASS == 0u) {
        return sc_dot_q4_k_sub_q8_1(BlockQ4_KBuf(w_bda), row * n_blk + (sb >> 3u), sb & 7u, x);
    } else if (EXP_CLASS == 1u) {
        return sc_dot_q5_k_sub_q8_1(BlockQ5_KBuf(w_bda), row * n_blk + (sb >> 3u), sb & 7u, x);
    } else {
        uint nb32 = n_blk << 3u;
        return sc_dot_q8_0_q8_1(BlockQ8_0Buf(w_bda).b[row * nb32 + sb], x);
    }
}

void main() {
    uint lane   = gl_SubgroupInvocationID;
    uint sg_id  = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;
    uint sg_sz  = gl_SubgroupSize;

    if (STAGE == 0u) {
        uint row = gl_WorkGroupID.x * num_sg + sg_id;
        if (row >= pc.ff_dim) return;

        BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_q8_bda);
        F32Buf       O = F32Buf(pc.out_bda);
        uint n_sb  = pc.hidden >> 5u;
        uint n_blk = pc.hidden >> 8u;

        float g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
        float u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
        for (uint sb = lane; sb < n_sb; sb += sg_sz) {
            BlockQ8_1 x0 = X.b[sb];
            g0 += dot_gate_up_sub(pc.gate_bda, row, sb, n_blk, x0);
            u0 += dot_gate_up_sub(pc.up_bda,   row, sb, n_blk, x0);
            if (pc.M > 1u) {
                BlockQ8_1 x1 = X.b[n_sb + sb];
                g1 += dot_gate_up_sub(pc.gate_bda, row, sb, n_blk, x1);
                u1 += dot_gate_up_sub(pc.up_bda,   row, sb, n_blk, x1);
            }
            if (pc.M > 2u) {
                BlockQ8_1 x2 = X.b[2u * n_sb + sb];
                g2 += dot_gate_up_sub(pc.gate_bda, row, sb, n_blk, x2);
                u2 += dot_gate_up_sub(pc.up_bda,   row, sb, n_blk, x2);
            }
            if (pc.M > 3u) {
                BlockQ8_1 x3 = X.b[3u * n_sb + sb];
                g3 += dot_gate_up_sub(pc.gate_bda, row, sb, n_blk, x3);
                u3 += dot_gate_up_sub(pc.up_bda,   row, sb, n_blk, x3);
            }
        }
        g0 = subgroupAdd(g0); u0 = subgroupAdd(u0);
        if (pc.M > 1u) { g1 = subgroupAdd(g1); u1 = subgroupAdd(u1); }
        if (pc.M > 2u) { g2 = subgroupAdd(g2); u2 = subgroupAdd(u2); }
        if (pc.M > 3u) { g3 = subgroupAdd(g3); u3 = subgroupAdd(u3); }

        if (subgroupElect()) {
            O.d[row] = sc_silu(g0) * u0;
            if (pc.M > 1u) O.d[pc.ff_dim + row]      = sc_silu(g1) * u1;
            if (pc.M > 2u) O.d[2u * pc.ff_dim + row] = sc_silu(g2) * u2;
            if (pc.M > 3u) O.d[3u * pc.ff_dim + row] = sc_silu(g3) * u3;
        }
        return;
    }

    if (STAGE == 1u) {
        uint row = gl_WorkGroupID.x * num_sg + sg_id;
        if (row >= pc.hidden) return;

        BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_q8_bda);
        F32Buf       O = F32Buf(pc.out_bda);
        uint n_sb  = pc.ff_dim >> 5u;
        uint n_blk = pc.ff_dim >> 8u;

        float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        for (uint sb = lane; sb < n_sb; sb += sg_sz) {
            d0 += dot_down_sub(pc.down_bda, row, sb, n_blk, X.b[sb]);
            if (pc.M > 1u) d1 += dot_down_sub(pc.down_bda, row, sb, n_blk, X.b[n_sb + sb]);
            if (pc.M > 2u) d2 += dot_down_sub(pc.down_bda, row, sb, n_blk, X.b[2u * n_sb + sb]);
            if (pc.M > 3u) d3 += dot_down_sub(pc.down_bda, row, sb, n_blk, X.b[3u * n_sb + sb]);
        }
        d0 = subgroupAdd(d0);
        if (pc.M > 1u) d1 = subgroupAdd(d1);
        if (pc.M > 2u) d2 = subgroupAdd(d2);
        if (pc.M > 3u) d3 = subgroupAdd(d3);

        if (subgroupElect()) {
            if (pc.accum != 0u) {
                O.d[row] += d0 * pc.rw0;
                if (pc.M > 1u) O.d[pc.hidden + row]      += d1 * pc.rw1;
                if (pc.M > 2u) O.d[2u * pc.hidden + row] += d2 * pc.rw2;
                if (pc.M > 3u) O.d[3u * pc.hidden + row] += d3 * pc.rw3;
            } else {
                O.d[row] = d0 * pc.rw0;
                if (pc.M > 1u) O.d[pc.hidden + row]      = d1 * pc.rw1;
                if (pc.M > 2u) O.d[2u * pc.hidden + row] = d2 * pc.rw2;
                if (pc.M > 3u) O.d[3u * pc.hidden + row] = d3 * pc.rw3;
            }
        }
        return;
    }

    /* STAGE == 2: Single-pass fully fused SwiGLU expert in 1 workgroup (Wave32: 4 subgroups) */
    BlockQ8_1Buf X = BlockQ8_1Buf(pc.x_q8_bda);
    F32Buf       O = F32Buf(pc.out_bda);

    uint n_hid_sb  = pc.hidden >> 5u;
    uint n_hid_blk = pc.hidden >> 8u;
    uint n_ff_sb   = pc.ff_dim >> 5u;
    uint n_ff_blk  = pc.ff_dim >> 8u;

    /* Pass 1: gate + up -> SiLU(gate) * up -> s_h[m][row] */
    for (uint row = sg_id; row < pc.ff_dim; row += num_sg) {
        float g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
        float u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
        for (uint sb = lane; sb < n_hid_sb; sb += sg_sz) {
            BlockQ8_1 x0 = X.b[sb];
            g0 += dot_gate_up_sub(pc.gate_bda, row, sb, n_hid_blk, x0);
            u0 += dot_gate_up_sub(pc.up_bda,   row, sb, n_hid_blk, x0);
            if (pc.M > 1u) {
                BlockQ8_1 x1 = X.b[n_hid_sb + sb];
                g1 += dot_gate_up_sub(pc.gate_bda, row, sb, n_hid_blk, x1);
                u1 += dot_gate_up_sub(pc.up_bda,   row, sb, n_hid_blk, x1);
            }
            if (pc.M > 2u) {
                BlockQ8_1 x2 = X.b[2u * n_hid_sb + sb];
                g2 += dot_gate_up_sub(pc.gate_bda, row, sb, n_hid_blk, x2);
                u2 += dot_gate_up_sub(pc.up_bda,   row, sb, n_hid_blk, x2);
            }
            if (pc.M > 3u) {
                BlockQ8_1 x3 = X.b[3u * n_hid_sb + sb];
                g3 += dot_gate_up_sub(pc.gate_bda, row, sb, n_hid_blk, x3);
                u3 += dot_gate_up_sub(pc.up_bda,   row, sb, n_hid_blk, x3);
            }
        }
        g0 = subgroupAdd(g0); u0 = subgroupAdd(u0);
        if (pc.M > 1u) { g1 = subgroupAdd(g1); u1 = subgroupAdd(u1); }
        if (pc.M > 2u) { g2 = subgroupAdd(g2); u2 = subgroupAdd(u2); }
        if (pc.M > 3u) { g3 = subgroupAdd(g3); u3 = subgroupAdd(u3); }
        if (subgroupElect()) {
            s_h[0][row] = sc_silu(g0) * u0;
            if (pc.M > 1u) s_h[1][row] = sc_silu(g1) * u1;
            if (pc.M > 2u) s_h[2][row] = sc_silu(g2) * u2;
            if (pc.M > 3u) s_h[3][row] = sc_silu(g3) * u3;
        }
    }
    barrier();

    /* Pass 2: Quantize s_h[m][0..ff_dim-1] into s_hq[m][0..n_ff_sb-1] in LDS (Wave32: 1 sg = 1 blk) */
    for (uint m = 0u; m < pc.M; ++m) {
        for (uint sb = sg_id; sb < n_ff_sb; sb += num_sg) {
            float v    = s_h[m][sb * 32u + lane];
            float amax = subgroupMax(abs(v));
            float d    = amax / 127.0;
            float id   = (d != 0.0) ? (1.0 / d) : 0.0;
            int   q    = clamp(int(round(v * id)), -127, 127);
            s_qtmp[sg_id][lane] = q;
            int sum_q = subgroupAdd(q);
            subgroupMemoryBarrierShared();
            if (lane < 8u) {
                uint base = lane * 4u;
                s_hq[m][sb].qs[lane] = sc_pack_i8x4(
                    s_qtmp[sg_id][base], s_qtmp[sg_id][base + 1u],
                    s_qtmp[sg_id][base + 2u], s_qtmp[sg_id][base + 3u]);
            }
            if (lane == 0u) {
                s_hq[m][sb].d = sc_to_f16_rte(d);
                s_hq[m][sb].s = sc_to_f16_rte(float(sum_q) * d);
            }
        }
    }
    barrier();

    /* Pass 3: down projection reading s_hq from LDS -> weighted store/accumulate */
    for (uint row = sg_id; row < pc.hidden; row += num_sg) {
        float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        for (uint sb = lane; sb < n_ff_sb; sb += sg_sz) {
            d0 += dot_down_sub(pc.down_bda, row, sb, n_ff_blk, s_hq[0][sb]);
            if (pc.M > 1u) d1 += dot_down_sub(pc.down_bda, row, sb, n_ff_blk, s_hq[1][sb]);
            if (pc.M > 2u) d2 += dot_down_sub(pc.down_bda, row, sb, n_ff_blk, s_hq[2][sb]);
            if (pc.M > 3u) d3 += dot_down_sub(pc.down_bda, row, sb, n_ff_blk, s_hq[3][sb]);
        }
        d0 = subgroupAdd(d0);
        if (pc.M > 1u) d1 = subgroupAdd(d1);
        if (pc.M > 2u) d2 = subgroupAdd(d2);
        if (pc.M > 3u) d3 = subgroupAdd(d3);

        if (subgroupElect()) {
            if (pc.accum != 0u) {
                O.d[row] += d0 * pc.rw0;
                if (pc.M > 1u) O.d[pc.hidden + row]      += d1 * pc.rw1;
                if (pc.M > 2u) O.d[2u * pc.hidden + row] += d2 * pc.rw2;
                if (pc.M > 3u) O.d[3u * pc.hidden + row] += d3 * pc.rw3;
            } else {
                O.d[row] = d0 * pc.rw0;
                if (pc.M > 1u) O.d[pc.hidden + row]      = d1 * pc.rw1;
                if (pc.M > 2u) O.d[2u * pc.hidden + row] = d2 * pc.rw2;
                if (pc.M > 3u) O.d[3u * pc.hidden + row] = d3 * pc.rw3;
            }
        }
    }
}
