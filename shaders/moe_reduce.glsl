#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* GPU Canonical Rank-Order MoE Reduction + Fused HC Post-Combine (mode 0/3),
 * Fused Hybrid-Q4 Shared Expert SiLU * up * shexp_gate -> BlockQ8_1 (mode 1),
 * Batched Multi-Expert Q8_1 Quantize via ExpDescBuf (mode 2),
 * AND REAP per-(token, expert) weighted L2 norm collector (mode 4 decode / mode 5 prefill).
 *
 *   mode = 0: Dispatch gx = ceil(D / 128), gy = M, gz = 1
 *   mode = 1: Dispatch gx = ceil((D / 32) / 4), gy = M, gz = 1 (Wave32, 0 barriers!)
 *   mode = 2: Dispatch gx = ceil((D / 32) / 4), gy = M, gz = n_batch (Wave32, 0 barriers!)
 *   mode = 4/5: Dispatch gx = top_k, gy = M, gz = 1 (writes F32 norms to shexp_bda[M * top_k])
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

shared float s_reap_sg[16];

struct ExpDesc {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t inter_bda;
    uint64_t inter_q8_bda;
    uint64_t out_bda;
    uint     M;
    uint     pad;
    float    rw0;
    float    rw1;
    float    rw2;
    float    rw3;
};

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer ExpDescBuf {
    ExpDesc d[];
};

struct PfGemmDescQuant {
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t down_bda;
    uint64_t x_q8_bda;
    uint64_t inter_bda;
    uint64_t inter_q8_bda;
    uint64_t out_bda;
    uint     M;
    uint     tok_pack[4];
    float    rw[16];
    uint     pad;
};

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer PfGemmDescQuantBuf {
    PfGemmDescQuant d[];
};

layout(push_constant) uniform Push {
    uint64_t exp_bda;    /* mode 0: F32 [max_u, M, D]; mode 1: g F32; mode 2: ExpDescBuf */
    uint64_t shexp_bda;  /* mode 0: F32 [M, D]; mode 1: u F32 */
    uint64_t map_bda;    /* mode 0: U32 [M, top_k]; mode 1: shexp_gate F32 [M] */
    uint64_t res_hc_bda; /* mode 0: F32 [M, hc, D]; mode 1: BlockQ8_1 [M, D/32] */
    uint64_t inj_bda;    /* mode 0: F32 [M, hc] */
    uint     D;          /* mode 0: hidden; mode 1/2: ff_dim */
    uint     hc;         /* 4 */
    uint     M;          /* 1..4 */
    uint     top_k;      /* 8 */
    uint     mode;       /* 0, 1, or 2 */
    uint     pad0;
} pc;

void main() {
    if (pc.mode == 4u || pc.mode == 5u) {
        uint k = gl_WorkGroupID.x;
        uint m = gl_WorkGroupID.y;
        if (k >= pc.top_k || m >= pc.M) return;
        uint idx       = m * pc.top_k + k;
        uint slot_or_u = U32Buf(pc.map_bda).d[idx];
        float ss = 0.0;
        if (slot_or_u != 0xFFFFFFFFu) {
            F32Buf EXP = F32Buf(pc.exp_bda);
            uint vec_off = (pc.mode == 4u)
                ? ((slot_or_u * pc.M + m) * pc.D)
                : (slot_or_u * pc.D);
            for (uint i = gl_LocalInvocationID.x; i < pc.D; i += 128u) {
                float v = EXP.d[vec_off + i];
                ss += v * v;
            }
        }
        float sg_ss = subgroupAdd(ss);
        if (subgroupElect()) s_reap_sg[gl_SubgroupID] = sg_ss;
        barrier();
        if (gl_LocalInvocationID.x == 0u) {
            float tot = 0.0;
            for (uint s = 0u; s < gl_NumSubgroups; ++s) tot += s_reap_sg[s];
            F32Buf(pc.shexp_bda).d[idx] = sqrt(tot);
        }
        return;
    }

    uint m = gl_WorkGroupID.y;

    if (pc.mode == 0u || pc.mode == 3u) {
        uint i = gl_GlobalInvocationID.x;
        if (i >= pc.D || m >= pc.M) return;

        F32Buf EXP    = F32Buf(pc.exp_bda);
        U32Buf MAP    = U32Buf(pc.map_bda);
        F32Buf RES_HC = F32Buf(pc.res_hc_bda);
        F32Buf INJ    = F32Buf(pc.inj_bda);

        float acc = (pc.shexp_bda != 0ul) ? F32Buf(pc.shexp_bda).d[m * pc.D + i] : 0.0;
        uint map_base = m * pc.top_k;
        if (pc.mode == 0u) {
            for (uint k = 0u; k < pc.top_k; ++k) {
                uint u = MAP.d[map_base + k];
                if (u != 0xFFFFFFFFu) {
                    acc += EXP.d[(u * pc.M + m) * pc.D + i];
                }
            }
        } else {
            /* mode == 3u: flat slot-indexed expert reduction for P=1..64 grouped prefill */
            for (uint k = 0u; k < pc.top_k; ++k) {
                uint slot = MAP.d[map_base + k];
                if (slot != 0xFFFFFFFFu) {
                    acc += EXP.d[slot * pc.D + i];
                }
            }
        }

        uint hc_base  = m * pc.hc * pc.D;
        uint inj_base = m * pc.hc;
        for (uint s = 0u; s < pc.hc; ++s) {
            float w = 2.0 * sc_sigmoid(INJ.d[inj_base + s]);
            RES_HC.d[hc_base + s * pc.D + i] += w * acc;
        }
        return;
    }

    if (pc.mode == 7u) {
        /* Layer-Major CSR scatter-add: ACC[tok_id, i] += sum_{k=beg..end-1} EXP[slot_k, i] */
        uint i = gl_GlobalInvocationID.x;
        if (i >= pc.D || m >= pc.M) return;
        U32Buf TOKS = U32Buf(pc.map_bda);
        U32Buf OFF  = U32Buf(pc.res_hc_bda);
        U32Buf SLTS = U32Buf(pc.inj_bda);
        F32Buf EXP  = F32Buf(pc.exp_bda);
        F32Buf ACC  = F32Buf(pc.shexp_bda);
        uint tid = TOKS.d[m];
        uint beg = OFF.d[m];
        uint end = OFF.d[m + 1u];
        float acc = ACC.d[tid * pc.D + i];
        for (uint k = beg; k < end; ++k) {
            acc += EXP.d[SLTS.d[k] * pc.D + i];
        }
        ACC.d[tid * pc.D + i] = acc;
        return;
    }

    if (pc.mode == 8u) {
        /* Layer-Major HC FFN Post-Combine: res_hc += 2*sigmoid(inj) * (moe_acc + shexp) */
        uint i = gl_GlobalInvocationID.x;
        if (i >= pc.D || m >= pc.M) return;
        float acc = F32Buf(pc.exp_bda).d[m * pc.D + i]
                  + ((pc.shexp_bda != 0ul) ? F32Buf(pc.shexp_bda).d[m * pc.D + i] : 0.0);
        F32Buf RES_HC = F32Buf(pc.res_hc_bda);
        F32Buf INJ    = F32Buf(pc.inj_bda);
        uint hc_base  = m * pc.hc * pc.D;
        uint inj_base = m * pc.hc;
        for (uint s = 0u; s < pc.hc; ++s) {
            float w = 2.0 * sc_sigmoid(INJ.d[inj_base + s]);
            RES_HC.d[hc_base + s * pc.D + i] += w * acc;
        }
        return;
    }

    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint nb   = pc.D >> 5u;
    uint blk  = gl_WorkGroupID.x * 4u + sg;

    if (pc.mode == 2u || pc.mode == 6u) {
        uint64_t src_bda, dst_bda;
        uint ed_M;
        if (pc.mode == 2u) {
            ExpDesc ed = ExpDescBuf(pc.exp_bda).d[gl_WorkGroupID.z];
            src_bda = ed.inter_bda;
            dst_bda = ed.inter_q8_bda;
            ed_M    = ed.M;
        } else {
            PfGemmDescQuant gd = PfGemmDescQuantBuf(pc.exp_bda).d[gl_WorkGroupID.z];
            src_bda = gd.inter_bda;
            dst_bda = gd.inter_q8_bda;
            ed_M    = gd.M;
        }
        if (blk >= nb || m >= ed_M) return;

        F32Buf       SRC = F32Buf(src_bda);
        BlockQ8_1Buf DST = BlockQ8_1Buf(dst_bda);
        float v    = SRC.d[m * pc.D + blk * 32u + lane];
        float amax = subgroupMax(abs(v));
        float d    = amax / 127.0;
        float id   = (d != 0.0) ? (1.0 / d) : 0.0;
        int   q    = clamp(int(round(v * id)), -127, 127);
        int   sumq = subgroupAdd(q);
        uint  qi   = (lane & 7u) * 4u;
        int   q0   = subgroupShuffle(q, qi);
        int   q1   = subgroupShuffle(q, qi + 1u);
        int   q2   = subgroupShuffle(q, qi + 2u);
        int   q3   = subgroupShuffle(q, qi + 3u);

        uint out_blk = m * nb + blk;
        if (lane < 8u) DST.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
        if (lane == 0u) {
            DST.b[out_blk].d = sc_to_f16_rte(d);
            DST.b[out_blk].s = sc_to_f16_rte(float(sumq) * d);
        }
        return;
    }

    /* mode == 1: Fused shexp SiLU(g) * u * shexp_gate[m] -> BlockQ8_1 (Wave32, 0 barriers!) */
    if (blk >= nb || m >= pc.M) return;
    F32Buf G  = F32Buf(pc.exp_bda);
    F32Buf U  = F32Buf(pc.shexp_bda);
    F32Buf SG = F32Buf(pc.map_bda);
    uint idx  = m * pc.D + blk * 32u + lane;
    float v    = sc_silu(G.d[idx]) * U.d[idx] * SG.d[m];
    float amax = subgroupMax(abs(v));
    float d    = amax / 127.0;
    float id   = (d != 0.0) ? (1.0 / d) : 0.0;
    int   q    = clamp(int(round(v * id)), -127, 127);
    int   sumq = subgroupAdd(q);
    uint  qi   = (lane & 7u) * 4u;
    int   q0   = subgroupShuffle(q, qi);
    int   q1   = subgroupShuffle(q, qi + 1u);
    int   q2   = subgroupShuffle(q, qi + 2u);
    int   q3   = subgroupShuffle(q, qi + 3u);

    BlockQ8_1Buf DST = BlockQ8_1Buf(pc.res_hc_bda);
    uint out_blk = m * nb + blk;
    if (lane < 8u) DST.b[out_blk].qs[lane] = sc_pack_i8x4(q0, q1, q2, q3);
    if (lane == 0u) {
        DST.b[out_blk].d = sc_to_f16_rte(d);
        DST.b[out_blk].s = sc_to_f16_rte(float(sumq) * d);
    }
}
