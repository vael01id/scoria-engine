#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
#include "common_bda.glsl"

/* Production batched EXL3 mul1 MoE SwiGLU shader (RDNA2 Wave32, FP16_EXACT).
 * Handles all 6 EXL3-KFC-3.25bpw bitrates: BITS2 in {4, 5, 6, 7, 8, 10}.
 *
 * Expert blob layout at exp_bda (16KB header + contiguous trellis payloads):
 *   [0..4096)     gate.suh (f16[2048])    [4096..5120)   gate.svh (f16[512])
 *   [5120..9216)  up.suh   (f16[2048])    [9216..10240)  up.svh   (f16[512])
 *   [10240..11264) down.suh (f16[512])    [11264..15360) down.svh (f16[2048])
 *   [15360..16384) meta (magic, b2_gu, b2_dn, total_len)
 *   [16384..)      gate.trellis | up.trellis | down.trellis
 *
 * Specialization constants:
 *   OP      = 0: xform_gu (gx = max_M, gy = n_act)
 *   OP      = 1: swiglu_xform_d (gx = max_M, gy = n_act)
 *   OP      = 2: gemv_gu (gx = ff_dim/128, gy = n_bucket, gz = 0:gate/1:up)
 *   OP      = 3: gemv_down (gx = hidden/128, gy = n_bucket)
 *   BITS2   = 4, 5, 6, 7, 8, or 10 (ignored for OP=0,1)
 *   BATCH_M = 1, 2, or 4
 *   N_WAVES = 1 or 2
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint OP      = 2u;
layout(constant_id = 1) const uint BITS2   = 6u;
layout(constant_id = 2) const uint BATCH_M = 1u;
layout(constant_id = 3) const uint N_WAVES = 1u;

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer F32Vec2Buf {
    vec2 d[];
};

struct Exl3MoeDesc {
    uint64_t exp_bda;
    uint64_t x_bda;
    uint64_t xh_g_bda;
    uint64_t xh_u_bda;
    uint64_t xh_d_bda;
    uint64_t gate_bda;
    uint64_t up_bda;
    uint64_t out_bda;
    uint     M;
    uint     b2_gu;
    uint     b2_dn;
    uint     pad0;
    float    rw0;
    float    rw1;
    float    rw2;
    float    rw3;
}; /* 96 bytes */

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer Exl3MoeDescBuf {
    Exl3MoeDesc d[];
};

layout(push_constant) uniform Push {
    uint64_t desc_bda;
    uint     hidden;
    uint     ff_dim;
    uint     flags; /* bit0 = accum on down */
    uint     pad0;
} pc;

const uint64_t OFF_G_SUH = 0ul;
const uint64_t OFF_G_SVH = 4096ul;
const uint64_t OFF_U_SUH = 5120ul;
const uint64_t OFF_U_SVH = 9216ul;
const uint64_t OFF_D_SUH = 10240ul;
const uint64_t OFF_D_SVH = 11264ul;
const uint64_t OFF_TRELL = 16384ul;

const float HAD128_INV = 0.08838834764831845;
const uint  K_WAVES    = 4u / N_WAVES;
const uint  TILES_W    = 8u / N_WAVES;
const uint  TILE_U32   = 4u * BITS2;

shared float s_red[4][128];
shared uint  s_tile[4][160];

uint wrap_w(uint i, uint words) {
    return i >= words ? (i - words) : i;
}

uint mul1_hash(uint w) {
    return (w & 0xFFFFu) * 0x83DCD12Du;
}

void had128_wave(inout vec4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = vec4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    [[unroll]] for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        bool hi = (lane & mask) != 0u;
        vec4 p4 = subgroupShuffleXor(v, mask);
        v = hi ? (p4 - v) : (v + p4);
    }
    v *= HAD128_INV;
}

vec2 decode_mul1_fp16_pair(uint w0, uint w1) {
    uint s0 = dotPacked4x8EXT(mul1_hash(w0), 0x01010101u) + 0x6400u;
    uint s1 = dotPacked4x8EXT(mul1_hash(w1), 0x01010101u) + 0x6400u;
    f16vec2 h = f16vec2(uint16BitsToFloat16(uint16_t(s0)), uint16BitsToFloat16(uint16_t(s1)));
    const f16vec2 k_inv  = f16vec2(uint16BitsToFloat16(uint16_t(0x1EEEu)));
    const f16vec2 k_bias = f16vec2(uint16BitsToFloat16(uint16_t(0xC931u)));
    return vec2(fma(h, k_inv, k_bias));
}

void acc_tile(
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    vec4 x0123[BATCH_M],
    inout vec2 acc[BATCH_M]
) {
    vec2 f01 = decode_mul1_fp16_pair(w0, w1);
    vec2 f23 = decode_mul1_fp16_pair(w2, w3);
    vec2 f45 = decode_mul1_fp16_pair(w4, w5);
    vec2 f67 = decode_mul1_fp16_pair(w6, w7);
    [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm) {
        vec4 xv = x0123[tm];
        acc[tm].x = fma(f01.x, xv.x, acc[tm].x);
        acc[tm].x = fma(f01.y, xv.y, acc[tm].x);
        acc[tm].x = fma(f23.x, xv.z, acc[tm].x);
        acc[tm].x = fma(f23.y, xv.w, acc[tm].x);
        acc[tm].y = fma(f45.x, xv.x, acc[tm].y);
        acc[tm].y = fma(f45.y, xv.y, acc[tm].y);
        acc[tm].y = fma(f67.x, xv.z, acc[tm].y);
        acc[tm].y = fma(f67.y, xv.w, acc[tm].y);
    }
}

void main() {
    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;

    if (OP == 0u) {
        uint tm = gl_WorkGroupID.x;
        Exl3MoeDesc desc = Exl3MoeDescBuf(pc.desc_bda).d[gl_WorkGroupID.y];
        if (tm >= desc.M) return;
        uint xtok = (desc.pad0 != 0u) ? (((desc.pad0 >> (tm * 8u)) & 0xFFu) - 1u) : tm;
        uint bpw = (pc.hidden >> 7u) >> 2u; /* 4 for hidden=2048 */
        F32Vec4Buf X   = F32Vec4Buf(desc.x_bda + uint64_t(xtok) * uint64_t(pc.hidden) * 4ul);
        U32Vec2Buf SG  = U32Vec2Buf(desc.exp_bda + OFF_G_SUH);
        U32Vec2Buf SU  = U32Vec2Buf(desc.exp_bda + OFF_U_SUH);
        F32Vec4Buf OG  = F32Vec4Buf(desc.xh_g_bda + uint64_t(tm) * uint64_t(pc.hidden) * 4ul);
        F32Vec4Buf OU  = F32Vec4Buf(desc.xh_u_bda + uint64_t(tm) * uint64_t(pc.hidden) * 4ul);
        for (uint b = 0u; b < bpw; ++b) {
            uint qidx = (sg * bpw + b) * 32u + lane;
            vec4 x = X.d[qidx];
            uvec2 spg = SG.d[qidx];
            vec4 vg = x * vec4(unpackHalf2x16(spg.x), unpackHalf2x16(spg.y));
            had128_wave(vg, lane);
            OG.d[qidx] = vg;
            uvec2 spu = SU.d[qidx];
            vec4 vu = x * vec4(unpackHalf2x16(spu.x), unpackHalf2x16(spu.y));
            had128_wave(vu, lane);
            OU.d[qidx] = vu;
        }
        return;
    }

    if (OP == 1u) {
        uint tm = gl_WorkGroupID.x;
        Exl3MoeDesc desc = Exl3MoeDescBuf(pc.desc_bda).d[gl_WorkGroupID.y];
        if (tm >= desc.M) return;
        uint nblk = pc.ff_dim >> 7u; /* 4 for ff_dim=512 */
        F32Vec4Buf G   = F32Vec4Buf(desc.gate_bda + uint64_t(tm) * uint64_t(pc.ff_dim) * 4ul);
        F32Vec4Buf U   = F32Vec4Buf(desc.up_bda   + uint64_t(tm) * uint64_t(pc.ff_dim) * 4ul);
        U32Vec2Buf SD  = U32Vec2Buf(desc.exp_bda + OFF_D_SUH);
        F32Vec4Buf OD  = F32Vec4Buf(desc.xh_d_bda + uint64_t(tm) * uint64_t(pc.ff_dim) * 4ul);
        for (uint blk = sg; blk < nblk; blk += 4u) {
            uint qidx = blk * 32u + lane;
            vec4 g = G.d[qidx];
            vec4 u = U.d[qidx];
            vec4 v = vec4(sc_silu(g.x) * u.x, sc_silu(g.y) * u.y, sc_silu(g.z) * u.z, sc_silu(g.w) * u.w);
            uvec2 spd = SD.d[qidx];
            v *= vec4(unpackHalf2x16(spd.x), unpackHalf2x16(spd.y));
            had128_wave(v, lane);
            OD.d[qidx] = v;
        }
        return;
    }

    Exl3MoeDesc desc = Exl3MoeDescBuf(pc.desc_bda).d[gl_WorkGroupID.y];
    bool is_down = (OP == 3u);
    bool is_up   = (OP == 2u && gl_WorkGroupID.z == 1u);
    uint K = is_down ? pc.ff_dim : pc.hidden;
    uint N = is_down ? pc.hidden : pc.ff_dim;
    uint64_t sz_gu = uint64_t(desc.b2_gu) * 65536ul; /* (hidden/16)*(ff_dim/16)*16*b2 bytes for 2048x512 */
    if (pc.hidden != 2048u || pc.ff_dim != 512u) {
        sz_gu = uint64_t(pc.hidden >> 4u) * uint64_t(pc.ff_dim >> 4u) * uint64_t(desc.b2_gu) * 16ul;
    }
    uint64_t t_base  = desc.exp_bda + OFF_TRELL + (is_down ? (2ul * sz_gu) : (is_up ? sz_gu : 0ul));
    uint64_t x_base  = is_down ? desc.xh_d_bda : (is_up ? desc.xh_u_bda : desc.xh_g_bda);
    uint64_t sv_base = desc.exp_bda + (is_down ? OFF_D_SVH : (is_up ? OFF_U_SVH : OFF_G_SVH));
    uint64_t o_base  = is_down ? desc.out_bda  : (is_up ? desc.up_bda   : desc.gate_bda);

    uint nWave  = sg & (N_WAVES - 1u);
    uint kWave  = sg / N_WAVES;
    uint nb0    = gl_WorkGroupID.x * 8u;
    uint nbWave = nb0 + nWave * TILES_W;
    uint KT     = K >> 4u;
    uint NT     = N >> 4u;
    uint m      = lane & 3u;
    uint col0   = lane >> 2u;

    uint k2_i1 = 0u, k2_i0 = 0u, k2_sh = 0u;
    if (BITS2 == 4u) {
        k2_i1 = lane >> 1u;
        k2_i0 = (k2_i1 + 15u) & 15u;
        k2_sh = ((lane & 1u) == 0u) ? 16u : 0u;
    }
    uint k3_i0 = 0u, k3_i2 = 0u, k3_s2 = 0u;
    if (BITS2 == 6u) {
        uint t0 = lane << 3u;
        uint b1 = (t0 + 257u) * 3u;
        k3_i0 = wrap_w((b1 - 16u) >> 5u, 24u);
        k3_i2 = wrap_w((b1 + 20u) >> 5u, 24u);
        k3_s2 = (0u - (b1 + 21u)) & 31u;
    }
    uint hf_lo7 = 0u, hf_hi7 = 0u, hf_s7 = 0u;
    uint hf_lo3 = 0u, hf_hi3 = 0u, hf_s3 = 0u;
    if (BITS2 == 5u || BITS2 == 7u) {
        const uint KA    = BITS2 >> 1u;
        const uint WORDS = 4u * BITS2;
        const uint GSPAN = 18u + 3u * KA;
        uint e7 = (lane * 4u + 4u + 128u) * BITS2;
        uint e3 = e7 - 2u * BITS2;
        hf_hi7 = wrap_w((e7 - 1u) >> 5u, WORDS);
        hf_lo7 = wrap_w((e7 - GSPAN) >> 5u, WORDS);
        hf_s7  = (0u - e7) & 31u;
        hf_hi3 = wrap_w((e3 - 1u) >> 5u, WORDS);
        hf_lo3 = wrap_w((e3 - GSPAN) >> 5u, WORDS);
        hf_s3  = (0u - e3) & 31u;
    }
    uint k5_idx0 = 0u, k5_idx1 = 0u, k5_idx2 = 0u, k5_sh = 0u;
    if (BITS2 == 10u) {
        uint t0 = lane << 3u;
        uint b0 = (t0 + 257u) * 5u - 16u;
        uint b2 = b0 + 51u;
        uint iend = wrap_w((b2 - 1u) >> 5u, 40u);
        k5_idx2 = iend;
        k5_idx1 = (iend == 0u) ? 39u : (iend - 1u);
        k5_idx0 = (k5_idx1 == 0u) ? 39u : (k5_idx1 - 1u);
        k5_sh   = (0u - b2) & 31u;
    }
    uint shuf4  = (lane + 31u) & 31u;
    uint clampL = min(lane, TILE_U32 - 1u);

    vec2 acc[TILES_W][BATCH_M];
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni)
        [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm)
            acc[ni][tm] = vec2(0.0);

    for (uint kt = kWave; kt < KT; kt += K_WAVES) {
        vec4 x0123[BATCH_M];
        [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm) {
            if (tm < desc.M) {
                F32Vec2Buf X2 = F32Vec2Buf(x_base + (uint64_t(tm) * uint64_t(K) + uint64_t(kt * 16u)) * 4ul);
                x0123[tm] = vec4(X2.d[m], X2.d[m + 4u]);
            } else {
                x0123[tm] = vec4(0.0);
            }
        }
        uint64_t rowTileBase = t_base + uint64_t((kt * NT + nbWave) * TILE_U32) * 4ul;

        if (BITS2 == 8u) {
            U32Buf T = U32Buf(rowTileBase);
            uint tb[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tb[ni] = T.d[ni * 32u + lane];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint b = tb[ni];
                uint a = subgroupShuffle(b, shuf4);
                uint s = (b >> 20u) | (a << 12u);
                acc_tile((s >> 8u) & 0xFFFFu, (s >> 4u) & 0xFFFFu, s & 0xFFFFu, b >> 16u,
                         (b >> 12u) & 0xFFFFu, (b >> 8u) & 0xFFFFu, (b >> 4u) & 0xFFFFu, b & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else if (BITS2 == 6u) {
            U32Buf T = U32Buf(rowTileBase);
            uint tw[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tw[ni] = T.d[ni * 24u + clampL];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint a = subgroupShuffle(tw[ni], k3_i0);
                uint b = subgroupShuffle(tw[ni], k3_i2);
                uint64_t m64 = (uint64_t(a) << 32ul) | uint64_t(b);
                uint t7 = uint(m64 >> k3_s2);
                uint t3 = uint(m64 >> (k3_s2 + 12u));
                acc_tile((t3 >> 9u) & 0xFFFFu, (t3 >> 6u) & 0xFFFFu, (t3 >> 3u) & 0xFFFFu, t3 & 0xFFFFu,
                         (t7 >> 9u) & 0xFFFFu, (t7 >> 6u) & 0xFFFFu, (t7 >> 3u) & 0xFFFFu, t7 & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else if (BITS2 == 4u) {
            U32Buf T = U32Buf(rowTileBase);
            uint tw[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tw[ni] = T.d[ni * 16u + clampL];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint a = subgroupShuffle(tw[ni], k2_i0);
                uint b = subgroupShuffle(tw[ni], k2_i1);
                uint u = uint(((uint64_t(a) << 32ul) | uint64_t(b)) >> k2_sh);
                acc_tile((u >> 14u) & 0xFFFFu, (u >> 12u) & 0xFFFFu, (u >> 10u) & 0xFFFFu, (u >> 8u) & 0xFFFFu,
                         (u >> 6u) & 0xFFFFu,  (u >> 4u) & 0xFFFFu,  (u >> 2u) & 0xFFFFu,  u & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else if (BITS2 == 5u || BITS2 == 7u) {
            const uint KA = BITS2 >> 1u;
            U32Buf T = U32Buf(rowTileBase);
            uint tw[TILES_W];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) tw[ni] = T.d[ni * TILE_U32 + clampL];
            [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
                uint a7 = subgroupShuffle(tw[ni], hf_lo7);
                uint b7 = subgroupShuffle(tw[ni], hf_hi7);
                uint t7 = uint(((uint64_t(a7) << 32ul) | uint64_t(b7)) >> hf_s7);
                uint a3 = subgroupShuffle(tw[ni], hf_lo3);
                uint b3 = subgroupShuffle(tw[ni], hf_hi3);
                uint t3 = uint(((uint64_t(a3) << 32ul) | uint64_t(b3)) >> hf_s3);
                acc_tile((t3 >> (3u * KA + 2u)) & 0xFFFFu, (t3 >> (2u * KA + 1u)) & 0xFFFFu,
                         (t3 >> (KA + 1u)) & 0xFFFFu, t3 & 0xFFFFu,
                         (t7 >> (3u * KA + 2u)) & 0xFFFFu, (t7 >> (2u * KA + 1u)) & 0xFFFFu,
                         (t7 >> (KA + 1u)) & 0xFFFFu, t7 & 0xFFFFu,
                         x0123, acc[ni]);
            }
        } else {
            const uint GRP_T = (TILES_W >= 4u) ? 4u : TILES_W;
            const uint GRPS  = TILES_W / GRP_T;
            const uint GRP_W = GRP_T * 40u;
            const uint LOADS = (GRP_W + 31u) >> 5u;
            [[unroll]] for (uint grp = 0u; grp < GRPS; ++grp) {
                U32Buf T = U32Buf(rowTileBase + uint64_t(grp * GRP_W) * 4ul);
                [[unroll]] for (uint u = 0u; u < LOADS; ++u) {
                    uint idx = u * 32u + lane;
                    if (idx < GRP_W) s_tile[sg][idx] = T.d[idx];
                }
                subgroupMemoryBarrierShared();
                [[unroll]] for (uint ti = 0u; ti < GRP_T; ++ti) {
                    uint bo = ti * 40u;
                    uint u0 = s_tile[sg][bo + k5_idx0];
                    uint u1 = s_tile[sg][bo + k5_idx1];
                    uint u2 = s_tile[sg][bo + k5_idx2];
                    uint lo  = uint(((uint64_t(u1) << 32ul) | uint64_t(u2)) >> k5_sh);
                    uint mid = uint(((uint64_t(u0) << 32ul) | uint64_t(u1)) >> k5_sh);
                    uint m0  = (lo >> 20u) | (mid << 12u);
                    acc_tile((m0 >> 15u) & 0xFFFFu, (m0 >> 10u) & 0xFFFFu, (m0 >> 5u) & 0xFFFFu, m0 & 0xFFFFu,
                             (lo >> 15u) & 0xFFFFu, (lo >> 10u) & 0xFFFFu, (lo >> 5u) & 0xFFFFu, lo & 0xFFFFu,
                             x0123, acc[grp * GRP_T + ti]);
                }
            }
        }
    }

    U32Vec2Buf SV = U32Vec2Buf(sv_base + uint64_t(nb0 * 16u) * 2ul);
    uvec2 svp = (sg == 0u) ? SV.d[lane] : uvec2(0u);
    vec4  sv  = (sg == 0u) ? vec4(unpackHalf2x16(svp.x), unpackHalf2x16(svp.y)) : vec4(0.0);

    float rws[4] = float[4](desc.rw0, desc.rw1, desc.rw2, desc.rw3);
    uint colBase = nWave * TILES_W * 16u;
    [[unroll]] for (uint tm = 0u; tm < BATCH_M; ++tm) {
        if (tm >= desc.M) break;
        if (tm > 0u) barrier();
        [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
            vec2 v = acc[ni][tm];
            v += subgroupShuffleXor(v, 1u);
            v += subgroupShuffleXor(v, 2u);
            if (m == 0u) {
                s_red[kWave][colBase + ni * 16u + col0]      = v.x;
                s_red[kWave][colBase + ni * 16u + col0 + 8u] = v.y;
            }
        }
        barrier();
        if (sg == 0u) {
            uint base4 = lane * 4u;
            vec4 v = vec4(0.0);
            [[unroll]] for (uint w = 0u; w < K_WAVES; ++w)
                v += vec4(s_red[w][base4], s_red[w][base4 + 1u], s_red[w][base4 + 2u], s_red[w][base4 + 3u]);
            had128_wave(v, lane);
            v *= sv;
            if (is_down) v *= rws[tm];
            F32Vec4Buf OUT = F32Vec4Buf(o_base + (uint64_t(tm) * uint64_t(N) + uint64_t(nb0 * 16u)) * 4ul);
            if (is_down && (pc.flags & 1u) != 0u) OUT.d[lane] += v;
            else                                  OUT.d[lane]  = v;
        }
    }
}
