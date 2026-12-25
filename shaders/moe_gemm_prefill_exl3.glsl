#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
#include "common_bda.glsl"

/* Production RDNA2 non-WMMA Wave32 INT8-dp4a EXL3 mul1 Prefill MoE GEMM.
 * Modeled on shifter-780m exl3_gemm_rdna2.comp, extended to ALL 6 EXL3-KFC bitrates
 * (BITS2 in {4, 5, 6, 7, 8, 10}) with self-contained 16KB-header expert blobs.
 *
 * Activation record stride: 16 + K bytes (rounded to 16B):
 *   [0..3] float q1   [4..7] float 0   [8..11] float sumTot   [12..15] uint 0
 *   [16..16+K) int8 a1[K]
 *
 * Specialization constants:
 *   OP      = 0: quant_act (SWIGLU=0: x -> gate+up a_rec; SWIGLU=1: silu(g)*u -> down a_rec)
 *   OP      = 1: gemm_i8   (TM=64, TN=128, KS=64, 256 threads = 8 Wave32)
 *   BITS2   = 4, 5, 6, 7, 8, or 10 (OP=1 only)
 *   STAGE   = 0: gate+up (gz=0 gate, gz=1 up);  1: down (applies rw[tok])
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint OP     = 1u;
layout(constant_id = 1) const uint BITS2  = 6u;
layout(constant_id = 2) const uint STAGE  = 0u;
layout(constant_id = 3) const uint TM_CFG = 16u; /* 16 (M<=16 packed) or 64 */

layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16Buf {
    uint16_t d[];
};

/* Per-expert prefill descriptor (96 bytes, 8B-aligned) */
struct Exl3PfDesc {
    uint64_t exp_bda;      /* 16KB-header EXL3 expert blob */
    uint64_t x_bda;        /* STAGE=0: FP32[M, hidden] gathered tokens */
    uint64_t a_rec_g_bda;  /* OP=0/1: gate (or down) a_rec[M, a_stride] */
    uint64_t a_rec_u_bda;  /* OP=0/1: up a_rec[M, a_stride] */
    uint64_t gate_bda;     /* FP32[M, ff_dim] */
    uint64_t up_bda;       /* FP32[M, ff_dim] */
    uint64_t out_bda;      /* STAGE=1: FP32[M, hidden] */
    uint64_t rw_bda;       /* STAGE=1: FP32[M] routing weights */
    uint     M;            /* token count for this expert */
    uint     b2_gu;
    uint     b2_dn;
    uint     a_stride;     /* 16 + K (16B-aligned) */
    uint     tok_off;      /* 0 = contiguous x_bda, 1 = gather via tok_pack */
    uint     tok_pack[4];  /* up to 16 x 8-bit relative token offsets (when tok_off != 0) */
    uint     pad0;
    uint     pad1;
    uint     pad2;
}; /* 112 bytes */

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer Exl3PfDescBuf {
    Exl3PfDesc d[];
};

layout(push_constant) uniform Push {
    uint64_t desc_bda;
    uint     hidden;
    uint     ff_dim;
    uint     t0;           /* token tile offset (TM=64 multiples) for OP=1, or 0 */
    uint     pad0;
} pc;

const uint64_t OFF_G_SUH = 0ul;
const uint64_t OFF_G_SVH = 4096ul;
const uint64_t OFF_U_SUH = 5120ul;
const uint64_t OFF_U_SVH = 9216ul;
const uint64_t OFF_D_SUH = 10240ul;
const uint64_t OFF_D_SVH = 11264ul;
const uint64_t OFF_TRELL = 16384ul;

const float HAD128_INV    = 0.08838834764831845;
const float MUL1_I8_SCALE = 4.0 * 0.00676727294921875;
const float MUL1_I8_BIAS  = 0.231689453125 * 0.00676727294921875;
const uint  EXL3_A1_OFF   = 16u;

const uint TN       = 128u;
const uint TM       = 64u;
const uint KS       = 64u;
const uint KP_U32   = 18u; /* KS/4 + 2 = 72B/row, 0-way bank conflict */
const uint TILE_U32 = 4u * BITS2;

shared uint  Wp[TN * KP_U32]; /* 9,216 B (reused in epilogue for 16x128 rows = 8,192 B) */
shared uint  Ap[TM * KP_U32]; /* 4,608 B */
shared uint  St5[8][40];      /* 1,280 B staging for BITS2==10 (5.0 bpw) */
shared float tokSc[TM];
shared float tokBias[TM];
shared float tokRw[TM];
shared float shMax[8];
shared float shSum[8];

uint wrap_w(uint i, uint words) {
    return i >= words ? (i - words) : i;
}

uint mul1_hash(uint w) {
    return (w & 0xFFFFu) * 0x83DCD12Du;
}

uint decode_mul1_u8_byte(uint w) {
    return (dotPacked4x8EXT(mul1_hash(w), 0x01010101u) + 3u) >> 2u;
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

void quant_one_vec(uint K, uint64_t suh_bda, uint64_t out_bda, uint sg, uint lane, vec4 xbuf[4], uint nblk) {
    U32Vec2Buf SUH = U32Vec2Buf(suh_bda);
    vec4 vbuf[4];
    float lmax = 0.0;
    for (uint i = 0u; i < 4u; ++i) {
        uint blk = sg + i * 8u;
        if (blk < nblk) {
            uint qidx = blk * 32u + lane;
            uvec2 sp = SUH.d[qidx];
            vec4 v = xbuf[i] * vec4(unpackHalf2x16(sp.x), unpackHalf2x16(sp.y));
            had128_wave(v, lane);
            vbuf[i] = v;
            lmax = max(lmax, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
        } else {
            vbuf[i] = vec4(0.0);
        }
    }
    lmax = subgroupMax(lmax);
    if (subgroupElect()) shMax[sg] = lmax;
    barrier();
    float amax  = subgroupMax(lane < 8u ? shMax[lane] : 0.0);
    float q1    = max(amax, 1e-12) / 127.0;
    float invQ1 = 1.0 / q1;

    U32Buf O1 = U32Buf(out_bda + uint64_t(EXL3_A1_OFF));
    int sum1 = 0;
    for (uint i = 0u; i < 4u; ++i) {
        uint blk = sg + i * 8u;
        if (blk < nblk) {
            uint qidx = blk * 32u + lane;
            ivec4 qi1 = ivec4(clamp(round(vbuf[i] * invQ1), vec4(-127.0), vec4(127.0)));
            O1.d[qidx] = sc_pack_i8x4(qi1.x, qi1.y, qi1.z, qi1.w);
            sum1 += qi1.x + qi1.y + qi1.z + qi1.w;
        }
    }
    float lsum = q1 * float(subgroupAdd(sum1));
    if (subgroupElect()) shSum[sg] = lsum;
    barrier();
    if (sg == 0u) {
        float tot = subgroupAdd(lane < 8u ? shSum[lane] : 0.0);
        if (lane == 0u) {
            F32Buf H = F32Buf(out_bda);
            H.d[0] = q1;
            H.d[1] = 0.0;
            H.d[2] = tot;
            U32Buf(out_bda).d[3] = 0u;
        }
    }
    barrier();
}

void store_i8_quads(
    uint w0, uint w1, uint w2, uint w3,
    uint w4, uint w5, uint w6, uint w7,
    uint sg, uint lane, uint ktLocal
) {
    uint p01 = decode_mul1_u8_byte(w0) | (decode_mul1_u8_byte(w1) << 8u);
    uint p23 = decode_mul1_u8_byte(w2) | (decode_mul1_u8_byte(w3) << 8u);
    uint p45 = decode_mul1_u8_byte(w4) | (decode_mul1_u8_byte(w5) << 8u);
    uint p67 = decode_mul1_u8_byte(w6) | (decode_mul1_u8_byte(w7) << 8u);
    uint q01 = subgroupShuffleXor(p01, 1u);
    uint q23 = subgroupShuffleXor(p23, 1u);
    uint q45 = subgroupShuffleXor(p45, 1u);
    uint q67 = subgroupShuffleXor(p67, 1u);
    if ((lane & 1u) == 0u) {
        uint col0   = lane >> 2u;
        uint kOff   = ktLocal * 4u + ((lane & 2u) >> 1u);
        uint nBase0 = (sg * 16u + col0) * KP_U32;
        uint nBase1 = (sg * 16u + col0 + 8u) * KP_U32;
        Wp[nBase0 + kOff]      = (p01 | (q01 << 16u)) ^ 0x80808080u;
        Wp[nBase0 + kOff + 2u] = (p23 | (q23 << 16u)) ^ 0x80808080u;
        Wp[nBase1 + kOff]      = (p45 | (q45 << 16u)) ^ 0x80808080u;
        Wp[nBase1 + kOff + 2u] = (p67 | (q67 << 16u)) ^ 0x80808080u;
    }
}

void main() {
    uint tid  = gl_LocalInvocationID.x;
    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;

    if (OP == 0u) {
        /* Grid: (M, n_exps, 1) — each WG handles 1 token of 1 expert */
        Exl3PfDesc desc = Exl3PfDescBuf(pc.desc_bda).d[gl_WorkGroupID.y];
        uint tok = gl_WorkGroupID.x;
        if (tok >= desc.M) return;
        uint K    = (STAGE == 0u) ? pc.hidden : pc.ff_dim;
        uint nblk = K >> 7u; /* 16 for 2048, 4 for 512 */
        vec4 xbuf[4];
        if (STAGE == 0u) {
            uint xtok = tok;
            if (desc.tok_off == 1u) {
                xtok = (desc.tok_pack[tok >> 2u] >> ((tok & 3u) * 8u)) & 0xFFu;
            } else if (desc.tok_off == 2u) {
                uint64_t tidx_bda = uint64_t(desc.pad0) | (uint64_t(desc.pad1) << 32ul);
                xtok = U32Buf(tidx_bda).d[tok];
            }
            F32Vec4Buf X = F32Vec4Buf(desc.x_bda + uint64_t(xtok) * uint64_t(K) * 4ul);
            for (uint i = 0u; i < 4u; ++i) {
                uint blk = sg + i * 8u;
                xbuf[i] = (blk < nblk) ? X.d[blk * 32u + lane] : vec4(0.0);
            }
            uint64_t og = desc.a_rec_g_bda + uint64_t(tok) * uint64_t(desc.a_stride);
            uint64_t ou = desc.a_rec_u_bda + uint64_t(tok) * uint64_t(desc.a_stride);
            quant_one_vec(K, desc.exp_bda + OFF_G_SUH, og, sg, lane, xbuf, nblk);
            quant_one_vec(K, desc.exp_bda + OFF_U_SUH, ou, sg, lane, xbuf, nblk);
        } else {
            F32Vec4Buf G = F32Vec4Buf(desc.gate_bda + uint64_t(tok) * uint64_t(K) * 4ul);
            F32Vec4Buf U = F32Vec4Buf(desc.up_bda   + uint64_t(tok) * uint64_t(K) * 4ul);
            for (uint i = 0u; i < 4u; ++i) {
                uint blk = sg + i * 8u;
                if (blk < nblk) {
                    vec4 g = G.d[blk * 32u + lane];
                    vec4 u = U.d[blk * 32u + lane];
                    xbuf[i] = vec4(sc_silu(g.x) * u.x, sc_silu(g.y) * u.y, sc_silu(g.z) * u.z, sc_silu(g.w) * u.w);
                } else {
                    xbuf[i] = vec4(0.0);
                }
            }
            uint64_t od = desc.a_rec_g_bda + uint64_t(tok) * uint64_t(desc.a_stride);
            quant_one_vec(K, desc.exp_bda + OFF_D_SUH, od, sg, lane, xbuf, nblk);
        }
        return;
    }

    /* OP == 1: Wave32 dp4a GEMM (TM=64, TN=128, KS=64)
     * Grid: (N / 128, n_exps, STAGE==0 ? 2 : 1) */
    Exl3PfDesc desc = Exl3PfDescBuf(pc.desc_bda).d[gl_WorkGroupID.y];
    bool is_down = (STAGE == 1u);
    bool is_up   = (STAGE == 0u && gl_WorkGroupID.z == 1u);
    uint K       = is_down ? pc.ff_dim : pc.hidden;
    uint N       = is_down ? pc.hidden : pc.ff_dim;
    uint nb0     = gl_WorkGroupID.x * 8u;
    uint t0      = pc.t0;
    if (t0 >= desc.M || nb0 * 16u >= N) return;
    uint nt      = min(TM, desc.M - t0);

    uint64_t sz_gu = uint64_t(pc.hidden >> 4u) * uint64_t(pc.ff_dim >> 4u) * uint64_t(desc.b2_gu) * 16ul;
    uint64_t tBase = desc.exp_bda + OFF_TRELL + (is_down ? (2ul * sz_gu) : (is_up ? sz_gu : 0ul));
    uint64_t aBase = is_down ? desc.a_rec_g_bda : (is_up ? desc.a_rec_u_bda : desc.a_rec_g_bda);
    uint64_t svBda = desc.exp_bda + (is_down ? OFF_D_SVH : (is_up ? OFF_U_SVH : OFF_G_SVH));
    uint64_t yBda  = is_down ? desc.out_bda : (is_up ? desc.up_bda : desc.gate_bda);

    uint tm_lim = (TM_CFG == 16u) ? 16u : TM;
    if (tid < tm_lim) {
        uint gTok = t0 + min(tid, nt - 1u);
        uint64_t ab = aBase + uint64_t(gTok) * uint64_t(desc.a_stride);
        tokSc[tid]   = (tid < nt) ? (F32Buf(ab).d[0] * MUL1_I8_SCALE) : 0.0;
        tokBias[tid] = (tid < nt) ? (F32Buf(ab).d[2] * MUL1_I8_BIAS)  : 0.0;
        tokRw[tid]   = (tid < nt && is_down) ? F32Buf(desc.rw_bda).d[gTok] : 1.0;
    }

    uint sgN     = (TM_CFG == 16u) ? sg : (sg & 3u);
    uint sgM     = (TM_CFG == 16u) ? 0u : (sg >> 2u);
    uint cLoc    = (lane & 7u) * 2u;
    uint cBase   = (TM_CFG == 16u) ? (sg * 16u + cLoc) : (sgN * 32u + cLoc);
    uint tLoc    = (lane >> 3u) * 4u;
    uint tBaseSt = sgM * 32u + tLoc;

    int acc[2][2][8];
    [[unroll]] for (uint j = 0u; j < 2u; ++j)
        [[unroll]] for (uint i = 0u; i < 2u; ++i)
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                acc[j][i][e] = 0;

    uint KT = K >> 4u;
    uint NT = N >> 4u;
    uint64_t kTileStepBytes = uint64_t(NT * TILE_U32) * 4ul;
    uint64_t wTileBase      = tBase + uint64_t((nb0 + sg) * TILE_U32) * 4ul;

    uint k2_i1 = 0u, k2_i0 = 0u, k2_sh = 0u;
    if (BITS2 == 4u) {
        k2_i1 = lane >> 1u;
        k2_i0 = (k2_i1 + 15u) & 15u;
        k2_sh = ((lane & 1u) == 0u) ? 16u : 0u;
    }
    uint k3_i0 = 0u, k3_i2 = 0u, k3_s2 = 0u;
    if (BITS2 == 6u) {
        uint t0l = lane << 3u;
        uint b1  = (t0l + 257u) * 3u;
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
        uint t0l = lane << 3u;
        uint b0  = (t0l + 257u) * 5u - 16u;
        uint b2  = b0 + 51u;
        uint iend = wrap_w((b2 - 1u) >> 5u, 40u);
        k5_idx2 = iend;
        k5_idx1 = (iend == 0u) ? 39u : (iend - 1u);
        k5_idx0 = (k5_idx1 == 0u) ? 39u : (k5_idx1 - 1u);
        k5_sh   = (0u - b2) & 31u;
    }
    uint shuf4  = (lane + 31u) & 31u;
    uint clampL = min(lane, TILE_U32 - 1u);

    uint lr     = tid >> 2u;
    uint lq     = tid & 3u;
    uint aTok0  = t0 + min(lr, nt - 1u);
    bool ok0    = lr < nt;
    uint64_t xBase0 = aBase + uint64_t(aTok0) * uint64_t(desc.a_stride) + uint64_t(EXL3_A1_OFF) + uint64_t(lq * 16u);

    for (uint kt = 0u; kt < KT; kt += 4u) {
        if (kt > 0u) barrier();
        if (TM_CFG != 16u || lr < 16u) {
            uvec4 xa0 = ok0 ? U32Vec4Buf(xBase0 + uint64_t(kt * 16u)).d[0] : uvec4(0u);
            uint d0 = lr * KP_U32 + lq * 4u;
            Ap[d0 + 0u] = xa0.x; Ap[d0 + 1u] = xa0.y; Ap[d0 + 2u] = xa0.z; Ap[d0 + 3u] = xa0.w;
        }

        [[unroll]] for (uint kti = 0u; kti < 4u; ++kti) {
            U32Buf Tbuf = U32Buf(wTileBase + uint64_t(kt + kti) * kTileStepBytes);
            if (BITS2 == 8u) {
                uint b = Tbuf.d[lane];
                uint a = subgroupShuffle(b, shuf4);
                uint s = (b >> 20u) | (a << 12u);
                store_i8_quads((s >> 8u) & 0xFFFFu, (s >> 4u) & 0xFFFFu, s & 0xFFFFu, b >> 16u,
                               (b >> 12u) & 0xFFFFu, (b >> 8u) & 0xFFFFu, (b >> 4u) & 0xFFFFu, b & 0xFFFFu,
                               sg, lane, kti);
            } else if (BITS2 == 6u) {
                uint tw = Tbuf.d[clampL];
                uint a = subgroupShuffle(tw, k3_i0);
                uint b = subgroupShuffle(tw, k3_i2);
                uint64_t m64 = (uint64_t(a) << 32ul) | uint64_t(b);
                uint t7 = uint(m64 >> k3_s2);
                uint t3 = uint(m64 >> (k3_s2 + 12u));
                store_i8_quads((t3 >> 9u) & 0xFFFFu, (t3 >> 6u) & 0xFFFFu, (t3 >> 3u) & 0xFFFFu, t3 & 0xFFFFu,
                               (t7 >> 9u) & 0xFFFFu, (t7 >> 6u) & 0xFFFFu, (t7 >> 3u) & 0xFFFFu, t7 & 0xFFFFu,
                               sg, lane, kti);
            } else if (BITS2 == 4u) {
                uint tw = Tbuf.d[clampL];
                uint a = subgroupShuffle(tw, k2_i0);
                uint b = subgroupShuffle(tw, k2_i1);
                uint u = uint(((uint64_t(a) << 32ul) | uint64_t(b)) >> k2_sh);
                store_i8_quads((u >> 14u) & 0xFFFFu, (u >> 12u) & 0xFFFFu, (u >> 10u) & 0xFFFFu, (u >> 8u) & 0xFFFFu,
                               (u >> 6u) & 0xFFFFu,  (u >> 4u) & 0xFFFFu,  (u >> 2u) & 0xFFFFu,  u & 0xFFFFu,
                               sg, lane, kti);
            } else if (BITS2 == 5u || BITS2 == 7u) {
                const uint KA = BITS2 >> 1u;
                uint tw = Tbuf.d[clampL];
                uint a7 = subgroupShuffle(tw, hf_lo7);
                uint b7 = subgroupShuffle(tw, hf_hi7);
                uint t7 = uint(((uint64_t(a7) << 32ul) | uint64_t(b7)) >> hf_s7);
                uint a3 = subgroupShuffle(tw, hf_lo3);
                uint b3 = subgroupShuffle(tw, hf_hi3);
                uint t3 = uint(((uint64_t(a3) << 32ul) | uint64_t(b3)) >> hf_s3);
                store_i8_quads((t3 >> (3u * KA + 2u)) & 0xFFFFu, (t3 >> (2u * KA + 1u)) & 0xFFFFu,
                               (t3 >> (KA + 1u)) & 0xFFFFu, t3 & 0xFFFFu,
                               (t7 >> (3u * KA + 2u)) & 0xFFFFu, (t7 >> (2u * KA + 1u)) & 0xFFFFu,
                               (t7 >> (KA + 1u)) & 0xFFFFu, t7 & 0xFFFFu,
                               sg, lane, kti);
            } else {
                St5[sg][lane] = Tbuf.d[lane];
                if (lane < 8u) St5[sg][32u + lane] = Tbuf.d[32u + lane];
                subgroupMemoryBarrierShared();
                uint u0 = St5[sg][k5_idx0];
                uint u1 = St5[sg][k5_idx1];
                uint u2 = St5[sg][k5_idx2];
                uint lo  = uint(((uint64_t(u1) << 32ul) | uint64_t(u2)) >> k5_sh);
                uint mid = uint(((uint64_t(u0) << 32ul) | uint64_t(u1)) >> k5_sh);
                uint m0  = (lo >> 20u) | (mid << 12u);
                store_i8_quads((m0 >> 15u) & 0xFFFFu, (m0 >> 10u) & 0xFFFFu, (m0 >> 5u) & 0xFFFFu, m0 & 0xFFFFu,
                               (lo >> 15u) & 0xFFFFu, (lo >> 10u) & 0xFFFFu, (lo >> 5u) & 0xFFFFu, lo & 0xFFFFu,
                               sg, lane, kti);
            }
        }
        barrier();

        if (TM_CFG == 16u) {
            [[unroll]] for (uint kk = 0u; kk < 16u; ++kk) {
                int wq00 = int(Wp[(cBase +  0u) * KP_U32 + kk]);
                int wq01 = int(Wp[(cBase +  1u) * KP_U32 + kk]);
                int aq00 = int(Ap[(tBaseSt +  0u) * KP_U32 + kk]);
                int aq01 = int(Ap[(tBaseSt +  1u) * KP_U32 + kk]);
                int aq02 = int(Ap[(tBaseSt +  2u) * KP_U32 + kk]);
                int aq03 = int(Ap[(tBaseSt +  3u) * KP_U32 + kk]);
                acc[0][0][0] += dotPacked4x8EXT(aq00, wq00); acc[0][0][1] += dotPacked4x8EXT(aq00, wq01);
                acc[0][0][2] += dotPacked4x8EXT(aq01, wq00); acc[0][0][3] += dotPacked4x8EXT(aq01, wq01);
                acc[0][0][4] += dotPacked4x8EXT(aq02, wq00); acc[0][0][5] += dotPacked4x8EXT(aq02, wq01);
                acc[0][0][6] += dotPacked4x8EXT(aq03, wq00); acc[0][0][7] += dotPacked4x8EXT(aq03, wq01);
            }
        } else {
            [[unroll]] for (uint kk = 0u; kk < 16u; kk += 4u) {
                uvec4 wq00 = uvec4(Wp[(cBase+ 0u)*KP_U32+kk], Wp[(cBase+ 0u)*KP_U32+kk+1u], Wp[(cBase+ 0u)*KP_U32+kk+2u], Wp[(cBase+ 0u)*KP_U32+kk+3u]);
                uvec4 wq01 = uvec4(Wp[(cBase+ 1u)*KP_U32+kk], Wp[(cBase+ 1u)*KP_U32+kk+1u], Wp[(cBase+ 1u)*KP_U32+kk+2u], Wp[(cBase+ 1u)*KP_U32+kk+3u]);
                uvec4 wq10 = uvec4(Wp[(cBase+16u)*KP_U32+kk], Wp[(cBase+16u)*KP_U32+kk+1u], Wp[(cBase+16u)*KP_U32+kk+2u], Wp[(cBase+16u)*KP_U32+kk+3u]);
                uvec4 wq11 = uvec4(Wp[(cBase+17u)*KP_U32+kk], Wp[(cBase+17u)*KP_U32+kk+1u], Wp[(cBase+17u)*KP_U32+kk+2u], Wp[(cBase+17u)*KP_U32+kk+3u]);
                uvec4 aq00 = uvec4(Ap[(tBaseSt+ 0u)*KP_U32+kk], Ap[(tBaseSt+ 0u)*KP_U32+kk+1u], Ap[(tBaseSt+ 0u)*KP_U32+kk+2u], Ap[(tBaseSt+ 0u)*KP_U32+kk+3u]);
                uvec4 aq01 = uvec4(Ap[(tBaseSt+ 1u)*KP_U32+kk], Ap[(tBaseSt+ 1u)*KP_U32+kk+1u], Ap[(tBaseSt+ 1u)*KP_U32+kk+2u], Ap[(tBaseSt+ 1u)*KP_U32+kk+3u]);
                uvec4 aq02 = uvec4(Ap[(tBaseSt+ 2u)*KP_U32+kk], Ap[(tBaseSt+ 2u)*KP_U32+kk+1u], Ap[(tBaseSt+ 2u)*KP_U32+kk+2u], Ap[(tBaseSt+ 2u)*KP_U32+kk+3u]);
                uvec4 aq03 = uvec4(Ap[(tBaseSt+ 3u)*KP_U32+kk], Ap[(tBaseSt+ 3u)*KP_U32+kk+1u], Ap[(tBaseSt+ 3u)*KP_U32+kk+2u], Ap[(tBaseSt+ 3u)*KP_U32+kk+3u]);
                uvec4 aq10 = uvec4(Ap[(tBaseSt+16u)*KP_U32+kk], Ap[(tBaseSt+16u)*KP_U32+kk+1u], Ap[(tBaseSt+16u)*KP_U32+kk+2u], Ap[(tBaseSt+16u)*KP_U32+kk+3u]);
                uvec4 aq11 = uvec4(Ap[(tBaseSt+17u)*KP_U32+kk], Ap[(tBaseSt+17u)*KP_U32+kk+1u], Ap[(tBaseSt+17u)*KP_U32+kk+2u], Ap[(tBaseSt+17u)*KP_U32+kk+3u]);
                uvec4 aq12 = uvec4(Ap[(tBaseSt+18u)*KP_U32+kk], Ap[(tBaseSt+18u)*KP_U32+kk+1u], Ap[(tBaseSt+18u)*KP_U32+kk+2u], Ap[(tBaseSt+18u)*KP_U32+kk+3u]);
                uvec4 aq13 = uvec4(Ap[(tBaseSt+19u)*KP_U32+kk], Ap[(tBaseSt+19u)*KP_U32+kk+1u], Ap[(tBaseSt+19u)*KP_U32+kk+2u], Ap[(tBaseSt+19u)*KP_U32+kk+3u]);
                #define D4(a,b) (dotPacked4x8EXT(int((a).x),int((b).x))+dotPacked4x8EXT(int((a).y),int((b).y))+dotPacked4x8EXT(int((a).z),int((b).z))+dotPacked4x8EXT(int((a).w),int((b).w)))
                acc[0][0][0]+=D4(aq00,wq00); acc[0][0][1]+=D4(aq00,wq01); acc[0][0][2]+=D4(aq01,wq00); acc[0][0][3]+=D4(aq01,wq01);
                acc[0][0][4]+=D4(aq02,wq00); acc[0][0][5]+=D4(aq02,wq01); acc[0][0][6]+=D4(aq03,wq00); acc[0][0][7]+=D4(aq03,wq01);
                acc[1][0][0]+=D4(aq00,wq10); acc[1][0][1]+=D4(aq00,wq11); acc[1][0][2]+=D4(aq01,wq10); acc[1][0][3]+=D4(aq01,wq11);
                acc[1][0][4]+=D4(aq02,wq10); acc[1][0][5]+=D4(aq02,wq11); acc[1][0][6]+=D4(aq03,wq10); acc[1][0][7]+=D4(aq03,wq11);
                acc[0][1][0]+=D4(aq10,wq00); acc[0][1][1]+=D4(aq10,wq01); acc[0][1][2]+=D4(aq11,wq00); acc[0][1][3]+=D4(aq11,wq01);
                acc[0][1][4]+=D4(aq12,wq00); acc[0][1][5]+=D4(aq12,wq01); acc[0][1][6]+=D4(aq13,wq00); acc[0][1][7]+=D4(aq13,wq01);
                acc[1][1][0]+=D4(aq10,wq10); acc[1][1][1]+=D4(aq10,wq11); acc[1][1][2]+=D4(aq11,wq10); acc[1][1][3]+=D4(aq11,wq11);
                acc[1][1][4]+=D4(aq12,wq10); acc[1][1][5]+=D4(aq12,wq11); acc[1][1][6]+=D4(aq13,wq10); acc[1][1][7]+=D4(aq13,wq11);
                #undef D4
            }
        }
    }

    U32Vec2Buf SV = U32Vec2Buf(svBda + uint64_t(nb0 * 16u) * 2ul);
    uvec2 svp = SV.d[lane];
    vec4 sv = vec4(unpackHalf2x16(svp.x), unpackHalf2x16(svp.y));

    [[unroll]] for (uint sm = 0u; sm < 2u; ++sm) {
        if (sm * 32u >= nt || (TM_CFG == 16u && sm > 0u)) break;
        [[unroll]] for (uint i = 0u; i < 2u; ++i) {
            if (sm * 32u + i * 16u >= nt || (TM_CFG == 16u && i > 0u)) break;
            barrier();
            if (TM_CFG == 16u) {
                [[unroll]] for (uint q = 0u; q < 4u; ++q)
                    [[unroll]] for (uint pp = 0u; pp < 2u; ++pp) {
                        uint row = (tLoc + q) * 128u + sg * 16u + cLoc + pp;
                        Wp[row] = uint(acc[0][0][q * 2u + pp]);
                    }
            } else if (sgM == sm) {
                [[unroll]] for (uint q = 0u; q < 4u; ++q)
                    [[unroll]] for (uint pp = 0u; pp < 2u; ++pp) {
                        uint row = (tLoc + q) * 128u + sgN * 32u + cLoc + pp;
                        Wp[row]       = uint(acc[0][i][q * 2u + pp]);
                        Wp[row + 16u] = uint(acc[1][i][q * 2u + pp]);
                    }
            }
            barrier();
            [[unroll]] for (uint rt = 0u; rt < 2u; ++rt) {
                uint tokLocal  = sg * 2u + rt;
                uint tokInTile = sm * 32u + i * 16u + tokLocal;
                if (tokInTile < nt) {
                    uint base = tokLocal * 128u + lane * 4u;
                    vec4 v = vec4(float(int(Wp[base + 0u])), float(int(Wp[base + 1u])),
                                  float(int(Wp[base + 2u])), float(int(Wp[base + 3u])));
                    v = v * tokSc[tokInTile] + vec4(tokBias[tokInTile]);
                    had128_wave(v, lane);
                    v *= sv;
                    if (is_down) v *= tokRw[tokInTile];
                    uint gTok = t0 + tokInTile;
                    F32Vec4Buf OUT = F32Vec4Buf(yBda + (uint64_t(gTok) * uint64_t(N) + uint64_t(nb0 * 16u)) * 4ul);
                    OUT.d[lane] = v;
                }
            }
        }
    }
}
