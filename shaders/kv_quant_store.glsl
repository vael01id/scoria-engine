#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* GPU K/V Cache Quantize & Direct Store (eliminates mid-QSA CPU submit+wait stalls).
 * Q8_0 uses 16B-aligned Coalesced SoA layout (272 B/head for hdim=256: f16 d[8] + u32 qs[64])
 * for bit-exact 0.00e+00 parity with BlockQ8_0 and 1x coalesced uvec2 loads in qsa_attn.
 * Dispatch: gx = hdim / 32 (8), gy = M * n_hkv, gz = 2 (z=0: K, z=1: V). Wave32 required.
 */
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64Buf {
    uint64_t d[];
};

layout(push_constant) uniform Push {
    uint64_t k_src_bda; /* F32 [M, n_hkv, hdim] */
    uint64_t v_src_bda; /* F32 [M, n_hkv, hdim] */
    uint64_t k_dst_bda; /* U64 chunk table -> F16/KvHeadQ8SoA [4096, n_hkv, hdim] */
    uint64_t v_dst_bda;
    uint     hdim;      /* 256 */
    uint     n_hkv;     /* 2 */
    uint     pos;       /* base KV token position */
    uint     M;         /* 1..64 */
    uint     kv_f16;    /* 1 = F16, 0 = Q8_0 SoA */
    uint     pad;
} pc;

void main() {
    uint blk  = gl_WorkGroupID.x;
    uint mh   = gl_WorkGroupID.y;
    uint is_v = gl_WorkGroupID.z;
    uint tid  = gl_LocalInvocationID.x;

    uint nb = pc.hdim >> 5u;
    if (blk >= nb || mh >= pc.M * pc.n_hkv) return;

    uint m  = mh / pc.n_hkv;
    uint kh = mh % pc.n_hkv;

    uint64_t src_bda = (is_v == 0u) ? pc.k_src_bda : pc.v_src_bda;
    uint64_t tbl_bda = (is_v == 0u) ? pc.k_dst_bda : pc.v_dst_bda;

    F32Buf SRC = F32Buf(src_bda);
    uint src_idx = mh * pc.hdim + blk * 32u + tid;
    float v = SRC.d[src_idx];

    uint     tok     = pc.pos + m;
    uint64_t dst_bda = U64Buf(tbl_bda).d[tok >> 12u];
    uint     dst_row = (tok & 4095u) * pc.n_hkv + kh;

    if (pc.kv_f16 != 0u) {
        F16Buf DST = F16Buf(dst_bda);
        DST.d[dst_row * pc.hdim + blk * 32u + tid] = sc_to_f16_rte(v);
        return;
    }

    /* Zero-LDS, zero-barrier Wave32 Q8_0 SoA pack: [float16_t d[nb] | uint32_t qs[nb*8]] */
    float amax = subgroupMax(abs(v));
    float d    = amax / 127.0;
    float id   = (d != 0.0) ? (1.0 / d) : 0.0;
    uint  q0   = uint(clamp(int(round(v * id)), -127, 127)) & 0xFFu;
    uint  q1   = subgroupShuffleXor(q0, 1u);
    uint  q2   = subgroupShuffleXor(q0, 2u);
    uint  q3   = subgroupShuffleXor(q0, 3u);

    uint64_t head_bda = dst_bda + uint64_t(dst_row) * uint64_t(nb * 34u);
    if ((tid & 3u) == 0u) {
        U32Buf QS = U32Buf(head_bda + uint64_t(nb * 2u));
        QS.d[blk * 8u + (tid >> 2u)] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    }
    if (tid == 0u) {
        F16Buf DS = F16Buf(head_bda);
        DS.d[blk] = sc_to_f16_rte(d);
    }
}
