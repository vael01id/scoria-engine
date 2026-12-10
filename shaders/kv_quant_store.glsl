#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* GPU K/V Cache Quantize & Direct Store (eliminates mid-QSA CPU submit+wait stalls).
 * Dispatch: gx = hdim / 32 (8), gy = M * n_hkv, gz = 2 (z=0: K, z=1: V). Wave32 required.
 */
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t k_src_bda; /* F32 [M, n_hkv, hdim] */
    uint64_t v_src_bda; /* F32 [M, n_hkv, hdim] */
    uint64_t k_dst_bda; /* F16 or BlockQ8_0 [max_ctx, n_hkv, hdim] */
    uint64_t v_dst_bda;
    uint     hdim;      /* 256 */
    uint     n_hkv;     /* 2 */
    uint     pos;       /* base KV token position */
    uint     M;         /* 1..4 */
    uint     kv_f16;    /* 1 = F16, 0 = Q8_0 */
    uint     pad;
} pc;

shared int s_q[32];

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
    uint64_t dst_bda = (is_v == 0u) ? pc.k_dst_bda : pc.v_dst_bda;

    F32Buf SRC = F32Buf(src_bda);
    uint src_idx = mh * pc.hdim + blk * 32u + tid;
    float v = SRC.d[src_idx];

    uint dst_row = (pc.pos + m) * pc.n_hkv + kh;

    if (pc.kv_f16 != 0u) {
        F16Buf DST = F16Buf(dst_bda);
        DST.d[dst_row * pc.hdim + blk * 32u + tid] = sc_to_f16_rte(v);
        return;
    }

    /* Q8_0: 32 elems -> { f16 d, uint16_t qs[16] } matching sc_quantize_row_q8_0 */
    float amax = subgroupMax(abs(v));
    float d    = amax / 127.0;
    float id   = (d != 0.0) ? (1.0 / d) : 0.0;
    int   q    = clamp(int(round(v * id)), -127, 127);
    s_q[tid]   = q;
    barrier();

    BlockQ8_0Buf DST = BlockQ8_0Buf(dst_bda);
    uint out_blk = dst_row * nb + blk;
    if (tid < 16u) {
        uint lo = uint(s_q[2u * tid])      & 0xFFu;
        uint hi = uint(s_q[2u * tid + 1u]) & 0xFFu;
        DST.b[out_blk].qs[tid] = uint16_t(lo | (hi << 8u));
    }
    if (tid == 0u) {
        DST.b[out_blk].d = sc_to_f16_rte(d);
    }
}
