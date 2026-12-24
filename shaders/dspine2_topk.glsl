#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* DSpine2 exact-row Top-K candidate shortlist selector for Pass-1 LM-head logits.
 *   mode = 0: stage1 per-tile top-T (gx = n_tiles, gy = N_rows, 256T)
 *   mode = 1: stage2 reduce n_tiles * T -> K_cand (gx = N_rows, 256T, max n_tiles*T <= 4096)
 */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t logits_bda;   /* F32 [N_rows, V] */
    uint64_t s1_vals_bda;  /* F32 [N_rows, n_tiles * T] */
    uint64_t s1_ids_bda;   /* I32 [N_rows, n_tiles * T] */
    uint64_t vtrim_ids_bda;/* optional U32 [V] remap table (0 = identity) */
    uint64_t out_ids_bda;  /* I32 [N_rows, K_cand] */
    uint     mode;
    uint     V;
    uint     n_tiles;
    uint     T;            /* top-T per tile (e.g. 4 or 8) */
    uint     K_cand;
} pc;

shared float s_mv[8];
shared uint  s_mi[8];

void wg_argmax(float my_v, uint my_i, uint tid, uint sg_id, out float out_v, out uint out_i) {
    float gm = subgroupMax(my_v);
    uint  gi = subgroupMin((my_v == gm) ? my_i : 0xFFFFFFFFu);
    if (subgroupElect()) { s_mv[sg_id] = gm; s_mi[sg_id] = gi; }
    barrier();
    float bv = -3.402823466e+38; uint bi = 0xFFFFFFFFu;
    for (uint g = 0u; g < 8u; ++g) {
        if (s_mv[g] > bv || (s_mv[g] == bv && s_mi[g] < bi)) { bv = s_mv[g]; bi = s_mi[g]; }
    }
    barrier();
    out_v = bv;
    out_i = bi;
}

void main() {
    uint tid   = gl_LocalInvocationID.x;
    uint sg_id = gl_SubgroupID;

    if (pc.mode == 0u) {
        uint tile = gl_WorkGroupID.x;
        uint row  = gl_WorkGroupID.y;
        uint chunk = (pc.V + pc.n_tiles - 1u) / pc.n_tiles;
        uint lo = tile * chunk;
        uint hi = min(lo + chunk, pc.V);
        F32Buf L  = F32Buf(pc.logits_bda + uint64_t(row) * uint64_t(pc.V) * 4ul);
        F32Buf SV = F32Buf(pc.s1_vals_bda + uint64_t(row * pc.n_tiles + tile) * uint64_t(pc.T) * 4ul);
        I32Buf SI = I32Buf(pc.s1_ids_bda + uint64_t(row * pc.n_tiles + tile) * uint64_t(pc.T) * 4ul);

        /* Maintain local top-T per thread (T <= 8), then merge T rounds across WG */
        float lv[8]; uint li[8];
        for (uint t = 0u; t < pc.T; ++t) { lv[t] = -3.402823466e+38; li[t] = 0xFFFFFFFFu; }
        for (uint idx = lo + tid; idx < hi; idx += 256u) {
            float v = L.d[idx];
            if (v > lv[pc.T - 1u]) {
                uint pos = pc.T - 1u;
                while (pos > 0u && v > lv[pos - 1u]) {
                    lv[pos] = lv[pos - 1u];
                    li[pos] = li[pos - 1u];
                    pos--;
                }
                lv[pos] = v;
                li[pos] = idx;
            }
        }
        uint ptr = 0u;
        for (uint t = 0u; t < pc.T; ++t) {
            float cv = (ptr < pc.T) ? lv[ptr] : -3.402823466e+38;
            uint  ci = (ptr < pc.T) ? li[ptr] : 0xFFFFFFFFu;
            float bv; uint bi;
            wg_argmax(cv, ci, tid, sg_id, bv, bi);
            if (tid == 0u) { SV.d[t] = bv; SI.d[t] = int(bi); }
            if (ci == bi && ptr < pc.T) ptr++;
        }
        return;
    }

    if (pc.mode == 2u) {
        /* core+dyn stage1: gx = n_tiles + dyn_tiles (e.g. 64 + 4 = 68), gy = max_k
         * logits_bda = logits_core[M, 8192], s1_vals_bda = out_s1_vals[M, (n_tiles+4)*T]
         * vtrim_ids_bda = core_ids[8192]
         * packed dyn via flags? Use:
         *   Wait: pass logits_dyn at logits_bda + 7*8192*4? Better: V = K_core,
         *   caller packs logits_core[8192] | logits_dyn[512] into logits_bda [M, 8704]
         *   and core_ids[8192] in vtrim_ids_bda, dyn_ids[M, 512] in out_ids_bda? No:
         *   In mode 2: row stride of logits_bda is (V + 512), V = K_core (8192),
         *   n_tiles = 64 (128 core/tile) + 4 dyn tiles (128 dyn/tile), T = 8.
         *   When idx < V -> ID = vtrim_ids_bda[idx]; else -> ID = out_ids_bda[row*512 + idx - V]
         *   (out_ids_bda points to dyn_ids during mode 2, then cand_ids during mode 1!).
         */
        uint tile = gl_WorkGroupID.x;
        uint row  = gl_WorkGroupID.y;
        uint n_dyn = 1024u;
        uint dyn_tiles = 8u;
        uint stride = pc.V + n_dyn;
        uint n_tot_tiles = pc.n_tiles + dyn_tiles;
        uint lo = tile * 128u;
        uint hi = min(lo + 128u, stride);
        F32Buf L  = F32Buf(pc.logits_bda + uint64_t(row) * uint64_t(stride) * 4ul);
        F32Buf SV = F32Buf(pc.s1_vals_bda + uint64_t(row * n_tot_tiles + tile) * uint64_t(pc.T) * 4ul);
        I32Buf SI = I32Buf(pc.s1_ids_bda + uint64_t(row * n_tot_tiles + tile) * uint64_t(pc.T) * 4ul);
        U32Buf CI = U32Buf(pc.vtrim_ids_bda);
        I32Buf DI = I32Buf(pc.out_ids_bda + uint64_t(row * n_dyn) * 4ul);

        float my_v = -3.402823466e+38;
        uint  my_i = 0xFFFFFFFFu;
        if (lo + tid < hi) {
            uint idx = lo + tid;
            my_v = L.d[idx];
            my_i = (idx < pc.V) ? CI.d[idx] : uint(DI.d[idx - pc.V]);
        }
        for (uint t = 0u; t < pc.T; ++t) {
            float bv; uint bi;
            wg_argmax(my_v, my_i, tid, sg_id, bv, bi);
            if (tid == 0u) { SV.d[t] = bv; SI.d[t] = int(bi); }
            if (my_i == bi && my_v == bv) { my_v = -3.402823466e+38; my_i = 0xFFFFFFFFu; }
        }
        return;
    }

    /* mode == 1: merge S = n_tiles * T candidates -> K_cand (K_cand <= 1024, S <= 4096) */
    uint row = gl_WorkGroupID.x;
    uint S   = pc.n_tiles * pc.T;
    F32Buf SV = F32Buf(pc.s1_vals_bda + uint64_t(row * S) * 4ul);
    I32Buf SI = I32Buf(pc.s1_ids_bda + uint64_t(row * S) * 4ul);
    I32Buf OI = I32Buf(pc.out_ids_bda + uint64_t(row * pc.K_cand) * 4ul);
    bool use_vt = (pc.vtrim_ids_bda != 0ul);
    U32Buf VT = U32Buf(use_vt ? pc.vtrim_ids_bda : pc.s1_ids_bda);

    /* Per-thread best tracking over strided slices of S (up to 16 per thread for S<=4096) */
    float tv[16]; uint ti[16];
    uint n_loc = 0u;
    for (uint j = tid; j < S && n_loc < 16u; j += 256u) {
        tv[n_loc] = SV.d[j];
        ti[n_loc] = uint(SI.d[j]);
        n_loc++;
    }
    for (uint k = 0u; k < pc.K_cand; ++k) {
        float best_v = -3.402823466e+38;
        uint  best_i = 0xFFFFFFFFu;
        uint  best_p = 0u;
        for (uint p = 0u; p < n_loc; ++p) {
            if (tv[p] > best_v) { best_v = tv[p]; best_i = ti[p]; best_p = p; }
        }
        float bv; uint bi;
        wg_argmax(best_v, best_i, tid, sg_id, bv, bi);
        if (tid == 0u) {
            uint out_tok = (use_vt && bi < pc.V) ? VT.d[bi] : bi;
            OI.d[k] = int(out_tok);
        }
        if (best_i == bi && best_v == bv) tv[best_p] = -3.402823466e+38;
    }
}
