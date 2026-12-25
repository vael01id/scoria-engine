#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* QSA Lightning Indexer (chunk-4 key pooling + RMSNorm + IMRoPE + ReLU score + exact Top-512 selection):
 *   mode = 0 (POOL_NORM_ROPE): Pool 4 raw keys -> RMSNorm -> IMRoPE -> store F16 k_pool[pool_id, 128]
 *              Dispatch: gx = n_new (1 WG of 128 threads per completed chunk-4 pool)
 *   mode = 1 (Q_NORM_ROPE):    RMSNorm + IMRoPE on q_idx[M, 4, 128]
 *              Dispatch: gx = 4, gy = M
 *   mode = 2 (SCORE):          score[m, p] = (1/sqrt(128)) * sum_{h=0..3} ReLU(dot(q[m,h], k_pool[p]))
 *              Dispatch: gx = n_pool, gy = M
 *   mode = 3 (TOPK_SELECT):    Exact top-K_pool (<= 512) pool selection -> expand to <= 2048 cells + <= 3 tail cells!
 *              Dispatch: gx = 1, gy = M
 */
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform Push {
    uint64_t a_bda;       /* mode0: k_raw[F32]; mode1: q_idx[F32]; mode2: q_idx[F32]; mode3: scores[M, n_pool] */
    uint64_t b_bda;       /* mode0: k_pool[F16]; mode1: w_q_norm;  mode2: k_pool[F16]; mode3: sel_cells[M, max_sel] */
    uint64_t c_bda;       /* mode0: w_k_norm;   mode1: q_pos[I32]; mode2: scores[M, n_pool]; mode3: sel_counts[M] */
    uint64_t d_bda;       /* mode0: pool_ids[U32] (optional); mode2: max_pool[I32]; mode3: q_pos[I32] */
    uint64_t e_bda;       /* mode0: pool_pos[I32] */
    uint     n_pool;      /* mode0: n_new; mode2/3: total pools */
    uint     top_k_pools; /* 512 */
    uint     max_sel;     /* 2051 (or stride of sel_cells per token) */
    uint     M;           /* 1..4 */
    uint     mode;        /* 0..3 */
    float    eps;         /* 1e-6 */
    float    theta_base;  /* 1e7 */
    uint     rope_dim;    /* 64 */
    uint     sec0;        /* 11 */
    uint     sec1;        /* 11 */
    uint     sec2;        /* 10 */
} pc;

shared float s_sg[8];
shared float s_vec[128];
shared uint  s_cnt;
shared uint  s_scan[128];
shared uint  s_hist[2048];
shared uint  s_sg_tot[8];
shared uint  s_prefix;
shared uint  s_rem;

float wg_sum_128(float v) {
    float sg = subgroupAdd(v);
    if (subgroupElect()) s_sg[gl_SubgroupID] = sg;
    barrier();
    float tot = 0.0;
    for (uint k = 0u; k < gl_NumSubgroups; ++k) tot += s_sg[k];
    barrier();
    return tot;
}

uint wg_sum_u32_128(uint v) {
    uint sg = subgroupAdd(v);
    if (subgroupElect()) s_scan[gl_SubgroupID] = sg;
    barrier();
    uint tot = 0u;
    for (uint k = 0u; k < gl_NumSubgroups; ++k) tot += s_scan[k];
    barrier();
    return tot;
}

void apply_imrope_shared(uint tid, int pos) {
    barrier();
    if (tid < (pc.rope_dim >> 1u)) {
        uint  half_d = pc.rope_dim >> 1u;
        float c, s;
        sc_imrope_sincos(tid, pc.rope_dim, pc.theta_base, pos, pos, pos, pc.sec0, pc.sec1, pc.sec2, c, s);
        float x0     = s_vec[tid];
        float x1     = s_vec[tid + half_d];
        s_vec[tid]          = x0 * c - x1 * s;
        s_vec[tid + half_d] = x0 * s + x1 * c;
    }
    barrier();
}

void main() {
    uint tid = gl_LocalInvocationID.x;

    if (pc.mode == 0u) {
        uint idx = gl_WorkGroupID.x;
        if (idx >= pc.n_pool) return;

        F32Buf KRAW = F32Buf(pc.a_bda);
        F16Buf KP   = F16Buf(pc.b_bda);
        F32Buf WN   = F32Buf(pc.c_bda);
        U32Buf PIDS = U32Buf(pc.d_bda);
        I32Buf PPOS = I32Buf(pc.e_bda);

        const uint IDX_RAW_RING_MASK = 1023u;
        uint pool_id = (pc.d_bda != 0ul) ? PIDS.d[idx] : idx;
        uint c0 = pool_id * 4u;
        float avg = 0.25 * (
            KRAW.d[((c0 + 0u) & IDX_RAW_RING_MASK) * 128u + tid] +
            KRAW.d[((c0 + 1u) & IDX_RAW_RING_MASK) * 128u + tid] +
            KRAW.d[((c0 + 2u) & IDX_RAW_RING_MASK) * 128u + tid] +
            KRAW.d[((c0 + 3u) & IDX_RAW_RING_MASK) * 128u + tid]
        );
        float ss      = wg_sum_128(avg * avg);
        float inv_rms = inversesqrt(ss / 128.0 + pc.eps);
        s_vec[tid]    = avg * inv_rms * WN.d[tid];

        int pos = (pc.e_bda != 0ul) ? PPOS.d[idx] : int(pool_id * 4u);
        apply_imrope_shared(tid, pos);
        KP.d[pool_id * 128u + tid] = sc_to_f16_rte(s_vec[tid]);
        return;
    }

    if (pc.mode == 1u) {
        uint h = gl_WorkGroupID.x;
        uint m = gl_WorkGroupID.y;
        if (h >= 4u || m >= pc.M) return;

        F32Buf Q    = F32Buf(pc.a_bda);
        F32Buf WN   = F32Buf(pc.b_bda);
        I32Buf QPOS = I32Buf(pc.c_bda);

        uint  base = (m * 4u + h) * 128u;
        float v    = Q.d[base + tid];
        float ss   = wg_sum_128(v * v);
        s_vec[tid] = v * inversesqrt(ss / 128.0 + pc.eps) * WN.d[tid];

        int pos = QPOS.d[m];
        apply_imrope_shared(tid, pos);
        Q.d[base + tid] = s_vec[tid];
        return;
    }

    if (pc.mode == 2u) {
        uint p = gl_WorkGroupID.x;
        uint m = gl_WorkGroupID.y;
        if (p >= pc.n_pool || m >= pc.M) return;

        F32Buf Q      = F32Buf(pc.a_bda);
        F16Buf KP     = F16Buf(pc.b_bda);
        F32Buf SCORES = F32Buf(pc.c_bda);
        I32Buf MAXP   = I32Buf(pc.d_bda);

        int max_p = MAXP.d[m];
        if (int(p) > max_p) {
            if (tid == 0u) SCORES.d[m * pc.n_pool + p] = -1.0;
            return;
        }

        float kv = float(KP.d[p * 128u + tid]);
        uint  qb = m * 512u;
        float s0 = subgroupAdd(Q.d[qb + 0u   + tid] * kv);
        float s1 = subgroupAdd(Q.d[qb + 128u + tid] * kv);
        float s2 = subgroupAdd(Q.d[qb + 256u + tid] * kv);
        float s3 = subgroupAdd(Q.d[qb + 384u + tid] * kv);
        if (subgroupElect()) {
            uint sg = gl_SubgroupID;
            s_vec[sg]       = s0;
            s_vec[sg + 8u]  = s1;
            s_vec[sg + 16u] = s2;
            s_vec[sg + 24u] = s3;
        }
        barrier();
        if (tid == 0u) {
            float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            for (uint k = 0u; k < gl_NumSubgroups; ++k) {
                d0 += s_vec[k];
                d1 += s_vec[k + 8u];
                d2 += s_vec[k + 16u];
                d3 += s_vec[k + 24u];
            }
            const float inv_sqrt128 = 0.08838834764831844;
            SCORES.d[m * pc.n_pool + p] = (max(d0, 0.0) + max(d1, 0.0) + max(d2, 0.0) + max(d3, 0.0)) * inv_sqrt128;
        }
        return;
    }

    /* mode == 3: Exact Top-K pool selection + tail expansion to <= 2051 KV cell indices */
    uint m = gl_WorkGroupID.y;
    if (m >= pc.M) return;

    F32Buf SCORES = F32Buf(pc.a_bda);
    U32Buf SEL    = U32Buf(pc.b_bda);
    U32Buf CNT    = U32Buf(pc.c_bda);
    I32Buf QPOS   = I32Buf(pc.d_bda);

    int  pos       = QPOS.d[m];
    uint total_tok = uint(pos + 1);
    uint n_valid   = min(pc.n_pool, total_tok >> 2u); /* complete pools 0..n_valid-1 */
    uint tail_beg  = n_valid << 2u;
    uint n_tail    = (total_tok > tail_beg) ? (total_tok - tail_beg) : 0u;
    uint sel_base  = m * pc.max_sel;
    uint score_base = m * pc.n_pool;

    if (n_valid <= pc.top_k_pools) {
        uint total_cells = total_tok;
        for (uint c = tid; c < total_cells; c += 128u) {
            SEL.d[sel_base + c] = c;
        }
        if (tid == 0u) CNT.d[m] = total_cells;
        return;
    }

    /* Exact 3-pass Wave32 11/10/11-bit LDS radix select (replaces 32-pass binary search) */
    if (tid == 0u) { s_prefix = 0u; s_rem = pc.top_k_pools; }
    barrier();

    const uint shifts[3] = uint[3](21u, 11u, 0u);
    const uint nbucks[3] = uint[3](2048u, 1024u, 2048u);
    const uint bmasks[3] = uint[3](0x7FFu, 0x3FFu, 0x7FFu);
    const uint pmasks[3] = uint[3](0u, 0xFFE00000u, 0xFFFFF800u);

    for (uint pass = 0u; pass < 3u; ++pass) {
        uint sh   = shifts[pass];
        uint nb   = nbucks[pass];
        uint bm   = bmasks[pass];
        uint pm   = pmasks[pass];
        uint pref = s_prefix;
        uint rem  = s_rem;
        for (uint b = tid; b < nb; b += 128u) s_hist[b] = 0u;
        barrier();
        for (uint p = tid; p < n_valid; p += 128u) {
            float sc = SCORES.d[score_base + p];
            uint  k  = (sc >= 0.0) ? (floatBitsToUint(sc) + 1u) : 0u;
            if ((k & pm) == pref) {
                atomicAdd(s_hist[(k >> sh) & bm], 1u);
            }
        }
        barrier();
        uint chunk  = nb >> 7u; /* 16 or 8 */
        uint hi_b   = nb - 1u - tid * chunk;
        uint my_sum = 0u;
        for (uint c = 0u; c < chunk; ++c) my_sum += s_hist[hi_b - c];
        uint sg_inc = subgroupInclusiveAdd(my_sum);
        if (gl_SubgroupInvocationID == gl_SubgroupSize - 1u) s_sg_tot[gl_SubgroupID] = sg_inc;
        barrier();
        uint sg_prev = 0u;
        for (uint s = 0u; s < gl_SubgroupID; ++s) sg_prev += s_sg_tot[s];
        uint my_end  = sg_prev + sg_inc;
        uint my_prev = my_end - my_sum;
        if (my_prev < rem && my_end >= rem) {
            uint run = my_prev;
            for (uint c = 0u; c < chunk; ++c) {
                uint b   = hi_b - c;
                uint cnt = s_hist[b];
                if (run + cnt >= rem) {
                    s_prefix = pref | (b << sh);
                    s_rem    = rem - run;
                    break;
                }
                run += cnt;
            }
        }
        barrier();
    }
    uint thresh = s_prefix;

    /* Pass A: collect pools with key > thresh using Wave32 subgroupBallot */
    if (tid == 0u) s_cnt = 0u;
    barrier();
    uint sg_id = gl_SubgroupID;
    uint n_sg  = gl_NumSubgroups;
    for (uint base_p = 0u; base_p < n_valid; base_p += 128u) {
        uint p = base_p + tid;
        bool take = false;
        if (p < n_valid) {
            float sc = SCORES.d[score_base + p];
            uint  k  = (sc >= 0.0) ? (floatBitsToUint(sc) + 1u) : 0u;
            take = (k > thresh);
        }
        uvec4 bal   = subgroupBallot(take);
        uint sg_cnt = subgroupBallotBitCount(bal);
        uint sg_off = subgroupBallotExclusiveBitCount(bal);
        if (subgroupElect()) s_sg_tot[sg_id] = sg_cnt;
        barrier();
        uint cur_cnt = s_cnt;
        uint sg_base = 0u;
        uint tot_blk = 0u;
        for (uint s = 0u; s < n_sg; ++s) {
            if (s < sg_id) sg_base += s_sg_tot[s];
            tot_blk += s_sg_tot[s];
        }
        if (take) {
            uint dst = sel_base + (cur_cnt + sg_base + sg_off) * 4u;
            SEL.d[dst + 0u] = p * 4u + 0u;
            SEL.d[dst + 1u] = p * 4u + 1u;
            SEL.d[dst + 2u] = p * 4u + 2u;
            SEL.d[dst + 3u] = p * 4u + 3u;
        }
        if (tid == 0u) s_cnt = cur_cnt + tot_blk;
        barrier();
    }

    /* Pass B: collect pools with key == thresh in ascending order until s_cnt == top_k_pools */
    for (uint base_p = 0u; base_p < n_valid && s_cnt < pc.top_k_pools; base_p += 128u) {
        uint p = base_p + tid;
        bool take = false;
        if (p < n_valid) {
            float sc = SCORES.d[score_base + p];
            uint  k  = (sc >= 0.0) ? (floatBitsToUint(sc) + 1u) : 0u;
            take = (k == thresh);
        }
        uvec4 bal   = subgroupBallot(take);
        uint sg_cnt = subgroupBallotBitCount(bal);
        uint sg_off = subgroupBallotExclusiveBitCount(bal);
        if (subgroupElect()) s_sg_tot[sg_id] = sg_cnt;
        barrier();
        uint cur_cnt = s_cnt;
        uint sg_base = 0u;
        uint tot_blk = 0u;
        for (uint s = 0u; s < n_sg; ++s) {
            if (s < sg_id) sg_base += s_sg_tot[s];
            tot_blk += s_sg_tot[s];
        }
        if (take) {
            uint out_idx = cur_cnt + sg_base + sg_off;
            if (out_idx < pc.top_k_pools) {
                uint dst = sel_base + out_idx * 4u;
                SEL.d[dst + 0u] = p * 4u + 0u;
                SEL.d[dst + 1u] = p * 4u + 1u;
                SEL.d[dst + 2u] = p * 4u + 2u;
                SEL.d[dst + 3u] = p * 4u + 3u;
            }
        }
        if (tid == 0u) s_cnt = min(pc.top_k_pools, cur_cnt + tot_blk);
        barrier();
    }

    /* Append 0..3 incomplete tail cells */
    uint pool_cells = s_cnt * 4u;
    if (tid < n_tail) {
        SEL.d[sel_base + pool_cells + tid] = tail_beg + tid;
    }
    if (tid == 0u) {
        CNT.d[m] = pool_cells + n_tail;
    }
}
