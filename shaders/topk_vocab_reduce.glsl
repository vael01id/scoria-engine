#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* GPU Top-32 + Online Softmax Vocab Reducer (2-stage, exact lowest-ID tie-breaking).
 *   mode = 0: Stage 1 from F32 logits[M, vocab] (gx = 256, gy = M, gz = 1)
 *             -> pval[M,256,32], pidx[M,256,32], pmzd[M,256,2], optional dval[M]
 *   mode = 1: Stage 2 reduce 256 sorted Top-32 lists + (m_wg, d_wg) (gx = M, gy = 1, gz = 1)
 *             -> ScGpuTopkRow[M] (ids[32], vals[32], k, max_z, sum_exp, draft_val) */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct ScGpuTopkRow {
    int   ids[32];
    float vals[32];
    uint  k;
    float max_z;
    float sum_exp;
    float draft_val;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer ScGpuTopkRowBuf {
    ScGpuTopkRow r[];
};

layout(push_constant) uniform Push {
    uint64_t a_bda;         /* m0: logits[M,vocab]   | m1: pval[M,256,32] */
    uint64_t b_bda;         /* m0: pval[M,256,32]    | m1: pidx[M,256,32] */
    uint64_t c_bda;         /* m0: pidx[M,256,32]    | m1: pmzd[M,256,2]  */
    uint64_t d_bda;         /* m0: pmzd[M,256,2]     | m1: out_topk[M]    */
    uint64_t e_bda;         /* m0: pen_bits (or 0)   | m1: dval[M] (or 0) */
    uint64_t f_bda;         /* m0: pen_extra[12] (0) | m1: unused         */
    uint64_t g_bda;         /* m0: dval[M] (or 0)    | m1: unused         */
    uint64_t h_bda;         /* m0: draft_ids[M] (0)  | m1: unused         */
    uint     vocab;
    uint     r0_len;
    uint     r1_start;
    uint     r1_len;
    uint     top_k;         /* 1..32 */
    uint     mode;          /* 0 or 1 */
    float    inv_temp;
    float    repeat_penalty;
    float    presence_penalty;
    uint     pad;
} pc;

shared float s_v[256];
shared uint  s_i[256];
shared float s_top_v[32];
shared uint  s_top_i[32];
shared float s_mz[16];
shared float s_dz[16];
shared float s_win_v;
shared uint  s_win_i;
shared uint  s_any;

float sc_apply_pen(float v, float rp, float pp) {
    if (rp > 1.0) v = (v > 0.0) ? (v / rp) : (v * rp);
    if (pp > 0.0) v -= pp;
    return v;
}

void bitonic_sort_desc(uint tid, uint n) {
    for (uint k = 2u; k <= n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < n) {
                uint ixj = tid ^ j;
                if (ixj > tid) {
                    bool  asc      = ((tid & k) != 0u);
                    float va       = s_v[tid]; uint ia = s_i[tid];
                    float vb       = s_v[ixj]; uint ib = s_i[ixj];
                    bool  a_better = sc_argmax_better(va, ia, vb, ib);
                    if (asc == a_better) {
                        s_v[tid] = vb; s_i[tid] = ib;
                        s_v[ixj] = va; s_i[ixj] = ia;
                    }
                }
            }
            barrier();
        }
    }
}

void main() {
    uint tid    = gl_LocalInvocationID.x;
    uint sg_id  = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;

    if (pc.mode == 0u) {
        uint m           = gl_WorkGroupID.y;
        uint wg          = gl_WorkGroupID.x;
        uint total_rows  = pc.r0_len + pc.r1_len;
        uint rows_per_wg = (total_rows + 255u) >> 8u;
        uint wg_start    = wg * rows_per_wg;
        uint wg_end      = min(wg_start + rows_per_wg, total_rows);

        bool has_pen = (pc.repeat_penalty > 1.0 || pc.presence_penalty > 0.0);
        int  d_tok   = (pc.h_bda != 0ul) ? I32Buf(pc.h_bda).d[m] : -1;
        uint lbase   = m * pc.vocab;

        if (tid < 32u) {
            s_top_v[tid] = -3.402823466e+38;
            s_top_i[tid] = 0xFFFFFFFFu;
        }
        barrier();

        float m_thr = -3.402823466e+38;
        float d_thr = 0.0;

        for (uint base = wg_start; base < wg_end; base += 256u) {
            uint  idx = base + tid;
            float v   = -3.402823466e+38;
            uint  row = 0xFFFFFFFFu;

            if (idx < wg_end) {
                uint r = (idx < pc.r0_len) ? idx : (pc.r1_start + (idx - pc.r0_len));
                float raw = F32Buf(pc.a_bda).d[lbase + r];
                if (!(raw != raw) && !isinf(raw)) {
                    if (has_pen) {
                        bool pen = (pc.e_bda != 0ul) && ((U32Buf(pc.e_bda).d[r >> 5u] & (1u << (r & 31u))) != 0u);
                        if (!pen && pc.f_bda != 0ul) {
                            for (uint j = 0u; j < m; ++j) {
                                if (int(r) == I32Buf(pc.f_bda).d[j]) { pen = true; break; }
                            }
                        }
                        if (pen) raw = sc_apply_pen(raw, pc.repeat_penalty, pc.presence_penalty);
                    }
                    if (!(raw != raw) && !isinf(raw)) {
                        v   = raw;
                        row = r;
                        if (pc.inv_temp > 0.0) {
                            float z = v * pc.inv_temp;
                            if (d_thr == 0.0) {
                                m_thr = z;
                                d_thr = 1.0;
                            } else if (z > m_thr) {
                                d_thr = d_thr * exp(m_thr - z) + 1.0;
                                m_thr = z;
                            } else if (z > m_thr - 21.0) {
                                d_thr += exp(z - m_thr);
                            }
                        }
                        if (pc.g_bda != 0ul && int(r) == d_tok) {
                            F32Buf(pc.g_bda).d[m] = v;
                        }
                    }
                }
            }

            if (tid == 0u) s_any = 0u;
            barrier();
            bool cand = (row != 0xFFFFFFFFu) && sc_argmax_better(v, row, s_top_v[31], s_top_i[31]);
            if (any(notEqual(subgroupBallot(cand), uvec4(0u)))) {
                if (subgroupElect()) s_any = 1u;
            }
            barrier();
            if (s_any != 0u) {
                if (cand) {
                    s_v[tid] = v;
                    s_i[tid] = row;
                } else {
                    s_v[tid] = -3.402823466e+38;
                    s_i[tid] = 0xFFFFFFFFu;
                }
                barrier();
                bitonic_sort_desc(tid, 256u);
                if (tid < 32u) {
                    s_v[32u + tid] = s_top_v[tid];
                    s_i[32u + tid] = s_top_i[tid];
                }
                barrier();
                bitonic_sort_desc(tid, 64u);
                if (tid < 32u) {
                    s_top_v[tid] = s_v[tid];
                    s_top_i[tid] = s_i[tid];
                }
                barrier();
            }
        }

        float sg_max_z = subgroupMax((d_thr > 0.0) ? m_thr : -3.402823466e+38);
        if (subgroupElect()) s_mz[sg_id] = sg_max_z;
        barrier();
        float wg_max_z = s_mz[0];
        for (uint k = 1u; k < num_sg; ++k) {
            if (s_mz[k] > wg_max_z) wg_max_z = s_mz[k];
        }
        float term = (d_thr > 0.0) ? (d_thr * exp(m_thr - wg_max_z)) : 0.0;
        float sg_sum = subgroupAdd(term);
        if (subgroupElect()) s_dz[sg_id] = sg_sum;
        barrier();

        if (tid == 0u) {
            float wg_sum = 0.0;
            for (uint k = 0u; k < num_sg; ++k) wg_sum += s_dz[k];
            uint mo = (m * 256u + wg) * 2u;
            F32Buf(pc.d_bda).d[mo + 0u] = wg_max_z;
            F32Buf(pc.d_bda).d[mo + 1u] = wg_sum;
        }
        if (tid < 32u) {
            uint o = (m * 256u + wg) * 32u + tid;
            F32Buf(pc.b_bda).d[o] = s_top_v[tid];
            U32Buf(pc.c_bda).d[o] = s_top_i[tid];
        }
        return;
    }

    /* mode == 1u: Stage 2 K-way merge of 256 sorted Top-32 lists + global (max_z, sum_exp) */
    uint m = gl_WorkGroupID.x;
    uint pm_base = (m * 256u + tid) * 2u;
    float m_wg = F32Buf(pc.c_bda).d[pm_base + 0u];
    float d_wg = F32Buf(pc.c_bda).d[pm_base + 1u];

    float sg_max_z = subgroupMax((d_wg > 0.0) ? m_wg : -3.402823466e+38);
    if (subgroupElect()) s_mz[sg_id] = sg_max_z;
    barrier();

    float global_max_z = s_mz[0];
    for (uint k = 1u; k < num_sg; ++k) {
        if (s_mz[k] > global_max_z) global_max_z = s_mz[k];
    }

    float term = (d_wg > 0.0) ? (d_wg * exp(m_wg - global_max_z)) : 0.0;
    float sg_sum = subgroupAdd(term);
    if (subgroupElect()) s_dz[sg_id] = sg_sum;
    barrier();

    float global_sum_exp = 0.0;
    for (uint k = 0u; k < num_sg; ++k) global_sum_exp += s_dz[k];

    uint  list_base = (m * 256u + tid) * 32u;
    uint  ptr       = 0u;
    float cur_v     = F32Buf(pc.a_bda).d[list_base];
    uint  cur_i     = U32Buf(pc.b_bda).d[list_base];

    uint k_want = clamp(pc.top_k, 1u, 32u);
    uint k_out  = 0u;

    for (uint r = 0u; r < k_want; ++r) {
        bool  valid    = (cur_i != 0xFFFFFFFFu);
        float sg_max   = subgroupMax(valid ? cur_v : -3.402823466e+38);
        uint  sg_min_i = subgroupMin((valid && cur_v == sg_max) ? cur_i : 0xFFFFFFFFu);
        if (subgroupElect()) {
            s_v[sg_id] = sg_max;
            s_i[sg_id] = sg_min_i;
        }
        barrier();

        if (tid == 0u) {
            float bv = -3.402823466e+38;
            uint  bi = 0xFFFFFFFFu;
            for (uint k = 0u; k < num_sg; ++k) {
                if (sc_argmax_better(s_v[k], s_i[k], bv, bi)) {
                    bv = s_v[k];
                    bi = s_i[k];
                }
            }
            s_win_v = bv;
            s_win_i = bi;
        }
        barrier();

        uint win_i = s_win_i;
        if (win_i == 0xFFFFFFFFu) break;

        if (tid == 0u) {
            ScGpuTopkRowBuf(pc.d_bda).r[m].ids[r]  = int(win_i);
            ScGpuTopkRowBuf(pc.d_bda).r[m].vals[r] = s_win_v;
        }
        k_out = r + 1u;

        if (cur_i == win_i) {
            ptr++;
            if (ptr < 32u) {
                cur_v = F32Buf(pc.a_bda).d[list_base + ptr];
                cur_i = U32Buf(pc.b_bda).d[list_base + ptr];
            } else {
                cur_v = -3.402823466e+38;
                cur_i = 0xFFFFFFFFu;
            }
        }
        barrier();
    }

    if (tid == 0u) {
        ScGpuTopkRowBuf(pc.d_bda).r[m].k         = k_out;
        ScGpuTopkRowBuf(pc.d_bda).r[m].max_z     = global_max_z;
        ScGpuTopkRowBuf(pc.d_bda).r[m].sum_exp   = global_sum_exp;
        ScGpuTopkRowBuf(pc.d_bda).r[m].draft_val = (pc.e_bda != 0ul) ? F32Buf(pc.e_bda).d[m] : -3.402823466e+38;
    }
}
