#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_bda.glsl"

/* P6-3: GPU-Driven Cached MoE Scheduler.
 * Reads router IDs/weights directly on GPU, applies exact ACE skip if enabled,
 * deduplicates active experts into canonical slot order u = 0..n_act-1,
 * populates ExpDesc[] for T1A/T1B cached hits (normal + HOBBIT Q2_K + fused shexp),
 * writes 6 VkDispatchIndirectCommand structs, and signals the Tutti coherent fence.
 */
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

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

struct SchedCfg {
    uint64_t router_ids_bda;
    uint64_t router_w_bda;
    uint64_t shexp_gate_bda;
    uint64_t bda_table_bda;
    uint64_t ace_proxy_bda;
    uint64_t desc_norm_bda;
    uint64_t desc_q2k_bda;
    uint64_t desc_shexp_bda;
    uint64_t ind_cmd_bda;
    uint64_t x_q8_bda;
    uint64_t moe_inter_bda;
    uint64_t moe_inter_q8_bda;
    uint64_t moe_exp_bda;
    uint64_t shexp_down_bda;
    uint64_t shexp_inter_q8_bda;
    uint64_t shexp_out_bda;
    uint     hidden;
    uint     ff_dim;
    uint     n_experts;
    uint     top_k;
    uint     gate_len;
    uint     up_len;
    uint     q2k_gate_len;
    uint     q2k_up_len;
    uint     gx0_norm;
    uint     gx1_norm;
    uint     gx0_q2k;
    uint     gx1_q2k;
    uint     gx_q8;
    uint     ace_min_k;
    float    ace_thresh;
    uint     pad0;
};

layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer SchedCfgBuf {
    SchedCfg c;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer U64ReadBuf {
    uint64_t d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer ExpDescBuf {
    ExpDesc d[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) coherent volatile buffer CoherentU64Buf {
    uint64_t d[];
};

layout(push_constant) uniform Push {
    uint64_t cfg_bda;
    uint64_t fence_bda;
    uint64_t fence_seq;
    uint     M;
    uint     pad;
} pc;

shared uint  s_top_id[4][16];
shared float s_top_w[4][16];
shared uint  s_eid[40];
shared uint  s_only_m[40];
shared uint  s_ntoks[40];
shared float s_rw[40][4];

void main() {
    if (gl_LocalInvocationID.x != 0u) return;

    SchedCfg cfg = SchedCfgBuf(pc.cfg_bda).c;
    uint M     = pc.M;
    uint top_k = cfg.top_k;

    U32Buf RIDS = U32Buf(cfg.router_ids_bda);
    F32Buf RW   = F32Buf(cfg.router_w_bda);

    /* 1. Load router top-K & apply bit-exact ACE token-adaptive skip if enabled */
    for (uint m = 0u; m < M; ++m) {
        uint base = m * top_k;
        for (uint k = 0u; k < top_k; ++k) {
            s_top_id[m][k] = RIDS.d[base + k];
            s_top_w[m][k]  = RW.d[base + k];
        }
        if (cfg.ace_thresh > 0.0 && top_k > 0u) {
            uint min_k = cfg.ace_min_k;
            if (min_k < 1u) min_k = 1u;
            if (min_k > top_k) min_k = top_k;
            float p0 = 1.0;
            if (cfg.ace_proxy_bda != 0ul && s_top_id[m][0] < cfg.n_experts) {
                p0 = F32Buf(cfg.ace_proxy_bda).d[s_top_id[m][0]];
            }
            float cutoff = cfg.ace_thresh * (s_top_w[m][0] * p0);
            bool pruned_any = false;
            for (uint k = min_k; k < top_k; ++k) {
                float wk = s_top_w[m][k];
                if (wk <= 0.0) continue;
                uint eid = s_top_id[m][k];
                float pk = 1.0;
                if (cfg.ace_proxy_bda != 0ul && eid < cfg.n_experts) {
                    pk = F32Buf(cfg.ace_proxy_bda).d[eid];
                }
                if ((wk * pk) < cutoff) {
                    s_top_w[m][k] = 0.0;
                    pruned_any = true;
                }
            }
            if (pruned_any) {
                float wsum = 0.0;
                for (uint k = 0u; k < top_k; ++k) wsum += s_top_w[m][k];
                if (wsum > 0.0) {
                    float inv = 1.0 / wsum;
                    for (uint k = 0u; k < top_k; ++k) s_top_w[m][k] *= inv;
                }
            }
        }
    }

    /* 2. Canonical deduplication in exact CPU order -> u = 0..n_act-1 */
    uint n_act = 0u;
    for (uint m = 0u; m < M; ++m) {
        for (uint k = 0u; k < top_k; ++k) {
            float wk = s_top_w[m][k];
            if (wk <= 0.0) continue;
            uint eid = s_top_id[m][k];
            uint found = 0xFFFFFFFFu;
            for (uint u = 0u; u < n_act; ++u) {
                if (s_eid[u] == eid) { found = u; break; }
            }
            if (found == 0xFFFFFFFFu) {
                if (n_act >= 40u) continue;
                found = n_act++;
                s_eid[found]    = eid;
                s_only_m[found] = m;
                s_ntoks[found]  = 1u;
                s_rw[found][0]  = 0.0;
                s_rw[found][1]  = 0.0;
                s_rw[found][2]  = 0.0;
                s_rw[found][3]  = 0.0;
                s_rw[found][m]  = wk;
            } else {
                s_rw[found][m] += wk;
                s_ntoks[found] += 1u;
            }
        }
    }

    /* 3. Look up GPU-resident T1A/T1B hits and populate ExpDesc arrays */
    U64ReadBuf BDA_TBL = U64ReadBuf(cfg.bda_table_bda);
    ExpDescBuf DNORM   = ExpDescBuf(cfg.desc_norm_bda);
    ExpDescBuf DQ2K    = ExpDescBuf(cfg.desc_q2k_bda);

    uint     F_str             = (cfg.ff_dim > 512u) ? cfg.ff_dim : 512u;
    uint64_t x_q8_tok_stride   = uint64_t(cfg.hidden >> 5u) * 36ul;
    uint64_t out_tok_stride    = uint64_t(cfg.hidden) * 4ul;
    uint64_t inter_slot_stride = 4ul * uint64_t(F_str) * 4ul;
    uint64_t inter_q8_stride   = 4ul * uint64_t(F_str >> 5u) * 36ul;
    uint64_t exp_slot_stride   = uint64_t(M) * out_tok_stride;

    uint n_norm = 0u;
    uint n_q2k  = 0u;
    for (uint u = 0u; u < n_act; ++u) {
        uint eid = s_eid[u];
        if (eid >= cfg.n_experts) continue;
        uint64_t raw = BDA_TBL.d[eid];
        if (raw == 0ul) continue;

        bool     is_q2k = ((raw & 1ul) != 0ul);
        bool     is_soa = ((raw & 2ul) != 0ul);
        uint64_t g_b    = raw & ~3ul;
        uint64_t u_b    = g_b + (is_q2k ? uint64_t(cfg.q2k_gate_len) : uint64_t(cfg.gate_len));
        uint64_t d_b    = u_b + (is_q2k ? uint64_t(cfg.q2k_up_len)   : uint64_t(cfg.up_len));
        uint64_t eb     = cfg.moe_exp_bda + uint64_t(u) * exp_slot_stride;

        ExpDesc ed;
        ed.gate_bda     = g_b | (is_soa ? 1ul : 0ul);
        ed.up_bda       = u_b;
        ed.down_bda     = d_b;
        ed.inter_bda    = cfg.moe_inter_bda    + uint64_t(u) * inter_slot_stride;
        ed.inter_q8_bda = cfg.moe_inter_q8_bda + uint64_t(u) * inter_q8_stride;
        ed.pad          = 0u;
        if (s_ntoks[u] == 1u) {
            uint om     = s_only_m[u];
            ed.x_q8_bda = cfg.x_q8_bda + uint64_t(om) * x_q8_tok_stride;
            ed.out_bda  = eb + uint64_t(om) * out_tok_stride;
            ed.M        = 1u;
            ed.rw0      = s_rw[u][om];
            ed.rw1      = 0.0;
            ed.rw2      = 0.0;
            ed.rw3      = 0.0;
        } else {
            ed.x_q8_bda = cfg.x_q8_bda;
            ed.out_bda  = eb;
            ed.M        = M;
            ed.rw0      = (M > 0u) ? s_rw[u][0] : 0.0;
            ed.rw1      = (M > 1u) ? s_rw[u][1] : 0.0;
            ed.rw2      = (M > 2u) ? s_rw[u][2] : 0.0;
            ed.rw3      = (M > 3u) ? s_rw[u][3] : 0.0;
        }

        if (is_q2k) {
            DQ2K.d[n_q2k++] = ed;
        } else {
            DNORM.d[n_norm++] = ed;
        }
    }

    /* 4. Populate fused shared-expert Stage 1 ExpDesc with live router shexp_gate */
    if (cfg.shexp_down_bda != 0ul && cfg.desc_shexp_bda != 0ul) {
        F32Buf SG = F32Buf(cfg.shexp_gate_bda);
        ExpDesc se;
        se.gate_bda     = 0ul;
        se.up_bda       = 0ul;
        se.down_bda     = cfg.shexp_down_bda;
        se.x_q8_bda     = 0ul;
        se.inter_bda    = 0ul;
        se.inter_q8_bda = cfg.shexp_inter_q8_bda;
        se.out_bda      = cfg.shexp_out_bda;
        se.M            = M;
        se.pad          = 0u;
        se.rw0          = (M > 0u) ? SG.d[0] : 0.0;
        se.rw1          = (M > 1u) ? SG.d[1] : 0.0;
        se.rw2          = (M > 2u) ? SG.d[2] : 0.0;
        se.rw3          = (M > 3u) ? SG.d[3] : 0.0;
        ExpDescBuf(cfg.desc_shexp_bda).d[0] = se;
    }

    /* 5. Write 6 VkDispatchIndirectCommand entries (norm/q2k x stage0/quant/stage1) */
    U32Buf IND = U32Buf(cfg.ind_cmd_bda);
    IND.d[0]  = (n_norm > 0u) ? cfg.gx0_norm : 0u;
    IND.d[1]  = n_norm;
    IND.d[2]  = (n_norm > 0u) ? 1u : 0u;

    IND.d[3]  = (n_q2k > 0u) ? cfg.gx0_q2k : 0u;
    IND.d[4]  = n_q2k;
    IND.d[5]  = (n_q2k > 0u) ? 1u : 0u;

    IND.d[6]  = (n_norm > 0u) ? cfg.gx_q8 : 0u;
    IND.d[7]  = (n_norm > 0u) ? M : 0u;
    IND.d[8]  = n_norm;

    IND.d[9]  = (n_q2k > 0u) ? cfg.gx_q8 : 0u;
    IND.d[10] = (n_q2k > 0u) ? M : 0u;
    IND.d[11] = n_q2k;

    IND.d[12] = (n_norm > 0u) ? cfg.gx1_norm : 0u;
    IND.d[13] = n_norm;
    IND.d[14] = (n_norm > 0u) ? 1u : 0u;

    IND.d[15] = (n_q2k > 0u) ? cfg.gx1_q2k : 0u;
    IND.d[16] = n_q2k;
    IND.d[17] = (n_q2k > 0u) ? 1u : 0u;

    /* 6. Signal Tutti coherent fence AFTER reading bda_table_bda so CPU can safely proceed */
    if (pc.fence_bda != 0ul) {
        memoryBarrierBuffer();
        CoherentU64Buf(pc.fence_bda).d[0] = pc.fence_seq;
    }
}
