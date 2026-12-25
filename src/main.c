#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <conio.h>
#include <io.h>

#ifndef ENABLE_VIRTUAL_TERMINAL_PROCESSING
#define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004
#endif
#ifndef ENABLE_QUICK_EDIT_MODE
#define ENABLE_QUICK_EDIT_MODE 0x0040
#endif
#ifndef ENABLE_EXTENDED_FLAGS
#define ENABLE_EXTENDED_FLAGS 0x0080
#endif
#ifndef ENABLE_MOUSE_INPUT
#define ENABLE_MOUSE_INPUT 0x0010
#endif
#ifndef ENABLE_PROCESSED_INPUT
#define ENABLE_PROCESSED_INPUT 0x0001
#endif
#ifndef ENABLE_ECHO_INPUT
#define ENABLE_ECHO_INPUT 0x0004
#endif
#ifndef ENABLE_LINE_INPUT
#define ENABLE_LINE_INPUT 0x0002
#endif

#include "scoria_engine.h"
#include "scoria_http.h"
#include "scoria_mtp.h"
#include "scoria_sam.h"
#include "scoria_quant.h"
#include <math.h>
#include "scoria_tok.h"
#include "scoria_types.h"

#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static volatile int32_t g_stop_flag = 0;

static void on_sigint(int sig) {
    (void)sig;
    g_stop_flag = 1;
}

typedef struct {
    sc_engine_t      *eng;
    sc_tok_t          tok;
    sc_spec_ctx_t    *spec;
    sc_spec_config_t  spec_cfg;
    int32_t           eos_id;
    int32_t           im_end_id;
    uint32_t          max_ctx;
    int32_t           think_budget;
    float             http_repeat_penalty;
    float             http_presence_penalty;
    float            *logits_buf;
    float            *h_buf;
    const char       *prefix_cache_path;
} sc_app_t;

/* ---- sc_spec_backend_t adapter over sc_engine_t ---- */

static int vk_fb(void *ctx, const int32_t *tokens, uint32_t n, float *out_logits, float *out_h) {
    return sc_engine_forward((sc_engine_t *)ctx, tokens, n, out_logits, out_h);
}

static int vk_mtp(void *ctx, int32_t tok, const float *h_in, float *out_logits, float *out_h) {
    return sc_engine_mtp_step((sc_engine_t *)ctx, tok, h_in, out_logits, out_h);
}

static int vk_fb_greedy(void *ctx, const int32_t *toks, uint32_t n, int32_t *out_ids) {
    return sc_engine_forward_greedy((sc_engine_t *)ctx, toks, n, out_ids);
}

static int vk_fb_greedy_regret(void *ctx, const int32_t *toks, uint32_t n, int32_t *out_ids, float *out_regrets) {
    return sc_engine_forward_greedy_regret((sc_engine_t *)ctx, toks, n, out_ids, out_regrets);
}

static int vk_fb_greedy_top3(void *ctx, const int32_t *toks, uint32_t n, int32_t *out_top3, float *out_regrets) {
    return sc_engine_forward_greedy_top3_regret((sc_engine_t *)ctx, toks, n, out_top3, out_regrets);
}

static int vk_mtp_greedy(void *ctx, int32_t tok, uint32_t step_idx, uint32_t h_sel, int32_t *out_id) {
    return sc_engine_mtp_step_greedy((sc_engine_t *)ctx, tok, step_idx, h_sel, out_id);
}

static int vk_mtp_greedy_top3(void *ctx, int32_t tok, uint32_t step_idx, uint32_t h_sel, int32_t out_top3[3]) {
    return sc_engine_mtp_step_greedy_top3((sc_engine_t *)ctx, tok, step_idx, h_sel, out_top3);
}

static int vk_mtp_greedy_top3_margin(void *ctx, int32_t tok, uint32_t step_idx, uint32_t h_sel, int32_t out_top3[3], float *out_margin) {
    return sc_engine_mtp_step_greedy_top3_margin((sc_engine_t *)ctx, tok, step_idx, h_sel, out_top3, out_margin);
}

static int vk_self_draft_cache_only(void *ctx, int32_t seed_tok, uint32_t k_steps, float evict_penalty, int32_t *out_ids, float *out_confs) {
    return sc_engine_self_draft_cache_only((sc_engine_t *)ctx, seed_tok, k_steps, evict_penalty, out_ids, out_confs);
}

static int vk_self_draft_cache_only_topk(
    void                          *ctx,
    int32_t                        seed_tok,
    uint32_t                       k_steps,
    float                          evict_penalty,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    uint32_t                       n_extra,
    int32_t                      (*pick_fn)(void *pick_ctx, uint32_t step_j, const sc_gpu_topk_row_t *row, float *out_conf),
    void                          *pick_ctx,
    int32_t                       *out_ids,
    float                         *out_confs
) {
    return sc_engine_self_draft_cache_only_topk((sc_engine_t *)ctx, seed_tok, k_steps, evict_penalty,
                                                sp, pen_bits, pen_extra, n_extra, pick_fn, pick_ctx,
                                                out_ids, out_confs);
}

static float vk_draft_miss_risk(void *ctx, int32_t token, uint32_t step_idx) {
    return sc_engine_draft_miss_risk((const sc_engine_t *)ctx, token, step_idx);
}

static int vk_df2_draft_block(
    void     *ctx,
    int32_t   anchor_tok,
    uint32_t  max_draft_k,
    uint32_t  h_select_idx,
    int32_t  *out_draft_ids,
    float    *out_draft_confs,
    uint32_t *out_k_drafted
) {
    return sc_engine_df2_draft_block((sc_engine_t *)ctx, anchor_tok, max_draft_k,
                                     h_select_idx, out_draft_ids, out_draft_confs, out_k_drafted);
}

static int vk_df2_draft_block_sp(
    void                          *ctx,
    int32_t                        anchor_tok,
    uint32_t                       max_draft_k,
    uint32_t                       h_select_idx,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    uint64_t                      *rng_state,
    int32_t                       *out_draft_ids,
    float                         *out_draft_confs,
    int32_t                       *out_q_ids,
    float                         *out_q_probs,
    uint32_t                      *out_q_n,
    uint32_t                      *out_k_drafted
) {
    return sc_engine_df2_draft_block_sp((sc_engine_t *)ctx, anchor_tok, max_draft_k,
                                        h_select_idx, sp, pen_bits, rng_state,
                                        out_draft_ids, out_draft_confs,
                                        out_q_ids, out_q_probs, out_q_n, out_k_drafted);
}

static int vk_df2_commit(void *ctx, uint32_t pre_pos, uint32_t n_verified) {
    return sc_engine_df2_commit((sc_engine_t *)ctx, pre_pos, n_verified);
}

static int vk_df2_govern(void *ctx, uint32_t req_k, uint32_t *out_k_cap, bool *out_fallback) {
    return sc_engine_df2_govern((sc_engine_t *)ctx, req_k, out_k_cap, out_fallback);
}

static void vk_df2_outcome(void *ctx, uint32_t k_drafted, uint32_t accepted) {
    sc_engine_df2_record_outcome((sc_engine_t *)ctx, k_drafted, accepted);
}

static uint32_t vk_df2_select_k(void *ctx, const float *p_sel, uint32_t k_drafted, float conf_thresh) {
    return sc_engine_df2_select_k((sc_engine_t *)ctx, p_sel, k_drafted, conf_thresh);
}

static int vk_df2_draft_tree(
    void *ctx, int32_t anchor_tok, uint32_t max_nodes,
    int32_t *out_tokens, int32_t *out_parents, uint32_t *out_depths,
    uint8_t *out_anc_mask, float *out_node_prob, uint32_t *out_n_nodes
) {
    sc_df2_tree_t tr;
    int rc = sc_engine_df2_draft_tree((sc_engine_t *)ctx, anchor_tok, max_nodes, &tr);
    if (rc != 0) return rc;
    memcpy(out_tokens, tr.tokens, sizeof(tr.tokens));
    memcpy(out_parents, tr.parents, sizeof(tr.parents));
    memcpy(out_depths, tr.depths, sizeof(tr.depths));
    memcpy(out_anc_mask, tr.anc_mask, sizeof(tr.anc_mask));
    memcpy(out_node_prob, tr.node_prob, sizeof(tr.node_prob));
    *out_n_nodes = tr.n_nodes;
    return 0;
}

static int vk_df2_draft_tree_sp(
    void *ctx, int32_t anchor_tok, uint32_t max_nodes,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    int32_t *out_tokens, int32_t *out_parents, uint32_t *out_depths,
    uint8_t *out_anc_mask, float *out_node_prob, uint32_t *out_n_nodes
) {
    sc_df2_tree_t tr;
    int rc = sc_engine_df2_draft_tree_sp((sc_engine_t *)ctx, anchor_tok, max_nodes, sp, pen_bits, &tr);
    if (rc != 0) return rc;
    memcpy(out_tokens, tr.tokens, sizeof(tr.tokens));
    memcpy(out_parents, tr.parents, sizeof(tr.parents));
    memcpy(out_depths, tr.depths, sizeof(tr.depths));
    memcpy(out_anc_mask, tr.anc_mask, sizeof(tr.anc_mask));
    memcpy(out_node_prob, tr.node_prob, sizeof(tr.node_prob));
    *out_n_nodes = tr.n_nodes;
    return 0;
}

static int vk_forward_tree_greedy_top3(
    void *ctx, const int32_t *tokens, const int32_t *parents,
    const uint32_t *depths, const uint8_t *anc_mask, uint32_t n_nodes, int32_t *out_top3_ids
) {
    sc_df2_tree_t tr;
    memset(&tr, 0, sizeof(tr));
    tr.n_nodes = n_nodes;
    memcpy(tr.tokens, tokens, (size_t)n_nodes * sizeof(int32_t));
    memcpy(tr.parents, parents, (size_t)n_nodes * sizeof(int32_t));
    memcpy(tr.depths, depths, (size_t)n_nodes * sizeof(uint32_t));
    memcpy(tr.anc_mask, anc_mask, (size_t)n_nodes * sizeof(uint8_t));
    return sc_engine_forward_tree_greedy_top3((sc_engine_t *)ctx, &tr, out_top3_ids);
}

static int vk_forward_tree_topk(
    void *ctx, const int32_t *tokens, const int32_t *parents,
    const uint32_t *depths, const uint8_t *anc_mask, uint32_t n_nodes,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    sc_gpu_topk_row_t *out_rows
) {
    sc_df2_tree_t tr;
    memset(&tr, 0, sizeof(tr));
    tr.n_nodes = n_nodes;
    memcpy(tr.tokens, tokens, (size_t)n_nodes * sizeof(int32_t));
    memcpy(tr.parents, parents, (size_t)n_nodes * sizeof(int32_t));
    memcpy(tr.depths, depths, (size_t)n_nodes * sizeof(uint32_t));
    memcpy(tr.anc_mask, anc_mask, (size_t)n_nodes * sizeof(uint8_t));
    return sc_engine_forward_tree_topk((sc_engine_t *)ctx, &tr, sp, pen_bits, out_rows);
}

static int vk_commit_tree_path(
    void *ctx, const int32_t *tokens, const int32_t *parents,
    const uint32_t *depths, uint32_t n_nodes, uint32_t pre_pos,
    const uint32_t *path_nodes, uint32_t n_path
) {
    sc_df2_tree_t tr;
    memset(&tr, 0, sizeof(tr));
    tr.n_nodes = n_nodes;
    memcpy(tr.tokens, tokens, (size_t)n_nodes * sizeof(int32_t));
    memcpy(tr.parents, parents, (size_t)n_nodes * sizeof(int32_t));
    memcpy(tr.depths, depths, (size_t)n_nodes * sizeof(uint32_t));
    return sc_engine_commit_tree_path((sc_engine_t *)ctx, &tr, pre_pos, path_nodes, n_path);
}

static int vk_burst_verify(
    void *ctx, const int32_t *tokens, uint32_t n_tokens,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    int (*pick_fn)(void *pick_ctx, uint32_t idx, const sc_gpu_topk_row_t *row, int32_t draft_tok, int32_t *out_tok),
    void *pick_ctx, float *out_last_h, uint32_t *out_accepted, int32_t *out_next_tok
) {
    return sc_engine_burst_verify((sc_engine_t *)ctx, tokens, n_tokens, sp, pen_bits,
                                  pick_fn, pick_ctx, out_last_h, out_accepted, out_next_tok);
}

static int vk_fb_topk(
    void                          *ctx,
    const int32_t                 *tokens,
    uint32_t                       n,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    sc_gpu_topk_row_t             *out_rows
) {
    return sc_engine_forward_topk((sc_engine_t *)ctx, tokens, n, sp, pen_bits, pen_extra, out_rows);
}

static int vk_mtp_topk(
    void                          *ctx,
    int32_t                        tok,
    uint32_t                       step_idx,
    uint32_t                       h_sel,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    uint32_t                       n_extra,
    sc_gpu_topk_row_t             *out_row
) {
    return sc_engine_mtp_step_topk((sc_engine_t *)ctx, tok, step_idx, h_sel, sp, pen_bits, pen_extra, n_extra, out_row);
}

static int vk_trunc(void *ctx, uint32_t new_pos) {
    sc_engine_t *eng = (sc_engine_t *)ctx;
    if (sc_engine_has_checkpoint(eng, new_pos)) {
        return sc_engine_state_truncate(eng, new_pos);
    }
    return SC_SPEC_NEED_REPLAY;
}

static int vk_restore_pre(void *ctx, void *snap) {
    (void)snap;
    sc_engine_t *eng = (sc_engine_t *)ctx;
    uint32_t pre_pos = sc_engine_ckpt_pre_pos(eng);
    if (sc_engine_has_checkpoint(eng, pre_pos)) {
        return sc_engine_state_truncate(eng, pre_pos);
    }
    return -1;
}

/* ---- sc_http_engine_cb_t adapters ---- */

static int http_cb_encode(void *ctx, const char *text, size_t len, int32_t *out_ids, size_t max_ids) {
    sc_app_t *app = (sc_app_t *)ctx;
    return sc_tok_encode(&app->tok, text, len, out_ids, max_ids, true);
}

static int http_cb_decode(void *ctx, const int32_t *ids, size_t n_ids, char *out_buf, size_t max_buf) {
    sc_app_t *app = (sc_app_t *)ctx;
    return sc_tok_decode(&app->tok, ids, n_ids, out_buf, max_buf);
}

static void http_cb_snap_free(void *ctx, void *snap) {
    (void)ctx;
    sc_engine_state_snap_free((sc_engine_state_snap_t *)snap);
}

static bool is_stop_tok(const sc_app_t *app, int32_t tid) {
    if (tid == app->eos_id) return true;
    if (app->im_end_id >= 0 && tid == app->im_end_id) return true;
    return false;
}

typedef struct {
    int32_t  stage; /* 0 = init, 1 = in <think>, 2 = after </think> */
    char     buf[64];
    size_t   len;
    uint32_t thought_toks;
} think_scan_t;

static void think_scan_feed(think_scan_t *ts, sc_app_t *app, int32_t tid) {
    if (ts->stage >= 2) return;
    char piece[512];
    int n = sc_tok_decode(&app->tok, &tid, 1U, piece, sizeof(piece));
    if (n <= 0) return;
    size_t plen = (size_t)n;

    if (ts->stage == 0) {
        size_t cp = (ts->len + plen > sizeof(ts->buf)) ? (sizeof(ts->buf) - ts->len) : plen;
        memcpy(ts->buf + ts->len, piece, cp);
        ts->len += cp;

        size_t ws = 0U;
        while (ws < ts->len && (ts->buf[ws] == ' ' || ts->buf[ws] == '\t' ||
                                ts->buf[ws] == '\n' || ts->buf[ws] == '\r')) ws++;
        size_t rem = ts->len - ws;
        static const char open_tag[] = "<think>";
        if (rem >= 7U && memcmp(ts->buf + ws, open_tag, 7U) == 0) {
            ts->stage = 1;
            ts->thought_toks = 1U;
            size_t tail_len = ts->len - (ws + 7U);
            if (tail_len > 7U) tail_len = 7U;
            memmove(ts->buf, ts->buf + ts->len - tail_len, tail_len);
            ts->len = tail_len;
            return;
        }
        if ((rem > 0U && !(rem < 7U && memcmp(ts->buf + ws, open_tag, rem) == 0)) ||
            ts->len >= sizeof(ts->buf)) {
            ts->stage = 2;
        }
        return;
    }

    ts->thought_toks++;
    char scan[520];
    size_t keep = (ts->len > 7U) ? 7U : ts->len;
    if (keep > 0U) memcpy(scan, ts->buf, keep);
    size_t add = (plen > sizeof(scan) - keep) ? (sizeof(scan) - keep) : plen;
    memcpy(scan + keep, piece, add);
    size_t slen = keep + add;
    for (size_t i = 0; i + 8U <= slen; ++i) {
        if (memcmp(scan + i, "</think>", 8U) == 0) {
            ts->stage = 2;
            return;
        }
    }
    size_t nkeep = (slen > 7U) ? 7U : slen;
    memcpy(ts->buf, scan + slen - nkeep, nkeep);
    ts->len = nkeep;
}

/* Inject "\n</think>\n\n", sync speculative checkpoint & KV state, and sample post-think token. */
static int force_close_think_seq(
    sc_app_t *app,
    int32_t *hist, size_t *hist_len, size_t hist_cap,
    const sc_spec_sample_params_t *sp,
    int32_t *out_close_ids, int *out_n_close, int32_t *out_tok
) {
    static const char close_str[] = "\n</think>\n\n";
    int n_close = sc_tok_encode(&app->tok, close_str, sizeof(close_str) - 1U, out_close_ids, 16U, true);
    if (n_close <= 0 || *hist_len + (size_t)n_close + 2U >= hist_cap) return -1;

    uint32_t lp = sc_engine_pos(app->eng);
    if (lp > (uint32_t)*hist_len) {
        if (!sc_engine_has_checkpoint(app->eng, (uint32_t)*hist_len) ||
            sc_engine_state_truncate(app->eng, (uint32_t)*hist_len) != 0) {
            sc_engine_reset_state(app->eng);
            lp = 0U;
        } else {
            lp = (uint32_t)*hist_len;
        }
    }
    for (int ci = 0; ci < n_close; ++ci) hist[(*hist_len)++] = out_close_ids[ci];
    size_t d_close = *hist_len - (size_t)lp;
    if (d_close > 1U &&
        sc_engine_prefill(app->eng, hist + lp, (uint32_t)(d_close - 1U), NULL, NULL) != 0) {
        return -2;
    }
    if (sc_engine_prefill(app->eng, &hist[*hist_len - 1U], 1U, app->logits_buf, app->h_buf) != 0 ||
        sc_spec_reset(app->spec, hist, *hist_len, sc_engine_pos(app->eng), app->h_buf) != 0) {
        return -3;
    }
    *out_n_close = n_close;
    *out_tok     = sc_spec_sample_logits(app->spec, app->logits_buf, sp);
    return 0;
}

static int run_generation(
    sc_app_t                       *app,
    const int32_t                  *prompt_tokens,
    size_t                          n_prompt,
    int32_t                         max_tokens,
    const sc_spec_sample_params_t  *sp,
    size_t                          prefix_hit_len,
    void                           *prefix_snap,
    sc_token_emit_fn                emit,
    void                           *emit_ctx,
    void                          **out_new_snap,
    size_t                         *out_new_prefix_len
) {
    if (n_prompt == 0) return -1;
    if (app->max_ctx > 0U) {
        if (n_prompt >= (size_t)app->max_ctx) return -1;
        size_t avail = (size_t)app->max_ctx - n_prompt;
        avail = (avail > SC_SPEC_MAX_K + 2U) ? (avail - (SC_SPEC_MAX_K + 2U)) : 1U;
        if (max_tokens > 0 && (size_t)max_tokens > avail) max_tokens = (int32_t)avail;
    }
    bool restored_from_ram = false;
    if (prefix_hit_len > 0 && prefix_hit_len < n_prompt && prefix_snap != NULL) {
        if (sc_engine_state_snap_restore(app->eng, (const sc_engine_state_snap_t *)prefix_snap) == 0) {
            restored_from_ram = true;
        } else {
            sc_engine_reset_state(app->eng);
            prefix_hit_len = 0;
        }
    }
    if (app->prefix_cache_path && n_prompt > 1U && prefix_hit_len + 128U < n_prompt) {
        uint32_t restored = 0U;
        LARGE_INTEGER pc_f, pc_t0, pc_t1;
        QueryPerformanceFrequency(&pc_f);
        QueryPerformanceCounter(&pc_t0);
        int prc = sc_engine_prefix_load_best(app->eng, app->prefix_cache_path,
                                             prompt_tokens, (uint32_t)n_prompt,
                                             (uint32_t)prefix_hit_len, &restored);
        QueryPerformanceCounter(&pc_t1);
        if (prc == 0 && restored > prefix_hit_len && restored < n_prompt) {
            prefix_hit_len = (size_t)restored;
            restored_from_ram = false;
            double ms = 1000.0 * (double)(pc_t1.QuadPart - pc_t0.QuadPart) / (double)pc_f.QuadPart;
            fprintf(stderr, "[scoria prefix] restored %u/%zu tok from %s (%.1f ms)\n",
                    restored, n_prompt, app->prefix_cache_path, ms);
        } else if (!restored_from_ram) {
            sc_engine_reset_state(app->eng);
            prefix_hit_len = 0;
        }
    } else if (!restored_from_ram) {
        sc_engine_reset_state(app->eng);
        prefix_hit_len = 0;
    }

    if (n_prompt > 1U) {
        const size_t snap_len = n_prompt - 1U;
        if (snap_len > prefix_hit_len) {
            /* INF-3: collect up to 3 <|im_end|> structural boundaries (system, turn N-2, turn N-1) */
            size_t bnd_pos[3] = { 0U, 0U, 0U };
            const char *bnd_ext[3] = { NULL, NULL, NULL };
            uint32_t n_bnd = 0U;
            if (app->prefix_cache_path && app->im_end_id >= 0 && snap_len >= 128U) {
                size_t first_e = 0U, prev_e = 0U, last_e = 0U;
                for (size_t ti = 0U; ti + 16U < snap_len; ++ti) {
                    if (prompt_tokens[ti] == app->im_end_id) {
                        if (first_e == 0U) first_e = ti + 1U;
                        prev_e = last_e;
                        last_e = ti + 1U;
                    }
                }
                if (first_e > prefix_hit_len + 64U && first_e < snap_len) {
                    bnd_pos[n_bnd] = first_e; bnd_ext[n_bnd++] = ".b0";
                }
                if (prev_e > prefix_hit_len + 64U && prev_e > first_e + 64U && prev_e < snap_len) {
                    bnd_pos[n_bnd] = prev_e;  bnd_ext[n_bnd++] = ".b2";
                }
                if (last_e > prefix_hit_len + 64U && last_e > prev_e + 64U && last_e > first_e + 64U && last_e < snap_len) {
                    bnd_pos[n_bnd] = last_e;  bnd_ext[n_bnd++] = ".b1";
                }
            }
            uint32_t next_bnd = 0U;
            size_t done = 0U;
            const size_t todo = snap_len - prefix_hit_len;
            bool aborted = false;
            LARGE_INTEGER pf_freq, pf_t0, pf_now;
            QueryPerformanceFrequency(&pf_freq);
            QueryPerformanceCounter(&pf_t0);
            size_t pf_step = (size_t)SC_PREFILL_MAX_P * 4U;
            {
                const char *evp = getenv("SC_LM_MAX_P");
                if (evp && atoi(evp) >= (int)SC_PREFILL_MAX_P && atoi(evp) <= 16384) {
                    pf_step = (size_t)atoi(evp);
                }
            }
            if (todo >= 256U) {
                fprintf(stderr, "[scoria prefill] start: prompt=%zu cached=%zu to_prefill=%zu (P=%zu chunks)\n",
                        n_prompt, prefix_hit_len, todo, pf_step);
            }
            while (done < todo) {
                if (g_stop_flag || (emit && !emit(emit_ctx, -1, NULL, 0))) {
                    aborted = true;
                    break;
                }
                size_t chunk = todo - done;
                if (chunk > pf_step) chunk = pf_step;
                size_t cur_pos = prefix_hit_len + done;
                while (next_bnd < n_bnd && bnd_pos[next_bnd] <= cur_pos) next_bnd++;
                bool save_bnd = false;
                uint32_t bnd_idx = 0U;
                if (next_bnd < n_bnd && cur_pos + chunk >= bnd_pos[next_bnd]) {
                    chunk = bnd_pos[next_bnd] - cur_pos;
                    bnd_idx = next_bnd++;
                    save_bnd = true;
                }
                if (sc_engine_prefill(app->eng, prompt_tokens + cur_pos,
                                      (uint32_t)chunk, NULL, NULL) != 0) {
                    return -3;
                }
                done += chunk;
                if (save_bnd && app->prefix_cache_path) {
                    char bp[600];
                    int nw = snprintf(bp, sizeof(bp), "%s%s", app->prefix_cache_path, bnd_ext[bnd_idx]);
                    if (nw > 0 && (size_t)nw < sizeof(bp)) {
                        (void)sc_engine_prefix_save_file(app->eng, bp);
                    }
                }
                if (todo >= 256U) {
                    QueryPerformanceCounter(&pf_now);
                    double sec = (double)(pf_now.QuadPart - pf_t0.QuadPart) / (double)pf_freq.QuadPart;
                    fprintf(stderr, "\r[scoria prefill] %zu/%zu tok (%.1f tok/s, %.1fs)...   ",
                            done, todo, sec > 0.0 ? (double)done / sec : 0.0, sec);
                }
            }
            if (todo >= 256U) fprintf(stderr, "%s\n", aborted ? "[aborted]" : "[done]");
            if (done > 0U && app->prefix_cache_path) {
                (void)sc_engine_prefix_save_file(app->eng, app->prefix_cache_path);
            }
            /* Cache prefix state (even partial progress on abort so next turn reuses it) */
            if (done > 0U && out_new_snap && out_new_prefix_len) {
                sc_engine_state_snap_t *ns = sc_engine_state_snap_create(app->eng);
                if (ns && sc_engine_state_snap_capture(app->eng, ns) == 0) {
                    *out_new_snap       = ns;
                    *out_new_prefix_len = prefix_hit_len + done;
                } else {
                    sc_engine_state_snap_free(ns);
                }
            }
            if (aborted) return 0;
        }
        if (g_stop_flag || (emit && !emit(emit_ctx, -1, NULL, 0))) return 0;
        if (sc_engine_prefill(app->eng, &prompt_tokens[n_prompt - 1U], 1U,
                              app->logits_buf, app->h_buf) != 0) {
            return -3;
        }
    } else {
        if (g_stop_flag || (emit && !emit(emit_ctx, -1, NULL, 0))) return 0;
        if (sc_engine_prefill(app->eng, prompt_tokens, 1U, app->logits_buf, app->h_buf) != 0) {
            return -3;
        }
    }

    if (sc_spec_reset(app->spec, prompt_tokens, n_prompt, sc_engine_pos(app->eng), app->h_buf) != 0) {
        return -4;
    }

    int32_t cur_tok = sc_spec_sample_logits(app->spec, app->logits_buf, sp);
    int32_t emitted = 0;
    if (max_tokens <= 0) return 0;

    int32_t *hist = NULL;
    size_t hist_len = 0U, hist_cap = 0U;
    think_scan_t tscan;
    memset(&tscan, 0, sizeof(tscan));
    if (app->think_budget > 0) {
        int32_t to_id = -1;
        if (sc_tok_encode(&app->tok, "<think>", 7U, &to_id, 1U, true) == 1 &&
            prompt_tokens[n_prompt - 1U] == to_id) {
            tscan.stage = 1;
        }
        hist_cap = n_prompt + (size_t)max_tokens + 32U;
        hist = (int32_t *)malloc(hist_cap * sizeof(int32_t));
        if (hist) {
            memcpy(hist, prompt_tokens, n_prompt * sizeof(int32_t));
            hist_len = n_prompt;
        } else {
            hist_cap = 0U;
        }
    }

    int rc = 0;
    if (emit && !emit(emit_ctx, cur_tok, NULL, 0)) goto gen_done;
    if (hist && hist_len < hist_cap) hist[hist_len++] = cur_tok;
    if (hist) think_scan_feed(&tscan, app, cur_tok);
    emitted++;
    if (is_stop_tok(app, cur_tok) || emitted >= max_tokens) goto gen_done;

    int32_t step_out[SC_BURST_MAX_K + 1U];
    sc_spec_step_info_t sinfo;
    while (emitted < max_tokens && !g_stop_flag) {
        int n_em = sc_spec_burst_step(app->spec, cur_tok, sp, step_out, SC_BURST_MAX_K + 1U, &sinfo);
        if (n_em == 0) n_em = sc_spec_step(app->spec, cur_tok, sp, step_out, &sinfo);
        if (n_em <= 0) { fprintf(stderr, "[scoria] sc_spec_step failed: rc=%d\n", n_em); rc = -5; break; }
        bool stop = false;
        for (int i = 0; i < n_em && emitted < max_tokens; ++i) {
            int32_t tid = step_out[i];
            if (emit && !emit(emit_ctx, tid, NULL, 0)) { stop = true; break; }
            if (hist && hist_len < hist_cap) hist[hist_len++] = tid;
            if (hist && !is_stop_tok(app, tid)) think_scan_feed(&tscan, app, tid);
            emitted++;
            if (is_stop_tok(app, tid)) { stop = true; break; }
        }
        if (stop) break;
        cur_tok = step_out[n_em - 1];

        if (hist && app->think_budget > 0 && tscan.stage == 1 &&
            tscan.thought_toks >= (uint32_t)app->think_budget &&
            emitted < max_tokens && !g_stop_flag) {
            int32_t close_ids[16];
            int n_close = 0;
            int32_t next_tok = 0;
            if (force_close_think_seq(app, hist, &hist_len, hist_cap, sp,
                                      close_ids, &n_close, &next_tok) != 0) {
                rc = -6;
                break;
            }
            for (int ci = 0; ci < n_close; ++ci) {
                if (emit && !emit(emit_ctx, close_ids[ci], NULL, 0)) { stop = true; break; }
            }
            tscan.stage = 2;
            if (stop) break;
            cur_tok = next_tok;
            if (emit && !emit(emit_ctx, cur_tok, NULL, 0)) break;
            if (hist_len < hist_cap) hist[hist_len++] = cur_tok;
            emitted++;
            if (is_stop_tok(app, cur_tok)) break;
        }
    }

gen_done:
    free(hist);
    return rc;
}

static int http_cb_generate(
    void                   *ctx,
    const int32_t          *prompt_tokens,
    size_t                  n_prompt,
    const sc_chat_params_t *params,
    size_t                  prefix_hit_len,
    void                   *prefix_snap,
    sc_token_emit_fn        emit,
    void                   *emit_ctx,
    void                  **out_new_snap,
    size_t                 *out_new_prefix_len
) {
    sc_app_t *app = (sc_app_t *)ctx;
    sc_spec_sample_params_t sp = {
        .temperature      = params ? params->temperature : 0.0f,
        .top_k            = params ? params->top_k : 0,
        .top_p            = params ? params->top_p : 1.0f,
        .repeat_penalty   = params ? params->repeat_penalty : app->http_repeat_penalty,
        .presence_penalty = params ? params->presence_penalty : app->http_presence_penalty
    };
    int32_t max_tok = (params && params->max_tokens > 0) ? params->max_tokens : SC_HTTP_DEFAULT_MAX_TOKENS;
    return run_generation(app, prompt_tokens, n_prompt, max_tok, &sp,
                          prefix_hit_len, prefix_snap, emit, emit_ctx,
                          out_new_snap, out_new_prefix_len);
}

static bool cli_emit_stdout(void *emit_ctx, int32_t token_id, const char *piece, size_t piece_len) {
    sc_app_t *app = (sc_app_t *)emit_ctx;
    if (is_stop_tok(app, token_id)) return false;
    if (piece && piece_len > 0) {
        fwrite(piece, 1U, piece_len, stdout);
        fflush(stdout);
        return true;
    }
    char buf[512];
    int n = sc_tok_decode(&app->tok, &token_id, 1U, buf, sizeof(buf));
    if (n > 0) {
        fwrite(buf, 1U, (size_t)n, stdout);
        fflush(stdout);
    }
    return true;
}

/* ---- Interactive Terminal UI (TrueColor Markdown + word wrap + clickable Hide/Show Thinking) ---- */

typedef enum {
    SC_UI_INIT = 0,
    SC_UI_THINK,
    SC_UI_ANSWER
} sc_think_stage_t;

typedef struct {
    bool   use_ansi;
    bool   is_think;
    int    max_w;
    int    code_max_w;
    int    col;
    int    indent;
    bool   at_line_start;
    bool   in_code_block;
    bool   in_fence_hdr;
    bool   fence_closing;
    uint8_t heading_lvl;
    bool   in_blockquote;
    bool   in_table_line;
    bool   in_bold;
    bool   in_italic;
    bool   in_inline_code;
    int    term_cols;
    char   line_head[16];
    size_t line_head_len;
    char   fence_lang[32];
    size_t fence_lang_len;
    char   word[256];
    size_t word_len;
    char  *tbl_cur;
    size_t tbl_cur_len;
    size_t tbl_cur_cap;
    char **tbl_rows;
    size_t tbl_n_rows;
    size_t tbl_cap_rows;
} sc_md_stream_t;

#define SC_UI_HIST_MAX 32

typedef struct {
    sc_think_stage_t stage;
    bool             live_show;
    int              live_drawn_rows;
    bool             use_ansi;
    bool             is_tty_in;
    bool             raw_in_set;
    DWORD            raw_in_mode;
    HANDLE           h_out;
    HANDLE           h_in;
    DWORD            orig_out_mode;
    DWORD            orig_in_mode;
    char            *thought_buf;
    size_t           thought_len;
    size_t           thought_cap;
    size_t           printed_len;
    char            *answer_buf;
    size_t           answer_len;
    size_t           answer_cap;
    uint32_t         thought_toks;
    LARGE_INTEGER    freq;
    LARGE_INTEGER    t_think0;
    double           thought_secs;
    bool             thought_forced;
    bool             thought_aborted;
    bool             has_stats;
    int32_t          stat_toks;
    double           stat_toks_s;
    size_t           stat_ctx_used;
    uint32_t         stat_ctx_max;
    char             pending[32];
    size_t           pending_len;
    bool             answer_started;
    ULONGLONG        last_draw_ms;
    sc_md_stream_t   md;
    char            *hist[SC_UI_HIST_MAX];
    size_t           hist_count;
} sc_think_ui_t;

static int ui_term_cols(const sc_think_ui_t *ui) {
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (ui && ui->h_out != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(ui->h_out, &csbi)) {
        int w = (int)(csbi.srWindow.Right - csbi.srWindow.Left + 1);
        if (w >= 48) return w;
    }
    return 100;
}

static int ui_term_rows(const sc_think_ui_t *ui) {
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (ui && ui->h_out != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(ui->h_out, &csbi)) {
        int h = (int)(csbi.srWindow.Bottom - csbi.srWindow.Top + 1);
        if (h >= 10) return h;
    }
    return 30;
}

static SHORT ui_cursor_y(const sc_think_ui_t *ui) {
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (ui && ui->h_out != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(ui->h_out, &csbi)) {
        return csbi.dwCursorPosition.Y;
    }
    return -1;
}

static void ui_clear_from_row(const sc_think_ui_t *ui, SHORT row) {
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (!ui || ui->h_out == INVALID_HANDLE_VALUE || row < 0) return;
    if (!GetConsoleScreenBufferInfo(ui->h_out, &csbi)) return;
    if (row >= csbi.dwSize.Y) return;
    DWORD cells = (DWORD)(csbi.dwSize.Y - row) * (DWORD)csbi.dwSize.X;
    COORD origin = { 0, row };
    DWORD written = 0;
    FillConsoleOutputCharacterW(ui->h_out, L' ', cells, origin, &written);
    FillConsoleOutputAttribute(ui->h_out, csbi.wAttributes, cells, origin, &written);
    SetConsoleCursorPosition(ui->h_out, origin);
}

static bool ui_copy_text_clipboard(const char *utf8) {
    if (!utf8 || !utf8[0]) return false;
    int wlen = MultiByteToWideChar(CP_UTF8, 0U, utf8, -1, NULL, 0);
    if (wlen <= 0) return false;
    HGLOBAL hmem = GlobalAlloc(GMEM_MOVEABLE, (size_t)wlen * sizeof(WCHAR));
    if (!hmem) return false;
    WCHAR *wbuf = (WCHAR *)GlobalLock(hmem);
    if (!wbuf) { GlobalFree(hmem); return false; }
    MultiByteToWideChar(CP_UTF8, 0U, utf8, -1, wbuf, wlen);
    GlobalUnlock(hmem);
    if (!OpenClipboard(NULL)) { GlobalFree(hmem); return false; }
    EmptyClipboard();
    if (!SetClipboardData(CF_UNICODETEXT, hmem)) {
        CloseClipboard();
        GlobalFree(hmem);
        return false;
    }
    CloseClipboard();
    return true;
}

static void ui_print_rule(int w, const char *color_ansi) {
    int n = (w > 4) ? (w - 4) : 40;
    if (n > 116) n = 116;
    printf("  %s", color_ansi);
    for (int i = 0; i < n; ++i) fputs("\xe2\x94\x80", stdout);
    printf("\x1b[0m\n");
}

static void think_ui_init(sc_think_ui_t *ui) {
    memset(ui, 0, sizeof(*ui));
    QueryPerformanceFrequency(&ui->freq);
    ui->is_tty_in = (_isatty(_fileno(stdin)) != 0);
    ui->h_out     = GetStdHandle(STD_OUTPUT_HANDLE);
    ui->h_in      = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (ui->h_out != INVALID_HANDLE_VALUE && _isatty(_fileno(stdout)) && GetConsoleMode(ui->h_out, &mode)) {
        ui->orig_out_mode = mode;
        if (SetConsoleMode(ui->h_out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            ui->use_ansi = true;
        }
    }
    if (ui->is_tty_in && ui->use_ansi && ui->h_in != INVALID_HANDLE_VALUE &&
        GetConsoleMode(ui->h_in, &ui->orig_in_mode)) {
        /* Preserve ENABLE_QUICK_EDIT_MODE and avoid VT mouse hijack so Windows Terminal native scroll & drag-copy always work! */
        DWORD in_m = (ui->orig_in_mode & ~(DWORD)(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_MOUSE_INPUT)) |
                     ENABLE_QUICK_EDIT_MODE | ENABLE_EXTENDED_FLAGS | ENABLE_PROCESSED_INPUT;
        if (SetConsoleMode(ui->h_in, in_m)) {
            ui->raw_in_set  = true;
            ui->raw_in_mode = in_m;
        }
    }
}

static void md_table_reset(sc_md_stream_t *m);

static void think_ui_free(sc_think_ui_t *ui) {
    if (ui->raw_in_set && ui->h_in != INVALID_HANDLE_VALUE) {
        SetConsoleMode(ui->h_in, ui->orig_in_mode);
        ui->raw_in_set = false;
    }
    md_table_reset(&ui->md);
    free(ui->thought_buf);
    free(ui->answer_buf);
    ui->thought_buf = NULL;
    ui->answer_buf  = NULL;
    ui->thought_len = ui->thought_cap = 0U;
    ui->answer_len  = ui->answer_cap  = 0U;
    for (size_t i = 0U; i < ui->hist_count; ++i) {
        free(ui->hist[i]);
        ui->hist[i] = NULL;
    }
    ui->hist_count = 0U;
}

static void ui_buf_append(char **buf, size_t *len, size_t *cap, const char *s, size_t n) {
    if (n == 0U) return;
    if (*len + n + 1U > *cap) {
        size_t nc = *cap ? *cap * 2U : 4096U;
        while (nc < *len + n + 1U) nc *= 2U;
        char *nb = (char *)realloc(*buf, nc);
        if (!nb) return;
        *buf = nb;
        *cap = nc;
    }
    memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = '\0';
}

static size_t think_suffix_partial_close(const char *s, size_t len) {
    static const char tag[] = "</think>";
    size_t max_k = (len < 7U) ? len : 7U;
    for (size_t k = max_k; k > 0U; --k) {
        if (memcmp(s + (len - k), tag, k) == 0) return k;
    }
    return 0U;
}

typedef struct {
    const char *ptr;
    size_t      len;
} sc_ui_line_t;

static int ui_utf8_cp_cols(const char *s, size_t n, size_t pos, size_t *out_bytes) {
    uint8_t b = (uint8_t)s[pos];
    if (b < 0x80U) {
        *out_bytes = 1U;
        if (b == '\t') return 4;
        return (b < 0x20U || b == 0x7FU) ? 0 : 1;
    }
    if ((b & 0xE0U) == 0xC0U && pos + 1U < n) {
        *out_bytes = 2U;
        return 1;
    }
    if ((b & 0xF0U) == 0xE0U && pos + 2U < n) {
        *out_bytes = 3U;
        uint32_t cp = ((uint32_t)(b & 0x0FU) << 12U) |
                      ((uint32_t)(s[pos + 1U] & 0x3FU) << 6U) |
                      ((uint32_t)(s[pos + 2U] & 0x3FU));
        return ((cp >= 0x2E80U && cp <= 0x9FFFU) || (cp >= 0xF900U && cp <= 0xFAFFU)) ? 2 : 1;
    }
    if ((b & 0xF8U) == 0xF0U && pos + 3U < n) {
        *out_bytes = 4U;
        return 2;
    }
    *out_bytes = 1U;
    return 1;
}

static bool ui_push_line(sc_ui_line_t **arr, size_t *cnt, size_t *cap, const char *ptr, size_t len) {
    while (len > 0U && ptr[len - 1U] == '\r') len--;
    if (*cnt == *cap) {
        size_t nc = (*cap > 0U) ? (*cap * 2U) : 64U;
        sc_ui_line_t *na = (sc_ui_line_t *)realloc(*arr, nc * sizeof(sc_ui_line_t));
        if (!na) return false;
        *arr = na;
        *cap = nc;
    }
    (*arr)[(*cnt)++] = (sc_ui_line_t){ ptr, len };
    return true;
}

static size_t ui_wrap_lines_minw(
    const char    *src,
    size_t         len,
    int            max_w,
    int            min_w,
    sc_ui_line_t **out_lines
) {
    *out_lines = NULL;
    if (!src || len == 0U) return 0U;
    if (max_w < min_w) max_w = min_w;
    sc_ui_line_t *arr = NULL;
    size_t cnt = 0U, cap = 0U;
    size_t pos = 0U;
    while (pos <= len) {
        size_t nl = pos;
        while (nl < len && src[nl] != '\n') nl++;
        size_t ls = pos, le = nl;
        while (le > ls && src[le - 1U] == '\r') le--;
        if (ls == le) {
            ui_push_line(&arr, &cnt, &cap, src + ls, 0U);
        } else {
            size_t cur = ls;
            while (cur < le) {
                size_t p = cur, last_sp = SIZE_MAX;
                int vis = 0;
                while (p < le) {
                    size_t cb = 1U;
                    int cw = ui_utf8_cp_cols(src, le, p, &cb);
                    if (vis + cw > max_w && p > cur) {
                        if (last_sp != SIZE_MAX && last_sp > cur) {
                            ui_push_line(&arr, &cnt, &cap, src + cur, last_sp - cur);
                            cur = last_sp + 1U;
                        } else {
                            ui_push_line(&arr, &cnt, &cap, src + cur, p - cur);
                            cur = p;
                        }
                        break;
                    }
                    if (src[p] == ' ' || src[p] == '\t') last_sp = p;
                    vis += cw;
                    p += cb;
                }
                if (p >= le) {
                    ui_push_line(&arr, &cnt, &cap, src + cur, le - cur);
                    break;
                }
            }
        }
        if (nl >= len) break;
        pos = nl + 1U;
    }
    *out_lines = arr;
    return cnt;
}

static size_t ui_wrap_thought_lines(
    const char    *src,
    size_t         len,
    int            max_w,
    sc_ui_line_t **out_lines
) {
    return ui_wrap_lines_minw(src, len, max_w, 16, out_lines);
}

static void ui_print_line_sanitized(const char *p, size_t len) {
    for (size_t i = 0U; i < len; ++i) {
        uint8_t b = (uint8_t)p[i];
        if (b == '\t') fputs("    ", stdout);
        else if (b < 0x20U || b == 0x7FU) continue;
        else putchar((int)b);
    }
}

enum { SC_STY_BOLD = 1U, SC_STY_ITALIC = 2U, SC_STY_CODE = 4U, SC_MD_TBL_MAX_COLS = 12 };

static void md_table_reset(sc_md_stream_t *m) {
    if (m->tbl_rows) {
        for (size_t i = 0U; i < m->tbl_n_rows; ++i) free(m->tbl_rows[i]);
        free(m->tbl_rows);
        m->tbl_rows = NULL;
    }
    free(m->tbl_cur);
    m->tbl_cur = NULL;
    m->tbl_cur_len = m->tbl_cur_cap = 0U;
    m->tbl_n_rows = m->tbl_cap_rows = 0U;
    m->in_table_line = false;
}

static void md_stream_init(sc_md_stream_t *m, const sc_think_ui_t *ui, bool is_think) {
    memset(m, 0, sizeof(*m));
    m->use_ansi      = ui->use_ansi;
    m->is_think      = is_think;
    int cols         = ui_term_cols(ui);
    m->term_cols     = cols;
    m->code_max_w    = (cols > 6) ? (cols - 4) : 72;
    m->max_w         = (cols > 8) ? (cols - 6) : 64;
    if (m->max_w > 120) m->max_w = 120;
    m->indent        = is_think ? 4 : 2;
    m->at_line_start = true;
}

static void md_emit_sty_ansi(bool is_think, bool is_blockquote, uint8_t st) {
    fputs("\x1b[0m", stdout);
    if (st & SC_STY_CODE) {
        fputs("\x1b[38;2;125;211;252m", stdout);
    } else if (is_think) {
        fputs("\x1b[38;2;156;163;175m", stdout);
    } else if (is_blockquote) {
        fputs("\x1b[38;2;186;200;216m", stdout);
    } else {
        fputs("\x1b[38;2;241;245;249m", stdout);
    }
    if (st & SC_STY_BOLD)   fputs("\x1b[1m", stdout);
    if (st & SC_STY_ITALIC) fputs("\x1b[3m", stdout);
}

static void md_apply_style(const sc_md_stream_t *m) {
    if (!m->use_ansi) return;
    if (m->in_code_block) {
        fputs("\x1b[0m\x1b[38;2;165;243;252m", stdout);
        return;
    }
    if (m->heading_lvl > 0U) {
        fputs((m->heading_lvl <= 2U) ? "\x1b[0m\x1b[1;38;2;125;211;252m"
                                    : "\x1b[0m\x1b[1;38;2;56;189;248m",
              stdout);
        return;
    }
    uint8_t st = (m->in_bold ? SC_STY_BOLD : 0U) |
                 (m->in_italic ? SC_STY_ITALIC : 0U) |
                 (m->in_inline_code ? SC_STY_CODE : 0U);
    md_emit_sty_ansi(m->is_think, m->in_blockquote, st);
}

static void md_emit_line_prefix(sc_md_stream_t *m) {
    if (!m->at_line_start) return;
    m->at_line_start = false;
    if (!m->use_ansi) {
        m->col = 0;
        return;
    }
    if (m->is_think) {
        fputs("  \x1b[38;2;71;85;105m\xe2\x94\x82 \x1b[0m", stdout);
        m->col = 4;
    } else if (m->in_code_block) {
        fputs("  \x1b[38;2;56;189;248m\xe2\x94\x82 \x1b[0m", stdout);
        m->col = 4;
    } else if (m->in_blockquote) {
        fputs("  \x1b[38;2;100;116;139m\xe2\x94\x83 \x1b[0m", stdout);
        m->col = 4;
    } else {
        int spaces = (m->indent > 2) ? m->indent : 2;
        for (int i = 0; i < spaces; ++i) putchar(' ');
        m->col = spaces;
    }
    md_apply_style(m);
}

static int md_utf8_vis_len(const char *s, size_t n) {
    int vis = 0;
    for (size_t i = 0U; i < n;) {
        size_t cb = 1U;
        vis += ui_utf8_cp_cols(s, n, i, &cb);
        i += cb;
    }
    return vis;
}

static bool md_is_alnum_c(char c) {
    unsigned char u = (unsigned char)c;
    return (u >= '0' && u <= '9') || (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z');
}

static bool md_is_close_punct(char c) {
    return c == ',' || c == '.' || c == ':' || c == ';' || c == ')' ||
           c == ']' || c == '!' || c == '?';
}

/* Strip inline **bold**, *italic*, ***both***, and `code` into plain + per-byte style masks. */
static size_t md_parse_inline(
    const char *src,
    size_t      n,
    uint8_t    *io_st,
    char       *plain,
    uint8_t    *psty,
    size_t      cap,
    bool        whole_line
) {
    uint8_t st = *io_st;
    size_t pn = 0U;
    for (size_t i = 0U; i < n;) {
        char c = src[i];
        if (!(st & SC_STY_CODE) && c == '\\' && i + 1U < n &&
            (src[i + 1U] == '*' || src[i + 1U] == '`' || src[i + 1U] == '|')) {
            if (pn < cap) { plain[pn] = src[i + 1U]; psty[pn] = st; pn++; }
            i += 2U;
            continue;
        }
        if (c == '`') {
            size_t run = (i + 1U < n && src[i + 1U] == '`') ? 2U : 1U;
            st ^= SC_STY_CODE;
            i += run;
            continue;
        }
        if (!(st & SC_STY_CODE) && c == '*') {
            size_t run = 1U;
            while (i + run < n && src[i + run] == '*') run++;
            if (run <= 3U) {
                bool left_sp  = (i == 0U || src[i - 1U] == ' ' || src[i - 1U] == '\t');
                bool right_sp = (i + run >= n || src[i + run] == ' ' || src[i + run] == '\t');
                bool intra_mul = (run == 1U && i > 0U && i + 1U < n &&
                                  md_is_alnum_c(src[i - 1U]) && md_is_alnum_c(src[i + 1U])) ||
                                 (run == 2U && i > 0U && i + 2U < n &&
                                  src[i - 1U] >= '0' && src[i - 1U] <= '9' &&
                                  src[i + 2U] >= '0' && src[i + 2U] <= '9');
                if (!(left_sp && right_sp) && !intra_mul && !(whole_line == false && n == run &&
                      !((run == 1U && (st & SC_STY_ITALIC)) ||
                        (run == 2U && (st & SC_STY_BOLD)) ||
                        (run == 3U && (st & (SC_STY_BOLD | SC_STY_ITALIC)))))) {
                    bool active = (run == 3U) ? ((st & (SC_STY_BOLD | SC_STY_ITALIC)) != 0U)
                                : (run == 2U) ? ((st & SC_STY_BOLD) != 0U)
                                              : ((st & SC_STY_ITALIC) != 0U);
                    bool can_open  = !right_sp && (i + run < n) && !md_is_close_punct(src[i + run]);
                    bool can_close = !left_sp;
                    if (active ? can_close : can_open) {
                        if (run == 3U) { st ^= (SC_STY_BOLD | SC_STY_ITALIC); }
                        else if (run == 2U) { st ^= SC_STY_BOLD; }
                        else { st ^= SC_STY_ITALIC; }
                        i += run;
                        continue;
                    }
                }
            }
            for (size_t k = 0U; k < run && pn < cap; ++k) {
                plain[pn] = '*'; psty[pn] = st; pn++;
            }
            i += run;
            continue;
        }
        if (pn < cap) { plain[pn] = c; psty[pn] = st; pn++; }
        i++;
    }
    *io_st = st;
    return pn;
}

static void md_emit_styled_slice(
    bool           is_think,
    bool           is_blockquote,
    bool           raw_style_override,
    const char    *plain,
    const uint8_t *psty,
    size_t         len,
    uint8_t       *io_cur_st
) {
    if (raw_style_override) {
        fwrite(plain, 1U, len, stdout);
        return;
    }
    for (size_t i = 0U; i < len;) {
        if (psty[i] != *io_cur_st) {
            *io_cur_st = psty[i];
            md_emit_sty_ansi(is_think, is_blockquote, *io_cur_st);
        }
        size_t j = i + 1U;
        while (j < len && psty[j] == psty[i]) j++;
        fwrite(plain + i, 1U, j - i, stdout);
        i = j;
    }
}

static void md_flush_word(sc_md_stream_t *m) {
    if (m->word_len == 0U) return;
    if (!m->use_ansi) {
        fwrite(m->word, 1U, m->word_len, stdout);
        m->word_len = 0U;
        return;
    }
    if (m->at_line_start) md_emit_line_prefix(m);

    if (m->in_code_block) {
        int vis = md_utf8_vis_len(m->word, m->word_len);
        if (m->col > m->indent && m->col + vis > m->code_max_w) {
            fputs("\x1b[0m\n", stdout);
            m->at_line_start = true;
            m->col = 0;
            md_emit_line_prefix(m);
        }
        fwrite(m->word, 1U, m->word_len, stdout);
        m->col += vis;
        m->word_len = 0U;
        return;
    }

    char    plain[512];
    uint8_t psty[512];
    uint8_t st_start = (m->in_bold ? SC_STY_BOLD : 0U) |
                       (m->in_italic ? SC_STY_ITALIC : 0U) |
                       (m->in_inline_code ? SC_STY_CODE : 0U);
    uint8_t st = st_start;
    size_t  pn = md_parse_inline(m->word, m->word_len, &st, plain, psty, sizeof(plain) - 1U, false);

    int vis = md_utf8_vis_len(plain, pn);
    if (m->col > m->indent && m->col + vis > m->max_w) {
        fputs("\x1b[0m\n", stdout);
        m->at_line_start = true;
        m->col = 0;
        md_emit_line_prefix(m);
    }

    uint8_t cur_st = st_start;
    md_emit_styled_slice(m->is_think, m->in_blockquote, m->heading_lvl > 0U, plain, psty, pn, &cur_st);
    if (st != cur_st && m->heading_lvl == 0U) {
        md_emit_sty_ansi(m->is_think, m->in_blockquote, st);
    }

    m->in_bold        = (st & SC_STY_BOLD) != 0U;
    m->in_italic      = (st & SC_STY_ITALIC) != 0U;
    m->in_inline_code = (st & SC_STY_CODE) != 0U;
    m->col += vis;
    m->word_len = 0U;
}

static void md_tbl_append_char(sc_md_stream_t *m, char c) {
    if (m->tbl_cur_len >= 4095U) return;
    if (m->tbl_cur_len + 2U > m->tbl_cur_cap) {
        size_t nc = m->tbl_cur_cap ? (m->tbl_cur_cap * 2U) : 256U;
        char *nb = (char *)realloc(m->tbl_cur, nc);
        if (!nb) return;
        m->tbl_cur = nb;
        m->tbl_cur_cap = nc;
    }
    m->tbl_cur[m->tbl_cur_len++] = c;
    m->tbl_cur[m->tbl_cur_len]   = '\0';
}

static void md_tbl_commit_line(sc_md_stream_t *m) {
    size_t n = m->tbl_cur_len;
    while (n > 0U && (m->tbl_cur[n - 1U] == ' ' || m->tbl_cur[n - 1U] == '\t' || m->tbl_cur[n - 1U] == '\r')) {
        n--;
    }
    if (m->tbl_n_rows == m->tbl_cap_rows) {
        size_t nc = m->tbl_cap_rows ? (m->tbl_cap_rows * 2U) : 16U;
        char **na = (char **)realloc(m->tbl_rows, nc * sizeof(char *));
        if (!na) { m->tbl_cur_len = 0U; m->in_table_line = false; return; }
        m->tbl_rows = na;
        m->tbl_cap_rows = nc;
    }
    char *copy = (char *)malloc(n + 1U);
    if (copy) {
        if (n > 0U && m->tbl_cur) memcpy(copy, m->tbl_cur, n);
        copy[n] = '\0';
        m->tbl_rows[m->tbl_n_rows++] = copy;
    }
    m->tbl_cur_len   = 0U;
    m->in_table_line = false;
    m->at_line_start = true;
    m->col           = 0;
}

typedef struct {
    char         *plain;
    uint8_t      *sty;
    size_t        plen;
    sc_ui_line_t *lines;
    size_t        n_lines;
} sc_md_cell_t;

static int md_split_table_row(const char *row, sc_ui_line_t out[SC_MD_TBL_MAX_COLS]) {
    const char *p = row;
    while (*p == ' ' || *p == '\t') p++;
    size_t len = strlen(p);
    while (len > 0U && (p[len - 1U] == ' ' || p[len - 1U] == '\t')) len--;
    if (len > 0U && p[0] == '|') { p++; len--; }
    if (len > 0U && p[len - 1U] == '|' && !(len >= 2U && p[len - 2U] == '\\')) len--;

    int nc = 0;
    size_t cs = 0U;
    bool in_code = false;
    for (size_t i = 0U; i <= len; ++i) {
        bool at_end = (i == len);
        if (!at_end) {
            if (p[i] == '\\' && i + 1U < len) { i++; continue; }
            if (p[i] == '`') { in_code = !in_code; continue; }
            if (in_code || p[i] != '|') continue;
        }
        size_t s = cs, e = i;
        while (s < e && (p[s] == ' ' || p[s] == '\t')) s++;
        while (e > s && (p[e - 1U] == ' ' || p[e - 1U] == '\t')) e--;
        if (nc < SC_MD_TBL_MAX_COLS) {
            out[nc++] = (sc_ui_line_t){ p + s, e - s };
        }
        cs = i + 1U;
        if (nc == SC_MD_TBL_MAX_COLS && !at_end) {
            size_t tail_s = cs, tail_e = len;
            while (tail_s < tail_e && (p[tail_s] == ' ' || p[tail_s] == '\t')) tail_s++;
            while (tail_e > tail_s && (p[tail_e - 1U] == ' ' || p[tail_e - 1U] == '\t')) tail_e--;
            out[SC_MD_TBL_MAX_COLS - 1].len = (size_t)((p + tail_e) - out[SC_MD_TBL_MAX_COLS - 1].ptr);
            break;
        }
    }
    return nc;
}

static bool md_is_table_sep(const sc_ui_line_t *cells, int nc, uint8_t align[SC_MD_TBL_MAX_COLS]) {
    if (nc <= 0) return false;
    for (int c = 0; c < nc; ++c) {
        if (cells[c].len == 0U) return false;
        size_t dashes = 0U;
        for (size_t k = 0U; k < cells[c].len; ++k) {
            char ch = cells[c].ptr[k];
            if (ch == '-') dashes++;
            else if (ch != ':') return false;
        }
        if (dashes == 0U) return false;
        if (align) {
            bool lcol = (cells[c].ptr[0] == ':');
            bool rcol = (cells[c].len > 1U && cells[c].ptr[cells[c].len - 1U] == ':');
            align[c] = (lcol && rcol) ? 1U : (rcol ? 2U : 0U);
        }
    }
    return true;
}

static void md_print_tbl_border(
    int         n_cols,
    const int  *col_w,
    const char *l,
    const char *mid,
    const char *r
) {
    fputs("  \x1b[38;2;71;85;105m", stdout);
    fputs(l, stdout);
    for (int c = 0; c < n_cols; ++c) {
        for (int k = 0; k < col_w[c] + 2; ++k) fputs("\xe2\x94\x80", stdout);
        fputs((c + 1 < n_cols) ? mid : r, stdout);
    }
    fputs("\x1b[0m\n", stdout);
}

static void md_flush_table(sc_md_stream_t *m) {
    if (m->tbl_n_rows == 0U) return;
    if (!m->use_ansi) {
        for (size_t r = 0U; r < m->tbl_n_rows; ++r) printf("%s\n", m->tbl_rows[r]);
        md_table_reset(m);
        return;
    }

    size_t nr = m->tbl_n_rows;
    bool         *is_sep   = (bool *)calloc(nr, sizeof(bool));
    sc_ui_line_t *raw_grid = (sc_ui_line_t *)calloc(nr * SC_MD_TBL_MAX_COLS, sizeof(sc_ui_line_t));
    int          *row_nc   = (int *)calloc(nr, sizeof(int));
    sc_md_cell_t *parsed   = (sc_md_cell_t *)calloc(nr * SC_MD_TBL_MAX_COLS, sizeof(sc_md_cell_t));
    if (!is_sep || !raw_grid || !row_nc || !parsed) {
        free(is_sep); free(raw_grid); free(row_nc); free(parsed);
        for (size_t r = 0U; r < nr; ++r) printf("  %s\n", m->tbl_rows[r]);
        md_table_reset(m);
        return;
    }

    int n_cols = 0;
    uint8_t col_align[SC_MD_TBL_MAX_COLS] = { 0 };
    bool has_sep = false;
    size_t sep_row = SIZE_MAX;

    for (size_t r = 0U; r < nr; ++r) {
        sc_ui_line_t *rc = raw_grid + r * SC_MD_TBL_MAX_COLS;
        int nc = md_split_table_row(m->tbl_rows[r], rc);
        row_nc[r] = nc;
        if (nc > n_cols) n_cols = nc;
        uint8_t al_tmp[SC_MD_TBL_MAX_COLS] = { 0 };
        if (md_is_table_sep(rc, nc, al_tmp)) {
            is_sep[r] = true;
            if (!has_sep) {
                has_sep = true;
                sep_row = r;
                memcpy(col_align, al_tmp, sizeof(col_align));
            }
        }
    }

    /* Single malformed non-table pipe line -> print cleanly as prose */
    if (n_cols <= 0 || (!has_sep && nr == 1U && n_cols < 2)) {
        free(is_sep); free(raw_grid); free(row_nc); free(parsed);
        char *single = m->tbl_rows[0];
        m->tbl_rows[0] = NULL;
        size_t sl = strlen(single);
        md_table_reset(m);
        md_emit_line_prefix(m);
        char   pl[512];
        uint8_t ps[512];
        uint8_t st = 0U, cst = 0U;
        size_t pn = md_parse_inline(single, sl, &st, pl, ps, sizeof(pl) - 1U, true);
        md_emit_styled_slice(m->is_think, m->in_blockquote, false, pl, ps, pn, &cst);
        fputs("\x1b[0m\n", stdout);
        m->at_line_start = true;
        m->col = 0;
        free(single);
        return;
    }

    int nat_w[SC_MD_TBL_MAX_COLS];
    int col_w[SC_MD_TBL_MAX_COLS];
    for (int c = 0; c < n_cols; ++c) nat_w[c] = 1;

    for (size_t r = 0U; r < nr; ++r) {
        if (is_sep[r]) continue;
        for (int c = 0; c < n_cols; ++c) {
            sc_ui_line_t raw = (c < row_nc[r]) ? raw_grid[r * SC_MD_TBL_MAX_COLS + c] : (sc_ui_line_t){ "", 0U };
            sc_md_cell_t *cell = &parsed[r * SC_MD_TBL_MAX_COLS + c];
            cell->plain = (char *)malloc(raw.len + 1U);
            cell->sty   = (uint8_t *)malloc(raw.len + 1U);
            if (cell->plain && cell->sty) {
                uint8_t st = 0U;
                cell->plen = md_parse_inline(raw.ptr, raw.len, &st, cell->plain, cell->sty, raw.len, true);
                cell->plain[cell->plen] = '\0';
                int vw = md_utf8_vis_len(cell->plain, cell->plen);
                if (vw > nat_w[c]) nat_w[c] = vw;
            }
        }
    }

    for (int c = 0; c < n_cols; ++c) col_w[c] = nat_w[c];
    int budget = (m->term_cols > 24) ? (m->term_cols - 4) : 20;
    int max_sum = budget - (3 + 3 * n_cols);
    if (max_sum < n_cols * 4) max_sum = n_cols * 4;
    for (;;) {
        int sum = 0;
        for (int c = 0; c < n_cols; ++c) sum += col_w[c];
        if (sum <= max_sum) break;
        int best = -1, best_over = -1;
        for (int c = 0; c < n_cols; ++c) {
            int min_c = (nat_w[c] < 6) ? nat_w[c] : 6;
            int over  = col_w[c] - min_c;
            if (over > best_over) { best_over = over; best = c; }
        }
        if (best >= 0 && best_over > 0) {
            col_w[best]--;
            continue;
        }
        int widest = 0;
        for (int c = 1; c < n_cols; ++c) {
            if (col_w[c] > col_w[widest]) widest = c;
        }
        if (col_w[widest] <= 2) break;
        col_w[widest]--;
    }

    bool any_multi_data = false;
    size_t *row_h = (size_t *)calloc(nr, sizeof(size_t));
    for (size_t r = 0U; r < nr; ++r) {
        if (is_sep[r] || !row_h) continue;
        size_t mh = 1U;
        for (int c = 0; c < n_cols; ++c) {
            sc_md_cell_t *cell = &parsed[r * SC_MD_TBL_MAX_COLS + c];
            cell->n_lines = ui_wrap_lines_minw(cell->plain, cell->plen, col_w[c], 1, &cell->lines);
            if (cell->n_lines > mh) mh = cell->n_lines;
        }
        row_h[r] = mh;
        if (mh > 1U && (!has_sep || r > sep_row)) any_multi_data = true;
    }

    md_print_tbl_border(n_cols, col_w, "\xe2\x94\x8c", "\xe2\x94\xac", "\xe2\x94\x90");
    bool drew_content = false;
    for (size_t r = 0U; r < nr; ++r) {
        if (is_sep[r]) {
            if (drew_content) {
                md_print_tbl_border(n_cols, col_w, "\xe2\x94\x9c", "\xe2\x94\xbc", "\xe2\x94\xa4");
            }
            continue;
        }
        if (drew_content && any_multi_data && (!has_sep || r > sep_row + 1U)) {
            md_print_tbl_border(n_cols, col_w, "\xe2\x94\x9c", "\xe2\x94\xbc", "\xe2\x94\xa4");
        }
        bool is_hdr = has_sep && (r < sep_row);
        size_t rh = row_h ? row_h[r] : 1U;
        for (size_t li = 0U; li < rh; ++li) {
            fputs("  \x1b[38;2;71;85;105m\xe2\x94\x82\x1b[0m", stdout);
            for (int c = 0; c < n_cols; ++c) {
                putchar(' ');
                const sc_md_cell_t *cell = &parsed[r * SC_MD_TBL_MAX_COLS + c];
                const char *sp = "";
                size_t sl = 0U;
                size_t off = 0U;
                if (li < cell->n_lines && cell->lines) {
                    sp = cell->lines[li].ptr;
                    sl = cell->lines[li].len;
                    while (sl > 0U && sp[sl - 1U] == ' ') sl--;
                    if (cell->plain && sp >= cell->plain) off = (size_t)(sp - cell->plain);
                }
                int vis = md_utf8_vis_len(sp, sl);
                int pad = (col_w[c] > vis) ? (col_w[c] - vis) : 0;
                int lpad = (col_align[c] == 1U) ? (pad / 2)
                         : (col_align[c] == 2U) ? pad : 0;
                int rpad = pad - lpad;
                for (int k = 0; k < lpad; ++k) putchar(' ');
                if (sl > 0U) {
                    if (is_hdr) {
                        fputs("\x1b[1;38;2;125;211;252m", stdout);
                        fwrite(sp, 1U, sl, stdout);
                        fputs("\x1b[0m", stdout);
                    } else {
                        uint8_t cur_st = 255U;
                        md_emit_styled_slice(m->is_think, false, false, sp, cell->sty + off, sl, &cur_st);
                        fputs("\x1b[0m", stdout);
                    }
                }
                for (int k = 0; k < rpad; ++k) putchar(' ');
                fputs(" \x1b[38;2;71;85;105m\xe2\x94\x82\x1b[0m", stdout);
            }
            putchar('\n');
        }
        drew_content = true;
    }
    md_print_tbl_border(n_cols, col_w, "\xe2\x94\x94", "\xe2\x94\xb4", "\xe2\x94\x98");

    for (size_t i = 0U; i < nr * SC_MD_TBL_MAX_COLS; ++i) {
        free(parsed[i].plain);
        free(parsed[i].sty);
        free(parsed[i].lines);
    }
    free(row_h);
    free(is_sep);
    free(raw_grid);
    free(row_nc);
    free(parsed);
    md_table_reset(m);
    m->at_line_start = true;
    m->col = 0;
}

static void md_flush_line_head(sc_md_stream_t *m) {
    size_t hl = m->line_head_len;
    m->line_head_len = 0U;
    md_emit_line_prefix(m);
    for (size_t k = 0U; k < hl; ++k) {
        char hc = m->line_head[k];
        if (hc == ' ' || hc == '\t') {
            md_flush_word(m);
            int lim = m->in_code_block ? m->code_max_w : m->max_w;
            if ((m->in_code_block || m->col > m->indent) && m->col < lim) {
                putchar(' ');
                m->col++;
            }
        } else if (m->word_len + 1U < sizeof(m->word)) {
            m->word[m->word_len++] = hc;
        }
    }
}

static bool md_is_hr_line(const char *s, size_t n) {
    while (n > 0U && s[n - 1U] == ' ') n--;
    if (n < 3U) return false;
    char ch = s[0];
    if (ch != '-' && ch != '*' && ch != '_') return false;
    for (size_t i = 1U; i < n; ++i) {
        if (s[i] != ch) return false;
    }
    return true;
}

static void md_stream_feed(sc_md_stream_t *m, const char *s, size_t n) {
    if (!m->use_ansi) {
        fwrite(s, 1U, n, stdout);
        return;
    }
    for (size_t i = 0U; i < n; ++i) {
        char c = s[i];
        if (c == '\r') continue;

        if (m->in_table_line) {
            if (c == '\n') {
                md_tbl_commit_line(m);
                if (m->tbl_n_rows >= 64U) md_flush_table(m);
            } else {
                md_tbl_append_char(m, c);
            }
            continue;
        }

        if (m->in_fence_hdr) {
            if (c == '\n') {
                m->fence_lang[m->fence_lang_len] = '\0';
                if (!m->fence_closing) {
                    const char *lang = m->fence_lang_len > 0U ? m->fence_lang : "code";
                    printf("  \x1b[38;2;71;85;105m\xe2\x94\x8c\xe2\x94\x80 \x1b[48;2;30;41;59;1;38;2;125;211;252m %s \x1b[0m\n", lang);
                    m->in_code_block = true;
                    m->indent = 4;
                } else {
                    printf("  \x1b[38;2;71;85;105m\xe2\x94\x94\xe2\x94\x80\x1b[0m\n");
                    m->in_code_block = false;
                    m->indent = m->is_think ? 4 : 2;
                }
                m->in_fence_hdr   = false;
                m->fence_lang_len = 0U;
                m->at_line_start  = true;
                m->col            = 0;
            } else if (c != ' ' && c != '\t' && m->fence_lang_len + 1U < sizeof(m->fence_lang)) {
                m->fence_lang[m->fence_lang_len++] = c;
            }
            continue;
        }

        if (c == '\n') {
            if (m->tbl_n_rows > 0U) md_flush_table(m);
            if (m->at_line_start && m->line_head_len > 0U) {
                if (!m->in_code_block && !m->is_think &&
                    md_is_hr_line(m->line_head, m->line_head_len)) {
                    ui_print_rule(m->max_w + 2, "\x1b[38;2;71;85;105m");
                    m->line_head_len = 0U;
                    m->at_line_start = true;
                    m->col = 0;
                    continue;
                }
                if (!m->in_code_block && !m->is_think &&
                    m->line_head_len == 1U && m->line_head[0] == '>') {
                    m->in_blockquote = true;
                    m->line_head_len = 0U;
                    md_emit_line_prefix(m);
                } else {
                    md_flush_line_head(m);
                }
            }
            md_flush_word(m);
            m->in_bold        = false;
            m->in_italic      = false;
            m->in_inline_code = false;
            m->heading_lvl    = 0U;
            m->in_blockquote  = false;
            if (!m->in_code_block) m->indent = m->is_think ? 4 : 2;
            fputs("\x1b[0m\n", stdout);
            m->at_line_start = true;
            m->col = 0;
            continue;
        }

        if (m->at_line_start) {
            if (!m->is_think && !m->in_code_block && c == '|') {
                bool only_sp = (m->line_head_len <= 3U);
                for (size_t k = 0U; k < m->line_head_len && only_sp; ++k) {
                    if (m->line_head[k] != ' ') only_sp = false;
                }
                if (only_sp) {
                    m->line_head_len = 0U;
                    m->in_table_line = true;
                    md_tbl_append_char(m, '|');
                    continue;
                }
            }

            if (m->tbl_n_rows > 0U && c != ' ') md_flush_table(m);

            if (m->line_head_len + 1U < sizeof(m->line_head)) {
                m->line_head[m->line_head_len++] = c;
                if (m->line_head_len == 3U && memcmp(m->line_head, "```", 3U) == 0) {
                    if (m->tbl_n_rows > 0U) md_flush_table(m);
                    m->fence_closing  = m->in_code_block;
                    m->in_fence_hdr   = true;
                    m->fence_lang_len = 0U;
                    m->line_head_len  = 0U;
                    continue;
                }
                if (c == '`' && m->line_head_len < 3U) {
                    bool all_ticks = true;
                    for (size_t k = 0U; k < m->line_head_len; ++k) {
                        if (m->line_head[k] != '`') { all_ticks = false; break; }
                    }
                    if (all_ticks) continue;
                }
                if (!m->is_think && !m->in_code_block) {
                    size_t lead = 0U;
                    while (lead < m->line_head_len && m->line_head[lead] == ' ') lead++;
                    size_t rem = m->line_head_len - lead;

                    /* Blockquote: optional <=3 leading spaces then "> " */
                    if (lead <= 3U && rem == 2U && m->line_head[lead] == '>' && m->line_head[lead + 1U] == ' ') {
                        if (m->tbl_n_rows > 0U) md_flush_table(m);
                        m->in_blockquote = true;
                        m->indent = 4;
                        md_emit_line_prefix(m);
                        m->line_head_len = 0U;
                        continue;
                    }
                    /* Bullets: optional 0..4 leading spaces then "- " or "* " */
                    if (lead <= 4U && rem == 2U &&
                        (m->line_head[lead] == '-' || m->line_head[lead] == '*') &&
                        m->line_head[lead + 1U] == ' ') {
                        if (m->tbl_n_rows > 0U) md_flush_table(m);
                        bool sub = (lead >= 2U);
                        m->at_line_start = false;
                        m->indent = sub ? 6 : 4;
                        if (sub) {
                            fputs("    \x1b[38;2;251;191;36m\xe2\x97\xa6\x1b[0m ", stdout);
                        } else {
                            fputs("  \x1b[38;2;251;146;60m\xe2\x80\xa2\x1b[0m ", stdout);
                        }
                        md_apply_style(m);
                        m->col = m->indent;
                        m->line_head_len = 0U;
                        continue;
                    }
                    /* Numbered list: optional 0..4 leading spaces, 1..3 digits, ". " */
                    if (lead <= 4U && rem >= 3U && rem <= 5U &&
                        m->line_head[m->line_head_len - 2U] == '.' &&
                        m->line_head[m->line_head_len - 1U] == ' ') {
                        bool all_dig = true;
                        for (size_t k = lead; k < m->line_head_len - 2U; ++k) {
                            if (m->line_head[k] < '0' || m->line_head[k] > '9') { all_dig = false; break; }
                        }
                        if (all_dig) {
                            if (m->tbl_n_rows > 0U) md_flush_table(m);
                            int base = (lead >= 2U) ? 4 : 2;
                            size_t ndig = rem - 2U;
                            m->indent = base + (int)ndig + 2;
                            m->at_line_start = false;
                            for (int k = 0; k < base; ++k) putchar(' ');
                            fputs("\x1b[38;2;251;146;60m", stdout);
                            fwrite(m->line_head + lead, 1U, ndig + 1U, stdout);
                            fputs("\x1b[0m ", stdout);
                            md_apply_style(m);
                            m->col = m->indent;
                            m->line_head_len = 0U;
                            continue;
                        }
                    }
                    /* Headings: "# " through "###### " */
                    if (lead == 0U && rem >= 2U && rem <= 7U &&
                        m->line_head[0] == '#' && m->line_head[rem - 1U] == ' ') {
                        bool all_hash = true;
                        for (size_t k = 0U; k < rem - 1U; ++k) {
                            if (m->line_head[k] != '#') { all_hash = false; break; }
                        }
                        if (all_hash) {
                            if (m->tbl_n_rows > 0U) md_flush_table(m);
                            m->heading_lvl = (uint8_t)(rem - 1U);
                            m->indent = 2;
                            md_emit_line_prefix(m);
                            m->line_head_len = 0U;
                            continue;
                        }
                    }
                    /* Keep buffering partial prefixes up to limit */
                    bool keep_buf = false;
                    if (m->line_head_len <= 4U && lead == m->line_head_len) {
                        keep_buf = true;
                    } else if (lead <= 4U && rem == 1U &&
                               (m->line_head[lead] == '-' || m->line_head[lead] == '*' || m->line_head[lead] == '>')) {
                        keep_buf = true;
                    } else if (lead <= 4U && rem >= 1U && rem <= 4U) {
                        bool dig_or_dot = true;
                        size_t end_d = rem;
                        if (m->line_head[lead + rem - 1U] == '.' && rem >= 2U) end_d = rem - 1U;
                        for (size_t k = lead; k < lead + end_d; ++k) {
                            if (m->line_head[k] < '0' || m->line_head[k] > '9') { dig_or_dot = false; break; }
                        }
                        if (dig_or_dot) keep_buf = true;
                    }
                    if (lead == 0U && m->line_head_len < 7U) {
                        bool all_h = true, all_r = true;
                        char rch = m->line_head[0];
                        if (rch != '-' && rch != '*' && rch != '_') all_r = false;
                        for (size_t k = 0U; k < m->line_head_len; ++k) {
                            if (m->line_head[k] != '#') all_h = false;
                            if (all_r && m->line_head[k] != rch) all_r = false;
                        }
                        if ((all_h && m->line_head_len <= 6U) || all_r) keep_buf = true;
                    }
                    if (keep_buf) continue;
                }
                if (m->tbl_n_rows > 0U) md_flush_table(m);
                md_flush_line_head(m);
                continue;
            }
            if (m->tbl_n_rows > 0U) md_flush_table(m);
            md_flush_line_head(m);
        }

        if (c == ' ' || c == '\t') {
            md_flush_word(m);
            if (m->at_line_start) {
                md_emit_line_prefix(m);
                if (m->in_code_block && m->col < m->code_max_w) {
                    int spc = (c == '\t') ? 4 : 1;
                    for (int k = 0; k < spc && m->col < m->code_max_w; ++k) { putchar(' '); m->col++; }
                }
            } else if (m->in_code_block) {
                int spc = (c == '\t') ? 4 : 1;
                for (int k = 0; k < spc && m->col < m->code_max_w; ++k) { putchar(' '); m->col++; }
            } else if (m->col > m->indent && m->col + 1 <= m->max_w) {
                putchar(' ');
                m->col++;
            }
            continue;
        }

        if (m->word_len + 1U >= sizeof(m->word)) md_flush_word(m);
        m->word[m->word_len++] = c;
    }
}

static void md_stream_end(sc_md_stream_t *m) {
    if (m->in_table_line && m->tbl_cur_len > 0U) md_tbl_commit_line(m);
    if (m->tbl_n_rows > 0U) md_flush_table(m);
    if (m->use_ansi && m->at_line_start && m->line_head_len > 0U) {
        md_flush_line_head(m);
    }
    md_flush_word(m);
    if (m->use_ansi && m->in_code_block) {
        printf("\x1b[0m\n  \x1b[38;2;71;85;105m\xe2\x94\x94\xe2\x94\x80\x1b[0m");
        m->in_code_block = false;
    }
    if (m->use_ansi) fputs("\x1b[0m", stdout);
    md_table_reset(m);
}

static void ui_erase_live_box(sc_think_ui_t *ui) {
    if (!ui || !ui->use_ansi || ui->live_drawn_rows <= 0) return;
    if (ui->live_drawn_rows > 1) {
        printf("\r\x1b[%dA\x1b[0J", ui->live_drawn_rows - 1);
    } else {
        printf("\r\x1b[2K\x1b[0J");
    }
    ui->live_drawn_rows = 0;
}

static void ui_render_live_think(sc_think_ui_t *ui, bool force) {
    if (!ui) return;
    size_t hold = think_suffix_partial_close(ui->thought_buf, ui->thought_len);
    size_t safe_len = (ui->thought_len > hold) ? (ui->thought_len - hold) : 0U;

    if (!ui->use_ansi) {
        if (!ui->live_show) return;
        if (ui->live_drawn_rows == 0) {
            printf("\n--- [Thinking] ---\n");
            ui->live_drawn_rows = 1;
        }
        if (safe_len > ui->printed_len && ui->thought_buf) {
            fwrite(ui->thought_buf + ui->printed_len, 1U, safe_len - ui->printed_len, stdout);
            ui->printed_len = safe_len;
            fflush(stdout);
        }
        return;
    }

    ULONGLONG now = GetTickCount64();
    ULONGLONG min_dt = ui->live_show ? 70ULL : 90ULL;
    if (!force && (now - ui->last_draw_ms) < min_dt) return;
    ui->last_draw_ms = now;

    LARGE_INTEGER t1;
    QueryPerformanceCounter(&t1);
    double secs = (double)(t1.QuadPart - ui->t_think0.QuadPart) /
                  (double)(ui->freq.QuadPart ? ui->freq.QuadPart : 1LL);

    fputs("\x1b[?2026h", stdout);
    ui_erase_live_box(ui);

    if (!ui->live_show) {
        static const char *const spin[8] = {
            "\xe2\xa0\x8b", "\xe2\xa0\x99", "\xe2\xa0\xb9", "\xe2\xa0\xb8",
            "\xe2\xa0\xbc", "\xe2\xa0\xb4", "\xe2\xa0\xa6", "\xe2\xa0\xa7"
        };
        const char *sp = spin[(ui->thought_toks >> 1U) & 7U];
        printf("  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[38;2;56;189;248m%s Thinking\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 %u tok \xc2\xb7 %.1fs\x1b[0m  \x1b[38;2;100;116;139m[T peek \xc2\xb7 Esc stop]\x1b[0m",
               sp, ui->thought_toks, secs);
        ui->live_drawn_rows = 1;
    } else {
        int cols = ui_term_cols(ui);
        int max_w = (cols > 8) ? (cols - 8) : 32;
        if (max_w < 32) max_w = 32;
        if (max_w > 110) max_w = 110;
        int term_h = ui_term_rows(ui);
        int max_body = term_h - 8;
        if (max_body > 14) max_body = 14;
        if (max_body < 4) max_body = (term_h > 6) ? (term_h - 5) : 3;

        sc_ui_line_t *lines = NULL;
        size_t n_lines = ui_wrap_thought_lines(ui->thought_buf, safe_len, max_w, &lines);
        int rows = 1;
        printf("  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[1;38;2;56;189;248m\xe2\x97\x88 Thinking\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 live \xc2\xb7 %u tok \xc2\xb7 %.1fs\x1b[0m  \x1b[48;2;30;41;59;1;38;2;251;191;36m T hide \xc2\xb7 Esc stop \x1b[0m\n",
               ui->thought_toks, secs);
        size_t start = 0U;
        if (n_lines > (size_t)max_body) {
            start = n_lines - (size_t)max_body;
            printf("  \x1b[38;2;71;85;105m\xe2\x94\x82 \xe2\x80\xa6 (%zu earlier lines \xc2\xb7 Tab /v for full after answer)\x1b[0m\n", start);
            rows++;
        }
        for (size_t i = start; i < n_lines; ++i) {
            fputs("  \x1b[38;2;71;85;105m\xe2\x94\x82\x1b[0m \x1b[38;2;148;163;184m", stdout);
            ui_print_line_sanitized(lines[i].ptr, lines[i].len);
            fputs("\x1b[0m\n", stdout);
            rows++;
        }
        fputs("  \x1b[38;2;100;116;139m\xe2\x95\xb5\x1b[0m", stdout);
        rows++;
        ui->live_drawn_rows = rows;
        ui->printed_len = safe_len;
        free(lines);
    }

    fputs("\x1b[?2026l", stdout);
    fflush(stdout);
}

static void ui_toggle_live(sc_think_ui_t *ui) {
    ui->live_show = !ui->live_show;
    ui_render_live_think(ui, true);
}

static void think_ui_poll_key(sc_think_ui_t *ui) {
    if (!ui->is_tty_in) return;
    if (ui->raw_in_set && ui->h_in != INVALID_HANDLE_VALUE) {
        INPUT_RECORD recs[16];
        DWORD n_ev = 0;
        while (PeekConsoleInputW(ui->h_in, recs, 16U, &n_ev) && n_ev > 0U) {
            INPUT_RECORD *r = &recs[0];
            if (r->EventType == MOUSE_EVENT || r->EventType == FOCUS_EVENT ||
                r->EventType == MENU_EVENT || r->EventType == WINDOW_BUFFER_SIZE_EVENT ||
                (r->EventType == KEY_EVENT && !r->Event.KeyEvent.bKeyDown)) {
                INPUT_RECORD dummy;
                DWORD rd = 0;
                ReadConsoleInputW(ui->h_in, &dummy, 1U, &rd);
                continue;
            }
            if (r->EventType == KEY_EVENT && r->Event.KeyEvent.bKeyDown) {
                WCHAR wc = r->Event.KeyEvent.uChar.UnicodeChar;
                WORD  vk = r->Event.KeyEvent.wVirtualKeyCode;
                if (vk == VK_SHIFT || vk == VK_CONTROL || vk == VK_MENU ||
                    vk == VK_LWIN || vk == VK_RWIN) {
                    INPUT_RECORD dummy;
                    DWORD rd = 0;
                    ReadConsoleInputW(ui->h_in, &dummy, 1U, &rd);
                    continue;
                }
                if (vk == VK_ESCAPE || wc == 27 || wc == 3) {
                    INPUT_RECORD dummy;
                    DWORD rd = 0;
                    ReadConsoleInputW(ui->h_in, &dummy, 1U, &rd);
                    g_stop_flag = 1;
                    continue;
                }
                if ((ui->stage == SC_UI_THINK || ui->stage == SC_UI_INIT) &&
                    (wc == L't' || wc == L'T' || wc == 20 || vk == 'T')) {
                    INPUT_RECORD dummy;
                    DWORD rd = 0;
                    ReadConsoleInputW(ui->h_in, &dummy, 1U, &rd);
                    if (ui->stage == SC_UI_THINK) {
                        ui_toggle_live(ui);
                    } else {
                        ui->live_show = !ui->live_show;
                    }
                    continue;
                }
            }
            break;
        }
        return;
    }
    while (_kbhit()) {
        int ch = _getch();
        if (ch == 0 || ch == 0xE0) {
            if (_kbhit()) (void)_getch();
            continue;
        }
        if (ch == 27 || ch == 3) {
            g_stop_flag = 1;
            continue;
        }
        if ((ui->stage == SC_UI_THINK || ui->stage == SC_UI_INIT) &&
            (ch == 't' || ch == 'T' || ch == 20)) {
            if (ui->stage == SC_UI_THINK) ui_toggle_live(ui);
            else ui->live_show = !ui->live_show;
        }
    }
}

static void ui_print_footer_bar(const sc_think_ui_t *ui) {
    if (!ui->has_stats || !ui->use_ansi) return;
    printf("\n  \x1b[38;2;71;85;105m\xe2\x94\x80\xe2\x94\x80\x1b[0m \x1b[38;2;56;189;248m\xe2\x9a\xa1\x1b[0m \x1b[38;2;148;163;184m%d tok \xc2\xb7 \x1b[1;38;2;52;211;153m%.2f tok/s\x1b[0;38;2;148;163;184m \xc2\xb7 ctx %zu/%u\x1b[0m",
           ui->stat_toks, ui->stat_toks_s, ui->stat_ctx_used, ui->stat_ctx_max);
    if (ui->thought_len > 0U && ui->thought_toks > 0U) {
        printf("  \x1b[48;2;30;41;59;1;38;2;251;191;36m \xe2\x96\xb8 Think \xc2\xb7 Tab /v \x1b[0m");
    }
    if (ui->answer_len > 0U) {
        printf("  \x1b[48;2;30;41;59;38;2;148;163;184m /copy \xc2\xb7 /save \x1b[0m");
    }
    putchar('\n');
    fflush(stdout);
}

static void ui_render_thought_card(const sc_think_ui_t *ui) {
    const char *tag = ui->thought_aborted ? " \xc2\xb7 stopped" : (ui->thought_forced ? " \xc2\xb7 budget" : "");
    char meta[96];
    int mlen = snprintf(meta, sizeof(meta), "%u tok \xc2\xb7 %.1fs%s", ui->thought_toks, ui->thought_secs, tag);
    if (mlen < 0) mlen = 0;

    if (!ui->use_ansi) {
        if (ui->thought_aborted) {
            printf("[Thinking berhenti: %u tok | %.1fs | ketik /v untuk lihat]\n", ui->thought_toks, ui->thought_secs);
        } else {
            printf("[Thought: %u tok | %.1fs%s] [Ketik /v untuk lihat thinking]\n",
                   ui->thought_toks, ui->thought_secs, ui->thought_forced ? " | budget" : "");
        }
        return;
    }

    printf("  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[38;2;251;146;60m\xe2\x97\x88 Thought\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 %s\x1b[0m  \x1b[48;2;30;41;59;1;38;2;251;191;36m \xe2\x96\xb8 Show \xc2\xb7 Tab /v \x1b[0m\n",
           meta);
}

static void ui_print_scoria_badge(const sc_think_ui_t *ui) {
    if (ui->use_ansi) {
        printf("\n  \x1b[1;38;2;56;189;248m\xe2\x97\x86 Scoria\x1b[0m\n");
    } else {
        fputs("Scoria> ", stdout);
    }
}

static void think_ui_print_full(const sc_think_ui_t *ui);

static void ui_open_thought_overlay(const sc_think_ui_t *ui) {
    if (!ui || ui->thought_len == 0U || !ui->thought_buf) {
        think_ui_print_full(ui);
        return;
    }
    if (!ui->use_ansi || !ui->is_tty_in || !ui->raw_in_set || ui->h_in == INVALID_HANDLE_VALUE) {
        think_ui_print_full(ui);
        return;
    }

    const char *tag = ui->thought_aborted ? " \xc2\xb7 stopped" : (ui->thought_forced ? " \xc2\xb7 budget" : "");
    sc_ui_line_t *lines = NULL;
    size_t n_lines = 0U;
    int wrap_cols = -1;
    size_t top = 0U;
    bool copied_flash = false;

    fputs("\x1b[?1049h\x1b[?25l", stdout);
    fflush(stdout);

    for (;;) {
        int cols = ui_term_cols(ui);
        int rows = ui_term_rows(ui);
        if (cols != wrap_cols) {
            int max_w = (cols > 8) ? (cols - 8) : 32;
            if (max_w < 32) max_w = 32;
            if (max_w > 110) max_w = 110;
            free(lines);
            n_lines = ui_wrap_thought_lines(ui->thought_buf, ui->thought_len, max_w, &lines);
            wrap_cols = cols;
        }
        int body_h = (rows > 6) ? (rows - 4) : 3;
        size_t max_top = (n_lines > (size_t)body_h) ? (n_lines - (size_t)body_h) : 0U;
        if (top > max_top) top = max_top;
        size_t end_l = (top + (size_t)body_h < n_lines) ? (top + (size_t)body_h) : n_lines;

        fputs("\x1b[?2026h\x1b[H\x1b[2J", stdout);
        printf("  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[1;38;2;56;189;248m\xe2\x97\x88 Thinking\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 %u tok \xc2\xb7 %.1fs%s  (%zu\xe2\x80\x93%zu / %zu lines)\x1b[0m\n",
               ui->thought_toks, ui->thought_secs, tag,
               n_lines ? (top + 1U) : 0U, end_l, n_lines);
        ui_print_rule(cols, "\x1b[38;2;51;65;85m");

        for (int r = 0; r < body_h; ++r) {
            size_t li = top + (size_t)r;
            if (li < n_lines) {
                fputs("  \x1b[38;2;71;85;105m\xe2\x94\x82\x1b[0m \x1b[38;2;148;163;184m", stdout);
                ui_print_line_sanitized(lines[li].ptr, lines[li].len);
                fputs("\x1b[0m\n", stdout);
            } else {
                fputs("  \x1b[38;2;71;85;105m\xe2\x94\x82\x1b[0m\n", stdout);
            }
        }

        const char *flash = copied_flash ? "  \x1b[38;2;52;211;153m\xc2\xb7 Copied!\x1b[0m" : "";
        printf("  \x1b[38;2;100;116;139m\xe2\x95\xb0\xe2\x94\x80\x1b[0m \x1b[48;2;30;41;59;1;38;2;251;191;36m \xe2\x86\x91/\xe2\x86\x93 Scroll \xc2\xb7 PgUp/PgDn \xc2\xb7 Home/End \xc2\xb7 C Copy \xc2\xb7 Tab/Esc/Q Close \x1b[0m%s",
               flash);
        fputs("\x1b[?2026l", stdout);
        fflush(stdout);
        copied_flash = false;

        bool exit_overlay = false;
        for (;;) {
            INPUT_RECORD ir;
            DWORD rd = 0;
            if (!ReadConsoleInputW(ui->h_in, &ir, 1U, &rd) || rd == 0U) {
                exit_overlay = true;
                break;
            }
            if (ir.EventType == WINDOW_BUFFER_SIZE_EVENT) break;
            if (ir.EventType != KEY_EVENT || !ir.Event.KeyEvent.bKeyDown) continue;
            const KEY_EVENT_RECORD *ke = &ir.Event.KeyEvent;
            WORD vk = ke->wVirtualKeyCode;
            WCHAR wc = ke->uChar.UnicodeChar;
            if (vk == VK_SHIFT || vk == VK_CONTROL || vk == VK_MENU || vk == VK_LWIN || vk == VK_RWIN) continue;

            size_t page = (body_h > 2) ? (size_t)(body_h - 2) : 1U;
            if (vk == VK_UP || wc == L'k' || wc == L'K') {
                if (top > 0U) top--;
                break;
            }
            if (vk == VK_DOWN || wc == L'j' || wc == L'J') {
                if (top < max_top) top++;
                break;
            }
            if (vk == VK_PRIOR) {
                top = (top > page) ? (top - page) : 0U;
                break;
            }
            if (vk == VK_NEXT || wc == L' ') {
                top = (top + page < max_top) ? (top + page) : max_top;
                break;
            }
            if (vk == VK_HOME || wc == L'g') {
                top = 0U;
                break;
            }
            if (vk == VK_END || wc == L'G') {
                top = max_top;
                break;
            }
            if (wc == L'c' || wc == L'C') {
                copied_flash = ui_copy_text_clipboard(ui->thought_buf);
                break;
            }
            if (vk == VK_TAB || vk == VK_ESCAPE || vk == VK_RETURN ||
                wc == 3 || wc == 20 || wc == 27 ||
                wc == L'q' || wc == L'Q' || wc == L't' || wc == L'T') {
                exit_overlay = true;
                break;
            }
        }
        if (exit_overlay) break;
    }

    fputs("\x1b[?25h\x1b[?1049l", stdout);
    fflush(stdout);
    free(lines);
}

static void think_ui_begin_turn(sc_think_ui_t *ui, bool no_think) {
    ui->stage           = SC_UI_INIT;
    ui->live_show       = false;
    ui->live_drawn_rows = 0;
    ui->thought_len     = 0U;
    ui->printed_len     = 0U;
    ui->answer_len      = 0U;
    ui->thought_toks    = 0U;
    ui->thought_secs    = 0.0;
    ui->thought_forced  = false;
    ui->thought_aborted = false;
    ui->has_stats       = false;
    ui->pending_len     = 0U;
    ui->answer_started  = false;
    ui->last_draw_ms    = 0ULL;
    if (ui->thought_buf) ui->thought_buf[0] = '\0';
    if (ui->answer_buf) ui->answer_buf[0]   = '\0';
    QueryPerformanceCounter(&ui->t_think0);

    if (ui->use_ansi) {
        ui_print_rule(ui_term_cols(ui), "\x1b[38;2;51;65;85m");
    }

    if (no_think) {
        ui->stage = SC_UI_ANSWER;
        ui->answer_started = true;
        ui_print_scoria_badge(ui);
        md_stream_init(&ui->md, ui, false);
        fflush(stdout);
    } else {
        /* Aligned Qwen4 template opens "<think>" in the prompt itself. */
        ui->stage = SC_UI_THINK;
    }
}

static void think_ui_print_full(const sc_think_ui_t *ui) {
    if (ui->thought_len == 0U || !ui->thought_buf) {
        printf(ui->use_ansi ? "  \x1b[38;2;148;163;184m[scoria] Belum ada thinking di turn terakhir.\x1b[0m\n"
                            : "[scoria] Belum ada thinking di turn terakhir.\n");
        fflush(stdout);
        return;
    }
    if (ui->use_ansi) {
        printf("\n  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[1;38;2;56;189;248m\xe2\x97\x88 Thinking\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 %u tok \xc2\xb7 %.1fs\x1b[0m\n",
               ui->thought_toks, ui->thought_secs);
        sc_md_stream_t tm;
        md_stream_init(&tm, ui, true);
        md_stream_feed(&tm, ui->thought_buf, ui->thought_len);
        md_stream_end(&tm);
        printf("\n  \x1b[38;2;100;116;139m\xe2\x95\xb5\x1b[0m\n");
    } else {
        printf("=== [Thinking: %u tok | %.1fs] ===\n", ui->thought_toks, ui->thought_secs);
        fwrite(ui->thought_buf, 1U, ui->thought_len, stdout);
        if (ui->thought_buf[ui->thought_len - 1U] != '\n') printf("\n");
        printf("=== [End Thinking] ===\n");
    }
    fflush(stdout);
}

static void think_ui_finish_think(sc_think_ui_t *ui, size_t close_pos, bool forced,
                                  const char *ans_tail, size_t ans_len) {
    LARGE_INTEGER t1;
    QueryPerformanceCounter(&t1);
    ui->thought_secs   = (double)(t1.QuadPart - ui->t_think0.QuadPart) /
                         (double)(ui->freq.QuadPart ? ui->freq.QuadPart : 1LL);
    ui->thought_forced = forced;

    while (close_pos > 0U && ui->thought_buf &&
           (ui->thought_buf[close_pos - 1U] == '\n' || ui->thought_buf[close_pos - 1U] == '\r')) {
        close_pos--;
    }
    ui->thought_len = close_pos;
    if (ui->thought_buf) ui->thought_buf[ui->thought_len] = '\0';

    if (ui->use_ansi) {
        fputs("\x1b[?2026h", stdout);
        ui_erase_live_box(ui);
        fputs("\x1b[?2026l", stdout);
    } else if (ui->live_show) {
        printf("\n");
    }
    ui_render_thought_card(ui);

    ui->stage = SC_UI_ANSWER;
    ui->answer_started = true;
    ui_print_scoria_badge(ui);
    md_stream_init(&ui->md, ui, false);
    if (ans_tail && ans_len > 0U) {
        ui_buf_append(&ui->answer_buf, &ui->answer_len, &ui->answer_cap, ans_tail, ans_len);
        md_stream_feed(&ui->md, ans_tail, ans_len);
    }
    fflush(stdout);
}

static void think_ui_feed_tok(sc_think_ui_t *ui, sc_app_t *app, int32_t tid) {
    char buf[512];
    int n = sc_tok_decode(&app->tok, &tid, 1U, buf, sizeof(buf));
    if (n <= 0) return;
    size_t len = (size_t)n;

    if (ui->stage == SC_UI_ANSWER) {
        if (!ui->answer_started) {
            ui->answer_started = true;
            ui_print_scoria_badge(ui);
            md_stream_init(&ui->md, ui, false);
        }
        ui_buf_append(&ui->answer_buf, &ui->answer_len, &ui->answer_cap, buf, len);
        md_stream_feed(&ui->md, buf, len);
        fflush(stdout);
        return;
    }

    if (ui->stage == SC_UI_INIT) {
        ui->thought_toks++;
        size_t copy_n = len;
        if (ui->pending_len + copy_n > sizeof(ui->pending)) {
            copy_n = sizeof(ui->pending) - ui->pending_len;
        }
        memcpy(ui->pending + ui->pending_len, buf, copy_n);
        ui->pending_len += copy_n;

        size_t ws = 0U;
        while (ws < ui->pending_len &&
               (ui->pending[ws] == ' ' || ui->pending[ws] == '\t' ||
                ui->pending[ws] == '\n' || ui->pending[ws] == '\r')) {
            ws++;
        }
        static const char open_tag[] = "<think>";
        size_t rem = ui->pending_len - ws;
        if (rem >= 7U && memcmp(ui->pending + ws, open_tag, 7U) == 0) {
            ui->stage = SC_UI_THINK;
            QueryPerformanceCounter(&ui->t_think0);
            size_t after = ws + 7U;
            if (after < ui->pending_len && ui->pending[after] == '\n') after++;
            if (after < ui->pending_len) {
                ui_buf_append(&ui->thought_buf, &ui->thought_len, &ui->thought_cap,
                              ui->pending + after, ui->pending_len - after);
            }
            if (len > copy_n) {
                ui_buf_append(&ui->thought_buf, &ui->thought_len, &ui->thought_cap,
                              buf + copy_n, len - copy_n);
            }
            ui->pending_len = 0U;
            ui_render_live_think(ui, true);
            return;
        }
        if (rem == 0U || (rem < 7U && memcmp(ui->pending + ws, open_tag, rem) == 0 &&
                          ui->pending_len < sizeof(ui->pending))) {
            return;
        }
        /* No <think> tag: switch directly to answer */
        ui->stage = SC_UI_ANSWER;
        ui->thought_toks = 0U;
        ui->answer_started = true;
        ui_print_scoria_badge(ui);
        md_stream_init(&ui->md, ui, false);
        ui_buf_append(&ui->answer_buf, &ui->answer_len, &ui->answer_cap, ui->pending, ui->pending_len);
        md_stream_feed(&ui->md, ui->pending, ui->pending_len);
        if (len > copy_n) {
            ui_buf_append(&ui->answer_buf, &ui->answer_len, &ui->answer_cap, buf + copy_n, len - copy_n);
            md_stream_feed(&ui->md, buf + copy_n, len - copy_n);
        }
        fflush(stdout);
        ui->pending_len = 0U;
        return;
    }

    /* SC_UI_THINK */
    ui->thought_toks++;
    think_ui_poll_key(ui);
    size_t old_len = ui->thought_len;
    ui_buf_append(&ui->thought_buf, &ui->thought_len, &ui->thought_cap, buf, len);
    if (!ui->thought_buf) return;

    size_t scan_from = (old_len >= 7U) ? (old_len - 7U) : 0U;
    size_t close_pos = SIZE_MAX;
    if (ui->thought_len >= 8U) {
        for (size_t p = scan_from; p + 8U <= ui->thought_len; ++p) {
            if (memcmp(ui->thought_buf + p, "</think>", 8U) == 0) {
                close_pos = p;
                break;
            }
        }
    }

    if (close_pos != SIZE_MAX) {
        size_t after = (close_pos + 8U <= ui->thought_len) ? (close_pos + 8U) : ui->thought_len;
        while (after < ui->thought_len && (ui->thought_buf[after] == '\n' || ui->thought_buf[after] == '\r')) {
            after++;
        }
        size_t ans_len = ui->thought_len - after;
        char ans_tmp[512];
        if (ans_len > sizeof(ans_tmp)) ans_len = sizeof(ans_tmp);
        if (ans_len > 0U) memcpy(ans_tmp, ui->thought_buf + after, ans_len);
        think_ui_finish_think(ui, close_pos, false, ans_tmp, ans_len);
        return;
    }

    ui_render_live_think(ui, false);
}

static void think_ui_force_close(sc_think_ui_t *ui) {
    if (ui->stage == SC_UI_THINK) {
        think_ui_finish_think(ui, ui->thought_len, true, NULL, 0U);
    }
}

static void think_ui_end_turn(sc_think_ui_t *ui) {
    if (ui->stage == SC_UI_INIT) {
        ui->answer_started = true;
        ui_print_scoria_badge(ui);
        md_stream_init(&ui->md, ui, false);
        if (ui->pending_len > 0U) {
            ui_buf_append(&ui->answer_buf, &ui->answer_len, &ui->answer_cap, ui->pending, ui->pending_len);
            md_stream_feed(&ui->md, ui->pending, ui->pending_len);
        }
        md_stream_end(&ui->md);
        putchar('\n');
        ui->pending_len = 0U;
    } else if (ui->stage == SC_UI_THINK) {
        LARGE_INTEGER t1;
        QueryPerformanceCounter(&t1);
        ui->thought_secs    = (double)(t1.QuadPart - ui->t_think0.QuadPart) /
                              (double)(ui->freq.QuadPart ? ui->freq.QuadPart : 1LL);
        ui->thought_aborted = true;
        if (ui->use_ansi) {
            fputs("\x1b[?2026h", stdout);
            ui_erase_live_box(ui);
            fputs("\x1b[?2026l", stdout);
        } else if (ui->live_show) {
            printf("\n");
        }
        ui_render_thought_card(ui);
    } else if (ui->stage == SC_UI_ANSWER) {
        md_stream_end(&ui->md);
        putchar('\n');
    }
    fflush(stdout);
}

static void think_ui_set_turn_stats(sc_think_ui_t *ui, int32_t tok, double tok_s, size_t ctx_used, uint32_t ctx_max) {
    ui->has_stats     = true;
    ui->stat_toks     = tok;
    ui->stat_toks_s   = tok_s;
    ui->stat_ctx_used = ctx_used;
    ui->stat_ctx_max  = ctx_max;
    if (ui->use_ansi) {
        ui_print_footer_bar(ui);
    } else {
        fprintf(stderr, "\n[%d tok | %.2f tok/s | ctx %zu/%u]\n", tok, tok_s, ctx_used, ctx_max);
    }
}

static void tui_hist_push(sc_think_ui_t *ui, const char *line) {
    if (!line || !line[0]) return;
    if (ui->hist_count > 0U && strcmp(ui->hist[ui->hist_count - 1U], line) == 0) return;
    if (ui->hist_count == SC_UI_HIST_MAX) {
        free(ui->hist[0]);
        memmove(ui->hist, ui->hist + 1, (SC_UI_HIST_MAX - 1U) * sizeof(ui->hist[0]));
        ui->hist_count--;
    }
    ui->hist[ui->hist_count++] = _strdup(line);
}

static void tui_redraw_prompt_line(const sc_think_ui_t *ui, SHORT prompt_row, const char *buf, size_t cur) {
    if (prompt_row >= 0 && ui->h_out != INVALID_HANDLE_VALUE) {
        ui_clear_from_row(ui, prompt_row);
    } else {
        printf("\r\x1b[2K");
    }
    printf("  \x1b[1;38;2;52;211;153m\xe2\x94\x83\x1b[0m \x1b[1;38;2;226;232;240mYou \xe2\x80\xba \x1b[0m");
    size_t len = strlen(buf);
    fwrite(buf, 1U, len, stdout);
    if (cur < len) {
        int back = md_utf8_vis_len(buf + cur, len - cur);
        if (back > 0) printf("\x1b[%dD", back);
    }
    fflush(stdout);
}

static bool tui_read_line(sc_think_ui_t *ui, char *buf, size_t cap) {
    if (!ui->use_ansi || !ui->is_tty_in || ui->h_in == INVALID_HANDLE_VALUE) {
        printf("\nYou> ");
        fflush(stdout);
        if (!fgets(buf, (int)cap, stdin)) {
            printf("\n");
            return false;
        }
        return true;
    }

    if (ui->raw_in_set && ui->h_in != INVALID_HANDLE_VALUE) {
        SetConsoleMode(ui->h_in, ui->raw_in_mode & ~(DWORD)ENABLE_PROCESSED_INPUT);
    }
    printf("\n  \x1b[1;38;2;52;211;153m\xe2\x94\x83\x1b[0m \x1b[1;38;2;226;232;240mYou \xe2\x80\xba \x1b[0m");
    fflush(stdout);
    SHORT  prompt_row = ui_cursor_y(ui);
    size_t len = 0U, cur = 0U;
    buf[0] = '\0';
    size_t h_idx = ui->hist_count;
    WCHAR  high_surrogate = 0;

    for (;;) {
        INPUT_RECORD rec;
        DWORD rd = 0;
        if (!ReadConsoleInputW(ui->h_in, &rec, 1U, &rd) || rd == 0U) {
            if (ui->raw_in_set) SetConsoleMode(ui->h_in, ui->raw_in_mode);
            printf("\n");
            return false;
        }
        if (rec.EventType != KEY_EVENT || !rec.Event.KeyEvent.bKeyDown) continue;

        const KEY_EVENT_RECORD *ke = &rec.Event.KeyEvent;
        WORD  vk = ke->wVirtualKeyCode;
        WCHAR wc = ke->uChar.UnicodeChar;

        if (wc == 4 && len == 0U) { /* Ctrl+D on empty line */
            if (ui->raw_in_set) SetConsoleMode(ui->h_in, ui->raw_in_mode);
            printf("\n");
            return false;
        }
        if (wc == 3) { /* Ctrl+C clears current prompt line */
            len = cur = 0U;
            buf[0] = '\0';
            h_idx = ui->hist_count;
            tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            continue;
        }
        if (wc == 20 ||
            (vk == 'T' && (ke->dwControlKeyState & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED |
                                                    LEFT_ALT_PRESSED | RIGHT_ALT_PRESSED))) ||
            (vk == VK_TAB && len == 0U)) { /* Ctrl+T / Alt+T / Tab (empty line) opens thinking overlay */
            if (ui->thought_len > 0U) {
                ui_open_thought_overlay(ui);
                tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            }
            continue;
        }
        if (wc == 21) { /* Ctrl+U clears line */
            len = cur = 0U;
            buf[0] = '\0';
            tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            continue;
        }
        if (vk == VK_RETURN) {
            if (ui->raw_in_set) SetConsoleMode(ui->h_in, ui->raw_in_mode);
            printf("\n");
            fflush(stdout);
            tui_hist_push(ui, buf);
            return true;
        }
        if (vk == VK_BACK) {
            if (cur > 0U) {
                size_t prev = cur - 1U;
                while (prev > 0U && (((uint8_t)buf[prev] & 0xC0U) == 0x80U)) prev--;
                memmove(buf + prev, buf + cur, len - cur + 1U);
                len -= (cur - prev);
                cur = prev;
                tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            }
            continue;
        }
        if (vk == VK_DELETE) {
            if (cur < len) {
                size_t nxt = cur + 1U;
                while (nxt < len && (((uint8_t)buf[nxt] & 0xC0U) == 0x80U)) nxt++;
                memmove(buf + cur, buf + nxt, len - nxt + 1U);
                len -= (nxt - cur);
                tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            }
            continue;
        }
        if (vk == VK_LEFT) {
            if (cur > 0U) {
                cur--;
                while (cur > 0U && (((uint8_t)buf[cur] & 0xC0U) == 0x80U)) cur--;
                tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            }
            continue;
        }
        if (vk == VK_RIGHT) {
            if (cur < len) {
                cur++;
                while (cur < len && (((uint8_t)buf[cur] & 0xC0U) == 0x80U)) cur++;
                tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            }
            continue;
        }
        if (vk == VK_HOME) {
            cur = 0U;
            tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            continue;
        }
        if (vk == VK_END) {
            cur = len;
            tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            continue;
        }
        if (vk == VK_UP) {
            if (h_idx > 0U) {
                h_idx--;
                snprintf(buf, cap, "%s", ui->hist[h_idx]);
                len = cur = strlen(buf);
                tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            }
            continue;
        }
        if (vk == VK_DOWN) {
            if (h_idx + 1U < ui->hist_count) {
                h_idx++;
                snprintf(buf, cap, "%s", ui->hist[h_idx]);
            } else {
                h_idx = ui->hist_count;
                buf[0] = '\0';
            }
            len = cur = strlen(buf);
            tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            continue;
        }
        if (wc >= 0xD800U && wc <= 0xDBFFU) {
            high_surrogate = wc;
            continue;
        }
        WCHAR wpair[2];
        int   wn = 0;
        if (high_surrogate != 0U && wc >= 0xDC00U && wc <= 0xDFFFU) {
            wpair[0] = high_surrogate;
            wpair[1] = wc;
            wn = 2;
            high_surrogate = 0U;
        } else {
            high_surrogate = 0U;
            if (wc < 0x20U && wc != L'\t') continue;
            wpair[0] = (wc == L'\t') ? L' ' : wc;
            wn = 1;
        }
        char u8[8];
        int u8n = WideCharToMultiByte(CP_UTF8, 0U, wpair, wn, u8, (int)sizeof(u8), NULL, NULL);
        if (u8n > 0 && len + (size_t)u8n + 1U < cap) {
            bool at_end = (cur == len);
            memmove(buf + cur + (size_t)u8n, buf + cur, len - cur + 1U);
            memcpy(buf + cur, u8, (size_t)u8n);
            len += (size_t)u8n;
            cur += (size_t)u8n;
            if (at_end) {
                fwrite(u8, 1U, (size_t)u8n, stdout);
                fflush(stdout);
            } else {
                tui_redraw_prompt_line(ui, prompt_row, buf, cur);
            }
        }
    }
}

static void ui_print_banner(const sc_think_ui_t *ui, uint32_t ctx, uint32_t mtp_k, int pld,
                            int32_t max_tok, bool no_think, int32_t think_budget) {
    if (!ui->use_ansi) {
        fprintf(stderr,
                "[scoria] Interactive chat ready (ctx=%u, mtp_k=%u, pld=%d, max_tok=%d, think=%s, budget=%d).\n"
                "[scoria] Commands: /v (thinking), /copy [all|think], /save [file], /think, /budget <n>, /reset, /exit | T/Tab toggle, Esc stop.\n",
                ctx, mtp_k, pld, max_tok, no_think ? "off" : "on", think_budget);
        return;
    }
    fflush(stderr);
    printf("\n  \x1b[38;2;100;116;139m\xe2\x94\x83\x1b[0m \x1b[1;38;2;251;146;60mSCORIA\x1b[0m  \x1b[38;2;148;163;184m\xc2\xb7  \x1b[38;2;241;245;249mQwen4-35B-A3B REAP-160 \x1b[38;2;148;163;184m(Radeon 680M + IoRing)\x1b[0m\n");
    printf("  \x1b[38;2;100;116;139m\xe2\x94\x83\x1b[0m \x1b[38;2;148;163;184mctx \x1b[38;2;56;189;248m%u\x1b[38;2;148;163;184m  \xc2\xb7  max_tok \x1b[38;2;241;245;249m%d\x1b[38;2;148;163;184m  \xc2\xb7  mtp \x1b[38;2;241;245;249m%u\x1b[38;2;148;163;184m  \xc2\xb7  think \x1b[38;2;52;211;153m%s\x1b[38;2;148;163;184m (budget %d)\x1b[0m\n",
           ctx, max_tok, mtp_k, no_think ? "off" : "on", think_budget);
    printf("  \x1b[38;2;100;116;139m\xe2\x94\x83\x1b[0m \x1b[38;2;148;163;184mMouse scroll & block normal  \xc2\xb7  Tab / T / /v think  \xc2\xb7  Esc stop  \xc2\xb7  /copy  \xc2\xb7  /save  \xc2\xb7  /reset  \xc2\xb7  /exit\x1b[0m\n");
    fflush(stdout);
}

static bool find_shards_in_dir(const char *dir, char *s1, size_t cap1, char *s2, size_t cap2) {
    char pat[512];
    WIN32_FIND_DATAA fd;
    snprintf(pat, sizeof(pat), "%s\\*-00001-of-00002.gguf", dir);
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return false;
    snprintf(s1, cap1, "%s\\%s", dir, fd.cFileName);
    FindClose(h);

    snprintf(pat, sizeof(pat), "%s\\*-00002-of-00002.gguf", dir);
    h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return false;
    snprintf(s2, cap2, "%s\\%s", dir, fd.cFileName);
    FindClose(h);
    return true;
}

static void print_usage(void) {
    printf(
        "scoria - Bare-Metal Vulkan RDNA 2 + Win11 IoRing Engine for Qwen4-35B-A3B\n"
        "Usage: scoria [options]\n"
        "  -m <s1> <s2>             Shard 1 and Shard 2 GGUF paths\n"
        "  --model-dir <dir>        Auto-discover 2-shard GGUF (default C:\\models\\qwen4-35b-a3b)\n"
        "  -p, --prompt <text>      Single-shot prompt text (omit for interactive chat)\n"
        "  -i, --interactive        Interactive multi-turn terminal chat (default if no -p/--serve)\n"
        "  --chat                   Wrap single-shot -p prompt in Qwen4 ChatML template\n"
        "  --no-think               Skip <think> reasoning block (direct answer; toggle via /think)\n"
        "  -n, --max-tokens <n>     Max generated tokens (default 256 single-shot, 2048 interactive)\n"
        "  --ctx <n>                Context length (default 16384 Q8_0 / 8192 F16)\n"
        "  --kv-f16                 Use FP16 KV cache instead of Q8_0\n"
        "  --backbone-exact         Keep Q8_0 backbone (default)\n"
        "  --backbone-hybrid-q4     On-the-fly Q4_K/Q5_K backbone requant (+500 GPU expert slots)\n"
        "  --ssm-q5k-fallback       Keep DeltaNet attn_qkv_gate/ssm_out in Q5_K under hybrid-q4\n"
        "  --lm-q4k                 P5-3 opt-in Q4_K SOA LM head (-18.2%% output.weight size)\n"
        "  --lm-lora <path.sclm>    Opt-in target lm_head LoRA (default OFF/lossless)\n"
        "  --lora <path.sclora>     Opt-in attention q/k/v/o LoRA (default OFF/lossless)\n"
        "  --lora-scale <f>         Multiplier for --lora adapter scale (default 1.0)\n"
        "  --hc-q4k                 Opt-in Q4_K SOA hc_*_up weights (-80 MiB backbone/tok)\n"
        "  --mtp <k>                MTP speculative draft depth 0..5 (default 0)\n"
        "  --dflash2 <path.scdf2>   DF-3 DFlash2 block-diffusion speculative drafter\n"
        "  --dspine2 <path.scds2>   Track 4 DSpine2-b8 lossless drafter (no blk.40 needed)\n"
        "  --dflash2-max-k <1..7>   Max drafted tokens per DFlash2 block (default 7)\n"
        "  --dflash2-conf-thresh <f> Cumulative confidence cutoff (default 0.75; 0=OFF)\n"
        "  --dflash2-governor <0|1> DF-4 miss-risk roofline governor (default 0)\n"
        "  --df2-fb-max-k <1..5>    DF-4 adaptive blk.40 fallback max depth (default 1)\n"
        "  --dflash2-turbo          DF-4 opt-in tail-slot Q3_S shadow read (default OFF)\n"
        "  --moe-spec-budget <B>    Opt-in near-lossless expert cap for M=2..17 misses (0=OFF, m=0 exact)\n"
        "  --adaptive-k             Adaptive MTP K via EMA acceptance rate\n"
        "  --prompt-lookup          Phase 6 0-cost N-gram prompt lookup drafting\n"
        "  --suffix-tree            P4-4 opt-in SuffixDecoding multi-branch CPU suffix tree\n"
        "  --pld-max-k <k>          Max PLD draft depth 1..11 (default 3)\n"
        "  --burst-edit <0|1>       Track 6 lossless SamLookup burst editing (default 0)\n"
        "  --burst-max-k <32..128>  Max burst draft tokens when --burst-edit 1 (default 64)\n"
        "  --asd-regret <f>         P4-4 opt-in ASD regret threshold (0.0 = 100%% lossless)\n"
        "  --evict-penalty <f>      P7-1 EVICT cost-aware draft truncation penalty (0.0 = OFF)\n"
        "  --self-draft-k <n>       P7-2 cache-only self-assisted greedy draft depth (0 = OFF)\n"
        "  --prefetch-markov        Phase 6 cross-layer Markov predictive prefetch (lossless)\n"
        "  --lookahead-router       P7-4 opt-in async L+1 Residual-Lookahead GPU prefetch (default OFF)\n"
        "  --q4la <path.scq4la>     Track 3b opt-in lossless qwen4-lookahead 4-stream HC router (default OFF)\n"
        "  --q4la-tau <f>           Track 3b Platt margin threshold tau (default 0.70)\n"
        "  --writer-overlay <p[:s]> CE-8 opt-in rank-1 writer overlay (.scovl, optional :scale override)\n"
        "  --tokenizer <path>       Optional tokenizer path (tokenizer.json or GGUF; default shard1)\n"
        "  --prune-miss-thresh <f>  Phase 6 opt-in cache-aware tail pruning threshold\n"
        "  --toll-margin <f>        Opt-in TollRoute miss->resident logit margin (0.0 = OFF)\n"
        "  --toll-max-subs <n>      TollRoute max substituted ranks/token (default 2)\n"
        "  --toll-min-rank <r>      TollRoute protected top ranks (default 3)\n"
        "  --split-proj-io <0|1>    Split-projection async NVMe IO gate+up/down (default 1)\n"
        "  --temp <f> --top-k <k> --top-p <p> --seed <u> --repeat-penalty <f> --presence-penalty <f>\n"
        "  --think-budget <n>       Auto-close </think> after <n> thinking tokens (interactive & --serve; 0=unlimited)\n"
        "  --serve <port>           Start OpenAI-compatible HTTP/SSE server on 127.0.0.1:<port>\n"
        "  --host <addr>            Server bind address (default 127.0.0.1)\n"
        "  --prefix-cache-slots <n> Prefix snapshot cache slots (default 2)\n"
        "  --validate               Enable Vulkan validation layers\n"
        "  --profile                Enable Vulkan timestamp per-phase profiler\n"
        "  --force-io-fallback      Use OVERLAPPED+IOCP instead of Win11 IoRing\n"
        "  --max-cache-mib <f>      Optional expert cache cap in MiB (0 = auto <=10 GB)\n"
        "  --cache-ceil-mb <MB>     Override global RAM ceiling in MB (0 = auto: 10 GB if <20 GiB RAM)\n"
        "  --no-mtp-load            Skip blk.40 MTP load & Pool C (~528 MiB redirected to trunk cache)\n"
        "  --cache-policy <pol>     Cache eviction policy: s3fifo (default) | least-stale | admit-victim\n"
        "  --session-affinity       P7-9 opt-in fast-decay session domain affinity EWMA\n"
        "  --threads <n>            CPU threads for startup requant\n"
        "  --warm-cache <path>      Pre-warm cache sequentially from ~42 KB hot-expert file\n"
        "  --save-hot-cache <path>  Merge & save observed expert frequencies on exit\n"
        "  --hot-cache <path>       Shorthand: both --warm-cache and --save-hot-cache\n"
        "  --pld-cache <path>       Persistent 3/4-gram suffix cache (~2 MB) for --prompt-lookup\n"
        "  --prefix-cache <path>    Persistent disk prefix cache (state + KV + indexer)\n"
        "  --eval-ppl <file>        Teacher-forced PPL + optional exact full-vocab KL-Div dump/compare\n"
        "  --eval-max-tok <n>       Max tokens for --eval-ppl (default 2048)\n"
        "  --eval-kl-save <path>    Save raw FP32 reference logits [n_pred, vocab] for KL-Div\n"
        "  --eval-kl-ref <path>     Compare live logits against saved FP32 reference (exact KL/top-k)\n"
        "  --eval-json <path>       Write --eval-ppl summary JSON\n"
        "  --dump-df2-taps <out>    Dump F16 DFlash2 training taps (.scdt) via prefill\n"
        "  --dump-df2-corpus <txt>  Input corpus file delimited by <|SCORIA_DOC|> lines\n"
        "  --dump-df2-max-tok <n>   Max tokens to dump (default 150000)\n"
        "  --dump-df2-topk <out>    Dump exact target top-K logits (.sctk) aligned to .scdt\n"
        "  --dump-df2-scdt <in>     Input .scdt file for --dump-df2-topk\n"
        "  --dump-df2-k <n>         Top-K width for --dump-df2-topk (default 32, max 64)\n"
        "  --expert-stripe <e> <o>  Dual-NVMe contiguous 1-SQE even/odd .scpack stripes (LL9)\n"
        "  --hobbit-q2k <e> <o>     P4-5b opt-in HOBBIT 2-bit Q2_K shadow miss offload stripes\n"
        "  --kbvq <e> <o>           P6-4 opt-in KBVQ-MoE 2.50-bpw codebook VQ shadow miss stripes\n"
        "  --q3s <e> <o>            P7-5a opt-in Q3_S 3.50-bpw shadow miss offload stripes\n"
        "  --pool-b-q3s             P7-5b opt-in compressed Pool B cache using Q3_S (needs --q3s)\n"
        "  --prefill-shadow-max-cnt <n> P7-6 opt-in P>16 selective prefill shadow max hit count (0=OFF)\n"
        "  --prefill-shadow-thresh <f>  P7-6 opt-in P>16 max router weight for prefill shadow (def 0.12)\n"
        "  --hobbit-thresh <f>      P4-5b optional router-weight threshold keeping high-w misses full-prec\n"
        "  --reap-calib <path>      P4-6a opt-in REAP activation*router-gate calibration collector (.reap)\n"
        "  --ace-thresh <f>         P5-2 opt-in ACE token-adaptive expert skip threshold (0.0 = OFF)\n"
        "  --ace-min-k <n>          P5-2 minimum kept experts per token (default 5)\n"
        "  --ace-proxy <path>       P5-2 optional .reap file for per-expert L2 activation proxies\n"
        "  --mtp-ace-thresh <f>     P6-4 lossless MTP draft-only ACE threshold (0.0 = OFF)\n"
        "  --mtp-min-k <n>          P6-4 minimum kept experts per MTP draft token (default 5)\n"
    );
}

static void print_spec_stats(const sc_spec_ctx_t *spec, const sc_spec_config_t *scfg, FILE *fp) {
    if (!spec || !scfg || !fp) return;
    if (scfg->max_draft_k == 0U && !scfg->enable_prompt_lookup && scfg->self_draft_k == 0U && scfg->dflash2_max_k == 0U) return;
    sc_spec_stats_t ss;
    sc_spec_get_stats(spec, &ss);
    fprintf(fp,
            "[scoria spec] steps=%llu emitted=%llu avg_tok/step=%.2f | MTP accept=%.1f%% (%llu/%llu) | PLD accept=%.1f%% (%llu/%llu) | TR accept=%.1f%% (%llu/%llu) | ASD=%llu",
            (unsigned long long)ss.total_steps, (unsigned long long)ss.total_emitted,
            ss.avg_tokens_per_step, ss.mtp_accept_rate * 100.0,
            (unsigned long long)ss.mtp_accepted, (unsigned long long)ss.mtp_drafted,
            ss.pld_accept_rate * 100.0,
            (unsigned long long)ss.pld_accepted, (unsigned long long)ss.pld_drafted,
            ss.tr_accept_rate * 100.0,
            (unsigned long long)ss.tr_accepted, (unsigned long long)ss.tr_drafted,
            (unsigned long long)ss.asd_accepted);
    if (ss.self_drafted > 0ULL) {
        fprintf(fp, " | SELF accept=%.1f%% (%llu/%llu)",
                ss.self_accept_rate * 100.0,
                (unsigned long long)ss.self_accepted, (unsigned long long)ss.self_drafted);
    }
    if (ss.df2_drafted > 0ULL || scfg->dflash2_max_k > 0U) {
        fprintf(fp, " | DF2 accept=%.1f%% (%llu/%llu)",
                ss.df2_accept_rate * 100.0,
                (unsigned long long)ss.df2_accepted, (unsigned long long)ss.df2_drafted);
    }
    if (ss.burst_steps > 0ULL || scfg->burst_edit) {
        double br = ss.burst_drafted ? (100.0 * (double)ss.burst_accepted / (double)ss.burst_drafted) : 0.0;
        fprintf(fp, " | BURST steps=%llu accept=%.1f%% (%llu/%llu)",
                (unsigned long long)ss.burst_steps, br,
                (unsigned long long)ss.burst_accepted, (unsigned long long)ss.burst_drafted);
    }
    fprintf(fp, " | replays=%llu", (unsigned long long)ss.replay_count);
    if (ss.evict_truncated > 0ULL) {
        fprintf(fp, " | EVICT_trunc=%llu", (unsigned long long)ss.evict_truncated);
    }
    fprintf(fp, "\n");
}

static int cmp_dbl_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef struct {
    const int32_t *tokens;
    uint32_t       n_tokens;
    uint32_t       vocab;
    FILE          *save_fp;
    FILE          *ref_fp;
    float         *ref_row;
    double        *p_probs;
    uint32_t       n_pred;
    double         nll_sum;
    double         nll_ref_sum;
    double         kl_sum;
    double        *kls;
    double        *dnlls;
    uint64_t       top1_agree;
    uint64_t       top5_agree;
    uint64_t       gt_top1;
    uint64_t       gt_top1_ref;
    uint32_t       cap_pred;
    int32_t        err;
    uint32_t       worst_pos[8];
    double         worst_kl[8];
    int32_t        worst_pred[8];
    int32_t        worst_ref[8];
    int32_t        worst_tgt[8];
} sc_ppl_ctx_t;

static void eval_ppl_cb(uint32_t pos0, uint32_t count, const float *logits, void *user) {
    sc_ppl_ctx_t *ctx = (sc_ppl_ctx_t *)user;
    if (ctx->err) return;
    const uint32_t V = ctx->vocab;
    for (uint32_t r = 0U; r < count; ++r) {
        uint32_t t = pos0 + r;
        if (t + 1U >= ctx->n_tokens) break;
        const float *row = logits + (size_t)r * V;
        int32_t tgt = ctx->tokens[t + 1U];
        if (ctx->save_fp) {
            if (fwrite(row, sizeof(float), V, ctx->save_fp) != V) { ctx->err = -10; return; }
        }
        double mx = (double)row[0];
        int32_t am = 0;
        for (uint32_t v = 1U; v < V; ++v) {
            double x = (double)row[v];
            if (x > mx) { mx = x; am = (int32_t)v; }
        }
        double sum = 0.0;
        for (uint32_t v = 0U; v < V; ++v) sum += exp((double)row[v] - mx);
        double lse = mx + log(sum);
        double nll = lse - (double)row[tgt];
        ctx->nll_sum += nll;
        if (am == tgt) ctx->gt_top1++;

        if (ctx->ref_fp && ctx->ref_row && ctx->p_probs) {
            if (fread(ctx->ref_row, sizeof(float), V, ctx->ref_fp) != V) { ctx->err = -11; return; }
            double mxr = (double)ctx->ref_row[0];
            int32_t amr = 0;
            for (uint32_t v = 1U; v < V; ++v) {
                double x = (double)ctx->ref_row[v];
                if (x > mxr) { mxr = x; amr = (int32_t)v; }
            }
            double sumr = 0.0;
            for (uint32_t v = 0U; v < V; ++v) {
                double e = exp((double)ctx->ref_row[v] - mxr);
                ctx->p_probs[v] = e;
                sumr += e;
            }
            double lser = mxr + log(sumr);
            double nllr = lser - (double)ctx->ref_row[tgt];
            ctx->nll_ref_sum += nllr;
            if (amr == tgt) ctx->gt_top1_ref++;
            if (am == amr)  ctx->top1_agree++;
            /* top-5 overlap check (candidate argmax in ref top-5) */
            double thr5 = -1e30;
            int32_t rtop5[5] = {0};
            double  vtop5[5] = {-1e30, -1e30, -1e30, -1e30, -1e30};
            for (uint32_t v = 0U; v < V; ++v) {
                double x = (double)ctx->ref_row[v];
                if (x > vtop5[4]) {
                    int j = 4;
                    while (j > 0 && x > vtop5[j - 1]) { vtop5[j] = vtop5[j - 1]; rtop5[j] = rtop5[j - 1]; --j; }
                    vtop5[j] = x; rtop5[j] = (int32_t)v;
                }
            }
            (void)thr5;
            for (int j = 0; j < 5; ++j) {
                if (am == rtop5[j]) { ctx->top5_agree++; break; }
            }
            double inv_sumr = 1.0 / sumr;
            double kl = 0.0;
            for (uint32_t v = 0U; v < V; ++v) {
                double p = ctx->p_probs[v] * inv_sumr;
                if (p > 1e-18) {
                    double dlp = ((double)ctx->ref_row[v] - lser) - ((double)row[v] - lse);
                    kl += p * dlp;
                }
            }
            if (kl < 0.0) kl = 0.0;
            ctx->kl_sum += kl;
            if (ctx->n_pred < ctx->cap_pred) {
                ctx->kls[ctx->n_pred] = kl;
                ctx->dnlls[ctx->n_pred] = nll - nllr;
            }
            int wmin = 0;
            for (int k = 1; k < 8; ++k) if (ctx->worst_kl[k] < ctx->worst_kl[wmin]) wmin = k;
            if (kl > ctx->worst_kl[wmin]) {
                ctx->worst_kl[wmin]   = kl;
                ctx->worst_pos[wmin]  = t;
                ctx->worst_pred[wmin] = am;
                ctx->worst_ref[wmin]  = amr;
                ctx->worst_tgt[wmin]  = tgt;
            }
        }
        ctx->n_pred++;
    }
}

static int run_eval_ppl(
    sc_app_t   *app,
    const char *text_path,
    uint32_t    max_tok,
    const char *kl_save_path,
    const char *kl_ref_path,
    const char *json_path
) {
    FILE *fp = fopen(text_path, "rb");
    if (!fp) { fprintf(stderr, "[eval-ppl] cannot open %s\n", text_path); return 2; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0) { fclose(fp); fprintf(stderr, "[eval-ppl] empty file %s\n", text_path); return 2; }
    char *txt = (char *)malloc((size_t)fsz + 1U);
    if (!txt || fread(txt, 1U, (size_t)fsz, fp) != (size_t)fsz) {
        free(txt); fclose(fp); fprintf(stderr, "[eval-ppl] read failed\n"); return 2;
    }
    txt[fsz] = '\0';
    fclose(fp);

    int need = sc_tok_encode(&app->tok, txt, (size_t)fsz, NULL, 0U, false);
    if (need < 0) need = -need;
    if (need < 2) { free(txt); fprintf(stderr, "[eval-ppl] too few tokens (%d)\n", need); return 2; }
    int32_t *all_ids = (int32_t *)malloc((size_t)need * sizeof(int32_t));
    int got = sc_tok_encode(&app->tok, txt, (size_t)fsz, all_ids, (size_t)need, false);
    free(txt);
    if (got < 2) { free(all_ids); fprintf(stderr, "[eval-ppl] encode failed (%d)\n", got); return 2; }
    uint32_t n_tok = (uint32_t)got;
    if (max_tok > 0U && n_tok > max_tok) n_tok = max_tok;

    const sc_hparams_t *hp = sc_engine_hparams(app->eng);
    const uint32_t V = hp->vocab_size;
    sc_ppl_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.tokens   = all_ids;
    ctx.n_tokens = n_tok;
    ctx.vocab    = V;
    ctx.cap_pred = n_tok - 1U;
    if (kl_save_path) {
        ctx.save_fp = fopen(kl_save_path, "wb");
        if (!ctx.save_fp) { free(all_ids); fprintf(stderr, "[eval-ppl] cannot write %s\n", kl_save_path); return 2; }
    }
    if (kl_ref_path) {
        ctx.ref_fp  = fopen(kl_ref_path, "rb");
        ctx.ref_row = (float *)malloc((size_t)V * sizeof(float));
        ctx.p_probs = (double *)malloc((size_t)V * sizeof(double));
        ctx.kls     = (double *)malloc((size_t)ctx.cap_pred * sizeof(double));
        ctx.dnlls   = (double *)malloc((size_t)ctx.cap_pred * sizeof(double));
        if (!ctx.ref_fp || !ctx.ref_row || !ctx.p_probs || !ctx.kls || !ctx.dnlls) {
            if (ctx.save_fp) fclose(ctx.save_fp);
            if (ctx.ref_fp) fclose(ctx.ref_fp);
            free(ctx.ref_row); free(ctx.p_probs); free(ctx.kls); free(ctx.dnlls); free(all_ids);
            fprintf(stderr, "[eval-ppl] cannot open ref or OOM\n");
            return 2;
        }
    }

    int rc = sc_engine_eval_logits(app->eng, all_ids, n_tok, eval_ppl_cb, &ctx);
    if (ctx.save_fp) fclose(ctx.save_fp);
    if (ctx.ref_fp) fclose(ctx.ref_fp);
    if (rc != 0 || ctx.err != 0 || ctx.n_pred == 0U) {
        fprintf(stderr, "[eval-ppl] failed rc=%d err=%d n_pred=%u\n", rc, ctx.err, ctx.n_pred);
        free(ctx.ref_row); free(ctx.p_probs); free(ctx.kls); free(ctx.dnlls); free(all_ids);
        return 3;
    }

    double mean_nll = ctx.nll_sum / (double)ctx.n_pred;
    double ppl      = exp(mean_nll);
    double acc1     = 100.0 * (double)ctx.gt_top1 / (double)ctx.n_pred;
    fprintf(stderr, "[eval-ppl] %s | n_tok=%u n_pred=%u | NLL=%.6f PPL=%.4f top1_gt=%.2f%%\n",
            text_path, n_tok, ctx.n_pred, mean_nll, ppl, acc1);

    const char *base_name = text_path;
    for (const char *p = text_path; *p; ++p) if (*p == '/' || *p == '\\') base_name = p + 1;
    FILE *jf = json_path ? fopen(json_path, "w") : NULL;
    if (ctx.ref_row && ctx.n_pred > 0U) {
        qsort(ctx.kls, ctx.n_pred, sizeof(double), cmp_dbl_asc);
        qsort(ctx.dnlls, ctx.n_pred, sizeof(double), cmp_dbl_asc);
        uint32_t i50 = (uint32_t)((ctx.n_pred - 1U) * 0.50);
        uint32_t i95 = (uint32_t)((ctx.n_pred - 1U) * 0.95);
        uint32_t i99 = (uint32_t)((ctx.n_pred - 1U) * 0.99);
        uint32_t imx = ctx.n_pred - 1U;
        double mean_nllr = ctx.nll_ref_sum / (double)ctx.n_pred;
        double ppl_r     = exp(mean_nllr);
        double mean_kl   = ctx.kl_sum / (double)ctx.n_pred;
        double mean_dnll = mean_nll - mean_nllr;
        double t1_ag     = 100.0 * (double)ctx.top1_agree / (double)ctx.n_pred;
        double t5_ag     = 100.0 * (double)ctx.top5_agree / (double)ctx.n_pred;
        double acc1_r    = 100.0 * (double)ctx.gt_top1_ref / (double)ctx.n_pred;
        fprintf(stderr,
                "[eval-kl] ref_PPL=%.4f cand_PPL=%.4f ratio=%.4fx dNLL=%.6f | "
                "KL mean=%.6f p50=%.6f p95=%.6f p99=%.6f max=%.6f | "
                "top1_agree=%.2f%% top5_agree=%.2f%% gt_top1=%.2f%%->%.2f%%\n",
                ppl_r, ppl, ppl / ppl_r, mean_dnll,
                mean_kl, ctx.kls[i50], ctx.kls[i95], ctx.kls[i99], ctx.kls[imx],
                t1_ag, t5_ag, acc1_r, acc1);
        if (jf) {
            fprintf(jf,
                    "{\n  \"file\": \"%s\",\n  \"n_tok\": %u,\n  \"n_pred\": %u,\n"
                    "  \"ref_nll\": %.8f,\n  \"ref_ppl\": %.6f,\n  \"ref_top1_gt_pct\": %.4f,\n"
                    "  \"cand_nll\": %.8f,\n  \"cand_ppl\": %.6f,\n  \"cand_top1_gt_pct\": %.4f,\n"
                    "  \"ppl_ratio\": %.6f,\n  \"mean_dnll\": %.8f,\n"
                    "  \"dnll_p50\": %.8f,\n  \"dnll_p95\": %.8f,\n  \"dnll_p99\": %.8f,\n  \"dnll_max\": %.8f,\n"
                    "  \"kl_mean\": %.8f,\n  \"kl_p50\": %.8f,\n  \"kl_p95\": %.8f,\n  \"kl_p99\": %.8f,\n  \"kl_max\": %.8f,\n"
                    "  \"top1_agree_pct\": %.4f,\n  \"top5_agree_pct\": %.4f,\n  \"worst_tokens\": [",
                    base_name, n_tok, ctx.n_pred,
                    mean_nllr, ppl_r, acc1_r, mean_nll, ppl, acc1,
                    ppl / ppl_r, mean_dnll,
                    ctx.dnlls[i50], ctx.dnlls[i95], ctx.dnlls[i99], ctx.dnlls[imx],
                    mean_kl, ctx.kls[i50], ctx.kls[i95], ctx.kls[i99], ctx.kls[imx],
                    t1_ag, t5_ag);
            for (int k = 0; k < 8; ++k) {
                char st[64] = {0}, sr[64] = {0}, sp[64] = {0};
                sc_tok_decode(&app->tok, &ctx.worst_tgt[k], 1U, st, sizeof(st) - 1U);
                sc_tok_decode(&app->tok, &ctx.worst_ref[k], 1U, sr, sizeof(sr) - 1U);
                sc_tok_decode(&app->tok, &ctx.worst_pred[k], 1U, sp, sizeof(sp) - 1U);
                fprintf(jf, "%s{\"pos\":%u,\"kl\":%.6f,\"tgt_id\":%d,\"ref_id\":%d,\"cand_id\":%d}",
                        k ? "," : "", ctx.worst_pos[k], ctx.worst_kl[k],
                        ctx.worst_tgt[k], ctx.worst_ref[k], ctx.worst_pred[k]);
                (void)st; (void)sr; (void)sp;
            }
            fprintf(jf, "]\n}\n");
        }
    } else if (jf) {
        fprintf(jf,
                "{\n  \"file\": \"%s\",\n  \"n_tok\": %u,\n  \"n_pred\": %u,\n"
                "  \"nll\": %.8f,\n  \"ppl\": %.6f,\n  \"top1_gt_pct\": %.4f\n}\n",
                base_name, n_tok, ctx.n_pred, mean_nll, ppl, acc1);
    }
    if (jf) fclose(jf);
    free(ctx.ref_row); free(ctx.p_probs); free(ctx.kls); free(ctx.dnlls); free(all_ids);
    return 0;
}

static int run_dump_df2_taps(
    sc_app_t   *app,
    const char *corpus_path,
    const char *out_path,
    uint32_t    max_tok
) {
    if (!sc_engine_has_dflash2(app->eng)) {
        fprintf(stderr, "[dump-df2] requires --dflash2 <path.scdf2>\n");
        return 2;
    }
    FILE *cf = fopen(corpus_path, "rb");
    if (!cf) { fprintf(stderr, "[dump-df2] cannot open corpus %s\n", corpus_path); return 2; }
    fseek(cf, 0, SEEK_END);
    long csz = ftell(cf);
    fseek(cf, 0, SEEK_SET);
    if (csz <= 0) { fclose(cf); fprintf(stderr, "[dump-df2] empty corpus\n"); return 2; }
    char *buf = (char *)malloc((size_t)csz + 1U);
    if (!buf || fread(buf, 1U, (size_t)csz, cf) != (size_t)csz) {
        free(buf); fclose(cf); fprintf(stderr, "[dump-df2] corpus read failed\n"); return 2;
    }
    buf[csz] = '\0';
    fclose(cf);

    FILE *of = fopen(out_path, "wb");
    if (!of) { free(buf); fprintf(stderr, "[dump-df2] cannot open output %s\n", out_path); return 2; }

    typedef struct {
        uint32_t magic;
        uint32_t version;
        uint32_t n_taps;
        uint32_t hidden;
        int32_t  target_layer_ids[5];
        uint32_t pad0;
        uint64_t total_tokens;
        uint64_t total_docs;
        uint8_t  reserved[8];
    } scdt_hdr_t; /* exact 64 bytes, no implicit padding */
    const sc_hparams_t *hp = sc_engine_hparams(app->eng);
    scdt_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic   = 0x54444353U; /* "SCDT" */
    hdr.version = 1U;
    hdr.n_taps  = 5U;
    hdr.hidden  = hp->hidden_size;
    hdr.target_layer_ids[0] = 19;
    hdr.target_layer_ids[1] = 23;
    hdr.target_layer_ids[2] = 27;
    hdr.target_layer_ids[3] = 31;
    hdr.target_layer_ids[4] = 35;
    if (fwrite(&hdr, sizeof(hdr), 1U, of) != 1U) {
        fclose(of); free(buf); fprintf(stderr, "[dump-df2] header write failed\n"); return 2;
    }

    const char *delim = "<|SCORIA_DOC|>";
    const size_t dlen = strlen(delim);
    const char *p = buf;
    uint32_t doc_id = 0U;
    uint64_t written = 0ULL;
    ULONGLONG t0 = GetTickCount64();
    int rc = 0;

    while (*p && (max_tok == 0U || written < (uint64_t)max_tok)) {
        const char *sep = strstr(p, delim);
        size_t slen = sep ? (size_t)(sep - p) : strlen(p);
        while (slen > 0U && (p[0] == '\r' || p[0] == '\n')) { p++; slen--; }
        size_t trim = slen;
        while (trim > 0U && (p[trim - 1U] == '\r' || p[trim - 1U] == '\n' || p[trim - 1U] == ' ')) trim--;
        if (trim >= 16U) {
            int need = sc_tok_encode(&app->tok, p, trim, NULL, 0U, true);
            if (need < 0) need = -need;
            if (need >= 16) {
                int32_t *ids = (int32_t *)malloc((size_t)need * sizeof(int32_t));
                if (!ids) { rc = -2; break; }
                int got = sc_tok_encode(&app->tok, p, trim, ids, (size_t)need, true);
                if (got >= 16) {
                    uint32_t off = 0U;
                    uint32_t n_all = (uint32_t)got;
                    while (off + 16U <= n_all && (max_tok == 0U || written < (uint64_t)max_tok)) {
                        uint32_t seg = n_all - off;
                        if (seg > 1024U) seg = 1024U;
                        if (max_tok > 0U && written + (uint64_t)seg > (uint64_t)max_tok) {
                            uint32_t left = (uint32_t)((uint64_t)max_tok - written);
                            if (left <= 4U) break;
                            seg = left;
                        }
                        sc_engine_reset_state(app->eng);
                        rc = sc_engine_prefill_dump_taps(app->eng, ids + off, seg, doc_id, of, &written);
                        if (rc != 0) break;
                        doc_id++;
                        off += seg;
                    }
                    fflush(of);
                    if (rc != 0) { free(ids); break; }
                    if ((doc_id % 10U) == 0U || (max_tok > 0U && written >= (uint64_t)max_tok)) {
                        double sec = (double)(GetTickCount64() - t0) / 1000.0;
                        double tps = (sec > 0.1) ? ((double)written / sec) : 0.0;
                        double eta = (max_tok > 0U && tps > 1.0) ? ((double)(max_tok - written) / tps / 60.0) : 0.0;
                        fprintf(stderr, "[dump-df2] docs=%u tok=%llu/%u (%.1f tok/s, %.1f min elapsed, ETA %.1f min)\n",
                                doc_id, (unsigned long long)written, max_tok, tps, sec / 60.0, eta);
                        fflush(stderr);
                    }
                }
                free(ids);
            }
        }
        if (!sep) break;
        p = sep + dlen;
    }

    hdr.total_tokens = written;
    hdr.total_docs   = (uint64_t)doc_id;
    fseek(of, 0, SEEK_SET);
    (void)fwrite(&hdr, sizeof(hdr), 1U, of);
    fflush(of);
    fclose(of);
    free(buf);
    fprintf(stderr, "[dump-df2] DONE rc=%d docs=%u tokens=%llu out=%s (%.2f GB)\n",
            rc, doc_id, (unsigned long long)written, out_path,
            (double)written * (double)(5U * hp->hidden_size * 2U + 4U) / 1e9);
    return rc;
}

typedef struct {
    uint32_t  vocab;
    uint32_t  top_k;
    uint32_t  max_pos;
    int32_t  *out_ids;
    uint16_t *out_f16;
    uint64_t  nonfinite;
} sctk_cb_ctx_t;

static void sctk_logits_cb(uint32_t pos0, uint32_t count, const float *logits, void *user) {
    sctk_cb_ctx_t *st = (sctk_cb_ctx_t *)user;
    const uint32_t V = st->vocab;
    const uint32_t K = st->top_k;
    for (uint32_t r = 0U; r < count; ++r) {
        uint32_t pos = pos0 + r;
        if (pos >= st->max_pos) break;
        const float *row = logits + (size_t)r * V;
        float    bv[64];
        int32_t  bi[64];
        for (uint32_t k = 0U; k < K; ++k) { bv[k] = -3.402823466e+38f; bi[k] = 0; }
        float min_v = bv[K - 1U];
        for (uint32_t v = 0U; v < V; ++v) {
            float x = row[v];
            if (!(x > min_v)) continue;
            if (!isfinite(x)) { st->nonfinite++; continue; }
            uint32_t j = K - 1U;
            while (j > 0U && x > bv[j - 1U]) {
                bv[j] = bv[j - 1U];
                bi[j] = bi[j - 1U];
                j--;
            }
            bv[j] = x;
            bi[j] = (int32_t)v;
            min_v = bv[K - 1U];
        }
        int32_t  *di = st->out_ids + (size_t)pos * K;
        uint16_t *df = st->out_f16 + (size_t)pos * K;
        for (uint32_t k = 0U; k < K; ++k) {
            di[k] = bi[k];
            df[k] = sc_fp32_to_fp16(bv[k]);
        }
    }
}

static int run_dump_df2_topk(
    sc_app_t   *app,
    const char *scdt_path,
    const char *out_path,
    uint32_t    top_k,
    uint32_t    max_tok
) {
    if (top_k < 1U) top_k = 1U;
    if (top_k > 64U) top_k = 64U;
    FILE *cf = fopen(scdt_path, "rb");
    if (!cf) { fprintf(stderr, "[dump-topk] cannot open scdt %s\n", scdt_path); return 2; }
    typedef struct {
        uint32_t magic, version, n_taps, hidden;
        int32_t  target_layer_ids[5];
        uint32_t pad0;
        uint64_t total_tokens, total_docs;
        uint8_t  reserved[8];
    } scdt_hdr_t;
    scdt_hdr_t shdr;
    if (fread(&shdr, sizeof(shdr), 1U, cf) != 1U || shdr.magic != 0x54444353U || shdr.version != 1U) {
        fclose(cf); fprintf(stderr, "[dump-topk] bad scdt header\n"); return 2;
    }
    typedef struct {
        uint32_t magic, version, top_k, vocab_size;
        uint64_t total_tokens, total_docs;
    } sctk_hdr_t;
    const sc_hparams_t *hp = sc_engine_hparams(app->eng);
    sctk_hdr_t ohdr = { 0x4B544353U, 1U, top_k, hp->vocab_size, 0ULL, 0ULL };
    const char *cd_env = getenv("SC_DUMP_COOLDOWN_MS");
    const DWORD cd_ms = (cd_env && cd_env[0]) ? (DWORD)strtoul(cd_env, NULL, 10) : 0U;
    const char *res_env = getenv("SC_DUMP_RESUME");
    const bool do_resume = (res_env && strcmp(res_env, "1") == 0);
    uint64_t written = 0ULL, nonfinite = 0ULL;
    uint32_t docs_done = 0U, skip_docs = 0U;
    FILE *of = NULL;
    if (do_resume) {
        of = fopen(out_path, "r+b");
        if (of) {
            sctk_hdr_t ehdr;
            if (fread(&ehdr, sizeof(ehdr), 1U, of) == 1U &&
                ehdr.magic == 0x4B544353U && ehdr.version == 1U &&
                ehdr.top_k == top_k && ehdr.vocab_size == hp->vocab_size) {
                (void)_fseeki64(of, 0, SEEK_END);
                const int64_t fsize = _ftelli64(of);
                int64_t valid_end = (int64_t)sizeof(ehdr);
                (void)_fseeki64(of, valid_end, SEEK_SET);
                uint32_t rh[2];
                while (fread(rh, sizeof(rh), 1U, of) == 1U) {
                    int64_t cur = _ftelli64(of);
                    int64_t pay = (int64_t)rh[1] * (int64_t)(4U + top_k * 6U);
                    if (rh[1] == 0U || rh[1] > 65536U || cur < 0 || cur + pay > fsize ||
                        _fseeki64(of, pay, SEEK_CUR) != 0) break;
                    valid_end = cur + pay;
                    written += (uint64_t)rh[1];
                    skip_docs++;
                }
                docs_done = skip_docs;
                (void)_fseeki64(of, valid_end, SEEK_SET);
                fprintf(stderr, "[dump-topk] RESUME skip_docs=%u written=%llu offset=%lld\n",
                        skip_docs, (unsigned long long)written, (long long)valid_end);
                fflush(stderr);
            } else {
                fclose(of);
                of = NULL;
            }
        }
    }
    if (!of) {
        of = fopen(out_path, "wb");
        if (!of) { fclose(cf); fprintf(stderr, "[dump-topk] cannot open out %s\n", out_path); return 2; }
        if (fwrite(&ohdr, sizeof(ohdr), 1U, of) != 1U) {
            fclose(of); fclose(cf); return 2;
        }
    }

    const int64_t tap_stride = (int64_t)shdr.n_taps * (int64_t)shdr.hidden * 2LL;
    uint32_t cap = 1024U, cur_n = 0U, cur_did = UINT32_MAX, seen_docs = 0U;
    int32_t  *ids     = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t  *tk_ids  = (int32_t *)malloc((size_t)cap * top_k * sizeof(int32_t));
    uint16_t *tk_f16  = (uint16_t *)malloc((size_t)cap * top_k * sizeof(uint16_t));
    uint64_t start_tok = written;
    ULONGLONG t0 = GetTickCount64();
    int rc = (!ids || !tk_ids || !tk_f16) ? -2 : 0;

    bool eof = false;
    while (rc == 0) {
        uint32_t ch[2];
        bool has_ch = (fread(ch, sizeof(ch), 1U, cf) == 1U);
        if (!has_ch) eof = true;
        if ((eof || (cur_did != UINT32_MAX && ch[0] != cur_did)) && cur_n > 0U) {
            if (max_tok > 0U && written >= (uint64_t)max_tok) break;
            if (seen_docs < skip_docs) {
                seen_docs++;
                cur_n = 0U;
                if (eof) break;
                goto next_chunk;
            }
            seen_docs++;
            sctk_cb_ctx_t ctx = { hp->vocab_size, top_k, cur_n, tk_ids, tk_f16, 0ULL };
            rc = sc_engine_eval_logits(app->eng, ids, cur_n, sctk_logits_cb, &ctx);
            nonfinite += ctx.nonfinite;
            if (rc != 0) break;
            uint32_t rh[2] = { cur_did, cur_n };
            if (fwrite(rh, sizeof(rh), 1U, of) != 1U ||
                fwrite(ids, sizeof(int32_t), cur_n, of) != cur_n ||
                fwrite(tk_ids, sizeof(int32_t), (size_t)cur_n * top_k, of) != (size_t)cur_n * top_k ||
                fwrite(tk_f16, sizeof(uint16_t), (size_t)cur_n * top_k, of) != (size_t)cur_n * top_k) {
                rc = -4; break;
            }
            written += (uint64_t)cur_n;
            docs_done++;
            cur_n = 0U;
            if ((docs_done % 10U) == 0U || (max_tok > 0U && written >= (uint64_t)max_tok)) {
                ohdr.total_tokens = written;
                ohdr.total_docs   = (uint64_t)docs_done;
                int64_t cur_end = _ftelli64(of);
                if (cur_end >= (int64_t)sizeof(ohdr) && _fseeki64(of, 0, SEEK_SET) == 0) {
                    (void)fwrite(&ohdr, sizeof(ohdr), 1U, of);
                    (void)_fseeki64(of, cur_end, SEEK_SET);
                }
                double sec = (double)(GetTickCount64() - t0) / 1000.0;
                double tps = (sec > 0.1) ? ((double)(written - start_tok) / sec) : 0.0;
                double target_t = (max_tok > 0U) ? (double)max_tok : (double)shdr.total_tokens;
                double eta = (tps > 1.0 && target_t > (double)written) ? ((target_t - (double)written) / tps / 60.0) : 0.0;
                fprintf(stderr, "[dump-topk] docs=%u tok=%llu/%.0f (%.1f tok/s, %.1f min elapsed, ETA %.1f min, nonfin=%llu)\n",
                        docs_done, (unsigned long long)written, target_t, tps, sec / 60.0, eta, (unsigned long long)nonfinite);
                fflush(stderr);
                fflush(of);
            }
            if (max_tok > 0U && written >= (uint64_t)max_tok) break;
            if (cd_ms > 0U) Sleep((docs_done % 25U == 0U) ? (cd_ms * 5U) : cd_ms);
        }
        if (eof) break;
    next_chunk:
        cur_did = ch[0];
        uint32_t cnt = ch[1];
        if (cur_n + cnt > cap) {
            uint32_t ncap = (cur_n + cnt + 511U) & ~511U;
            int32_t  *ni  = (int32_t *)realloc(ids, (size_t)ncap * sizeof(int32_t));
            int32_t  *nti = (int32_t *)realloc(tk_ids, (size_t)ncap * top_k * sizeof(int32_t));
            uint16_t *ntf = (uint16_t *)realloc(tk_f16, (size_t)ncap * top_k * sizeof(uint16_t));
            if (!ni || !nti || !ntf) { rc = -2; if (ni) ids = ni; if (nti) tk_ids = nti; if (ntf) tk_f16 = ntf; break; }
            ids = ni; tk_ids = nti; tk_f16 = ntf; cap = ncap;
        }
        if (fread(ids + cur_n, sizeof(int32_t), cnt, cf) != cnt ||
            _fseeki64(cf, (int64_t)cnt * tap_stride, SEEK_CUR) != 0) {
            rc = -5; break;
        }
        cur_n += cnt;
    }

    ohdr.total_tokens = written;
    ohdr.total_docs   = (uint64_t)docs_done;
    fseek(of, 0, SEEK_SET);
    (void)fwrite(&ohdr, sizeof(ohdr), 1U, of);
    fflush(of); fclose(of); fclose(cf);
    free(ids); free(tk_ids); free(tk_f16);
    fprintf(stderr, "[dump-topk] DONE rc=%d docs=%u tokens=%llu K=%u nonfin=%llu out=%s (%.2f MB)\n",
            rc, docs_done, (unsigned long long)written, top_k, (unsigned long long)nonfinite, out_path,
            (double)written * (double)(4U + top_k * 6U) / 1e6);
    return rc;
}

int main(int argc, char **argv) {
    sc_engine_config_t ecfg = sc_engine_default_config();
    sc_spec_config_t   scfg = sc_spec_default_config();
    scfg.max_draft_k          = 0U;
    scfg.adaptive_k           = false;
    scfg.enable_prompt_lookup = false;

    const char *model_dir = "C:\\models\\qwen4-35b-a3b";
    const char *prompt    = NULL;
    const char *bind_host = "127.0.0.1";
    const char *save_hot_path = NULL;
    const char *pld_cache_path = NULL;
    const char *prefix_cache_path = NULL;
    const char *tokenizer_path = NULL;
    static char s_writer_ovl_path[512];
    const char *eval_ppl_path     = NULL;
    const char *eval_kl_save      = NULL;
    const char *eval_kl_ref       = NULL;
    const char *eval_json_path    = NULL;
    uint32_t    eval_max_tok      = 2048U;
    const char *dump_df2_out      = NULL;
    const char *dump_df2_corpus   = NULL;
    uint32_t    dump_df2_max_tok  = 150000U;
    const char *dump_df2_topk_out = NULL;
    const char *dump_df2_scdt_in  = NULL;
    uint32_t    dump_df2_k        = 32U;
    int32_t     max_tok   = 256;
    bool        max_tok_set = false;
    uint16_t    serve_port = 0;
    size_t      prefix_slots = SC_HTTP_DEFAULT_CACHE_SLOTS;
    bool        wrap_chat = false;
    bool        interactive = false;
    bool        no_think = false;
    int32_t     think_budget = 0;
    bool        seed_set = false;
    sc_spec_sample_params_t sp = { .temperature = 0.0f, .top_k = 40, .top_p = 0.95f,
                                   .repeat_penalty = 1.0f, .presence_penalty = 0.0f };

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage();
            return 0;
        } else if (strcmp(argv[i], "-m") == 0 && i + 2 < argc) {
            ecfg.shard1_path = argv[++i];
            ecfg.shard2_path = argv[++i];
        } else if (strcmp(argv[i], "--shard1") == 0 && i + 1 < argc) {
            ecfg.shard1_path = argv[++i];
        } else if (strcmp(argv[i], "--shard2") == 0 && i + 1 < argc) {
            ecfg.shard2_path = argv[++i];
        } else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--interactive") == 0) {
            interactive = true;
        } else if (strcmp(argv[i], "--chat") == 0) {
            wrap_chat = true;
        } else if (strcmp(argv[i], "--no-think") == 0) {
            no_think = true;
        } else if (strcmp(argv[i], "--think-budget") == 0 && i + 1 < argc) {
            think_budget = (int32_t)strtol(argv[++i], NULL, 10);
            if (think_budget < 0) think_budget = 0;
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--max-tokens") == 0) && i + 1 < argc) {
            max_tok = (int32_t)strtol(argv[++i], NULL, 10);
            max_tok_set = true;
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            ecfg.max_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--kv-f16") == 0) {
            ecfg.kv_f16 = true;
        } else if (strcmp(argv[i], "--backbone-exact") == 0) {
            ecfg.backbone_hybrid_q4 = false;
        } else if (strcmp(argv[i], "--backbone-hybrid-q4") == 0) {
            ecfg.backbone_hybrid_q4 = true;
        } else if (strcmp(argv[i], "--ssm-q5k-fallback") == 0) {
            ecfg.ssm_q5k_fallback = true;
        } else if (strcmp(argv[i], "--lm-q4k") == 0) {
            ecfg.lm_q4k = true;
        } else if (strcmp(argv[i], "--lm-lora") == 0 && i + 1 < argc) {
            ecfg.lm_lora_path = argv[++i];
        } else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            ecfg.attn_lora_path = argv[++i];
        } else if (strcmp(argv[i], "--lora-scale") == 0 && i + 1 < argc) {
            ecfg.attn_lora_scale = (float)atof(argv[++i]);
            ecfg.attn_lora_scale_set = true;
        } else if (strcmp(argv[i], "--hc-q4k") == 0) {
            ecfg.hc_q4k = true;
        } else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) {
            scfg.max_draft_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (scfg.max_draft_k > SC_MTP_MAX_K) scfg.max_draft_k = SC_MTP_MAX_K;
        } else if (strcmp(argv[i], "--dflash2") == 0 && i + 1 < argc) {
            ecfg.dflash2_path = argv[++i];
        } else if (strcmp(argv[i], "--dspine2") == 0 && i + 1 < argc) {
            ecfg.dspine2_path = argv[++i];
        } else if (strcmp(argv[i], "--dflash2-max-k") == 0 && i + 1 < argc) {
            ecfg.dflash2_max_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (ecfg.dflash2_max_k < 1U) ecfg.dflash2_max_k = 1U;
            if (ecfg.dflash2_max_k > 7U) ecfg.dflash2_max_k = 7U;
        } else if (strcmp(argv[i], "--dflash2-conf-thresh") == 0 && i + 1 < argc) {
            ecfg.dflash2_conf_thresh = (float)atof(argv[++i]);
            if (ecfg.dflash2_conf_thresh < 0.0f) ecfg.dflash2_conf_thresh = 0.0f;
        } else if (strcmp(argv[i], "--dflash2-governor") == 0 && i + 1 < argc) {
            ecfg.dflash2_governor = (strtoul(argv[++i], NULL, 10) != 0UL);
        } else if (strcmp(argv[i], "--df2-fb-max-k") == 0 && i + 1 < argc) {
            scfg.dflash2_fb_max_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (scfg.dflash2_fb_max_k < 1U) scfg.dflash2_fb_max_k = 1U;
            if (scfg.dflash2_fb_max_k > SC_MTP_MAX_K) scfg.dflash2_fb_max_k = SC_MTP_MAX_K;
        } else if (strcmp(argv[i], "--hybrid-drafter") == 0 && i + 1 < argc) {
            scfg.hybrid_drafter = (strtoul(argv[++i], NULL, 10) != 0UL);
        } else if (strcmp(argv[i], "--df2-mtp-handoff-ctx") == 0 && i + 1 < argc) {
            scfg.df2_mtp_handoff_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--dflash2-turbo") == 0) {
            ecfg.dflash2_turbo = true;
        } else if (strcmp(argv[i], "--dflash2-tree") == 0 && i + 1 < argc) {
            ecfg.dflash2_tree = (strtoul(argv[++i], NULL, 10) != 0UL);
        } else if (strcmp(argv[i], "--df2-vtrim") == 0 && i + 1 < argc) {
            ecfg.dflash2_vtrim_path = argv[++i];
        } else if (strcmp(argv[i], "--df2-adapt-k") == 0 && i + 1 < argc) {
            ecfg.dflash2_adapt_k = (strtoul(argv[++i], NULL, 10) != 0UL);
        } else if (strcmp(argv[i], "--moe-spec-budget") == 0 && i + 1 < argc) {
            ecfg.moe_spec_budget = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--adaptive-k") == 0) {
            scfg.adaptive_k = true;
        } else if (strcmp(argv[i], "--prompt-lookup") == 0) {
            scfg.enable_prompt_lookup = true;
        } else if (strcmp(argv[i], "--suffix-tree") == 0) {
            scfg.enable_prompt_lookup = true;
            scfg.enable_suffix_tree   = true;
        } else if (strcmp(argv[i], "--pld-max-k") == 0 && i + 1 < argc) {
            scfg.pld_max_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (scfg.pld_max_k > SC_SPEC_MAX_K) scfg.pld_max_k = SC_SPEC_MAX_K;
        } else if (strcmp(argv[i], "--burst-edit") == 0 && i + 1 < argc) {
            scfg.burst_edit = (strtoul(argv[++i], NULL, 10) != 0UL);
        } else if (strcmp(argv[i], "--burst-max-k") == 0 && i + 1 < argc) {
            scfg.burst_max_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (scfg.burst_max_k < SC_BURST_MIN_K) scfg.burst_max_k = SC_BURST_MIN_K;
            if (scfg.burst_max_k > SC_BURST_MAX_K) scfg.burst_max_k = SC_BURST_MAX_K;
        } else if (strcmp(argv[i], "--asd-regret") == 0 && i + 1 < argc) {
            scfg.asd_regret_thresh = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--evict-penalty") == 0 && i + 1 < argc) {
            scfg.evict_miss_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--self-draft-k") == 0 && i + 1 < argc) {
            scfg.self_draft_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (scfg.self_draft_k > SC_SPEC_MAX_K) scfg.self_draft_k = SC_SPEC_MAX_K;
        } else if (strcmp(argv[i], "--prefetch-markov") == 0) {
            ecfg.prefetch_markov = true;
        } else if (strcmp(argv[i], "--lookahead-router") == 0) {
            ecfg.lookahead_router = true;
        } else if (strcmp(argv[i], "--q4la") == 0 && i + 1 < argc) {
            ecfg.q4la_path = argv[++i];
        } else if (strcmp(argv[i], "--q4la-tau") == 0 && i + 1 < argc) {
            ecfg.q4la_tau = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (strcmp(argv[i], "--writer-overlay") == 0 && i + 1 < argc) {
            const char *arg = argv[++i];
            snprintf(s_writer_ovl_path, sizeof(s_writer_ovl_path), "%s", arg);
            char *colon = strrchr(s_writer_ovl_path, ':');
            if (colon && colon > s_writer_ovl_path + 1) {
                char *endp = NULL;
                float sc = (float)strtod(colon + 1, &endp);
                if (endp && *endp == '\0' && endp != colon + 1 && sc >= 0.0f) {
                    *colon = '\0';
                    ecfg.writer_overlay_scale = sc;
                }
            }
            ecfg.writer_overlay_path = s_writer_ovl_path;
        } else if (strcmp(argv[i], "--prune-miss-thresh") == 0 && i + 1 < argc) {
            ecfg.prune_miss_thresh = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--toll-margin") == 0 && i + 1 < argc) {
            ecfg.toll_margin = (float)atof(argv[++i]);
            if (ecfg.toll_margin < 0.0f) ecfg.toll_margin = 0.0f;
        } else if (strcmp(argv[i], "--toll-max-subs") == 0 && i + 1 < argc) {
            ecfg.toll_max_subs = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--toll-min-rank") == 0 && i + 1 < argc) {
            ecfg.toll_min_rank = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--split-proj-io") == 0 && i + 1 < argc) {
            ecfg.split_proj_io = (atoi(argv[++i]) != 0);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            sp.temperature = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            sp.top_k = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            sp.top_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            scfg.rng_seed = (uint64_t)strtoull(argv[++i], NULL, 10);
            seed_set = true;
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            sp.repeat_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            sp.presence_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) {
            serve_port = (uint16_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            bind_host = argv[++i];
        } else if (strcmp(argv[i], "--prefix-cache-slots") == 0 && i + 1 < argc) {
            prefix_slots = (size_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--validate") == 0) {
            ecfg.enable_validation = true;
        } else if (strcmp(argv[i], "--profile") == 0) {
            ecfg.enable_profile = true;
        } else if (strcmp(argv[i], "--force-io-fallback") == 0) {
            ecfg.force_io_fallback = true;
        } else if (strcmp(argv[i], "--max-cache-mib") == 0 && i + 1 < argc) {
            ecfg.max_cache_mib = atof(argv[++i]);
        } else if (strcmp(argv[i], "--cache-ceil-mb") == 0 && i + 1 < argc) {
            ecfg.cache_ceil_mb = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--no-mtp-load") == 0) {
            ecfg.no_mtp_load = true;
        } else if (strcmp(argv[i], "--cache-policy") == 0 && i + 1 < argc) {
            const char *pol = argv[++i];
            if (strcmp(pol, "least-stale") == 0) ecfg.cache_policy = SC_CACHE_POLICY_LEAST_STALE;
            else if (strcmp(pol, "admit-victim") == 0) ecfg.cache_policy = SC_CACHE_POLICY_ADMIT_VICTIM;
            else if (strcmp(pol, "s3fifo") == 0) ecfg.cache_policy = SC_CACHE_POLICY_S3FIFO;
            else {
                fprintf(stderr, "Unknown --cache-policy: %s\n", pol);
                return 1;
            }
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            ecfg.n_threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--warm-cache") == 0 && i + 1 < argc) {
            ecfg.warm_cache_path = argv[++i];
        } else if (strcmp(argv[i], "--save-hot-cache") == 0 && i + 1 < argc) {
            save_hot_path = argv[++i];
        } else if (strcmp(argv[i], "--hot-cache") == 0 && i + 1 < argc) {
            const char *hp_arg = argv[++i];
            ecfg.warm_cache_path = hp_arg;
            save_hot_path        = hp_arg;
        } else if (strcmp(argv[i], "--pld-cache") == 0 && i + 1 < argc) {
            pld_cache_path = argv[++i];
        } else if (strcmp(argv[i], "--prefix-cache") == 0 && i + 1 < argc) {
            prefix_cache_path = argv[++i];
        } else if (strcmp(argv[i], "--expert-stripe") == 0 && i + 2 < argc) {
            ecfg.expert_stripe_even_path = argv[++i];
            ecfg.expert_stripe_odd_path  = argv[++i];
        } else if ((strcmp(argv[i], "--hobbit-q2k") == 0 || strcmp(argv[i], "--kbvq") == 0 ||
                    strcmp(argv[i], "--q3s") == 0) && i + 2 < argc) {
            ecfg.hobbit_even_path = argv[++i];
            ecfg.hobbit_odd_path  = argv[++i];
        } else if (strcmp(argv[i], "--pool-b-q3s") == 0) {
            ecfg.pool_b_q3s = true;
        } else if (strcmp(argv[i], "--session-affinity") == 0) {
            ecfg.session_affinity = true;
        } else if (strcmp(argv[i], "--prefill-shadow-max-cnt") == 0 && i + 1 < argc) {
            ecfg.prefill_shadow_max_cnt = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--prefill-shadow-thresh") == 0 && i + 1 < argc) {
            ecfg.prefill_shadow_thresh = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--hobbit-thresh") == 0 && i + 1 < argc) {
            ecfg.hobbit_full_thresh = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--reap-calib") == 0 && i + 1 < argc) {
            ecfg.reap_calib_path = argv[++i];
        } else if (strcmp(argv[i], "--ace-thresh") == 0 && i + 1 < argc) {
            ecfg.ace_thresh = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--ace-min-k") == 0 && i + 1 < argc) {
            ecfg.ace_min_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--ace-proxy") == 0 && i + 1 < argc) {
            ecfg.ace_proxy_path = argv[++i];
        } else if (strcmp(argv[i], "--mtp-ace-thresh") == 0 && i + 1 < argc) {
            ecfg.mtp_ace_thresh = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--mtp-min-k") == 0 && i + 1 < argc) {
            ecfg.mtp_min_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--eval-ppl") == 0 && i + 1 < argc) {
            eval_ppl_path = argv[++i];
        } else if (strcmp(argv[i], "--eval-max-tok") == 0 && i + 1 < argc) {
            eval_max_tok = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--eval-kl-save") == 0 && i + 1 < argc) {
            eval_kl_save = argv[++i];
        } else if (strcmp(argv[i], "--eval-kl-ref") == 0 && i + 1 < argc) {
            eval_kl_ref = argv[++i];
        } else if (strcmp(argv[i], "--eval-json") == 0 && i + 1 < argc) {
            eval_json_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-df2-taps") == 0 && i + 1 < argc) {
            dump_df2_out = argv[++i];
        } else if (strcmp(argv[i], "--dump-df2-corpus") == 0 && i + 1 < argc) {
            dump_df2_corpus = argv[++i];
        } else if (strcmp(argv[i], "--dump-df2-max-tok") == 0 && i + 1 < argc) {
            dump_df2_max_tok = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--dump-df2-topk") == 0 && i + 1 < argc) {
            dump_df2_topk_out = argv[++i];
        } else if (strcmp(argv[i], "--dump-df2-scdt") == 0 && i + 1 < argc) {
            dump_df2_scdt_in = argv[++i];
        } else if (strcmp(argv[i], "--dump-df2-k") == 0 && i + 1 < argc) {
            dump_df2_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage();
            return 1;
        }
    }

    if (sp.temperature > 0.0f && !seed_set) {
        scfg.rng_seed = (uint64_t)GetTickCount64() ^ ((uint64_t)GetCurrentProcessId() << 32) ^ 0x9E3779B97F4A7C15ULL;
    }
    if (scfg.enable_prompt_lookup && scfg.pld_max_k == 0U) {
        scfg.pld_max_k = 3U; /* G7: decoupled PLD(k=3) default; pass --pld-max-k 4..11 for long matches */
    }
    if (scfg.adaptive_k && scfg.max_draft_k == 0U) {
        scfg.max_draft_k = 3U;
    }
    if (ecfg.dflash2_path && ecfg.dflash2_path[0] != '\0' &&
        ecfg.dspine2_path && ecfg.dspine2_path[0] != '\0') {
        fprintf(stderr, "Error: --dflash2 and --dspine2 are mutually exclusive\n");
        return 1;
    }
    if ((ecfg.dflash2_path && ecfg.dflash2_path[0] != '\0') ||
        (ecfg.dspine2_path && ecfg.dspine2_path[0] != '\0')) {
        scfg.dflash2_max_k       = ecfg.dflash2_max_k ? ecfg.dflash2_max_k : 7U;
        scfg.dflash2_conf_thresh = ecfg.dflash2_conf_thresh;
        scfg.dflash2_tree        = (ecfg.dspine2_path && ecfg.dspine2_path[0] != '\0') ? false : ecfg.dflash2_tree;
    } else {
        scfg.dflash2_max_k = 0U;
        scfg.dflash2_tree  = false;
    }
    uint32_t pld_k = scfg.enable_prompt_lookup ? scfg.pld_max_k : 0U;
    uint32_t df2_k = scfg.dflash2_max_k;
    uint32_t max_ck = (scfg.max_draft_k > pld_k) ? scfg.max_draft_k : pld_k;
    if (df2_k > max_ck) max_ck = df2_k;
    if (df2_k > 0U && scfg.dflash2_fb_max_k > max_ck) max_ck = scfg.dflash2_fb_max_k;
    if (scfg.dflash2_tree && df2_k > 0U && max_ck < df2_k + 1U) max_ck = df2_k + 1U;
    if (scfg.self_draft_k > max_ck) max_ck = scfg.self_draft_k;
    if (scfg.burst_edit && max_ck < 4U) max_ck = 4U;
    if (max_ck > 0U && max_ck < 3U) max_ck = 3U; /* P6-5 Token Recycling extends k_drafted up to 3 (M <= 4) */
    ecfg.max_ckpt_slots = (int32_t)max_ck;
    {
        const char *no_slim = getenv("SC_NO_SLIM_CKPT");
        ecfg.slim_ckpt = (max_ck > 1U && !scfg.dflash2_tree && !scfg.burst_edit &&
                          !(no_slim && no_slim[0] == '1'));
    }

    char auto_s1[512], auto_s2[512];
    if (!ecfg.shard1_path || !ecfg.shard2_path) {
        if (!find_shards_in_dir(model_dir, auto_s1, sizeof(auto_s1), auto_s2, sizeof(auto_s2))) {
            fprintf(stderr, "Could not locate 2-shard GGUF in '%s' (pass -m <s1> <s2>)\n", model_dir);
            return 1;
        }
        ecfg.shard1_path = auto_s1;
        ecfg.shard2_path = auto_s2;
    }

    signal(SIGINT, on_sigint);
    sc_app_t app;
    memset(&app, 0, sizeof(app));
    app.spec_cfg              = scfg;
    app.im_end_id             = -1;
    app.max_ctx               = ecfg.max_ctx ? ecfg.max_ctx : (ecfg.kv_f16 ? 8192U : 16384U);
    app.think_budget          = think_budget;
    app.http_repeat_penalty   = sp.repeat_penalty;
    app.http_presence_penalty = sp.presence_penalty;
    app.prefix_cache_path     = prefix_cache_path;

    char err[256] = {0};
    fprintf(stderr, "[scoria] loading tokenizer & engine (%s)...\n",
            ecfg.backbone_hybrid_q4 ? "hybrid-q4" : "exact-q8");
    if (sc_tok_load(&app.tok, tokenizer_path ? tokenizer_path : ecfg.shard1_path) != 0) {
        fprintf(stderr, "[scoria] sc_tok_load failed\n");
        return 1;
    }
    if (sc_engine_create(&app.eng, &ecfg, err, sizeof(err)) != 0) {
        fprintf(stderr, "[scoria] sc_engine_create failed: %s\n", err);
        sc_tok_free(&app.tok);
        return 1;
    }

    const sc_hparams_t *hp = sc_engine_hparams(app.eng);
    app.eos_id = (int32_t)(hp->eos_token_id ? hp->eos_token_id : SC_HTTP_DEFAULT_EOS_ID);
    int32_t im_tok[4];
    if (sc_tok_encode(&app.tok, "<|im_end|>", 10U, im_tok, 4U, true) == 1) {
        app.im_end_id = im_tok[0];
    }

    app.logits_buf = (float *)malloc((size_t)hp->vocab_size * sizeof(float));
    app.h_buf      = (float *)malloc((size_t)hp->hc_count * hp->hidden_size * sizeof(float));

    if (app.eos_id >= 0) scfg.asd_protected[scfg.n_asd_protected++] = app.eos_id;
    if (app.im_end_id >= 0 && app.im_end_id != app.eos_id) {
        scfg.asd_protected[scfg.n_asd_protected++] = app.im_end_id;
    }

    sc_spec_backend_t sb = {
        .ctx                  = app.eng,
        .vocab_size           = hp->vocab_size,
        .h_dim                = hp->hc_count * hp->hidden_size,
        .snap                 = NULL,
        .forward_batch        = vk_fb,
        .mtp_step             = sc_engine_has_mtp(app.eng) ? vk_mtp : NULL,
        .state_capture        = NULL,
        .state_restore        = vk_restore_pre,
        .state_truncate       = vk_trunc,
        .forward_batch_greedy        = vk_fb_greedy,
        .mtp_step_greedy             = sc_engine_has_mtp(app.eng) ? vk_mtp_greedy : NULL,
        .forward_batch_greedy_regret = vk_fb_greedy_regret,
        .forward_batch_greedy_top3   = vk_fb_greedy_top3,
        .mtp_step_greedy_top3        = sc_engine_has_mtp(app.eng) ? vk_mtp_greedy_top3 : NULL,
        .mtp_step_greedy_top3_margin = sc_engine_has_mtp(app.eng) ? vk_mtp_greedy_top3_margin : NULL,
        .self_draft_cache_only       = vk_self_draft_cache_only,
        .forward_batch_topk          = vk_fb_topk,
        .mtp_step_topk               = sc_engine_has_mtp(app.eng) ? vk_mtp_topk : NULL,
        .self_draft_cache_only_topk  = vk_self_draft_cache_only_topk,
        .draft_miss_risk             = vk_draft_miss_risk,
        .dflash2_draft_block         = sc_engine_has_dflash2(app.eng) ? vk_df2_draft_block : NULL,
        .dflash2_draft_block_sp      = sc_engine_has_dflash2(app.eng) ? vk_df2_draft_block_sp : NULL,
        .dflash2_commit              = sc_engine_has_dflash2(app.eng) ? vk_df2_commit : NULL,
        .dflash2_govern              = sc_engine_has_dflash2(app.eng) ? vk_df2_govern : NULL,
        .dflash2_outcome             = sc_engine_has_dflash2(app.eng) ? vk_df2_outcome : NULL,
        .dflash2_select_k            = sc_engine_has_dflash2(app.eng) ? vk_df2_select_k : NULL,
        .dflash2_draft_tree          = sc_engine_has_dflash2(app.eng) ? vk_df2_draft_tree : NULL,
        .dflash2_draft_tree_sp       = sc_engine_has_dflash2(app.eng) ? vk_df2_draft_tree_sp : NULL,
        .forward_tree_greedy_top3    = sc_engine_has_dflash2(app.eng) ? vk_forward_tree_greedy_top3 : NULL,
        .forward_tree_topk           = sc_engine_has_dflash2(app.eng) ? vk_forward_tree_topk : NULL,
        .commit_tree_path            = sc_engine_has_dflash2(app.eng) ? vk_commit_tree_path : NULL,
        .burst_verify                = vk_burst_verify
    };
    if (sc_spec_create(&app.spec, &sb, &scfg) != 0) {
        fprintf(stderr, "[scoria] sc_spec_create failed\n");
        goto cleanup;
    }
    if (pld_cache_path) {
        int n_ld = sc_spec_pld_cache_load(app.spec, pld_cache_path);
        if (n_ld >= 0) {
            fprintf(stderr, "[scoria] loaded %d PLD corpus n-grams from %s\n", n_ld, pld_cache_path);
        }
    }

    if (eval_ppl_path) {
        if (run_eval_ppl(&app, eval_ppl_path, eval_max_tok, eval_kl_save, eval_kl_ref, eval_json_path) != 0) {
            goto cleanup;
        }
    } else if (dump_df2_out && dump_df2_corpus) {
        if (run_dump_df2_taps(&app, dump_df2_corpus, dump_df2_out, dump_df2_max_tok) != 0) {
            goto cleanup;
        }
    } else if (dump_df2_topk_out && dump_df2_scdt_in) {
        if (run_dump_df2_topk(&app, dump_df2_scdt_in, dump_df2_topk_out, dump_df2_k, dump_df2_max_tok) != 0) {
            goto cleanup;
        }
    } else if (serve_port > 0) {
        sc_http_config_t hcfg = {
            .bind_addr          = bind_host,
            .port               = serve_port,
            .model_name         = SC_HTTP_DEFAULT_MODEL,
            .prefix_cache_slots       = prefix_slots,
            .default_max_tokens       = max_tok,
            .default_repeat_penalty   = sp.repeat_penalty,
            .default_presence_penalty = sp.presence_penalty,
            .eos_token_id             = app.im_end_id >= 0 ? app.im_end_id : app.eos_id,
            .no_think           = no_think,
            .external_stop_flag = &g_stop_flag
        };
        sc_http_engine_cb_t hcb = {
            .ctx          = &app,
            .on_encode    = http_cb_encode,
            .on_decode    = http_cb_decode,
            .on_generate  = http_cb_generate,
            .on_snap_free = http_cb_snap_free
        };
        sc_http_server_t *srv = NULL;
        if (sc_http_server_create(&srv, &hcfg, &hcb) != 0) {
            fprintf(stderr, "[scoria] sc_http_server_create failed on %s:%u\n", bind_host, serve_port);
            goto cleanup;
        }
        fprintf(stderr, "[scoria] OpenAI HTTP/SSE server listening on http://%s:%u/v1/chat/completions\n",
                bind_host, sc_http_server_port(srv));
        sc_http_server_run(srv);
        sc_http_server_destroy(srv);
    } else if (interactive || !prompt) {
        SetConsoleOutputCP(CP_UTF8);
        SetConsoleCP(CP_UTF8);
        if (!max_tok_set) max_tok = 2048;
        const uint32_t eff_ctx  = ecfg.max_ctx ? ecfg.max_ctx : (ecfg.kv_f16 ? 8192U : 16384U);
        const size_t   hist_cap = (size_t)eff_ctx + 64U;
        int32_t       *hist     = (int32_t *)malloc(hist_cap * sizeof(int32_t));
        size_t         hist_len = 0U;
        const size_t   line_cap = 65536U;
        char          *line     = (char *)malloc(line_cap);
        sc_think_ui_t  tui;
        think_ui_init(&tui);

        ui_print_banner(&tui, eff_ctx, scfg.max_draft_k, scfg.enable_prompt_lookup ? 1 : 0,
                        max_tok, no_think, think_budget);
        sc_engine_reset_state(app.eng);

        for (;;) {
            g_stop_flag = 0;
            if (!tui_read_line(&tui, line, line_cap)) break;
            size_t llen = strlen(line);
            while (llen > 0U && (line[llen - 1U] == '\n' || line[llen - 1U] == '\r')) line[--llen] = '\0';
            if (llen == 0U) continue;
            if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
            if (strcmp(line, "/v") == 0 || strcmp(line, "/view") == 0 ||
                strcmp(line, "/thought") == 0 || strcmp(line, "/thoughts") == 0) {
                ui_open_thought_overlay(&tui);
                continue;
            }
            if (strncmp(line, "/copy", 5) == 0 && (line[5] == '\0' || line[5] == ' ')) {
                const char *arg = (line[5] == ' ') ? (line + 6) : "";
                while (*arg == ' ') arg++;
                bool ok = false;
                size_t copied_bytes = 0U;
                if (strcmp(arg, "think") == 0 || strcmp(arg, "thought") == 0) {
                    if (tui.thought_len > 0U && tui.thought_buf) {
                        ok = ui_copy_text_clipboard(tui.thought_buf);
                        copied_bytes = tui.thought_len;
                    }
                } else if (strcmp(arg, "all") == 0) {
                    size_t tot = tui.thought_len + tui.answer_len + 32U;
                    char *tmp = (char *)malloc(tot);
                    if (tmp) {
                        int wn = 0;
                        if (tui.thought_len > 0U && tui.thought_buf && tui.answer_len > 0U && tui.answer_buf) {
                            wn = snprintf(tmp, tot, "<think>\n%s\n</think>\n\n%s", tui.thought_buf, tui.answer_buf);
                        } else if (tui.answer_len > 0U && tui.answer_buf) {
                            wn = snprintf(tmp, tot, "%s", tui.answer_buf);
                        } else if (tui.thought_len > 0U && tui.thought_buf) {
                            wn = snprintf(tmp, tot, "%s", tui.thought_buf);
                        }
                        if (wn > 0) {
                            ok = ui_copy_text_clipboard(tmp);
                            copied_bytes = (size_t)wn;
                        }
                        free(tmp);
                    }
                } else if (tui.answer_len > 0U && tui.answer_buf) {
                    ok = ui_copy_text_clipboard(tui.answer_buf);
                    copied_bytes = tui.answer_len;
                }
                if (ok) {
                    printf(tui.use_ansi ? "  \x1b[38;2;52;211;153m\xe2\x9c\x93\x1b[0m \x1b[38;2;148;163;184mCopied %zu chars to clipboard.\x1b[0m\n"
                                        : "[scoria] Copied %zu chars to clipboard.\n", copied_bytes);
                } else {
                    printf(tui.use_ansi ? "  \x1b[38;2;251;191;36m!\x1b[0m \x1b[38;2;148;163;184mBelum ada output / gagal akses clipboard.\x1b[0m\n"
                                        : "[scoria] Tidak ada output / clipboard gagal.\n");
                }
                continue;
            }
            if (strncmp(line, "/save", 5) == 0 && (line[5] == '\0' || line[5] == ' ')) {
                const char *fpath = (line[5] == ' ') ? (line + 6) : "scoria_last.md";
                while (*fpath == ' ') fpath++;
                if (!fpath[0]) fpath = "scoria_last.md";
                if (tui.answer_len == 0U && tui.thought_len == 0U) {
                    printf("  [scoria] Belum ada output untuk disimpan.\n");
                    continue;
                }
                FILE *fp = fopen(fpath, "wb");
                if (!fp) {
                    printf("  [scoria] Gagal membuka '%s'.\n", fpath);
                } else {
                    if (tui.thought_len > 0U && tui.thought_buf) {
                        fprintf(fp, "<think>\n%s\n</think>\n\n", tui.thought_buf);
                    }
                    if (tui.answer_len > 0U && tui.answer_buf) {
                        fwrite(tui.answer_buf, 1U, tui.answer_len, fp);
                    }
                    fclose(fp);
                    printf(tui.use_ansi ? "  \x1b[38;2;52;211;153m\xe2\x9c\x93\x1b[0m \x1b[38;2;148;163;184mSaved to %s\x1b[0m\n"
                                        : "[scoria] Saved to %s\n", fpath);
                }
                continue;
            }
            if (strcmp(line, "/think") == 0) {
                no_think = !no_think;
                if (tui.use_ansi) {
                    printf("  \x1b[38;2;56;189;248m\xe2\x9c\xa6\x1b[0m \x1b[38;2;148;163;184mThinking mode:\x1b[0m %s\n",
                           no_think ? "\x1b[38;2;251;191;36mOFF (direct)\x1b[0m" : "\x1b[38;2;52;211;153mON\x1b[0m");
                } else {
                    fprintf(stderr, "[scoria] thinking mode: %s\n", no_think ? "OFF (direct answer)" : "ON");
                }
                continue;
            }
            if (strncmp(line, "/budget", 7) == 0 && (line[7] == '\0' || line[7] == ' ')) {
                if (line[7] == ' ') {
                    int32_t nb = (int32_t)strtol(line + 8, NULL, 10);
                    think_budget = (nb > 0) ? nb : 0;
                }
                if (tui.use_ansi) {
                    printf("  \x1b[38;2;56;189;248m\xe2\x9c\xa6\x1b[0m \x1b[38;2;148;163;184mThink budget:\x1b[0m \x1b[38;2;241;245;249m%d tok\x1b[0m\n",
                           think_budget);
                } else {
                    fprintf(stderr, "[scoria] think budget: %d token (0 = unlimited)\n", think_budget);
                }
                continue;
            }
            if (strcmp(line, "/reset") == 0 || strcmp(line, "/clear") == 0) {
                sc_engine_reset_state(app.eng);
                hist_len = 0U;
                tui.thought_len = 0U;
                tui.answer_len  = 0U;
                tui.has_stats   = false;
                if (tui.use_ansi) {
                    printf("  \x1b[38;2;56;189;248m\xe2\x9c\xa6\x1b[0m \x1b[38;2;148;163;184mConversation reset.\x1b[0m\n");
                } else {
                    fprintf(stderr, "[scoria] conversation cleared.\n");
                }
                continue;
            }

            const char *asst_open = no_think ? "<|im_start|>assistant\n<think></think>"
                                             : "<|im_start|>assistant\n<think>";
            size_t msg_cap = llen + 160U;
            char  *msg_buf = (char *)malloc(msg_cap);
            if (hist_len == 0U) {
                snprintf(msg_buf, msg_cap, "<|im_start|>user\n%s<|im_end|>\n%s", line, asst_open);
            } else {
                snprintf(msg_buf, msg_cap, "\n<|im_start|>user\n%s<|im_end|>\n%s", line, asst_open);
            }
            int need_ids = sc_tok_encode(&app.tok, msg_buf, strlen(msg_buf), NULL, 0U, true);
            if (need_ids < 0) need_ids = -need_ids;
            if (hist_len + (size_t)need_ids + 512U >= hist_cap) {
                fprintf(stderr, "[scoria] context limit reached, resetting conversation.\n");
                sc_engine_reset_state(app.eng);
                hist_len = 0U;
                snprintf(msg_buf, msg_cap, "<|im_start|>user\n%s<|im_end|>\n%s", line, asst_open);
            }
            int n_new = sc_tok_encode(&app.tok, msg_buf, strlen(msg_buf),
                                      hist + hist_len, hist_cap - hist_len, true);
            free(msg_buf);
            if (n_new <= 0) { fprintf(stderr, "[scoria] encode failed\n"); continue; }
            hist_len += (size_t)n_new;

            uint32_t live_pos = sc_engine_pos(app.eng);
            if (live_pos > (uint32_t)hist_len) {
                sc_engine_reset_state(app.eng);
                live_pos = 0U;
            }
            if (live_pos == 0U && app.prefix_cache_path && hist_len > 1U) {
                uint32_t restored = 0U;
                LARGE_INTEGER pc_f, pc_t0, pc_t1;
                QueryPerformanceFrequency(&pc_f);
                QueryPerformanceCounter(&pc_t0);
                if (sc_engine_prefix_load_file(app.eng, app.prefix_cache_path,
                                               hist, (uint32_t)hist_len, &restored) == 0 &&
                    restored > 0U && restored < hist_len) {
                    live_pos = restored;
                    QueryPerformanceCounter(&pc_t1);
                    double ms = 1000.0 * (double)(pc_t1.QuadPart - pc_t0.QuadPart) / (double)pc_f.QuadPart;
                    fprintf(stderr, "[scoria prefix] restored %u/%zu tok from %s (%.1f ms)\n",
                            restored, hist_len, app.prefix_cache_path, ms);
                }
            }
            size_t delta = hist_len - (size_t)live_pos;
            if (delta > 1U) {
                if (sc_engine_prefill(app.eng, hist + live_pos, (uint32_t)(delta - 1U), NULL, NULL) != 0) {
                    fprintf(stderr, "[scoria] prefill error\n");
                    break;
                }
                if (app.prefix_cache_path && delta > 16U) {
                    (void)sc_engine_prefix_save_file(app.eng, app.prefix_cache_path);
                }
            }
            if (sc_engine_prefill(app.eng, &hist[hist_len - 1U], 1U, app.logits_buf, app.h_buf) != 0) {
                fprintf(stderr, "[scoria] prefill tail error\n");
                break;
            }
            if (sc_spec_reset(app.spec, hist, hist_len, sc_engine_pos(app.eng), app.h_buf) != 0) {
                fprintf(stderr, "[scoria] spec reset error\n");
                break;
            }

            LARGE_INTEGER qf, qt0, qt1;
            QueryPerformanceFrequency(&qf);
            QueryPerformanceCounter(&qt0);

            int32_t turn_max = max_tok;
            size_t ctx_room = ((size_t)eff_ctx > hist_len) ? ((size_t)eff_ctx - hist_len) : 0U;
            if ((size_t)turn_max > ctx_room) turn_max = (int32_t)ctx_room;

            think_ui_begin_turn(&tui, no_think);
            int32_t cur_tok = sc_spec_sample_logits(app.spec, app.logits_buf, &sp);
            int32_t emitted = 0;
            bool hit_stop   = false;
            if (turn_max > 0) {
                if (is_stop_tok(&app, cur_tok)) {
                    hit_stop = true;
                    if (hist_len < hist_cap) hist[hist_len++] = cur_tok;
                } else {
                    think_ui_feed_tok(&tui, &app, cur_tok);
                    if (hist_len < hist_cap) hist[hist_len++] = cur_tok;
                    emitted++;
                }
            }
            int32_t step_out[SC_BURST_MAX_K + 1U];
            sc_spec_step_info_t sinfo;
            while (!hit_stop && emitted < turn_max && !g_stop_flag) {
                think_ui_poll_key(&tui);
                int n_em = sc_spec_burst_step(app.spec, cur_tok, &sp, step_out, SC_BURST_MAX_K + 1U, &sinfo);
                if (n_em == 0) n_em = sc_spec_step(app.spec, cur_tok, &sp, step_out, &sinfo);
                if (n_em <= 0) { fprintf(stderr, "\n[scoria] decode error: %d\n", n_em); break; }
                for (int j = 0; j < n_em && emitted < turn_max; ++j) {
                    int32_t tid = step_out[j];
                    if (is_stop_tok(&app, tid)) {
                        hit_stop = true;
                        if (hist_len < hist_cap) hist[hist_len++] = tid;
                        break;
                    }
                    think_ui_feed_tok(&tui, &app, tid);
                    if (hist_len < hist_cap) hist[hist_len++] = tid;
                    emitted++;
                }
                if (hit_stop) break;
                cur_tok = step_out[n_em - 1];
                if (think_budget > 0 && tui.stage == SC_UI_THINK &&
                    tui.thought_toks >= (uint32_t)think_budget &&
                    emitted < turn_max && !g_stop_flag) {
                    int32_t close_ids[16];
                    int n_close = 0;
                    int32_t next_tok = 0;
                    if (force_close_think_seq(&app, hist, &hist_len, hist_cap, &sp,
                                              close_ids, &n_close, &next_tok) != 0) {
                        fprintf(stderr, "\n[scoria] think-close sync error\n");
                        break;
                    }
                    think_ui_force_close(&tui);
                    cur_tok = next_tok;
                    if (is_stop_tok(&app, cur_tok)) {
                        hit_stop = true;
                        if (hist_len < hist_cap) hist[hist_len++] = cur_tok;
                    } else {
                        think_ui_feed_tok(&tui, &app, cur_tok);
                        if (hist_len < hist_cap) hist[hist_len++] = cur_tok;
                        emitted++;
                    }
                }
            }
            think_ui_end_turn(&tui);
            if (!hit_stop && app.im_end_id >= 0 && hist_len < hist_cap) {
                hist[hist_len++] = app.im_end_id;
            }
            if (sc_engine_pos(app.eng) > (uint32_t)hist_len) {
                if (!sc_engine_has_checkpoint(app.eng, (uint32_t)hist_len) ||
                    sc_engine_state_truncate(app.eng, (uint32_t)hist_len) != 0) {
                    sc_engine_reset_state(app.eng);
                }
            }
            QueryPerformanceCounter(&qt1);
            double secs = (double)(qt1.QuadPart - qt0.QuadPart) / (double)(qf.QuadPart ? qf.QuadPart : 1LL);
            think_ui_set_turn_stats(&tui, emitted, secs > 1e-6 ? (double)emitted / secs : 0.0,
                                    hist_len, eff_ctx);
        }
        think_ui_free(&tui);
        free(line);
        free(hist);
        sc_engine_print_telemetry(app.eng, stderr);
        print_spec_stats(app.spec, &scfg, stderr);
    } else {
        if (!prompt) prompt = "Hello! Explain Vulkan buffer device addresses in one sentence.";
        char *chat_buf = NULL;
        const char *text_in = prompt;
        if (wrap_chat) {
            const char *asst_open = no_think ? "<|im_start|>assistant\n<think></think>"
                                             : "<|im_start|>assistant\n<think>";
            size_t need = strlen(prompt) + 160U;
            chat_buf = (char *)malloc(need);
            snprintf(chat_buf, need, "<|im_start|>user\n%s<|im_end|>\n%s", prompt, asst_open);
            text_in = chat_buf;
        }
        size_t text_len = strlen(text_in);
        int need_ids = sc_tok_encode(&app.tok, text_in, text_len, NULL, 0U, true);
        if (need_ids < 0) need_ids = -need_ids;
        int32_t *pids = (int32_t *)malloc((size_t)(need_ids + 4) * sizeof(int32_t));
        int n_ids = sc_tok_encode(&app.tok, text_in, text_len, pids, (size_t)(need_ids + 4), true);
        free(chat_buf);
        if (n_ids <= 0) {
            fprintf(stderr, "[scoria] failed to encode prompt\n");
            free(pids);
            goto cleanup;
        }

        fprintf(stderr, "[scoria] prompt=%d tok, max_gen=%d, mtp_k=%u, df2_k=%u, pld=%d, stree=%d, asd=%.2f, markov=%d\n",
                n_ids, max_tok, scfg.max_draft_k, scfg.dflash2_max_k, scfg.enable_prompt_lookup ? 1 : 0,
                scfg.enable_suffix_tree ? 1 : 0, scfg.asd_regret_thresh,
                ecfg.prefetch_markov ? 1 : 0);
        int rc = run_generation(&app, pids, (size_t)n_ids, max_tok, &sp,
                                0U, NULL, cli_emit_stdout, &app, NULL, NULL);
        printf("\n");
        free(pids);
        if (rc != 0) fprintf(stderr, "[scoria] generation error: %d\n", rc);

        sc_engine_print_telemetry(app.eng, stderr);
        print_spec_stats(app.spec, &scfg, stderr);
    }

cleanup:
    if (pld_cache_path && app.spec) {
        int n_saved = sc_spec_pld_cache_save(app.spec, pld_cache_path);
        if (n_saved >= 0) {
            fprintf(stderr, "[scoria] saved %d PLD corpus n-grams to %s\n", n_saved, pld_cache_path);
        }
    }
    if (save_hot_path && app.eng) {
        sc_engine_save_hot_cache(app.eng, save_hot_path);
    }
    if (ecfg.reap_calib_path && app.eng) {
        if (sc_engine_save_reap_calib(app.eng, ecfg.reap_calib_path) == 0) {
            sc_reap_calib_file_t *rcf = (sc_reap_calib_file_t *)malloc(sizeof(sc_reap_calib_file_t));
            if (rcf && sc_reap_calib_load(ecfg.reap_calib_path, rcf) == 0) {
                fprintf(stderr, "[scoria] saved REAP calibration -> %s\n", ecfg.reap_calib_path);
                sc_reap_calib_summarize(rcf, stderr);
            }
            free(rcf);
        } else {
            fprintf(stderr, "[scoria] failed saving REAP calibration -> %s\n", ecfg.reap_calib_path);
        }
    }
    sc_spec_free(app.spec);
    free(app.logits_buf);
    free(app.h_buf);
    sc_engine_destroy(app.eng);
    sc_tok_free(&app.tok);
    return 0;
}
