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
    if (prefix_hit_len > 0 && prefix_hit_len < n_prompt && prefix_snap != NULL) {
        if (sc_engine_state_snap_restore(app->eng, (const sc_engine_state_snap_t *)prefix_snap) != 0) {
            sc_engine_reset_state(app->eng);
            prefix_hit_len = 0;
        }
    } else {
        sc_engine_reset_state(app->eng);
        prefix_hit_len = 0;
    }

    if (n_prompt > 1U) {
        const size_t snap_len = n_prompt - 1U;
        if (snap_len > prefix_hit_len) {
            size_t done = 0U;
            const size_t todo = snap_len - prefix_hit_len;
            bool aborted = false;
            LARGE_INTEGER pf_freq, pf_t0, pf_now;
            QueryPerformanceFrequency(&pf_freq);
            QueryPerformanceCounter(&pf_t0);
            if (todo >= 256U) {
                fprintf(stderr, "[scoria prefill] start: prompt=%zu cached=%zu to_prefill=%zu (P=512 chunks)\n",
                        n_prompt, prefix_hit_len, todo);
            }
            while (done < todo) {
                if (g_stop_flag || (emit && !emit(emit_ctx, -1, NULL, 0))) {
                    aborted = true;
                    break;
                }
                size_t chunk = todo - done;
                if (chunk > 512U) chunk = 512U;
                if (sc_engine_prefill(app->eng, prompt_tokens + prefix_hit_len + done,
                                      (uint32_t)chunk, NULL, NULL) != 0) {
                    return -3;
                }
                done += chunk;
                if (todo >= 256U) {
                    QueryPerformanceCounter(&pf_now);
                    double sec = (double)(pf_now.QuadPart - pf_t0.QuadPart) / (double)pf_freq.QuadPart;
                    fprintf(stderr, "\r[scoria prefill] %zu/%zu tok (%.1f tok/s, %.1fs)...   ",
                            done, todo, sec > 0.0 ? (double)done / sec : 0.0, sec);
                }
            }
            if (todo >= 256U) fprintf(stderr, "%s\n", aborted ? "[aborted]" : "[done]");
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

    int32_t step_out[SC_SPEC_MAX_K + 1U];
    sc_spec_step_info_t sinfo;
    while (emitted < max_tokens && !g_stop_flag) {
        int n_em = sc_spec_step(app->spec, cur_tok, sp, step_out, &sinfo);
        if (n_em <= 0) { rc = -5; break; }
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
    bool   in_heading;
    bool   in_bold;
    bool   in_italic;
    bool   in_inline_code;
    char   line_head[8];
    size_t line_head_len;
    char   fence_lang[32];
    size_t fence_lang_len;
    char   word[256];
    size_t word_len;
} sc_md_stream_t;

#define SC_UI_HIST_MAX 32

typedef struct {
    sc_think_stage_t stage;
    bool             live_show;
    bool             expanded;
    bool             use_ansi;
    bool             is_tty_in;
    bool             raw_in_set;
    DWORD            raw_in_mode;
    HANDLE           h_out;
    HANDLE           h_in;
    DWORD            orig_out_mode;
    DWORD            orig_in_mode;
    SHORT            turn_start_row;
    bool             can_redraw;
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

static SHORT ui_cursor_y(const sc_think_ui_t *ui) {
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (ui && ui->h_out != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(ui->h_out, &csbi)) {
        return csbi.dwCursorPosition.Y;
    }
    return -1;
}

static bool ui_can_redraw_safely(const sc_think_ui_t *ui) {
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if (!ui || !ui->use_ansi || !ui->can_redraw || ui->turn_start_row < 0 ||
        ui->h_out == INVALID_HANDLE_VALUE) {
        return false;
    }
    if (!GetConsoleScreenBufferInfo(ui->h_out, &csbi)) return false;
    return (ui->turn_start_row >= csbi.srWindow.Top) &&
           (csbi.dwCursorPosition.Y >= ui->turn_start_row) &&
           (csbi.dwCursorPosition.Y <= csbi.srWindow.Bottom);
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

static void think_ui_free(sc_think_ui_t *ui) {
    if (ui->raw_in_set && ui->h_in != INVALID_HANDLE_VALUE) {
        SetConsoleMode(ui->h_in, ui->orig_in_mode);
        ui->raw_in_set = false;
    }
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

static void md_stream_init(sc_md_stream_t *m, const sc_think_ui_t *ui, bool is_think) {
    memset(m, 0, sizeof(*m));
    m->use_ansi      = ui->use_ansi;
    m->is_think      = is_think;
    int cols         = ui_term_cols(ui);
    m->code_max_w    = (cols > 6) ? (cols - 4) : 72;
    m->max_w         = (cols > 8) ? (cols - 6) : 64;
    if (m->max_w > 120) m->max_w = 120;
    m->indent        = is_think ? 4 : 2;
    m->at_line_start = true;
}

static void md_apply_style(const sc_md_stream_t *m) {
    if (!m->use_ansi) return;
    fputs("\x1b[0m", stdout);
    if (m->in_code_block) {
        fputs("\x1b[38;2;165;243;252m", stdout);
        return;
    }
    if (m->in_heading) {
        fputs("\x1b[1;38;2;56;189;248m", stdout);
        return;
    }
    if (m->in_inline_code) {
        fputs("\x1b[38;2;125;211;252m", stdout);
    } else if (m->is_think) {
        fputs("\x1b[38;2;156;163;175m", stdout);
    } else {
        fputs("\x1b[38;2;241;245;249m", stdout);
    }
    if (m->in_bold) fputs("\x1b[1m", stdout);
    if (m->in_italic) fputs("\x1b[3m", stdout);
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
        uint8_t b = (uint8_t)s[i];
        if (b < 0x80U) {
            vis++;
            i++;
        } else if ((b & 0xE0U) == 0xC0U) {
            vis++;
            i += 2U;
        } else if ((b & 0xF0U) == 0xE0U) {
            uint32_t cp = (uint32_t)(b & 0x0FU) << 12U;
            if (i + 1U < n) cp |= (uint32_t)(s[i + 1U] & 0x3FU) << 6U;
            if (i + 2U < n) cp |= (uint32_t)(s[i + 2U] & 0x3FU);
            vis += (cp >= 0x2E80U && cp <= 0x9FFFU) || (cp >= 0xF900U && cp <= 0xFAFFU) ? 2 : 1;
            i += 3U;
        } else if ((b & 0xF8U) == 0xF0U) {
            vis += 2;
            i += 4U;
        } else {
            i++;
        }
    }
    return vis;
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

    /* Strip inline **bold**, *italic*, `code` markers per word for clean rendering & exact wrapping */
    char   out[512];
    size_t out_n = 0U;
    bool   next_bold   = m->in_bold;
    bool   next_italic = m->in_italic;
    bool   next_code   = m->in_inline_code;
    bool   open_bold_now   = false;
    bool   open_italic_now = false;
    bool   open_code_now   = false;
    bool   close_bold_end   = false;
    bool   close_italic_end = false;
    bool   close_code_end   = false;

    const char *w = m->word;
    size_t      n = m->word_len;
    size_t      l = 0U, r = n;

    if (n > 2U && w[0] == '*' && w[1] == '*') {
        l += 2U;
        if (!next_bold) { next_bold = true; open_bold_now = true; }
    } else if (n > 1U && w[0] == '*' && w[1] != '*') {
        l += 1U;
        if (!next_italic) { next_italic = true; open_italic_now = true; }
    }
    if (r > l + 1U && w[l] == '`' && w[l + 1U] != '`') {
        l += 1U;
        if (!next_code) { next_code = true; open_code_now = true; }
    }

    /* Trim trailing punctuation before checking closing markers like *other.* or **bold**: */
    size_t trail_r = r;
    while (trail_r > l + 1U && (w[trail_r - 1U] == ',' || w[trail_r - 1U] == '.' ||
           w[trail_r - 1U] == ':' || w[trail_r - 1U] == ';' || w[trail_r - 1U] == ')' ||
           w[trail_r - 1U] == '!' || w[trail_r - 1U] == '?')) {
        if (w[trail_r - 2U] == '*' || w[trail_r - 2U] == '`') break;
        trail_r--;
    }
    size_t punct_n = r - trail_r;
    if (trail_r > l + 1U && w[trail_r - 1U] == '`' && w[trail_r - 2U] != '`') {
        trail_r--;
        if (next_code) close_code_end = true;
    }
    if (trail_r > l + 2U && w[trail_r - 1U] == '*' && w[trail_r - 2U] == '*') {
        trail_r -= 2U;
        if (next_bold) close_bold_end = true;
    } else if (trail_r > l + 1U && w[trail_r - 1U] == '*' && w[trail_r - 2U] != '*') {
        trail_r--;
        if (next_italic) close_italic_end = true;
    }

    if (trail_r > l && trail_r - l < sizeof(out) - 32U) {
        memcpy(out, w + l, trail_r - l);
        out_n = trail_r - l;
    } else {
        out_n = (n < sizeof(out) - 1U) ? n : (sizeof(out) - 1U);
        memcpy(out, w, out_n);
        punct_n = 0U;
        open_bold_now = open_italic_now = open_code_now = false;
        close_bold_end = close_italic_end = close_code_end = false;
    }

    int vis = md_utf8_vis_len(out, out_n) + md_utf8_vis_len(w + r - punct_n, punct_n);
    if (m->col > m->indent && m->col + vis > m->max_w) {
        fputs("\x1b[0m\n", stdout);
        m->at_line_start = true;
        m->col = 0;
        md_emit_line_prefix(m);
    }

    if (open_bold_now)   { m->in_bold = true; md_apply_style(m); }
    if (open_italic_now) { m->in_italic = true; md_apply_style(m); }
    if (open_code_now)   { m->in_inline_code = true; md_apply_style(m); }

    fwrite(out, 1U, out_n, stdout);

    if (close_code_end)   { m->in_inline_code = false; md_apply_style(m); }
    if (close_italic_end) { m->in_italic = false; md_apply_style(m); }
    if (close_bold_end)   { m->in_bold = false; md_apply_style(m); }

    if (punct_n > 0U) fwrite(w + r - punct_n, 1U, punct_n, stdout);
    m->col += vis;
    m->word_len = 0U;
}

static void md_stream_feed(sc_md_stream_t *m, const char *s, size_t n) {
    if (!m->use_ansi) {
        fwrite(s, 1U, n, stdout);
        return;
    }
    for (size_t i = 0U; i < n; ++i) {
        char c = s[i];
        if (c == '\r') continue;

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
            if (m->at_line_start && m->line_head_len > 0U) {
                if (m->line_head_len == 3U && memcmp(m->line_head, "---", 3U) == 0 && !m->in_code_block) {
                    ui_print_rule(m->max_w + 2, "\x1b[38;2;71;85;105m");
                    m->line_head_len = 0U;
                    m->at_line_start = true;
                    m->col = 0;
                    continue;
                }
                md_emit_line_prefix(m);
                fwrite(m->line_head, 1U, m->line_head_len, stdout);
                m->col += (int)m->line_head_len;
                m->line_head_len = 0U;
            }
            md_flush_word(m);
            m->in_bold = false;
            m->in_italic = false;
            m->in_inline_code = false;
            m->in_heading = false;
            if (!m->in_code_block) m->indent = m->is_think ? 4 : 2;
            fputs("\x1b[0m\n", stdout);
            m->at_line_start = true;
            m->col = 0;
            continue;
        }

        if (m->at_line_start) {
            if (m->line_head_len < 5U) {
                m->line_head[m->line_head_len++] = c;
                if (m->line_head_len == 3U && memcmp(m->line_head, "```", 3U) == 0) {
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
                    if (m->line_head_len == 2U && (memcmp(m->line_head, "- ", 2U) == 0 || memcmp(m->line_head, "* ", 2U) == 0)) {
                        m->indent = 4;
                        md_emit_line_prefix(m);
                        fputs("\x1b[38;2;251;146;60m\xe2\x80\xa2\x1b[0m ", stdout);
                        md_apply_style(m);
                        m->col = 4;
                        m->line_head_len = 0U;
                        continue;
                    }
                    if (c == ' ' && m->line_head_len >= 2U && m->line_head[0] == '#') {
                        bool all_hash = true;
                        for (size_t k = 0U; k < m->line_head_len - 1U; ++k) {
                            if (m->line_head[k] != '#') { all_hash = false; break; }
                        }
                        if (all_hash) {
                            m->in_heading = true;
                            m->indent = 2;
                            md_emit_line_prefix(m);
                            m->line_head_len = 0U;
                            continue;
                        }
                    }
                    if ((c == '#' || c == '-' || c == '*') && m->line_head_len < 4U) {
                        continue;
                    }
                }
                /* Flush unmatched line_head */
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
                continue;
            }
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
    if (m->use_ansi && m->at_line_start && m->line_head_len > 0U) {
        md_emit_line_prefix(m);
        fwrite(m->line_head, 1U, m->line_head_len, stdout);
        m->col += (int)m->line_head_len;
        m->line_head_len = 0U;
    }
    md_flush_word(m);
    if (m->use_ansi && m->in_code_block) {
        printf("\x1b[0m\n  \x1b[38;2;71;85;105m\xe2\x94\x94\xe2\x94\x80\x1b[0m");
        m->in_code_block = false;
    }
    if (m->use_ansi) fputs("\x1b[0m", stdout);
}

static void think_ui_draw_status(sc_think_ui_t *ui, bool force) {
    if (!ui->use_ansi || ui->live_show) return;
    ULONGLONG now = GetTickCount64();
    if (!force && (now - ui->last_draw_ms) < 90ULL) return;
    ui->last_draw_ms = now;
    LARGE_INTEGER t1;
    QueryPerformanceCounter(&t1);
    double secs = (double)(t1.QuadPart - ui->t_think0.QuadPart) /
                  (double)(ui->freq.QuadPart ? ui->freq.QuadPart : 1LL);
    static const char *const spin[8] = {
        "\xe2\xa0\x8b", "\xe2\xa0\x99", "\xe2\xa0\xb9", "\xe2\xa0\xb8",
        "\xe2\xa0\xbc", "\xe2\xa0\xb4", "\xe2\xa0\xa6", "\xe2\xa0\xa7"
    };
    const char *sp = spin[(ui->thought_toks >> 1U) & 7U];
    printf("\r\x1b[2K  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[38;2;56;189;248m%s Thinking\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 %u tok \xc2\xb7 %.1fs\x1b[0m  \x1b[38;2;100;116;139m[T peek \xc2\xb7 Esc stop]\x1b[0m",
           sp, ui->thought_toks, secs);
    fflush(stdout);
}

static void ui_draw_live_expanded_hdr(sc_think_ui_t *ui) {
    if (ui->use_ansi) {
        if (ui_can_redraw_safely(ui)) {
            ui_clear_from_row(ui, ui->turn_start_row);
        } else {
            printf("\r\x1b[2K\n");
        }
        printf("  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[1;38;2;56;189;248m\xe2\x97\x88 Thinking\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 live\x1b[0m  \x1b[48;2;30;41;59;1;38;2;251;191;36m T hide \xc2\xb7 Esc stop \x1b[0m\n");
    } else {
        printf("\n--- [Thinking] ---\n");
    }
    md_stream_init(&ui->md, ui, true);
    size_t hold = think_suffix_partial_close(ui->thought_buf, ui->thought_len);
    size_t safe_len = ui->thought_len - hold;
    if (safe_len > 0U) md_stream_feed(&ui->md, ui->thought_buf, safe_len);
    ui->printed_len = safe_len;
    fflush(stdout);
}

static void ui_toggle_live(sc_think_ui_t *ui) {
    ui->live_show = !ui->live_show;
    if (ui->live_show) {
        ui_draw_live_expanded_hdr(ui);
    } else {
        if (ui->use_ansi && ui_can_redraw_safely(ui)) {
            ui_clear_from_row(ui, ui->turn_start_row);
        } else {
            printf("\n");
        }
        think_ui_draw_status(ui, true);
    }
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
        if (ui->expanded) {
            printf("  \x1b[48;2;30;41;59;1;38;2;56;189;248m \xe2\x96\xbe Hide think \xc2\xb7 Tab /v \x1b[0m");
        } else {
            printf("  \x1b[48;2;30;41;59;1;38;2;251;191;36m \xe2\x96\xb8 Show think \xc2\xb7 Tab /v \x1b[0m");
        }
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

    if (ui->expanded && ui->thought_len > 0U && ui->thought_buf) {
        printf("  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[1;38;2;56;189;248m\xe2\x97\x88 Thinking\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 %s\x1b[0m  \x1b[48;2;30;41;59;1;38;2;56;189;248m \xe2\x96\xbe Hide \xc2\xb7 Tab /v \x1b[0m\n",
               meta);
        sc_md_stream_t tm;
        md_stream_init(&tm, ui, true);
        md_stream_feed(&tm, ui->thought_buf, ui->thought_len);
        md_stream_end(&tm);
        printf("\n  \x1b[38;2;100;116;139m\xe2\x95\xb5\x1b[0m\n");
    } else {
        printf("  \x1b[38;2;100;116;139m\xe2\x94\x82\x1b[0m \x1b[38;2;251;146;60m\xe2\x97\x88 Thought\x1b[0m \x1b[38;2;148;163;184m\xc2\xb7 %s\x1b[0m  \x1b[48;2;30;41;59;1;38;2;251;191;36m \xe2\x96\xb8 Show \xc2\xb7 Tab /v \x1b[0m\n",
               meta);
    }
}

static void ui_print_scoria_badge(const sc_think_ui_t *ui) {
    if (ui->use_ansi) {
        printf("\n  \x1b[1;38;2;56;189;248m\xe2\x97\x86 Scoria\x1b[0m\n");
    } else {
        fputs("Scoria> ", stdout);
    }
}

static void think_ui_print_full(const sc_think_ui_t *ui);

static void think_ui_redraw_turn(sc_think_ui_t *ui, const char *input_buf, size_t cur_byte, bool draw_prompt) {
    if (!ui->use_ansi) return;
    if (!ui_can_redraw_safely(ui)) {
        printf("\n");
        think_ui_print_full(ui);
    } else {
        ui_clear_from_row(ui, ui->turn_start_row);
        if (ui->thought_toks > 0U && ui->thought_len > 0U) {
            ui_render_thought_card(ui);
        }
        if (ui->answer_started) {
            ui_print_scoria_badge(ui);
            if (ui->answer_buf && ui->answer_len > 0U) {
                sc_md_stream_t am;
                md_stream_init(&am, ui, false);
                md_stream_feed(&am, ui->answer_buf, ui->answer_len);
                md_stream_end(&am);
            }
            putchar('\n');
        }
        ui_print_footer_bar(ui);
    }
    if (draw_prompt) {
        printf("\n  \x1b[1;38;2;52;211;153m\xe2\x94\x83\x1b[0m \x1b[1;38;2;226;232;240mYou \xe2\x80\xba \x1b[0m");
        if (input_buf) fwrite(input_buf, 1U, strlen(input_buf), stdout);
        if (input_buf) {
            size_t total_len = strlen(input_buf);
            if (cur_byte < total_len) {
                int back = md_utf8_vis_len(input_buf + cur_byte, total_len - cur_byte);
                if (back > 0) printf("\x1b[%dD", back);
            }
        }
    }
    fflush(stdout);
}

static void think_ui_begin_turn(sc_think_ui_t *ui, bool no_think) {
    ui->stage           = SC_UI_INIT;
    ui->live_show       = false;
    ui->expanded        = false;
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
    ui->turn_start_row = ui->use_ansi ? ui_cursor_y(ui) : -1;
    ui->can_redraw     = (ui->use_ansi && ui->turn_start_row >= 0);

    if (no_think) {
        ui->stage = SC_UI_ANSWER;
        ui->answer_started = true;
        ui_print_scoria_badge(ui);
        md_stream_init(&ui->md, ui, false);
        fflush(stdout);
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
    ui->expanded       = ui->live_show;

    while (close_pos > 0U && ui->thought_buf &&
           (ui->thought_buf[close_pos - 1U] == '\n' || ui->thought_buf[close_pos - 1U] == '\r')) {
        close_pos--;
    }
    ui->thought_len = close_pos;
    if (ui->thought_buf) ui->thought_buf[ui->thought_len] = '\0';

    if (ui->use_ansi) {
        if (!ui->live_show) {
            printf("\r\x1b[2K");
        } else if (ui_can_redraw_safely(ui)) {
            ui_clear_from_row(ui, ui->turn_start_row);
        } else {
            printf("\n  \x1b[38;2;100;116;139m\xe2\x95\xb5\x1b[0m\n");
        }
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
            if (ui->live_show) {
                ui_draw_live_expanded_hdr(ui);
            } else {
                think_ui_draw_status(ui, true);
            }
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

    if (ui->live_show) {
        size_t hold = think_suffix_partial_close(ui->thought_buf, ui->thought_len);
        size_t safe_len = ui->thought_len - hold;
        if (safe_len > ui->printed_len) {
            md_stream_feed(&ui->md, ui->thought_buf + ui->printed_len, safe_len - ui->printed_len);
            fflush(stdout);
            ui->printed_len = safe_len;
        }
    } else {
        think_ui_draw_status(ui, false);
    }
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
        ui->expanded        = ui->live_show;
        if (ui->use_ansi) {
            if (!ui->live_show) {
                printf("\r\x1b[2K");
            } else if (ui_can_redraw_safely(ui)) {
                ui_clear_from_row(ui, ui->turn_start_row);
            } else {
                printf("\n  \x1b[38;2;100;116;139m\xe2\x95\xb5\x1b[0m\n");
            }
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
            (vk == VK_TAB && len == 0U)) { /* Ctrl+T / Alt+T / Tab (empty line) toggles thinking */
            if (ui->thought_len > 0U) {
                ui->expanded = !ui->expanded;
                think_ui_redraw_turn(ui, buf, cur, true);
                prompt_row = ui_cursor_y(ui);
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
        "  --mtp <k>                MTP speculative draft depth 0..5 (default 0)\n"
        "  --adaptive-k             Adaptive MTP K via EMA acceptance rate\n"
        "  --prompt-lookup          Phase 6 0-cost N-gram prompt lookup drafting\n"
        "  --suffix-tree            P4-4 opt-in SuffixDecoding multi-branch CPU suffix tree\n"
        "  --pld-max-k <k>          Max PLD draft depth 1..11 (default 3)\n"
        "  --asd-regret <f>         P4-4 opt-in ASD regret threshold (0.0 = 100%% lossless)\n"
        "  --evict-penalty <f>      P7-1 EVICT cost-aware draft truncation penalty (0.0 = OFF)\n"
        "  --self-draft-k <n>       P7-2 cache-only self-assisted greedy draft depth (0 = OFF)\n"
        "  --prefetch-markov        Phase 6 cross-layer Markov predictive prefetch (lossless)\n"
        "  --lookahead-router       P7-4 opt-in async L+1 Residual-Lookahead GPU prefetch (default OFF)\n"
        "  --prune-miss-thresh <f>  Phase 6 opt-in cache-aware tail pruning threshold\n"
        "  --temp <f> --top-k <k> --top-p <p> --seed <u> --repeat-penalty <f> --presence-penalty <f>\n"
        "  --think-budget <n>       Auto-close </think> after <n> thinking tokens (interactive & --serve; 0=unlimited)\n"
        "  --serve <port>           Start OpenAI-compatible HTTP/SSE server on 127.0.0.1:<port>\n"
        "  --host <addr>            Server bind address (default 127.0.0.1)\n"
        "  --prefix-cache-slots <n> Prefix snapshot cache slots (default 2)\n"
        "  --validate               Enable Vulkan validation layers\n"
        "  --profile                Enable Vulkan timestamp per-phase profiler\n"
        "  --force-io-fallback      Use OVERLAPPED+IOCP instead of Win11 IoRing\n"
        "  --max-cache-mib <f>      Optional expert cache cap in MiB (0 = auto <=10 GB)\n"
        "  --cache-policy <pol>     P7-3 cache eviction policy: s3fifo (default) | least-stale\n"
        "  --session-affinity       P7-9 opt-in fast-decay session domain affinity EWMA\n"
        "  --threads <n>            CPU threads for startup requant\n"
        "  --warm-cache <path>      Pre-warm cache sequentially from ~42 KB hot-expert file\n"
        "  --save-hot-cache <path>  Merge & save observed expert frequencies on exit\n"
        "  --hot-cache <path>       Shorthand: both --warm-cache and --save-hot-cache\n"
        "  --pld-cache <path>       Persistent 3/4-gram suffix cache (~2 MB) for --prompt-lookup\n"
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
    if (scfg->max_draft_k == 0U && !scfg->enable_prompt_lookup && scfg->self_draft_k == 0U) return;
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
    if (ss.evict_truncated > 0ULL) {
        fprintf(fp, " | EVICT_trunc=%llu", (unsigned long long)ss.evict_truncated);
    }
    fprintf(fp, "\n");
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
        } else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) {
            scfg.max_draft_k = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (scfg.max_draft_k > SC_MTP_MAX_K) scfg.max_draft_k = SC_MTP_MAX_K;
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
        } else if (strcmp(argv[i], "--prune-miss-thresh") == 0 && i + 1 < argc) {
            ecfg.prune_miss_thresh = (float)atof(argv[++i]);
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
        } else if (strcmp(argv[i], "--cache-policy") == 0 && i + 1 < argc) {
            const char *pol = argv[++i];
            if (strcmp(pol, "least-stale") == 0) ecfg.cache_policy = SC_CACHE_POLICY_LEAST_STALE;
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
    uint32_t pld_k = scfg.enable_prompt_lookup ? scfg.pld_max_k : 0U;
    ecfg.max_ckpt_slots = (int32_t)((scfg.max_draft_k > pld_k) ? scfg.max_draft_k : pld_k);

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

    char err[256] = {0};
    fprintf(stderr, "[scoria] loading tokenizer & engine (%s)...\n",
            ecfg.backbone_hybrid_q4 ? "hybrid-q4" : "exact-q8");
    if (sc_tok_load(&app.tok, ecfg.shard1_path) != 0) {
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
        .self_draft_cache_only       = vk_self_draft_cache_only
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

    if (serve_port > 0) {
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
                if (tui.use_ansi && ui_can_redraw_safely(&tui) && tui.thought_len > 0U) {
                    tui.expanded = !tui.expanded;
                    think_ui_redraw_turn(&tui, "", 0U, false);
                } else {
                    think_ui_print_full(&tui);
                }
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
                tui.can_redraw  = false;
                if (tui.use_ansi) {
                    printf("  \x1b[38;2;56;189;248m\xe2\x9c\xa6\x1b[0m \x1b[38;2;148;163;184mConversation reset.\x1b[0m\n");
                } else {
                    fprintf(stderr, "[scoria] conversation cleared.\n");
                }
                continue;
            }

            const char *asst_open = no_think ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                                             : "<|im_start|>assistant\n";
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
            size_t delta = hist_len - (size_t)live_pos;
            if (delta > 1U) {
                if (sc_engine_prefill(app.eng, hist + live_pos, (uint32_t)(delta - 1U), NULL, NULL) != 0) {
                    fprintf(stderr, "[scoria] prefill error\n");
                    break;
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
            int32_t step_out[SC_SPEC_MAX_K + 1U];
            sc_spec_step_info_t sinfo;
            while (!hit_stop && emitted < turn_max && !g_stop_flag) {
                think_ui_poll_key(&tui);
                int n_em = sc_spec_step(app.spec, cur_tok, &sp, step_out, &sinfo);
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
            const char *asst_open = no_think ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                                             : "<|im_start|>assistant\n";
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

        fprintf(stderr, "[scoria] prompt=%d tok, max_gen=%d, mtp_k=%u, pld=%d, stree=%d, asd=%.2f, markov=%d\n",
                n_ids, max_tok, scfg.max_draft_k, scfg.enable_prompt_lookup ? 1 : 0,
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
