#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <conio.h>
#include <io.h>

#ifndef ENABLE_VIRTUAL_TERMINAL_PROCESSING
#define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004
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

static int vk_mtp_greedy(void *ctx, int32_t tok, uint32_t step_idx, uint32_t h_sel, int32_t *out_id) {
    return sc_engine_mtp_step_greedy((sc_engine_t *)ctx, tok, step_idx, h_sel, out_id);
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

    if (emit) {
        if (!emit(emit_ctx, cur_tok, NULL, 0)) return 0;
    }
    emitted++;
    if (is_stop_tok(app, cur_tok) || emitted >= max_tokens) return 0;

    int32_t step_out[SC_SPEC_MAX_K + 1U];
    sc_spec_step_info_t sinfo;
    while (emitted < max_tokens && !g_stop_flag) {
        int n_em = sc_spec_step(app->spec, cur_tok, sp, step_out, &sinfo);
        if (n_em <= 0) return -5;
        bool stop = false;
        for (int i = 0; i < n_em && emitted < max_tokens; ++i) {
            int32_t tid = step_out[i];
            if (emit && !emit(emit_ctx, tid, NULL, 0)) { stop = true; break; }
            emitted++;
            if (is_stop_tok(app, tid)) { stop = true; break; }
        }
        if (stop) break;
        cur_tok = step_out[n_em - 1];
    }
    return 0;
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
        .temperature = params ? params->temperature : 0.0f,
        .top_k       = params ? params->top_k : 0,
        .top_p       = params ? params->top_p : 1.0f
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

/* ---- Interactive Terminal Thinking UI (collapsed by default + live [T] peek + /v view) ---- */

typedef enum {
    SC_UI_INIT = 0,
    SC_UI_THINK,
    SC_UI_ANSWER
} sc_think_stage_t;

typedef struct {
    sc_think_stage_t stage;
    bool             live_show;
    bool             use_ansi;
    bool             is_tty_in;
    char            *thought_buf;
    size_t           thought_len;
    size_t           thought_cap;
    size_t           printed_len;
    uint32_t         thought_toks;
    LARGE_INTEGER    freq;
    LARGE_INTEGER    t_think0;
    double           thought_secs;
    char             pending[32];
    size_t           pending_len;
    bool             answer_started;
    ULONGLONG        last_draw_ms;
} sc_think_ui_t;

static void think_ui_init(sc_think_ui_t *ui) {
    memset(ui, 0, sizeof(*ui));
    QueryPerformanceFrequency(&ui->freq);
    ui->is_tty_in = (_isatty(_fileno(stdin)) != 0);
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (hOut != INVALID_HANDLE_VALUE && _isatty(_fileno(stdout)) && GetConsoleMode(hOut, &mode)) {
        if (SetConsoleMode(hOut, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            ui->use_ansi = true;
        }
    }
}

static void think_ui_free(sc_think_ui_t *ui) {
    free(ui->thought_buf);
    ui->thought_buf = NULL;
    ui->thought_len = ui->thought_cap = 0U;
}

static void think_ui_append_thought(sc_think_ui_t *ui, const char *s, size_t n) {
    if (n == 0U) return;
    if (ui->thought_len + n + 1U > ui->thought_cap) {
        size_t nc = ui->thought_cap ? ui->thought_cap * 2U : 4096U;
        while (nc < ui->thought_len + n + 1U) nc *= 2U;
        char *nb = (char *)realloc(ui->thought_buf, nc);
        if (!nb) return;
        ui->thought_buf = nb;
        ui->thought_cap = nc;
    }
    memcpy(ui->thought_buf + ui->thought_len, s, n);
    ui->thought_len += n;
    ui->thought_buf[ui->thought_len] = '\0';
}

static size_t think_suffix_partial_close(const char *s, size_t len) {
    static const char tag[] = "</think>";
    size_t max_k = (len < 7U) ? len : 7U;
    for (size_t k = max_k; k > 0U; --k) {
        if (memcmp(s + (len - k), tag, k) == 0) return k;
    }
    return 0U;
}

static void think_ui_draw_status(sc_think_ui_t *ui, bool force) {
    if (!ui->use_ansi || ui->live_show) return;
    ULONGLONG now = GetTickCount64();
    if (!force && (now - ui->last_draw_ms) < 90ULL) return;
    ui->last_draw_ms = now;
    LARGE_INTEGER t1;
    QueryPerformanceCounter(&t1);
    double secs = (double)(t1.QuadPart - ui->t_think0.QuadPart) / (double)(ui->freq.QuadPart ? ui->freq.QuadPart : 1LL);
    static const char spin[4] = { '|', '/', '-', '\\' };
    char sp = spin[(ui->thought_toks >> 1U) & 3U];
    if (ui->is_tty_in) {
        printf("\r\x1b[2K\x1b[36m[Thinking %c | %u tok | %.1fs]\x1b[0m \x1b[90m[T: intip]\x1b[0m",
               sp, ui->thought_toks, secs);
    } else {
        printf("\r\x1b[2K\x1b[36m[Thinking %c | %u tok | %.1fs]\x1b[0m",
               sp, ui->thought_toks, secs);
    }
    fflush(stdout);
}

static void think_ui_poll_key(sc_think_ui_t *ui) {
    if (!ui->is_tty_in || ui->stage != SC_UI_THINK) return;
    while (_kbhit()) {
        int ch = _getch();
        if (ch == 0 || ch == 0xE0) {
            if (_kbhit()) (void)_getch();
            continue;
        }
        if (ch == 't' || ch == 'T') {
            ui->live_show = !ui->live_show;
            if (ui->live_show) {
                if (ui->use_ansi) printf("\r\x1b[2K\x1b[90m--- [Thinking (tekan T sembunyikan)] ---\n");
                else printf("\n--- [Thinking] ---\n");
                size_t hold = think_suffix_partial_close(ui->thought_buf, ui->thought_len);
                size_t safe_len = ui->thought_len - hold;
                if (safe_len > 0U) fwrite(ui->thought_buf, 1U, safe_len, stdout);
                ui->printed_len = safe_len;
                fflush(stdout);
            } else {
                if (ui->use_ansi) printf("\x1b[0m\n");
                else printf("\n");
                think_ui_draw_status(ui, true);
            }
        }
    }
}

static void think_ui_begin_turn(sc_think_ui_t *ui, bool no_think) {
    ui->stage          = SC_UI_INIT;
    ui->live_show      = false;
    ui->thought_len    = 0U;
    ui->printed_len    = 0U;
    ui->thought_toks   = 0U;
    ui->thought_secs   = 0.0;
    ui->pending_len    = 0U;
    ui->answer_started = false;
    ui->last_draw_ms   = 0ULL;
    QueryPerformanceCounter(&ui->t_think0);
    if (no_think) {
        ui->stage = SC_UI_ANSWER;
        ui->answer_started = true;
        printf("Scoria> ");
        fflush(stdout);
    } else {
        ui->stage = SC_UI_INIT;
    }
}

static void think_ui_print_full(const sc_think_ui_t *ui) {
    if (ui->thought_len == 0U || !ui->thought_buf) {
        printf("[scoria] Belum ada thinking di turn terakhir.\n");
        return;
    }
    if (ui->use_ansi) {
        printf("\x1b[36m=== [Thinking: %u tok | %.1fs] ===\x1b[0m\n\x1b[90m",
               ui->thought_toks, ui->thought_secs);
    } else {
        printf("=== [Thinking: %u tok | %.1fs] ===\n", ui->thought_toks, ui->thought_secs);
    }
    fwrite(ui->thought_buf, 1U, ui->thought_len, stdout);
    if (ui->thought_buf[ui->thought_len - 1U] != '\n') printf("\n");
    if (ui->use_ansi) printf("\x1b[0m\x1b[36m=== [End Thinking] ===\x1b[0m\n");
    else printf("=== [End Thinking] ===\n");
    fflush(stdout);
}

static void think_ui_finish_think(sc_think_ui_t *ui, size_t close_pos, bool forced,
                                  const char *ans_tail, size_t ans_len) {
    LARGE_INTEGER t1;
    QueryPerformanceCounter(&t1);
    ui->thought_secs = (double)(t1.QuadPart - ui->t_think0.QuadPart) /
                       (double)(ui->freq.QuadPart ? ui->freq.QuadPart : 1LL);
    const char *tag = forced ? " | budget" : "";
    if (ui->live_show) {
        if (close_pos > ui->printed_len) {
            fwrite(ui->thought_buf + ui->printed_len, 1U, close_pos - ui->printed_len, stdout);
        }
        if (ui->use_ansi) {
            printf("\x1b[0m\n\x1b[36m[Thought: %u tok | %.1fs%s]\x1b[0m\n",
                   ui->thought_toks, ui->thought_secs, tag);
        } else {
            printf("\n[Thought: %u tok | %.1fs%s]\n", ui->thought_toks, ui->thought_secs, tag);
        }
    } else {
        if (ui->use_ansi) {
            printf("\r\x1b[2K\x1b[36m[Thought: %u tok | %.1fs%s]\x1b[0m \x1b[33m[Ketik /v untuk lihat thinking]\x1b[0m\n",
                   ui->thought_toks, ui->thought_secs, tag);
        } else {
            printf("[Thought: %u tok | %.1fs%s] [Ketik /v untuk lihat thinking]\n",
                   ui->thought_toks, ui->thought_secs, tag);
        }
    }

    while (close_pos > 0U && ui->thought_buf &&
           (ui->thought_buf[close_pos - 1U] == '\n' || ui->thought_buf[close_pos - 1U] == '\r')) {
        close_pos--;
    }
    ui->thought_len = close_pos;
    if (ui->thought_buf) ui->thought_buf[ui->thought_len] = '\0';

    ui->stage = SC_UI_ANSWER;
    ui->answer_started = true;
    printf("Scoria> ");
    if (ans_tail && ans_len > 0U) fwrite(ans_tail, 1U, ans_len, stdout);
    fflush(stdout);
}

static void think_ui_feed_tok(sc_think_ui_t *ui, sc_app_t *app, int32_t tid) {
    char buf[512];
    int n = sc_tok_decode(&app->tok, &tid, 1U, buf, sizeof(buf));
    if (n <= 0) return;
    size_t len = (size_t)n;

    if (ui->stage == SC_UI_ANSWER) {
        if (!ui->answer_started) {
            printf("Scoria> ");
            ui->answer_started = true;
        }
        fwrite(buf, 1U, len, stdout);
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
                if (ui->use_ansi) printf("\x1b[90m--- [Thinking (tekan T sembunyikan)] ---\n");
                else printf("--- [Thinking] ---\n");
                fflush(stdout);
            } else {
                think_ui_draw_status(ui, true);
            }
            size_t after = ws + 7U;
            if (after < ui->pending_len && ui->pending[after] == '\n') after++;
            if (after < ui->pending_len) {
                think_ui_append_thought(ui, ui->pending + after, ui->pending_len - after);
            }
            if (len > copy_n) {
                think_ui_append_thought(ui, buf + copy_n, len - copy_n);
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
        printf("Scoria> ");
        fwrite(ui->pending, 1U, ui->pending_len, stdout);
        if (len > copy_n) fwrite(buf + copy_n, 1U, len - copy_n, stdout);
        fflush(stdout);
        ui->pending_len = 0U;
        return;
    }

    /* SC_UI_THINK */
    ui->thought_toks++;
    think_ui_poll_key(ui);
    size_t old_len = ui->thought_len;
    think_ui_append_thought(ui, buf, len);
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
            fwrite(ui->thought_buf + ui->printed_len, 1U, safe_len - ui->printed_len, stdout);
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
        printf("Scoria> ");
        if (ui->pending_len > 0U) fwrite(ui->pending, 1U, ui->pending_len, stdout);
        fflush(stdout);
        ui->pending_len = 0U;
    } else if (ui->stage == SC_UI_THINK) {
        LARGE_INTEGER t1;
        QueryPerformanceCounter(&t1);
        ui->thought_secs = (double)(t1.QuadPart - ui->t_think0.QuadPart) /
                           (double)(ui->freq.QuadPart ? ui->freq.QuadPart : 1LL);
        if (ui->live_show) {
            if (ui->thought_len > ui->printed_len) {
                fwrite(ui->thought_buf + ui->printed_len, 1U, ui->thought_len - ui->printed_len, stdout);
            }
            if (ui->use_ansi) printf("\x1b[0m\n\x1b[33m[Thinking berhenti: %u tok | %.1fs | ketik /v untuk lihat]\x1b[0m\n",
                                     ui->thought_toks, ui->thought_secs);
            else printf("\n[Thinking berhenti: %u tok | %.1fs | ketik /v untuk lihat]\n",
                        ui->thought_toks, ui->thought_secs);
        } else {
            if (ui->use_ansi) printf("\r\x1b[2K\x1b[33m[Thinking berhenti: %u tok | %.1fs | ketik /v untuk lihat]\x1b[0m\n",
                                     ui->thought_toks, ui->thought_secs);
            else printf("[Thinking berhenti: %u tok | %.1fs | ketik /v untuk lihat]\n",
                        ui->thought_toks, ui->thought_secs);
        }
        fflush(stdout);
    }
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
        "  --prefetch-markov        Phase 6 cross-layer Markov predictive prefetch (lossless)\n"
        "  --lookahead-router       P5-0 opt-in synchronous L+1 GPU lookahead router (default OFF)\n"
        "  --prune-miss-thresh <f>  Phase 6 opt-in cache-aware tail pruning threshold\n"
        "  --temp <f> --top-k <k> --top-p <p> --seed <u> --repeat-penalty <f> --presence-penalty <f>\n"
        "  --think-budget <n>       Interactive mode: auto-close </think> after <n> thinking tokens (0=unlimited)\n"
        "  --serve <port>           Start OpenAI-compatible HTTP/SSE server on 127.0.0.1:<port>\n"
        "  --host <addr>            Server bind address (default 127.0.0.1)\n"
        "  --prefix-cache-slots <n> Prefix snapshot cache slots (default 2)\n"
        "  --validate               Enable Vulkan validation layers\n"
        "  --profile                Enable Vulkan timestamp per-phase profiler\n"
        "  --force-io-fallback      Use OVERLAPPED+IOCP instead of Win11 IoRing\n"
        "  --max-cache-mib <f>      Optional expert cache cap in MiB (0 = auto <=10 GB)\n"
        "  --threads <n>            CPU threads for startup requant\n"
        "  --warm-cache <path>      Pre-warm cache sequentially from ~42 KB hot-expert file\n"
        "  --save-hot-cache <path>  Merge & save observed expert frequencies on exit\n"
        "  --hot-cache <path>       Shorthand: both --warm-cache and --save-hot-cache\n"
        "  --pld-cache <path>       Persistent 3/4-gram suffix cache (~2 MB) for --prompt-lookup\n"
        "  --expert-stripe <e> <o>  Dual-NVMe contiguous 1-SQE even/odd .scpack stripes (LL9)\n"
        "  --hobbit-q2k <e> <o>     P4-5b opt-in HOBBIT 2-bit Q2_K shadow miss offload stripes\n"
        "  --hobbit-thresh <f>      P4-5b optional router-weight threshold keeping high-w misses full-prec\n"
        "  --reap-calib <path>      P4-6a opt-in REAP activation*router-gate calibration collector (.reap)\n"
        "  --ace-thresh <f>         P5-2 opt-in ACE token-adaptive expert skip threshold (0.0 = OFF)\n"
        "  --ace-min-k <n>          P5-2 minimum kept experts per token (default 5)\n"
        "  --ace-proxy <path>       P5-2 optional .reap file for per-expert L2 activation proxies\n"
    );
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
        } else if (strcmp(argv[i], "--hobbit-q2k") == 0 && i + 2 < argc) {
            ecfg.hobbit_even_path = argv[++i];
            ecfg.hobbit_odd_path  = argv[++i];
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
    app.spec_cfg  = scfg;
    app.im_end_id = -1;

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
        .forward_batch_greedy_regret = vk_fb_greedy_regret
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
            .prefix_cache_slots = prefix_slots,
            .default_max_tokens = max_tok,
            .eos_token_id       = app.im_end_id >= 0 ? app.im_end_id : app.eos_id,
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

        fprintf(stderr,
                "[scoria] Interactive chat ready (ctx=%u, mtp_k=%u, pld=%d, max_tok=%d, think=%s, budget=%d).\n"
                "[scoria] Commands: /v (lihat thinking), /think (on/off), /budget <n>, /reset, /exit | Tekan [T] saat thinking untuk intip live.\n",
                eff_ctx, scfg.max_draft_k, scfg.enable_prompt_lookup ? 1 : 0, max_tok,
                no_think ? "off" : "on", think_budget);
        sc_engine_reset_state(app.eng);

        for (;;) {
            g_stop_flag = 0;
            printf("\nYou> ");
            fflush(stdout);
            if (!fgets(line, (int)line_cap, stdin)) {
                printf("\n");
                break;
            }
            size_t llen = strlen(line);
            while (llen > 0U && (line[llen - 1U] == '\n' || line[llen - 1U] == '\r')) line[--llen] = '\0';
            if (llen == 0U) continue;
            if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
            if (strcmp(line, "/v") == 0 || strcmp(line, "/view") == 0 ||
                strcmp(line, "/thought") == 0 || strcmp(line, "/thoughts") == 0) {
                think_ui_print_full(&tui);
                continue;
            }
            if (strcmp(line, "/think") == 0) {
                no_think = !no_think;
                fprintf(stderr, "[scoria] thinking mode: %s\n", no_think ? "OFF (direct answer)" : "ON");
                continue;
            }
            if (strncmp(line, "/budget", 7) == 0 && (line[7] == '\0' || line[7] == ' ')) {
                if (line[7] == ' ') {
                    int32_t nb = (int32_t)strtol(line + 8, NULL, 10);
                    think_budget = (nb > 0) ? nb : 0;
                }
                fprintf(stderr, "[scoria] think budget: %d token (0 = unlimited)\n", think_budget);
                continue;
            }
            if (strcmp(line, "/reset") == 0) {
                sc_engine_reset_state(app.eng);
                hist_len = 0U;
                tui.thought_len = 0U;
                fprintf(stderr, "[scoria] conversation cleared.\n");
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
                    const char *close_str = "\n</think>\n\n";
                    int32_t close_ids[16];
                    int n_close = sc_tok_encode(&app.tok, close_str, strlen(close_str),
                                                close_ids, 16U, true);
                    if (n_close > 0 && hist_len + (size_t)n_close + 2U < hist_cap) {
                        uint32_t lp = sc_engine_pos(app.eng);
                        if (lp > (uint32_t)hist_len) {
                            if (!sc_engine_has_checkpoint(app.eng, (uint32_t)hist_len) ||
                                sc_engine_state_truncate(app.eng, (uint32_t)hist_len) != 0) {
                                sc_engine_reset_state(app.eng);
                                lp = 0U;
                            } else {
                                lp = (uint32_t)hist_len;
                            }
                        }
                        for (int ci = 0; ci < n_close; ++ci) hist[hist_len++] = close_ids[ci];
                        size_t d_close = hist_len - (size_t)lp;
                        if (d_close > 1U &&
                            sc_engine_prefill(app.eng, hist + lp, (uint32_t)(d_close - 1U), NULL, NULL) != 0) {
                            fprintf(stderr, "\n[scoria] think-close prefill error\n");
                            break;
                        }
                        if (sc_engine_prefill(app.eng, &hist[hist_len - 1U], 1U,
                                              app.logits_buf, app.h_buf) != 0 ||
                            sc_spec_reset(app.spec, hist, hist_len,
                                          sc_engine_pos(app.eng), app.h_buf) != 0) {
                            fprintf(stderr, "\n[scoria] think-close sync error\n");
                            break;
                        }
                        think_ui_force_close(&tui);
                        cur_tok = sc_spec_sample_logits(app.spec, app.logits_buf, &sp);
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
            fprintf(stderr, "\n[%d tok | %.2f tok/s | ctx %zu/%u]\n",
                    emitted, secs > 1e-6 ? (double)emitted / secs : 0.0, hist_len, eff_ctx);
        }
        think_ui_free(&tui);
        free(line);
        free(hist);
        sc_engine_print_telemetry(app.eng, stderr);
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
        if (scfg.max_draft_k > 0U || scfg.enable_prompt_lookup) {
            sc_spec_stats_t ss;
            sc_spec_get_stats(app.spec, &ss);
            fprintf(stderr,
                    "[scoria spec] steps=%llu emitted=%llu avg_tok/step=%.2f | MTP accept=%.1f%% (%llu/%llu) | PLD accept=%.1f%% (%llu/%llu) | ASD=%llu\n",
                    (unsigned long long)ss.total_steps, (unsigned long long)ss.total_emitted,
                    ss.avg_tokens_per_step, ss.mtp_accept_rate * 100.0,
                    (unsigned long long)ss.mtp_accepted, (unsigned long long)ss.mtp_drafted,
                    ss.pld_accept_rate * 100.0,
                    (unsigned long long)ss.pld_accepted, (unsigned long long)ss.pld_drafted,
                    (unsigned long long)ss.asd_accepted);
        }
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
