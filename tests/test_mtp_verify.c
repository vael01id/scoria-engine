#include "scoria_cpu_ref.h"
#include "scoria_mtp.h"
#include "scoria_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL %s:%d] ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fails++; \
    } \
} while (0)

static uint32_t g_rng = 0x9E3779B9U;
static uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rng_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00FFFFFFU) / (float)0x01000000U);
}

/* ============================================================================
 * Test 1: Phase 6 Prompt-Lookup N-gram Standalone Tests
 * ========================================================================== */
static void test_prompt_lookup_unit(void) {
    /* 1. Longest n=4 match beats earlier n=3 match; most recent match wins */
    const int32_t hist1[] = {
        10, 20, 30, 40, 99, 98, 97,          /* older 4-gram -> 99, 98, 97 */
        10, 20, 30, 40, 50, 60, 70, 80,      /* newer 4-gram -> 50, 60, 70, 80 */
        1,  2,  3,
        10, 20, 30, 40                       /* query suffix */
    };
    int32_t draft[SC_MTP_MAX_K] = {0};
    uint32_t k = sc_spec_prompt_lookup(hist1, sizeof(hist1)/sizeof(hist1[0]), 4096U, 4U, draft);
    CHECK(k == 4U && draft[0] == 50 && draft[1] == 60 && draft[2] == 70 && draft[3] == 80,
          "PLD recent 4-gram mismatch: k=%u [%d,%d,%d,%d]", k, draft[0], draft[1], draft[2], draft[3]);

    /* 2. Overlap continuation on periodic pattern [A,B,C,D,A,B,C] -> [D,A,B] */
    const int32_t hist2[] = { 1, 2, 3, 4, 1, 2, 3 };
    k = sc_spec_prompt_lookup(hist2, 7U, 4096U, 3U, draft);
    CHECK(k == 3U && draft[0] == 4 && draft[1] == 1 && draft[2] == 2,
          "PLD periodic overlap mismatch: k=%u [%d,%d,%d]", k, draft[0], draft[1], draft[2]);

    /* 3. Bigram fallback when 4-gram and 3-gram absent */
    const int32_t hist3[] = { 7, 8, 9, 42, 43, 1, 2, 3, 8, 9 };
    k = sc_spec_prompt_lookup(hist3, 10U, 4096U, 5U, draft);
    CHECK(k == 5U && draft[0] == 42 && draft[1] == 43, "PLD bigram fallback failed: k=%u d0=%d", k, draft[0]);

    /* 4. Window clamp skips matches outside window */
    k = sc_spec_prompt_lookup(hist3, 10U, 6U, 5U, draft);
    CHECK(k == 0U, "PLD window clamp should return 0, got %u", k);

    /* 5. No match */
    const int32_t hist4[] = { 1, 2, 3, 4, 5, 6 };
    k = sc_spec_prompt_lookup(hist4, 6U, 4096U, 3U, draft);
    CHECK(k == 0U, "PLD unique history should return 0, got %u", k);

    printf("PASS: Prompt-Lookup N-gram (4/3/2 priority, recency, overlap, window)\n");
}

/* ============================================================================
 * Test 2: Mock Stateful Recurrent (DeltaNet + Conv1D + PLE) + KV Model
 *   - Verifies 100% lossless greedy equivalence (K=1,2,3,5, adaptive_k, PLD)
 *   - Verifies forced rejection at EVERY position 0..K with 0.0e+00 state diff
 *   - Verifies BOTH direct state_truncate(0) AND SC_SPEC_NEED_REPLAY paths!
 * ========================================================================== */

#define MOCK_VOCAB    32U
#define MOCK_DIM      16U
#define MOCK_MAX_POS  96U

typedef struct {
    uint32_t pos;
    uint32_t mtp_pos;
    float    kv[MOCK_MAX_POS][MOCK_DIM];
    float    deltanet[MOCK_DIM];
    float    conv_hist[3][MOCK_DIM];
    int32_t  ple_prev[2];
    float    mtp_kv[MOCK_MAX_POS][MOCK_DIM];
} mock_state_t;

typedef struct {
    mock_state_t  st;
    mock_state_t *ckpt;                   /* heap-allocated [MOCK_MAX_POS + 1U] */
    bool          use_replay_mode;        /* if true, state_truncate returns SC_SPEC_NEED_REPLAY */
    int           mtp_mode;               /* 0=normal (~70% acc), 1=perfect, 2=adversarial, 3=force_reject_at */
    int           force_reject_idx;       /* for mtp_mode == 3 */
    uint32_t      mtp_draft_step;
    uint32_t      mtp_calls;
    uint32_t      fwd_calls;
} mock_model_t;

static mock_model_t *mock_create(void) {
    mock_model_t *m = (mock_model_t *)calloc(1U, sizeof(mock_model_t));
    m->ckpt = (mock_state_t *)calloc(MOCK_MAX_POS + 1U, sizeof(mock_state_t));
    return m;
}

static void mock_destroy(mock_model_t *m) {
    if (!m) return;
    free(m->ckpt);
    free(m);
}

static void mock_reset(mock_model_t *m) {
    memset(&m->st, 0, sizeof(m->st));
    m->st.ple_prev[0] = -1;
    m->st.ple_prev[1] = -1;
    if (m->ckpt) m->ckpt[0] = m->st;
    m->mtp_draft_step = 0U;
    m->mtp_calls = 0U;
    m->fwd_calls = 0U;
}

static void mock_step_one(mock_model_t *m, int32_t tok, float *out_logits, float *out_h) {
    mock_state_t *s = &m->st;
    const uint32_t p = s->pos;
    float x[MOCK_DIM];
    for (uint32_t d = 0; d < MOCK_DIM; ++d) {
        float emb = sinf((float)(tok + 1) * (0.37f * (float)(d + 1)) + 0.13f * (float)(p + 1));
        /* Mix PLE prev tokens, Conv1D ring, DeltaNet recurrent state, and KV attention */
        float ple = 0.08f * cosf((float)(s->ple_prev[0] + 2) * (float)(d + 1) + (float)(s->ple_prev[1] + 3));
        float conv = 0.5f * emb + 0.25f * s->conv_hist[0][d] + 0.15f * s->conv_hist[1][d] + 0.1f * s->conv_hist[2][d];
        s->conv_hist[2][d] = s->conv_hist[1][d];
        s->conv_hist[1][d] = s->conv_hist[0][d];
        s->conv_hist[0][d] = emb;

        /* Non-invertible nonlinear DeltaNet recurrence */
        float decay = 0.85f + 0.1f * sinf(conv);
        s->deltanet[d] = decay * s->deltanet[d] + (1.0f - decay) * tanhf(conv + ple);

        /* KV cache append & simple attention read */
        s->kv[p][d] = s->deltanet[d];
        float att = 0.0f;
        uint32_t w0 = (p > 8U) ? (p - 8U) : 0U;
        for (uint32_t q = w0; q <= p; ++q) att += s->kv[q][d];
        att /= (float)(p - w0 + 1U);
        x[d] = s->deltanet[d] + 0.35f * att;
    }
    s->ple_prev[1] = s->ple_prev[0];
    s->ple_prev[0] = tok;
    s->pos = p + 1U;
    if (m->ckpt && s->pos <= MOCK_MAX_POS) m->ckpt[s->pos] = *s;

    if (out_h) memcpy(out_h, x, sizeof(x));
    if (out_logits) {
        for (uint32_t v = 0; v < MOCK_VOCAB; ++v) {
            float acc = 0.0f;
            for (uint32_t d = 0; d < MOCK_DIM; ++d) {
                acc += x[d] * cosf((float)(v + 1) * 0.41f + (float)(d + 1) * 0.29f);
            }
            out_logits[v] = acc;
        }
    }
}

static int mock_forward_batch(void *ctx, const int32_t *tokens, uint32_t n, float *out_logits, float *out_h) {
    mock_model_t *m = (mock_model_t *)ctx;
    m->fwd_calls++;
    m->mtp_draft_step = 0U;
    for (uint32_t i = 0; i < n; ++i) {
        mock_step_one(m, tokens[i],
                      out_logits ? (out_logits + (size_t)i * MOCK_VOCAB) : NULL,
                      out_h      ? (out_h      + (size_t)i * MOCK_DIM)   : NULL);
    }
    return 0;
}

/* Oracle peek helper used ONLY by mock_mtp_step to simulate perfect/partial/forced-reject MTP draft */
static int32_t mock_peek_true_next(const mock_state_t *st_in, int32_t tok, mock_state_t *st_out) {
    mock_model_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.st = *st_in;
    float logits[MOCK_VOCAB];
    mock_step_one(&tmp, tok, logits, NULL);
    int32_t best = 0;
    for (uint32_t v = 1; v < MOCK_VOCAB; ++v) {
        if (logits[v] > logits[best]) best = (int32_t)v;
    }
    if (st_out) *st_out = tmp.st;
    return best;
}

static int mock_mtp_step(void *ctx, int32_t tok, const float *h_in, float *out_logits, float *out_h_out) {
    mock_model_t *m = (mock_model_t *)ctx;
    m->mtp_calls++;
    /* Mutate MTP KV cache to verify rollback also cleans MTP KV! */
    if (m->st.mtp_pos < MOCK_MAX_POS) {
        for (uint32_t d = 0; d < MOCK_DIM; ++d) {
            m->st.mtp_kv[m->st.mtp_pos][d] = (h_in ? h_in[d] : 0.0f) + 0.01f * (float)tok;
        }
        m->st.mtp_pos++;
    }

    int32_t target = 0;
    if (m->mtp_mode == 1 || m->mtp_mode == 3) {
        /* Peek exact greedy chain from current state for deterministic acceptance/rejection testing */
        static mock_state_t chain_st;
        if (m->mtp_draft_step == 0U) chain_st = m->st;
        target = mock_peek_true_next(&chain_st, tok, &chain_st);
        if (m->mtp_mode == 3 && (int)m->mtp_draft_step == m->force_reject_idx) {
            target = (target + 7) % (int32_t)MOCK_VOCAB; /* deliberately wrong at force_reject_idx! */
        }
    } else if (m->mtp_mode == 2) {
        /* Adversarial wrong draft (always disagrees) */
        target = (mock_peek_true_next(&m->st, tok, NULL) + 13) % (int32_t)MOCK_VOCAB;
    } else {
        /* Realistic imperfect draft: roughly correlates with h_in + tok */
        for (uint32_t v = 0; v < MOCK_VOCAB; ++v) {
            float acc = 0.0f;
            for (uint32_t d = 0; d < MOCK_DIM; ++d) {
                float hv = h_in ? h_in[d] : 0.0f;
                acc += (hv + 0.25f * sinf((float)(tok + 1) * (float)(d + 1)))
                     * cosf((float)(v + 1) * 0.41f + (float)(d + 1) * 0.29f);
            }
            out_logits[v] = acc;
        }
        if (out_h_out) {
            for (uint32_t d = 0; d < MOCK_DIM; ++d) {
                out_h_out[d] = (h_in ? 0.7f * h_in[d] : 0.0f) + 0.3f * sinf((float)(tok + 1) * (float)(d + 1));
            }
        }
        m->mtp_draft_step++;
        return 0;
    }

    for (uint32_t v = 0; v < MOCK_VOCAB; ++v) {
        out_logits[v] = ((int32_t)v == target) ? 5.0f : -1.0f;
    }
    if (out_h_out && h_in) memcpy(out_h_out, h_in, MOCK_DIM * sizeof(float));
    m->mtp_draft_step++;
    return 0;
}

static int mock_state_capture(void *ctx, void *snap) {
    mock_model_t *m = (mock_model_t *)ctx;
    *(mock_state_t *)snap = m->st;
    return 0;
}

static int mock_state_restore(void *ctx, void *snap) {
    mock_model_t *m = (mock_model_t *)ctx;
    m->st = *(const mock_state_t *)snap;
    return 0;
}

static int mock_state_truncate(void *ctx, uint32_t new_pos) {
    mock_model_t *m = (mock_model_t *)ctx;
    if (m->use_replay_mode) return SC_SPEC_NEED_REPLAY;
    if (new_pos > MOCK_MAX_POS) return -1;
    m->st = m->ckpt[new_pos];
    return 0;
}

static float state_max_diff(const mock_state_t *a, const mock_state_t *b) {
    if (a->pos != b->pos) return 999.0f;
    if (a->ple_prev[0] != b->ple_prev[0] || a->ple_prev[1] != b->ple_prev[1]) return 998.0f;
    float mx = 0.0f;
    for (uint32_t d = 0; d < MOCK_DIM; ++d) {
        float diff = fabsf(a->deltanet[d] - b->deltanet[d]);
        if (diff > mx) mx = diff;
        for (int k = 0; k < 3; ++k) {
            diff = fabsf(a->conv_hist[k][d] - b->conv_hist[k][d]);
            if (diff > mx) mx = diff;
        }
        for (uint32_t p = 0; p < a->pos; ++p) {
            diff = fabsf(a->kv[p][d] - b->kv[p][d]);
            if (diff > mx) mx = diff;
        }
    }
    return mx;
}

static void run_mock_seq(
    mock_model_t *m,
    uint32_t      max_k,
    bool          adaptive,
    bool          pld,
    const int32_t *prompt,
    size_t        n_prompt,
    size_t        n_gen,
    int32_t      *out_gen,
    sc_spec_stats_t *out_stats
) {
    mock_reset(m);
    mock_state_t snap;
    memset(&snap, 0, sizeof(snap));

    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.ctx            = m;
    be.vocab_size     = MOCK_VOCAB;
    be.h_dim          = MOCK_DIM;
    be.snap           = &snap;
    be.forward_batch  = mock_forward_batch;
    be.mtp_step       = mock_mtp_step;
    be.state_capture  = mock_state_capture;
    be.state_restore  = mock_state_restore;
    be.state_truncate = mock_state_truncate;

    sc_spec_config_t cfg = sc_spec_default_config();
    cfg.max_draft_k          = max_k;
    cfg.adaptive_k           = adaptive;
    cfg.enable_prompt_lookup = pld;

    sc_spec_ctx_t *spec = NULL;
    CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "sc_spec_create mock failed");

    /* Prefill prompt */
    float logits[MOCK_VOCAB], h_last[MOCK_DIM];
    for (size_t i = 0; i < n_prompt; ++i) {
        mock_step_one(m, prompt[i], (i + 1U == n_prompt) ? logits : NULL, (i + 1U == n_prompt) ? h_last : NULL);
    }

    CHECK(sc_spec_reset(spec, prompt, n_prompt, (uint32_t)n_prompt, h_last) == 0, "sc_spec_reset failed");
    sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };

    size_t produced = 0U;
    int32_t cur_tok = sc_spec_sample_logits(spec, logits, &sp);
    out_gen[produced++] = cur_tok;

    while (produced < n_gen) {
        int32_t emitted[1U + SC_MTP_MAX_K];
        int n_em = sc_spec_step(spec, cur_tok, &sp, emitted, NULL);
        CHECK(n_em >= 1 && n_em <= (int)(1U + SC_MTP_MAX_K), "invalid n_em=%d", n_em);
        for (int j = 0; j < n_em && produced < n_gen; ++j) {
            out_gen[produced++] = emitted[j];
        }
        cur_tok = emitted[n_em - 1];
    }

    if (out_stats) sc_spec_get_stats(spec, out_stats);
    sc_spec_free(spec);
}

static void test_mock_greedy_and_rollback(void) {
    const int32_t prompt[] = { 3, 7, 11, 15, 3, 7, 11, 15, 2, 9, 14, 21 };
    const size_t  n_prompt = sizeof(prompt) / sizeof(prompt[0]);
    const size_t  n_gen    = 40U;

    int32_t base_toks[40];
    mock_model_t *m_base = mock_create();
    run_mock_seq(m_base, 0U, false, false, prompt, n_prompt, n_gen, base_toks, NULL);
    mock_destroy(m_base);

    /* 1. Greedy equivalence for K=1,2,3,5, adaptive_k, PLD, BOTH rollback paths */
    const struct { uint32_t k; bool adap; bool pld; bool replay; int mode; const char *tag; } cases[] = {
        {1U, false, false, false, 0, "K=1 direct"},
        {2U, false, false, false, 0, "K=2 direct"},
        {3U, false, false, false, 0, "K=3 direct"},
        {5U, false, false, false, 0, "K=5 direct"},
        {3U, false, false, true,  0, "K=3 replay"},
        {5U, false, false, true,  2, "K=5 adversarial replay"},
        {5U, true,  false, false, 1, "adaptive_k=true perfect (climbs->5)"},
        {5U, true,  false, true,  2, "adaptive_k=true adversarial (drops->1)"},
        {5U, false, true,  true,  0, "PLD+MTP replay"}
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        mock_model_t *m = mock_create();
        m->use_replay_mode = cases[ci].replay;
        m->mtp_mode        = cases[ci].mode;

        int32_t got[40];
        sc_spec_stats_t st;
        run_mock_seq(m, cases[ci].k, cases[ci].adap, cases[ci].pld, prompt, n_prompt, n_gen, got, &st);
        CHECK(memcmp(got, base_toks, sizeof(base_toks)) == 0, "greedy mismatch in %s!", cases[ci].tag);
        if (cases[ci].adap && cases[ci].mode == 1) {
            CHECK(st.current_k == 5U && st.mtp_accept_rate > 0.99,
                  "adaptive_k perfect should reach K=5 (got K=%u rate=%.2f)", st.current_k, st.mtp_accept_rate);
        }
        if (cases[ci].adap && cases[ci].mode == 2) {
            CHECK(st.current_k == 1U && st.mtp_accept_rate == 0.0,
                  "adaptive_k adversarial should drop to K=1 (got K=%u rate=%.2f)", st.current_k, st.mtp_accept_rate);
        }
        mock_destroy(m);
    }

    /* 2. Forced rejection at EVERY position 0, 1, 2, 3, 4, 5 + exact 0.0e+00 state rollback check */
    for (int replay_mode = 0; replay_mode <= 1; ++replay_mode) {
        for (int rej = 0; rej <= (int)SC_MTP_MAX_K; ++rej) {
            mock_model_t *m_spec = mock_create();
            mock_model_t *m_gold = mock_create();
            m_spec->use_replay_mode  = (replay_mode != 0);
            m_spec->mtp_mode         = (rej == (int)SC_MTP_MAX_K) ? 1 : 3;
            m_spec->force_reject_idx = rej;

            mock_reset(m_spec);
            mock_reset(m_gold);

            float log_s[MOCK_VOCAB], h_s[MOCK_DIM], log_g[MOCK_VOCAB];
            for (size_t i = 0; i < n_prompt; ++i) {
                mock_step_one(m_spec, prompt[i], (i + 1U == n_prompt) ? log_s : NULL, (i + 1U == n_prompt) ? h_s : NULL);
                mock_step_one(m_gold, prompt[i], (i + 1U == n_prompt) ? log_g : NULL, NULL);
            }

            mock_state_t snap;
            sc_spec_backend_t be;
            memset(&be, 0, sizeof(be));
            be.ctx            = m_spec;
            be.vocab_size     = MOCK_VOCAB;
            be.h_dim          = MOCK_DIM;
            be.snap           = &snap;
            be.forward_batch  = mock_forward_batch;
            be.mtp_step       = mock_mtp_step;
            be.state_capture  = mock_state_capture;
            be.state_restore  = mock_state_restore;
            be.state_truncate = mock_state_truncate;

            sc_spec_config_t cfg = sc_spec_default_config();
            cfg.max_draft_k          = SC_MTP_MAX_K;
            cfg.adaptive_k           = false;
            cfg.enable_prompt_lookup = false;

            sc_spec_ctx_t *spec = NULL;
            CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "create rej test");
            CHECK(sc_spec_reset(spec, prompt, n_prompt, (uint32_t)n_prompt, h_s) == 0, "reset rej test");

            sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
            int32_t cur = sc_spec_sample_logits(spec, log_s, &sp);

            int32_t emitted[1U + SC_MTP_MAX_K];
            sc_spec_step_info_t info;
            int n_em = sc_spec_step(spec, cur, &sp, emitted, &info);
            CHECK(n_em == rej + 1, "rej=%d (replay=%d): expected n_em=%d, got %d", rej, replay_mode, rej + 1, n_em);
            CHECK((int)info.k_accepted == rej, "rej=%d: k_accepted=%u", rej, info.k_accepted);

            /* Advance golden K=0 model by the EXACT same 1 + rej accepted tokens (cur + emitted[0..rej-1]) */
            mock_step_one(m_gold, cur, log_g, NULL);
            int32_t g_next = sc_spec_sample_logits(spec, log_g, &sp);
            CHECK(g_next == emitted[0], "rej=%d emitted[0] mismatch", rej);
            for (int j = 0; j < rej; ++j) {
                mock_step_one(m_gold, emitted[j], log_g, NULL);
                g_next = sc_spec_sample_logits(spec, log_g, &sp);
                CHECK(g_next == emitted[j + 1], "rej=%d emitted[%d] mismatch", rej, j + 1);
            }

            float sdiff = state_max_diff(&m_spec->st, &m_gold->st);
            CHECK(sdiff == 0.0f, "rej=%d (replay=%d) state rollback diff=%.3e != 0.0!", rej, replay_mode, sdiff);
            sc_spec_free(spec);
            mock_destroy(m_spec);
            mock_destroy(m_gold);
        }
    }

    /* 3. Prompt-Lookup N-gram hit rate test on repetitive coding/JSON history */
    {
        mock_model_t *m  = mock_create();
        mock_model_t *mb = mock_create();
        m->use_replay_mode = true;
        m->mtp_mode        = 0;

        int32_t pld_prompt[64];
        size_t  plen = 0U;
        for (size_t i = 0; i < n_prompt; ++i) pld_prompt[plen++] = prompt[i];
        int32_t pld_base[24];
        run_mock_seq(mb, 0U, false, false, pld_prompt, plen, 24U, pld_base, NULL);

        int32_t edit_prompt[64];
        size_t elen = 0U;
        for (size_t i = 0; i < 16U; ++i) edit_prompt[elen++] = pld_base[i];
        for (size_t i = 0; i < n_prompt; ++i) edit_prompt[elen++] = prompt[i];

        int32_t ref_edit[24], got_edit[24];
        run_mock_seq(mb, 0U, false, false, edit_prompt, elen, 24U, ref_edit, NULL);

        sc_spec_stats_t st;
        run_mock_seq(m, 5U, false, true, edit_prompt, elen, 24U, got_edit, &st);
        CHECK(memcmp(ref_edit, got_edit, sizeof(ref_edit)) == 0, "PLD edit-prompt greedy mismatch!");
        CHECK(st.pld_drafted > 0ULL, "PLD should fire on repetitive edit prompt!");
        mock_destroy(m);
        mock_destroy(mb);
    }

    printf("PASS: Mock stateful recurrent+KV model (K=1,2,3,5, adaptive_k, PLD, rejection 0..5, rollback diff=0.0e+00)\n");
}

/* ============================================================================
 * Test 3: Real cpu_ref Synthetic 4L+PLE+DeltaNet+QSA+MoE+MTP Lossless Test
 * ========================================================================== */

typedef struct {
    void **ptrs;
    size_t n;
    size_t cap;
} ptr_list_t;

static void *t_alloc(ptr_list_t *pl, size_t nbytes) {
    void *p = calloc(1U, nbytes);
    if (pl->n == pl->cap) {
        pl->cap = pl->cap ? pl->cap * 2U : 128U;
        pl->ptrs = (void **)realloc(pl->ptrs, pl->cap * sizeof(void *));
    }
    pl->ptrs[pl->n++] = p;
    return p;
}

static void t_free_all(ptr_list_t *pl) {
    for (size_t i = 0; i < pl->n; ++i) free(pl->ptrs[i]);
    free(pl->ptrs);
    memset(pl, 0, sizeof(*pl));
}

static float *t_rand_f32(ptr_list_t *pl, size_t n, float amp) {
    float *p = (float *)t_alloc(pl, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) p[i] = rng_f32(-amp, amp);
    return p;
}

static float *t_ones_f32(ptr_list_t *pl, size_t n) {
    float *p = (float *)t_alloc(pl, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) p[i] = 1.0f + rng_f32(-0.05f, 0.05f);
    return p;
}

static sc_mat_t t_mat_f32(ptr_list_t *pl, uint32_t ne0, uint32_t ne1, float amp) {
    return (sc_mat_t){ t_rand_f32(pl, (size_t)ne0 * ne1, amp), SC_TYPE_F32, ne0, ne1 };
}

static sc_mat_t t_mat_q8(ptr_list_t *pl, uint32_t ne0, uint32_t ne1, float amp) {
    size_t rb = sc_quant_row_bytes(SC_TYPE_Q8_0, ne0);
    uint8_t *buf = (uint8_t *)t_alloc(pl, rb * ne1);
    float *tmp = (float *)malloc((size_t)ne0 * sizeof(float));
    for (uint32_t r = 0; r < ne1; ++r) {
        for (uint32_t c = 0; c < ne0; ++c) tmp[c] = rng_f32(-amp, amp);
        sc_quantize_row_q8_0(tmp, (sc_block_q8_0_t *)(buf + (size_t)r * rb), ne0);
    }
    free(tmp);
    return (sc_mat_t){ buf, SC_TYPE_Q8_0, ne0, ne1 };
}

typedef struct {
    sc_cpu_ctx_t *cpu;
    uint32_t      vocab_size;
    uint32_t      h_dim;
    int32_t       hist[256];
    uint32_t      pos;
    uint32_t      mtp_pos;
} cpu_adapter_t;

static int cpu_ad_forward_batch(void *ctx, const int32_t *tokens, uint32_t n, float *out_logits, float *out_h) {
    cpu_adapter_t *a = (cpu_adapter_t *)ctx;
    for (uint32_t i = 0; i < n; ++i) {
        a->hist[a->pos] = tokens[i];
        int rc = sc_cpu_forward_token(
            a->cpu, tokens[i], a->pos,
            out_logits != NULL,
            out_logits ? (out_logits + (size_t)i * a->vocab_size) : NULL,
            out_h      ? (out_h      + (size_t)i * a->h_dim)      : NULL
        );
        if (rc != 0) return rc;
        a->pos++;
    }
    return 0;
}

static int cpu_ad_mtp_step(void *ctx, int32_t token, const float *h_in, float *out_logits, float *out_h_out) {
    cpu_adapter_t *a = (cpu_adapter_t *)ctx;
    int rc = sc_cpu_forward_mtp(a->cpu, token, h_in, a->mtp_pos, true, out_logits, out_h_out);
    if (rc == 0) a->mtp_pos++;
    return rc;
}

static int cpu_ad_state_truncate(void *ctx, uint32_t new_pos) {
    cpu_adapter_t *a = (cpu_adapter_t *)ctx;
    sc_cpu_reset_state(a->cpu);
    for (uint32_t p = 0; p < new_pos; ++p) {
        int rc = sc_cpu_forward_token(a->cpu, a->hist[p], p, false, NULL, NULL);
        if (rc != 0) return rc;
    }
    a->pos     = new_pos;
    a->mtp_pos = (new_pos > 0U) ? (new_pos - 1U) : 0U;
    return 0;
}

static void test_real_cpu_ref_4l_mtp(void) {
    ptr_list_t pl;
    memset(&pl, 0, sizeof(pl));
    g_rng = 0x51A7E202U;

    sc_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.n_layers             = 5U; /* 4 trunk + 1 MTP */
    hp.nextn_predict_layers = 1U;
    hp.hidden_size          = 64U;
    hp.hc_count             = 4U;
    hp.hc_low_rank          = 16U;
    hp.moe_ff_dim           = 32U;
    hp.shared_ff_dim        = 32U;
    hp.n_experts            = 8U;
    hp.n_experts_used       = 2U;
    hp.n_heads_q            = 4U;
    hp.n_heads_kv           = 2U;
    hp.key_length           = 32U;
    hp.value_length         = 32U;
    hp.rope_dim             = 16U;
    hp.rope_sections[0]     = 3; hp.rope_sections[1] = 3; hp.rope_sections[2] = 2; hp.rope_sections[3] = 0;
    hp.rope_freq_base       = 1e7f;
    hp.rms_eps              = 1e-6f;
    hp.idx_head_count       = 2U;
    hp.idx_key_length       = 16U;
    hp.idx_top_k            = 2048U;
    hp.ssm_conv_kernel      = 4U;
    hp.ssm_state_size       = 16U;
    hp.ssm_group_count      = 2U;
    hp.ssm_time_step_rank   = 4U;
    hp.ssm_inner_size       = 64U;
    hp.vocab_size           = 128U;
    hp.recurrent_layers[0] = 1; hp.recurrent_layers[1] = 1; hp.recurrent_layers[2] = 1;
    hp.recurrent_layers[3] = 0; hp.recurrent_layers[4] = 0;
    hp.compress_ratios[3]  = 4; hp.compress_ratios[4]  = 4;
    hp.n_ple_layers        = 1U;
    hp.ple_layers[0]       = 1;
    hp.ple_ngram_size      = 3U;
    hp.ple_heads_per_ngram = 4U;
    hp.ple_conv_kernel     = 4U;
    hp.ple_dim             = 8U;
    hp.ple_eos_token_id    = 127U;
    hp.ple_layer_multipliers[0] = 23703573157769ULL;
    hp.ple_layer_multipliers[1] = 20109073645365ULL;
    hp.ple_layer_multipliers[2] = 8052911324071ULL;
    for (uint32_t h = 0; h < 8U; ++h) {
        hp.ple_head_offsets[h]     = (uint64_t)h * 16ULL;
        hp.ple_head_vocab_sizes[h] = 16ULL;
    }

    const uint32_t D = hp.hidden_size, HC = hp.hc_count, HCD = HC * D, LR = hp.hc_low_rank;
    sc_mat_t tok_embd  = t_mat_q8(&pl, D, hp.vocab_size, 0.5f);
    sc_mat_t ple_table = t_mat_f32(&pl, hp.ple_dim, 128U, 0.4f);
    float   *out_hc_n  = t_ones_f32(&pl, HCD);
    sc_mat_t out_hc_d  = t_mat_q8(&pl, HCD, LR, 0.1f);
    sc_mat_t out_hc_u  = t_mat_f32(&pl, LR, HCD, 0.1f);
    sc_mat_t out_w     = t_mat_q8(&pl, D, hp.vocab_size, 0.1f);

    sc_cpu_layer_t layers[5];
    memset(layers, 0, sizeof(layers));
    for (uint32_t il = 0; il < 5U; ++il) {
        sc_cpu_layer_t *L = &layers[il];
        L->hc_attn_norm     = t_ones_f32(&pl, HCD);
        L->hc_attn_down_inj = t_mat_q8(&pl, HCD, LR + HC, 0.1f);
        L->hc_attn_up       = t_mat_f32(&pl, LR, HCD, 0.1f);
        L->hc_ffn_norm      = t_ones_f32(&pl, HCD);
        L->hc_ffn_down_inj  = t_mat_q8(&pl, HCD, LR + HC, 0.1f);
        L->hc_ffn_up        = t_mat_f32(&pl, LR, HCD, 0.1f);
        if (hp.recurrent_layers[il]) {
            uint32_t conv_dim = hp.ssm_state_size * hp.ssm_group_count * 2U + hp.ssm_inner_size;
            L->attn_qkv_gate  = t_mat_q8(&pl, D, conv_dim + hp.ssm_inner_size, 0.1f);
            L->ssm_beta_alpha = t_mat_q8(&pl, D, hp.ssm_time_step_rank * 2U, 0.1f);
            L->ssm_conv1d     = t_rand_f32(&pl, (size_t)conv_dim * hp.ssm_conv_kernel, 0.25f);
            L->ssm_dt         = t_rand_f32(&pl, hp.ssm_time_step_rank, 0.2f);
            float *a          = (float *)t_alloc(&pl, hp.ssm_time_step_rank * sizeof(float));
            for (uint32_t h = 0; h < hp.ssm_time_step_rank; ++h) a[h] = -rng_f32(0.05f, 0.3f);
            L->ssm_a          = a;
            L->ssm_norm       = t_ones_f32(&pl, hp.ssm_state_size);
            L->ssm_out        = t_mat_q8(&pl, hp.ssm_inner_size, D, 0.1f);
        } else {
            L->attn_q      = t_mat_q8(&pl, D, hp.n_heads_q * hp.key_length * 2U, 0.1f);
            L->attn_k      = t_mat_q8(&pl, D, hp.n_heads_kv * hp.key_length, 0.1f);
            L->attn_v      = t_mat_q8(&pl, D, hp.n_heads_kv * hp.key_length, 0.1f);
            L->attn_output = t_mat_q8(&pl, hp.n_heads_q * hp.key_length, D, 0.1f);
            L->attn_q_norm = t_ones_f32(&pl, hp.key_length);
            L->attn_k_norm = t_ones_f32(&pl, hp.key_length);
            L->idx_q_proj  = t_mat_f32(&pl, D, hp.idx_head_count * hp.idx_key_length, 0.15f);
            L->idx_k_proj  = t_mat_f32(&pl, D, hp.idx_key_length, 0.15f);
            L->idx_q_norm  = t_ones_f32(&pl, hp.idx_key_length);
            L->idx_k_norm  = t_ones_f32(&pl, hp.idx_key_length);
        }
        if (il == 1U) {
            L->has_ple        = true;
            L->ple_key        = t_mat_q8(&pl, 8U * hp.ple_dim, HCD, 0.1f);
            L->ple_value      = t_mat_q8(&pl, 8U * hp.ple_dim, D, 0.1f);
            L->ple_norm_key   = t_ones_f32(&pl, HCD);
            L->ple_norm_query = t_ones_f32(&pl, HCD);
            L->ple_norm_conv  = t_ones_f32(&pl, HCD);
            L->ple_conv1d     = t_rand_f32(&pl, (size_t)HCD * hp.ple_conv_kernel, 0.2f);
        }
        L->ffn_gate_inp       = t_mat_f32(&pl, D, hp.n_experts, 0.2f);
        L->ffn_gate_inp_shexp = t_rand_f32(&pl, D, 0.2f);
        L->ffn_gate_shexp     = t_mat_q8(&pl, D, hp.shared_ff_dim, 0.1f);
        L->ffn_up_shexp       = t_mat_q8(&pl, D, hp.shared_ff_dim, 0.1f);
        L->ffn_down_shexp     = t_mat_q8(&pl, hp.shared_ff_dim, D, 0.1f);
        L->mem_exp_gate = (sc_mat_t *)t_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
        L->mem_exp_up   = (sc_mat_t *)t_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
        L->mem_exp_down = (sc_mat_t *)t_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
        for (uint32_t e = 0; e < hp.n_experts; ++e) {
            L->mem_exp_gate[e] = t_mat_q8(&pl, D, hp.moe_ff_dim, 0.1f);
            L->mem_exp_up[e]   = t_mat_q8(&pl, D, hp.moe_ff_dim, 0.1f);
            L->mem_exp_down[e] = t_mat_q8(&pl, hp.moe_ff_dim, D, 0.1f);
        }
    }

    sc_cpu_mtp_t mtp;
    mtp.eh_proj      = t_mat_q8(&pl, 2U * D, D, 0.1f);
    mtp.enorm        = t_ones_f32(&pl, D);
    mtp.hnorm        = t_ones_f32(&pl, HCD);
    mtp.hc_head_norm = t_ones_f32(&pl, HCD);
    mtp.hc_head_down = t_mat_q8(&pl, HCD, LR, 0.1f);
    mtp.hc_head_up   = t_mat_f32(&pl, LR, HCD, 0.1f);

    sc_cpu_ctx_t *cpu = NULL;
    CHECK(sc_cpu_create_synthetic(&cpu, &hp, 128U, true, 1U, &tok_embd, &ple_table,
                                  out_hc_n, &out_hc_d, &out_hc_u, &out_w, layers, &mtp) == 0,
          "sc_cpu_create_synthetic failed");

    const int32_t prompt[16] = { 5, 12, 33, 44, 127, 7, 19, 25, 88, 91, 5, 12, 33, 44, 14, 2 };
    const size_t  n_gen      = 24U;
    int32_t       base_gen[24];
    float         base_final_logits[128];

    /* Baseline K=0 via raw sc_cpu_forward_token */
    sc_cpu_reset_state(cpu);
    float logits[128], h_last[256];
    for (uint32_t p = 0; p < 16U; ++p) {
        CHECK(sc_cpu_forward_token(cpu, prompt[p], p, p == 15U, logits, h_last) == 0, "base prefill");
    }
    int32_t cur = 0;
    for (uint32_t v = 1; v < 128U; ++v) if (logits[v] > logits[cur]) cur = (int32_t)v;
    base_gen[0] = cur;
    for (uint32_t g = 1; g < (uint32_t)n_gen; ++g) {
        CHECK(sc_cpu_forward_token(cpu, cur, 16U + g - 1U, true, logits, NULL) == 0, "base gen");
        cur = 0;
        for (uint32_t v = 1; v < 128U; ++v) if (logits[v] > logits[cur]) cur = (int32_t)v;
        base_gen[g] = cur;
    }
    CHECK(sc_cpu_forward_token(cpu, base_gen[n_gen - 1U], 16U + (uint32_t)n_gen - 1U, true, base_final_logits, NULL) == 0,
          "base final logits");

    /* Test K=1, 2, 3, 5, adaptive_k=true, enable_prompt_lookup=true against real cpu_ref */
    const struct { uint32_t k; bool adap; bool pld; const char *tag; } cfgs[] = {
        {1U, false, false, "K=1"},
        {2U, false, false, "K=2"},
        {3U, false, false, "K=3"},
        {5U, false, false, "K=5"},
        {5U, true,  false, "adaptive_k"},
        {5U, true,  true,  "adaptive_k+PLD"}
    };

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        cpu_adapter_t ad;
        memset(&ad, 0, sizeof(ad));
        ad.cpu        = cpu;
        ad.vocab_size = hp.vocab_size;
        ad.h_dim      = HCD;

        sc_cpu_reset_state(cpu);
        for (uint32_t p = 0; p < 16U; ++p) {
            ad.hist[p] = prompt[p];
            CHECK(sc_cpu_forward_token(cpu, prompt[p], p, p == 15U, logits, h_last) == 0, "ad prefill");
            if (p + 1U < 16U) {
                CHECK(sc_cpu_forward_mtp(cpu, prompt[p + 1U], h_last, p, false, NULL, NULL) == 0, "ad mtp prefill");
            }
        }
        ad.pos     = 16U;
        ad.mtp_pos = 15U;

        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx            = &ad;
        be.vocab_size     = hp.vocab_size;
        be.h_dim          = HCD;
        be.forward_batch  = cpu_ad_forward_batch;
        be.mtp_step       = cpu_ad_mtp_step;
        be.state_truncate = cpu_ad_state_truncate;

        sc_spec_config_t scfg = sc_spec_default_config();
        scfg.max_draft_k          = cfgs[ci].k;
        scfg.adaptive_k           = cfgs[ci].adap;
        scfg.enable_prompt_lookup = cfgs[ci].pld;

        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &scfg) == 0, "create cpu_ref spec");
        CHECK(sc_spec_reset(spec, prompt, 16U, 16U, h_last) == 0, "reset cpu_ref spec");

        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t gen[24];
        size_t prod = 0U;
        int32_t ctok = sc_spec_sample_logits(spec, logits, &sp);
        gen[prod++] = ctok;

        while (prod < n_gen) {
            int32_t em[1U + SC_MTP_MAX_K];
            int n_em = sc_spec_step(spec, ctok, &sp, em, NULL);
            CHECK(n_em >= 1, "cpu_ref step failed %d", n_em);
            for (int j = 0; j < n_em && prod < n_gen; ++j) gen[prod++] = em[j];
            ctok = em[n_em - 1];
        }

        CHECK(memcmp(gen, base_gen, sizeof(base_gen)) == 0,
              "cpu_ref 4L+MTP greedy mismatch in %s!", cfgs[ci].tag);

        /* Verify exact post-rollback state bit-identity at final position */
        CHECK(cpu_ad_state_truncate(&ad, 16U + (uint32_t)n_gen - 1U) == 0, "trunc check");
        float got_final_logits[128];
        CHECK(sc_cpu_forward_token(cpu, gen[n_gen - 1U], 16U + (uint32_t)n_gen - 1U, true, got_final_logits, NULL) == 0,
              "got final logits");
        float mx = 0.0f;
        for (uint32_t v = 0; v < 128U; ++v) {
            float d = fabsf(got_final_logits[v] - base_final_logits[v]);
            if (d > mx) mx = d;
        }
        CHECK(mx == 0.0f, "cpu_ref final logits diff=%.3e in %s!", mx, cfgs[ci].tag);
        sc_spec_free(spec);
    }

    sc_cpu_free(cpu);
    t_free_all(&pl);
    printf("PASS: Real cpu_ref 4L+PLE+DeltaNet+QSA+MoE+MTP (K=1,2,3,5, adaptive_k, PLD: 100%% bit-identical, diff=0.0e+00)\n");
}

/* ============================================================================
 * Test 4: Stochastic Rejection Sampling Statistical Exactness (Chi-Squared / TVD)
 * ========================================================================== */

#define STOCH_V 8U

typedef struct {
    float p_logits[STOCH_V];
    float q_logits[STOCH_V];
} stoch_be_t;

static int stoch_fwd(void *ctx, const int32_t *tokens, uint32_t n, float *out_logits, float *out_h) {
    (void)tokens; (void)out_h;
    const stoch_be_t *b = (const stoch_be_t *)ctx;
    if (out_logits) {
        for (uint32_t i = 0; i < n; ++i) {
            memcpy(out_logits + (size_t)i * STOCH_V, b->p_logits, sizeof(b->p_logits));
        }
    }
    return 0;
}

static int stoch_mtp(void *ctx, int32_t tok, const float *h_in, float *out_logits, float *out_h) {
    (void)tok; (void)h_in; (void)out_h;
    const stoch_be_t *b = (const stoch_be_t *)ctx;
    memcpy(out_logits, b->q_logits, sizeof(b->q_logits));
    return 0;
}

static int stoch_noop_trunc(void *ctx, uint32_t new_pos) { (void)ctx; (void)new_pos; return 0; }

static void compute_exact_probs(const float logits[STOCH_V], float temp, int top_k, float top_p, double out_p[STOCH_V]) {
    double max_z = -1e300;
    for (uint32_t i = 0; i < STOCH_V; ++i) {
        double z = (double)logits[i] / (double)temp;
        if (z > max_z) max_z = z;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < STOCH_V; ++i) {
        out_p[i] = exp((double)logits[i] / (double)temp - max_z);
        sum += out_p[i];
    }
    for (uint32_t i = 0; i < STOCH_V; ++i) out_p[i] /= sum;

    /* Sort indices descending */
    uint32_t ord[STOCH_V];
    for (uint32_t i = 0; i < STOCH_V; ++i) ord[i] = i;
    for (uint32_t i = 0; i < STOCH_V; ++i) {
        for (uint32_t j = i + 1U; j < STOCH_V; ++j) {
            if (out_p[ord[j]] > out_p[ord[i]]) {
                uint32_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
            }
        }
    }
    uint32_t keep = (top_k > 0 && (uint32_t)top_k < STOCH_V) ? (uint32_t)top_k : STOCH_V;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        uint32_t kp = 0U;
        for (uint32_t i = 0; i < keep; ++i) {
            cum += out_p[ord[i]];
            kp = i + 1U;
            if (cum >= (double)top_p) break;
        }
        keep = kp;
    }
    double mask[STOCH_V] = {0};
    double ks = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        mask[ord[i]] = out_p[ord[i]];
        ks += mask[ord[i]];
    }
    for (uint32_t i = 0; i < STOCH_V; ++i) out_p[i] = mask[i] / ks;
}

static void test_stochastic_distribution(void) {
    /* Deliberately strongly mismatched Q vs P to stress rejection & residual norm(max(0, P-Q))! */
    stoch_be_t sbe = {
        .p_logits = { 2.1f, 1.4f, 0.9f, 0.4f, 0.1f, -0.3f, -1.2f, -2.5f },
        .q_logits = { 0.2f, 2.3f, -0.8f, 1.5f, 0.9f, 0.7f, 0.0f, -0.5f }
    };

    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.ctx            = &sbe;
    be.vocab_size     = STOCH_V;
    be.h_dim          = 0U;
    be.forward_batch  = stoch_fwd;
    be.mtp_step       = stoch_mtp;
    be.state_truncate = stoch_noop_trunc;

    const uint64_t N_TRIALS = 200000ULL;

    /* Subtest A: General MTP draft Q != P with temp=0.85, top_k=6, top_p=0.92 */
    {
        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k          = 1U;
        cfg.adaptive_k           = false;
        cfg.enable_prompt_lookup = false;
        cfg.rng_seed             = 0xABCDEF123456ULL;

        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "stoch A create");
        sc_spec_sample_params_t sp = { 0.85f, 6, 0.92f };
        double p_exact[STOCH_V];
        compute_exact_probs(sbe.p_logits, sp.temperature, sp.top_k, sp.top_p, p_exact);

        uint64_t counts[STOCH_V] = {0};
        for (uint64_t t = 0; t < N_TRIALS; ++t) {
            int32_t out[1U + SC_MTP_MAX_K];
            int n_em = sc_spec_step(spec, 0, &sp, out, NULL);
            CHECK(n_em >= 1, "stoch A step");
            counts[out[0]]++; /* out[0] is the verified sample at position 0 (accepted draft OR residual!) */
            if ((t & 2047ULL) == 2047ULL) sc_spec_reset(spec, NULL, 0U, 0U, NULL);
        }

        double tvd = 0.0, chi2 = 0.0;
        for (uint32_t v = 0; v < STOCH_V; ++v) {
            double emp = (double)counts[v] / (double)N_TRIALS;
            tvd += 0.5 * fabs(emp - p_exact[v]);
            if (p_exact[v] > 0.0) {
                double exp_c = p_exact[v] * (double)N_TRIALS;
                double diff  = (double)counts[v] - exp_c;
                chi2 += (diff * diff) / exp_c;
            } else {
                CHECK(counts[v] == 0ULL, "stoch A sampled masked token %u (%llu times)!", v, (unsigned long long)counts[v]);
            }
        }
        printf("PASS: Stochastic MTP rejection sampling (N=%llu, temp=0.85, top_k=6, top_p=0.92): TVD=%.5f, chi2=%.2f\n",
               (unsigned long long)N_TRIALS, tvd, chi2);
        CHECK(tvd < 0.005, "stoch A TVD=%.5f too large!", tvd);
        CHECK(chi2 < 30.0, "stoch A chi2=%.2f too large!", chi2);
        sc_spec_free(spec);
    }

    /* Subtest B: Prompt-Lookup point-mass draft Q(d)=1 under stochastic temp=0.9 */
    {
        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k          = 1U;
        cfg.adaptive_k           = false;
        cfg.enable_prompt_lookup = true;
        cfg.rng_seed             = 0x777788889999ULL;

        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "stoch B create");
        sc_spec_sample_params_t sp = { 0.9f, 0, 1.0f };
        double p_exact[STOCH_V];
        compute_exact_probs(sbe.p_logits, sp.temperature, 0, 1.0f, p_exact);

        const int32_t seed_hist[4] = { 1, 2, 3, 1 }; /* + cur_tok=2 -> matches bigram (1,2) -> proposes d=3! */
        uint64_t counts[STOCH_V] = {0};
        uint64_t pld_hits = 0ULL;
        for (uint64_t t = 0; t < N_TRIALS; ++t) {
            sc_spec_reset(spec, seed_hist, 4U, 4U, NULL);
            int32_t out[1U + SC_MTP_MAX_K];
            sc_spec_step_info_t info;
            int n_em = sc_spec_step(spec, 2, &sp, out, &info);
            CHECK(n_em >= 1 && info.draft_source == SC_DRAFT_PLD, "stoch B expected PLD");
            if (info.draft_source == SC_DRAFT_PLD) pld_hits++;
            counts[out[0]]++;
        }

        double tvd = 0.0, chi2 = 0.0;
        for (uint32_t v = 0; v < STOCH_V; ++v) {
            double emp = (double)counts[v] / (double)N_TRIALS;
            tvd += 0.5 * fabs(emp - p_exact[v]);
            double exp_c = p_exact[v] * (double)N_TRIALS;
            double diff  = (double)counts[v] - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        printf("PASS: Stochastic PLD point-mass rejection (N=%llu, pld=%llu, temp=0.90): TVD=%.5f, chi2=%.2f\n",
               (unsigned long long)N_TRIALS, (unsigned long long)pld_hits, tvd, chi2);
        CHECK(tvd < 0.005, "stoch B TVD=%.5f too large!", tvd);
        CHECK(chi2 < 30.0, "stoch B chi2=%.2f too large!", chi2);
        sc_spec_free(spec);
    }
}

static void test_pld_persistent_corpus(void) {
    const char *cache_path = "scoria_test_pld_corpus.bin";
    remove(cache_path);

    const int32_t prompt[] = { 4, 8, 12, 16, 20, 24, 28, 31, 5, 9, 13, 17 };
    const size_t  n_prompt = sizeof(prompt) / sizeof(prompt[0]);
    const size_t  n_gen    = 36U;

    int32_t base_toks[36];
    mock_model_t *m_base = mock_create();
    run_mock_seq(m_base, 0U, false, false, prompt, n_prompt, n_gen, base_toks, NULL);
    mock_destroy(m_base);

    /* Session 1: record prompt + generated tokens into persistent PLD corpus cache */
    int n_saved = 0;
    {
        mock_model_t *m = mock_create();
        mock_reset(m);
        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m; be.vocab_size = MOCK_VOCAB; be.h_dim = MOCK_DIM; be.snap = &snap;
        be.forward_batch = mock_forward_batch; be.state_capture = mock_state_capture;
        be.state_restore = mock_state_restore; be.state_truncate = mock_state_truncate;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 0U; cfg.pld_max_k = 3U; cfg.enable_prompt_lookup = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "pld corpus s1 create");
        CHECK(sc_spec_pld_cache_load(spec, cache_path) == 0, "pld corpus s1 empty load");

        float logits[MOCK_VOCAB], h_last[MOCK_DIM];
        for (size_t i = 0; i < n_prompt; ++i)
            mock_step_one(m, prompt[i], (i + 1U == n_prompt) ? logits : NULL, (i + 1U == n_prompt) ? h_last : NULL);
        CHECK(sc_spec_reset(spec, prompt, n_prompt, (uint32_t)n_prompt, h_last) == 0, "pld corpus s1 reset");
        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t got[36];
        size_t prod = 0U;
        int32_t cur = sc_spec_sample_logits(spec, logits, &sp);
        got[prod++] = cur;
        while (prod < n_gen) {
            int32_t em[1U + SC_MTP_MAX_K];
            int ne = sc_spec_step(spec, cur, &sp, em, NULL);
            CHECK(ne >= 1, "pld corpus s1 step");
            for (int j = 0; j < ne && prod < n_gen; ++j) got[prod++] = em[j];
            cur = em[ne - 1];
        }
        CHECK(memcmp(got, base_toks, sizeof(base_toks)) == 0, "pld corpus s1 greedy mismatch");
        n_saved = sc_spec_pld_cache_save(spec, cache_path);
        CHECK(n_saved > 20, "pld corpus s1 saved too few entries (%d)", n_saved);
        sc_spec_free(spec);
        mock_destroy(m);
    }

    /* Session 2 (fresh context): load saved corpus and verify cross-session PLD hits + exact match */
    {
        mock_model_t *m = mock_create();
        mock_reset(m);
        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m; be.vocab_size = MOCK_VOCAB; be.h_dim = MOCK_DIM; be.snap = &snap;
        be.forward_batch = mock_forward_batch; be.state_capture = mock_state_capture;
        be.state_restore = mock_state_restore; be.state_truncate = mock_state_truncate;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 0U; cfg.pld_max_k = 3U; cfg.enable_prompt_lookup = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "pld corpus s2 create");
        int n_ld = sc_spec_pld_cache_load(spec, cache_path);
        CHECK(n_ld == n_saved, "pld corpus s2 loaded=%d != saved=%d", n_ld, n_saved);

        float logits[MOCK_VOCAB], h_last[MOCK_DIM];
        for (size_t i = 0; i < n_prompt; ++i)
            mock_step_one(m, prompt[i], (i + 1U == n_prompt) ? logits : NULL, (i + 1U == n_prompt) ? h_last : NULL);
        CHECK(sc_spec_reset(spec, prompt, n_prompt, (uint32_t)n_prompt, h_last) == 0, "pld corpus s2 reset");
        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t got[36];
        size_t prod = 0U;
        int32_t cur = sc_spec_sample_logits(spec, logits, &sp);
        got[prod++] = cur;
        while (prod < n_gen) {
            int32_t em[1U + SC_MTP_MAX_K];
            int ne = sc_spec_step(spec, cur, &sp, em, NULL);
            CHECK(ne >= 1, "pld corpus s2 step");
            for (int j = 0; j < ne && prod < n_gen; ++j) got[prod++] = em[j];
            cur = em[ne - 1];
        }
        sc_spec_stats_t st;
        sc_spec_get_stats(spec, &st);
        CHECK(memcmp(got, base_toks, sizeof(base_toks)) == 0, "pld corpus s2 greedy mismatch");
        CHECK(st.pld_drafted >= 20U && st.pld_accepted >= 20U,
              "pld corpus s2 expected cross-session hits (drafted=%llu accepted=%llu)",
              (unsigned long long)st.pld_drafted, (unsigned long long)st.pld_accepted);
        printf("PASS: LL8 persistent PLD corpus (saved=%d, s2 pld=%llu/%llu, avg=%.2f tok/step)\n",
               n_saved, (unsigned long long)st.pld_accepted, (unsigned long long)st.pld_drafted,
               st.avg_tokens_per_step);
        sc_spec_free(spec);
        mock_destroy(m);
    }

    remove(cache_path);
}

static void test_unified_pld_mtp_fallback(void) {
    /* 1. Greedy partial PLD (k_pld=2) + MTP suffix fill (k_mtp=1) -> total k=3, exact telemetry & 0.0e+00 rollback */
    {
        const int32_t prompt[] = { 1, 2, 3, 5, 6, 5, 6, 5 }; /* + cur_tok=6 -> 4-gram (5,6,5,6) avail=2 */
        const size_t  n_prompt = sizeof(prompt) / sizeof(prompt[0]);
        const int32_t cur_tok  = 6;

        mock_model_t *m_spec = mock_create();
        mock_model_t *m_gold = mock_create();
        m_spec->use_replay_mode = true;
        m_spec->mtp_mode        = 0;

        float log_s[MOCK_VOCAB], h_s[MOCK_DIM], log_g[MOCK_VOCAB];
        for (size_t i = 0; i < n_prompt; ++i) {
            mock_step_one(m_spec, prompt[i], (i + 1U == n_prompt) ? log_s : NULL, (i + 1U == n_prompt) ? h_s : NULL);
            mock_step_one(m_gold, prompt[i], (i + 1U == n_prompt) ? log_g : NULL, NULL);
        }

        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m_spec; be.vocab_size = MOCK_VOCAB; be.h_dim = MOCK_DIM; be.snap = &snap;
        be.forward_batch = mock_forward_batch; be.mtp_step = mock_mtp_step;
        be.state_capture = mock_state_capture; be.state_restore = mock_state_restore;
        be.state_truncate = mock_state_truncate;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 3U; cfg.pld_max_k = 3U; cfg.adaptive_k = false; cfg.enable_prompt_lookup = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p4-0a greedy create");
        CHECK(sc_spec_reset(spec, prompt, n_prompt, (uint32_t)n_prompt, h_s) == 0, "p4-0a greedy reset");

        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t emitted[1U + SC_MTP_MAX_K];
        sc_spec_step_info_t info;
        int n_em = sc_spec_step(spec, cur_tok, &sp, emitted, &info);
        CHECK(n_em >= 1 && info.k_drafted == 3U, "p4-0a expected k_drafted=3, got %u", info.k_drafted);

        sc_spec_stats_t st;
        sc_spec_get_stats(spec, &st);
        CHECK(st.pld_drafted == 2ULL && st.mtp_drafted == 1ULL,
              "p4-0a telemetry split mismatch: pld=%llu mtp=%llu",
              (unsigned long long)st.pld_drafted, (unsigned long long)st.mtp_drafted);
        CHECK(st.pld_accepted + st.mtp_accepted == st.total_accepted, "p4-0a accepted sum mismatch");

        mock_step_one(m_gold, cur_tok, log_g, NULL);
        for (int j = 0; j < n_em; ++j) {
            int32_t g_tok = sc_spec_sample_logits(spec, log_g, &sp);
            CHECK(g_tok == emitted[j], "p4-0a greedy mismatch at %d: %d != %d", j, emitted[j], g_tok);
            if (j + 1 < n_em) mock_step_one(m_gold, emitted[j], log_g, NULL);
        }
        CHECK(state_max_diff(&m_spec->st, &m_gold->st) == 0.0f, "p4-0a rollback state diff != 0");
        sc_spec_free(spec);
        mock_destroy(m_spec);
        mock_destroy(m_gold);
    }

    /* 2. Long-history (hl > 16) 3-gram skip when MTP is active vs retained when MTP is disabled */
    {
        int32_t prompt[22];
        for (int i = 0; i < 22; ++i) prompt[i] = 100 + i;
        prompt[2] = 7; prompt[3] = 8; prompt[4] = 9; prompt[5] = 42;
        prompt[20] = 7; prompt[21] = 8; /* + cur_tok=9 -> 3-gram (7,8,9), no 4-gram */

        mock_model_t *m = mock_create();
        mock_reset(m);
        float logits[MOCK_VOCAB], h_last[MOCK_DIM];
        for (size_t i = 0; i < 22U; ++i)
            mock_step_one(m, prompt[i], (i == 21U) ? logits : NULL, (i == 21U) ? h_last : NULL);

        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m; be.vocab_size = MOCK_VOCAB; be.h_dim = MOCK_DIM; be.snap = &snap;
        be.forward_batch = mock_forward_batch; be.mtp_step = mock_mtp_step;
        be.state_capture = mock_state_capture; be.state_restore = mock_state_restore;
        be.state_truncate = mock_state_truncate;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 1U; cfg.pld_max_k = 3U; cfg.adaptive_k = false; cfg.enable_prompt_lookup = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p4-0a 3gram-skip create");
        CHECK(sc_spec_reset(spec, prompt, 22U, 22U, h_last) == 0, "p4-0a 3gram-skip reset");
        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t out[1U + SC_MTP_MAX_K];
        sc_spec_step_info_t info;
        CHECK(sc_spec_step(spec, 9, &sp, out, &info) >= 1, "p4-0a 3gram-skip step");
        CHECK(info.draft_source == SC_DRAFT_MTP && info.k_drafted == 1U,
              "p4-0a expected MTP to bypass noisy 3-gram (src=%d k=%u)", (int)info.draft_source, info.k_drafted);
        sc_spec_free(spec);

        mock_reset(m);
        for (size_t i = 0; i < 22U; ++i) mock_step_one(m, prompt[i], NULL, NULL);
        cfg.max_draft_k = 0U; be.mtp_step = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p4-0a pld-only create");
        CHECK(sc_spec_reset(spec, prompt, 22U, 22U, NULL) == 0, "p4-0a pld-only reset");
        CHECK(sc_spec_step(spec, 9, &sp, out, &info) >= 1, "p4-0a pld-only step");
        CHECK(info.draft_source == SC_DRAFT_PLD && info.k_drafted == 3U,
              "p4-0a expected 3-gram active when MTP disabled (src=%d k=%u)", (int)info.draft_source, info.k_drafted);
        sc_spec_free(spec);
        mock_destroy(m);
    }

    /* 3. Hybrid stochastic exactness: slot 0 from PLD (Q=1) + slots 1..2 from MTP (Q=draft_probs) */
    {
        stoch_be_t sbe = {
            .p_logits = { 2.1f, 1.4f, 0.9f, 0.4f, 0.1f, -0.3f, -1.2f, -2.5f },
            .q_logits = { 0.2f, 2.3f, -0.8f, 1.5f, 0.9f, 0.7f, 0.0f, -0.5f }
        };
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = &sbe; be.vocab_size = STOCH_V; be.h_dim = 0U;
        be.forward_batch = stoch_fwd; be.mtp_step = stoch_mtp; be.state_truncate = stoch_noop_trunc;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 3U; cfg.pld_max_k = 3U; cfg.adaptive_k = false;
        cfg.enable_prompt_lookup = true; cfg.rng_seed = 0x13572468ACE0ULL;

        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p4-0a stoch create");
        sc_spec_sample_params_t sp = { 0.9f, 0, 1.0f };
        double p_exact[STOCH_V];
        compute_exact_probs(sbe.p_logits, sp.temperature, 0, 1.0f, p_exact);

        const uint64_t N_TRIALS = 200000ULL;
        const int32_t seed_hist[7] = { 2, 3, 4, 1, 1, 1, 1 }; /* + cur_tok=1 -> 4-gram (1,1,1,1) avail=1 */
        uint64_t c0[STOCH_V] = {0}, c1[STOCH_V] = {0}, n1 = 0ULL;
        uint64_t tot_pld = 0ULL, tot_mtp = 0ULL;
        for (uint64_t t = 0; t < N_TRIALS; ++t) {
            sc_spec_reset(spec, seed_hist, 7U, 7U, NULL);
            int32_t out[1U + SC_MTP_MAX_K];
            int n_em = sc_spec_step(spec, 1, &sp, out, NULL);
            CHECK(n_em >= 1, "p4-0a stoch step");
            c0[out[0]]++;
            if (n_em >= 2) { c1[out[1]]++; n1++; }
            sc_spec_stats_t st;
            sc_spec_get_stats(spec, &st);
            tot_pld += st.pld_drafted;
            tot_mtp += st.mtp_drafted;
        }
        CHECK(tot_pld == N_TRIALS && tot_mtp == 2ULL * N_TRIALS,
              "p4-0a stoch split mismatch: pld=%llu mtp=%llu",
              (unsigned long long)tot_pld, (unsigned long long)tot_mtp);

        double tvd0 = 0.0, tvd1 = 0.0;
        for (uint32_t v = 0; v < STOCH_V; ++v) {
            tvd0 += 0.5 * fabs((double)c0[v] / (double)N_TRIALS - p_exact[v]);
            tvd1 += 0.5 * fabs((double)c1[v] / (double)n1       - p_exact[v]);
        }
        printf("PASS: P4-0a Unified PLD+MTP fallback (greedy rollback=0.0e+00, 3g-bypass, stoch TVD0=%.5f TVD1=%.5f)\n",
               tvd0, tvd1);
        CHECK(tvd0 < 0.005 && tvd1 < 0.015, "p4-0a stoch TVD too large: %.5f / %.5f", tvd0, tvd1);
        sc_spec_free(spec);
    }

    /* 4. P4-3 Extended PLD M=9..12 (pld_max_k = 11) + replay rollback exactness */
    {
        int32_t prompt[40];
        prompt[0] = 10; prompt[1] = 11; prompt[2] = 12; prompt[3] = 13;
        for (int i = 0; i < 12; ++i) prompt[4 + i] = 20 + i;  /* 12 continuation tokens */
        for (int i = 16; i < 36; ++i) prompt[i] = 100 + i;   /* unique middle tokens */
        prompt[36] = 10; prompt[37] = 11; prompt[38] = 12; prompt[39] = 13;
        int32_t p35_11[16];
        uint32_t k11 = sc_spec_prompt_lookup(prompt, 40U, 4096U, SC_SPEC_MAX_K, p35_11);
        CHECK(k11 == SC_SPEC_MAX_K, "P4-3 expected sc_spec_prompt_lookup k=%u, got %u", SC_SPEC_MAX_K, k11);

        mock_model_t *m_spec = mock_create();
        mock_model_t *m_gold = mock_create();
        m_spec->use_replay_mode = true;
        mock_reset(m_spec);
        mock_reset(m_gold);

        float log_g[MOCK_VOCAB];
        for (size_t i = 0; i < 39U; ++i) {
            mock_step_one(m_spec, prompt[i], NULL, NULL);
            mock_step_one(m_gold, prompt[i], NULL, NULL);
        }
        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m_spec; be.vocab_size = MOCK_VOCAB; be.h_dim = 0U; be.snap = &snap;
        be.forward_batch = mock_forward_batch; be.state_capture = mock_state_capture;
        be.state_restore = mock_state_restore; be.state_truncate = mock_state_truncate;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 0U; cfg.pld_max_k = SC_SPEC_MAX_K; cfg.enable_prompt_lookup = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p4-3 pld11 create");
        CHECK(sc_spec_reset(spec, prompt, 39U, 39U, NULL) == 0, "p4-3 pld11 reset");

        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t cur_tok = prompt[39]; /* completes 4-gram [10,11,12,13] -> drafts 11 tokens (M=12) */
        int32_t out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;
        int n_em = sc_spec_step(spec, cur_tok, &sp, out, &info);
        CHECK(n_em >= 1 && info.k_drafted == SC_SPEC_MAX_K, "p4-3 expected k_drafted=%u, got %u",
              SC_SPEC_MAX_K, info.k_drafted);

        mock_step_one(m_gold, cur_tok, log_g, NULL);
        for (int j = 0; j < n_em; ++j) {
            int32_t g_tok = sc_spec_sample_logits(spec, log_g, &sp);
            CHECK(g_tok == out[j], "p4-3 mismatch at %d: %d != %d", j, out[j], g_tok);
            if (j + 1 < n_em) mock_step_one(m_gold, out[j], log_g, NULL);
        }
        CHECK(state_max_diff(&m_spec->st, &m_gold->st) == 0.0f, "p4-3 rollback diff != 0");
        printf("PASS: P4-3 Extended PLD M=%u verify (k_drafted=%u, rollback=0.0e+00)\n",
               1U + SC_SPEC_MAX_K, info.k_drafted);
        sc_spec_free(spec);
        mock_destroy(m_spec);
        mock_destroy(m_gold);
    }
}

typedef struct {
    int32_t logits_top[8];
    int32_t draft_tok[8];
    float   regrets[8];
    uint32_t n_calls;
} asd_mock_t;

static int asd_mock_fwd_regret(
    void          *ctx,
    const int32_t *tokens,
    uint32_t       n,
    int32_t       *out_argmax_ids,
    float         *out_regrets
) {
    (void)tokens;
    asd_mock_t *am = (asd_mock_t *)ctx;
    am->n_calls++;
    for (uint32_t i = 0U; i < n; ++i) {
        out_argmax_ids[i] = am->logits_top[i];
        if (out_regrets && i + 1U < n) {
            out_regrets[i] = am->regrets[i];
        }
    }
    return 0;
}

static int asd_mock_fwd_greedy(
    void          *ctx,
    const int32_t *tokens,
    uint32_t       n,
    int32_t       *out_argmax_ids
) {
    return asd_mock_fwd_regret(ctx, tokens, n, out_argmax_ids, NULL);
}

static int asd_mock_fwd_logits(
    void          *ctx,
    const int32_t *tokens,
    uint32_t       n,
    float         *out_logits_all,
    float         *out_h_all
) {
    (void)tokens;
    (void)out_h_all;
    asd_mock_t *am = (asd_mock_t *)ctx;
    for (uint32_t i = 0U; i < n; ++i) {
        float *dst = out_logits_all + (size_t)i * 8U;
        for (uint32_t v = 0U; v < 8U; ++v) dst[v] = -10.0f;
        dst[am->logits_top[i]] = 10.0f;
        if (i + 1U < n && am->draft_tok[i] != am->logits_top[i]) {
            dst[am->draft_tok[i]] = 10.0f - am->regrets[i];
        }
    }
    return 0;
}

static int asd_mock_mtp_greedy(
    void     *ctx,
    int32_t   token,
    uint32_t  step_idx,
    uint32_t  h_select_idx,
    int32_t  *out_argmax_id
) {
    (void)token;
    (void)h_select_idx;
    asd_mock_t *am = (asd_mock_t *)ctx;
    *out_argmax_id = am->draft_tok[step_idx];
    return 0;
}

static int asd_mock_noop_trunc(void *ctx, uint32_t new_pos) {
    (void)ctx; (void)new_pos; return 0;
}

static void test_p4_4_asd_and_suffix_tree(void) {
    /* 1. SuffixDecoding CPU Suffix Tree: multi-branch DP beats recency-only 4-gram, longest match, 3-gram conf gate, 0.0 rollback */
    {
        /* History: [10,11,12,13] followed twice by [20,21,22,23] (expected=4*0.4=1.6),
         * twice by [30,31]/[30,32] (branches), and ONCE at the very end by [99] (most recent!).
         * Old pld_h4 returns [99]; SuffixDecoding DP picks [20,21,22,23]! */
        const int32_t prompt[] = {
            10, 11, 12, 13, 20, 21, 22, 23,
            10, 11, 12, 13, 20, 21, 22, 23,
            10, 11, 12, 13, 30, 31,
            10, 11, 12, 13, 30, 32,
            10, 11, 12, 13, 99,
            10, 11, 12
        };
        const size_t n_prompt = sizeof(prompt) / sizeof(prompt[0]);

        mock_model_t *m_spec = mock_create();
        mock_model_t *m_gold = mock_create();
        m_spec->use_replay_mode = true;
        mock_reset(m_spec);
        mock_reset(m_gold);

        float log_g[MOCK_VOCAB];
        for (size_t i = 0; i < n_prompt; ++i) {
            mock_step_one(m_spec, prompt[i], NULL, NULL);
            mock_step_one(m_gold, prompt[i], NULL, NULL);
        }

        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m_spec; be.vocab_size = MOCK_VOCAB; be.h_dim = 0U; be.snap = &snap;
        be.forward_batch = mock_forward_batch; be.state_capture = mock_state_capture;
        be.state_restore = mock_state_restore; be.state_truncate = mock_state_truncate;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 0U; cfg.pld_max_k = 4U;
        cfg.enable_prompt_lookup = true; cfg.enable_suffix_tree = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p4-4 st create");
        CHECK(sc_spec_reset(spec, prompt, n_prompt, (uint32_t)n_prompt, NULL) == 0, "p4-4 st reset");

        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;
        /* cur_tok = 13 completes [10,11,12,13] */
        int n_em = sc_spec_step(spec, 13, &sp, out, &info);
        CHECK(n_em >= 1 && info.draft_source == SC_DRAFT_PLD && info.k_drafted == 4U,
              "p4-4 st expected k_drafted=4 from SuffixTree (src=%d k=%u)", (int)info.draft_source, info.k_drafted);

        /* Verify 100% lossless greedy parity & 0.0 rollback diff against unspeculated golden model */
        mock_step_one(m_gold, 13, log_g, NULL);
        for (int j = 0; j < n_em; ++j) {
            int32_t g_tok = sc_spec_sample_logits(spec, log_g, &sp);
            CHECK(g_tok == out[j], "p4-4 st lossless mismatch at %d: %d != %d", j, out[j], g_tok);
            if (j + 1 < n_em) mock_step_one(m_gold, out[j], log_g, NULL);
        }
        CHECK(state_max_diff(&m_spec->st, &m_gold->st) == 0.0f, "p4-4 st rollback diff != 0");
        sc_spec_free(spec);
        mock_destroy(m_spec);
        mock_destroy(m_gold);

        /* Also verify SuffixTree selects the exact [20,21,22,23] DP path over recency [99] */
        asd_mock_t am;
        memset(&am, 0, sizeof(am));
        am.logits_top[0] = 20; am.logits_top[1] = 21; am.logits_top[2] = 22; am.logits_top[3] = 23;
        sc_spec_backend_t abe;
        memset(&abe, 0, sizeof(abe));
        abe.ctx = &am; abe.vocab_size = 64U; abe.h_dim = 0U;
        abe.forward_batch = mock_forward_batch; /* unused because greedy callback is provided */
        abe.forward_batch_greedy = asd_mock_fwd_greedy;
        abe.state_truncate = asd_mock_noop_trunc;
        /* wait: forward_batch_greedy_regret isn't needed when asd_regret_thresh == 0 */
        sc_spec_ctx_t *spec2 = NULL;
        CHECK(sc_spec_create(&spec2, &abe, &cfg) == 0, "p4-4 st2 create");
        CHECK(sc_spec_reset(spec2, prompt, n_prompt, (uint32_t)n_prompt, NULL) == 0, "p4-4 st2 reset");
        am.logits_top[4] = 24;
        n_em = sc_spec_step(spec2, 13, &sp, out, &info);
        CHECK(n_em == 5 && out[0] == 20 && out[1] == 21 && out[2] == 22 && out[3] == 23 && out[4] == 24,
              "p4-4 st expected DP path [20,21,22,23,24], got n_em=%d [%d,%d,%d,%d]",
              n_em, out[0], out[1], out[2], out[3]);
        sc_spec_free(spec2);
    }

    /* 2. SuffixTree with active MTP: 1-hit 3-gram bypassed, 2-hit deterministic 3-gram accepted */
    {
        int32_t prompt[24];
        for (int i = 0; i < 24; ++i) prompt[i] = 100 + i;
        prompt[2] = 7; prompt[3] = 8; prompt[4] = 9; prompt[5] = 42;
        prompt[22] = 7; prompt[23] = 8; /* 1-hit 3-gram (7,8,9) -> bypass */
        asd_mock_t am;
        memset(&am, 0, sizeof(am));
        am.draft_tok[0] = 55; am.logits_top[0] = 55; am.logits_top[1] = 56;
        sc_spec_backend_t abe;
        memset(&abe, 0, sizeof(abe));
        abe.ctx = &am; abe.vocab_size = 200U; abe.h_dim = 0U;
        abe.forward_batch = asd_mock_fwd_logits;
        abe.forward_batch_greedy = asd_mock_fwd_greedy;
        abe.mtp_step_greedy = asd_mock_mtp_greedy;
        abe.state_truncate = asd_mock_noop_trunc;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 1U; cfg.pld_max_k = 3U; cfg.adaptive_k = false;
        cfg.enable_prompt_lookup = true; cfg.enable_suffix_tree = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &abe, &cfg) == 0, "p4-4 st 3g create");
        CHECK(sc_spec_reset(spec, prompt, 24U, 24U, NULL) == 0, "p4-4 st 3g reset");
        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;
        CHECK(sc_spec_step(spec, 9, &sp, out, &info) == 2 && info.draft_source == SC_DRAFT_MTP,
              "p4-4 st expected 1-hit 3-gram bypass to MTP (src=%d)", (int)info.draft_source);

        /* Now repeat (7,8,9)->42,43 twice -> deterministic 2-hit 3-gram should fire! */
        prompt[5] = 42; prompt[6] = 43;
        prompt[7] = 7;  prompt[8] = 8; prompt[9] = 9; prompt[10] = 42; prompt[11] = 43;
        am.logits_top[0] = 42; am.logits_top[1] = 43; am.logits_top[2] = 44;
        CHECK(sc_spec_reset(spec, prompt, 24U, 24U, NULL) == 0, "p4-4 st 3g2 reset");
        int n_em = sc_spec_step(spec, 9, &sp, out, &info);
        CHECK(n_em >= 2 && info.draft_source == SC_DRAFT_PLD && out[0] == 42 && out[1] == 43,
              "p4-4 st expected 2-hit 3-gram PLD hit (src=%d out0=%d out1=%d)",
              (int)info.draft_source, out[0], out[1]);
        sc_spec_free(spec);
    }

    /* 3. ASD Relaxed Verification: regret gate, cumulative cap, protected stop token, GPU regret callback & CPU logits */
    {
        asd_mock_t am;
        memset(&am, 0, sizeof(am));
        am.draft_tok[0]  = 3; am.draft_tok[1]  = 4; am.draft_tok[2]  = 5;
        am.logits_top[0] = 1; am.logits_top[1] = 2; am.logits_top[2] = 5; am.logits_top[3] = 6;
        am.regrets[0]    = 0.30f; /* small regret -> pass under threshold 0.50 */
        am.regrets[1]    = 0.35f; /* cum = 0.65 > 0.50 -> must stop here! */
        am.regrets[2]    = 0.00f;

        sc_spec_backend_t abe;
        memset(&abe, 0, sizeof(abe));
        abe.ctx = &am; abe.vocab_size = 8U; abe.h_dim = 0U;
        abe.forward_batch = asd_mock_fwd_logits;
        abe.forward_batch_greedy = asd_mock_fwd_greedy;
        abe.forward_batch_greedy_regret = asd_mock_fwd_regret;
        abe.mtp_step_greedy = asd_mock_mtp_greedy;
        abe.state_truncate = asd_mock_noop_trunc;

        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
        int32_t out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;

        /* 3a. Default lossless (asd_regret_thresh = 0.0f): rejects draft[0]=3 and emits logits_top[0]=1 */
        sc_spec_config_t cfg0 = sc_spec_default_config();
        cfg0.max_draft_k = 3U; cfg0.adaptive_k = false; cfg0.enable_prompt_lookup = false;
        cfg0.asd_regret_thresh = 0.0f;
        sc_spec_ctx_t *s0 = NULL;
        CHECK(sc_spec_create(&s0, &abe, &cfg0) == 0, "p4-4 asd0 create");
        int n0 = sc_spec_step(s0, 0, &sp, out, &info);
        CHECK(n0 == 1 && out[0] == 1 && info.k_accepted == 0U,
              "p4-4 asd0 expected exact reject (n=%d out0=%d)", n0, out[0]);
        sc_spec_free(s0);

        /* 3b. Opt-in ASD (asd_regret_thresh = 0.50f) via GPU regret callback: accepts draft[0]=3, rejects draft[1] due to cum cap */
        sc_spec_config_t cfg1 = cfg0;
        cfg1.asd_regret_thresh = 0.50f;
        sc_spec_ctx_t *s1 = NULL;
        CHECK(sc_spec_create(&s1, &abe, &cfg1) == 0, "p4-4 asd1 create");
        int n1 = sc_spec_step(s1, 0, &sp, out, &info);
        sc_spec_stats_t st1;
        sc_spec_get_stats(s1, &st1);
        CHECK(n1 == 2 && out[0] == 3 && out[1] == 2 && info.k_accepted == 1U && st1.asd_accepted == 1ULL,
              "p4-4 asd1 expected [3,2] cum-cap (n=%d [%d,%d] asd=%llu)",
              n1, out[0], out[1], (unsigned long long)st1.asd_accepted);

        /* 3c. Bridge mismatch + exact suffix match (cum=0.30, draft[1]==top[1], draft[2]==top[2] -> emit 4 tokens!) */
        am.logits_top[1] = 4; am.regrets[1] = 0.0f; am.regrets[2] = 0.0f;
        sc_spec_reset(s1, NULL, 0U, 0U, NULL);
        int n2 = sc_spec_step(s1, 0, &sp, out, &info);
        CHECK(n2 == 4 && out[0] == 3 && out[1] == 4 && out[2] == 5 && out[3] == 6,
              "p4-4 asd bridge suffix expected [3,4,5,6], got n=%d", n2);

        /* 3d. Protected stop token must NEVER be approx-accepted */
        cfg1.n_asd_protected = 1U; cfg1.asd_protected[0] = 3;
        sc_spec_ctx_t *s_prot = NULL;
        CHECK(sc_spec_create(&s_prot, &abe, &cfg1) == 0, "p4-4 prot create");
        int n_prot = sc_spec_step(s_prot, 0, &sp, out, &info);
        CHECK(n_prot == 1 && out[0] == 1, "p4-4 protected token must reject (n=%d out0=%d)", n_prot, out[0]);
        sc_spec_free(s_prot);
        sc_spec_free(s1);
    }

    printf("PASS: P4-4 SuffixDecoding CPU Suffix Tree + ASD Regret Gate (lossless=0.0e+00, DP path, cum-cap, protected)\n");
}

typedef struct {
    uint32_t pos;
    uint32_t mtp_calls;
} tr_mock_t;

static int tr_mock_fb_noop(void *c, const int32_t *t, uint32_t n, float *l, float *h) {
    (void)c; (void)t; (void)n; (void)l; (void)h;
    return 0;
}

static int tr_mock_fb_top3(void *c, const int32_t *tokens, uint32_t n, int32_t *out_top3, float *out_regrets) {
    tr_mock_t *tm = (tr_mock_t *)c;
    for (uint32_t i = 0U; i < n; ++i) {
        int32_t x = tokens[i];
        int32_t y = (x + 1) & 7;
        out_top3[i * 3U + 0U] = y;
        out_top3[i * 3U + 1U] = (y + 1) & 7;
        out_top3[i * 3U + 2U] = (y + 2) & 7;
        if (out_regrets && i + 1U < n) out_regrets[i] = 0.0f;
    }
    tm->pos += n;
    return 0;
}

static int tr_mock_mtp_top3(void *c, int32_t tok, uint32_t step_idx, uint32_t h_sel, int32_t out_top3[3]) {
    (void)step_idx; (void)h_sel;
    tr_mock_t *tm = (tr_mock_t *)c;
    tm->mtp_calls++;
    int32_t y = (tok + 1) & 7;
    out_top3[0] = y; out_top3[1] = (y + 1) & 7; out_top3[2] = (y + 2) & 7;
    return 0;
}

static int tr_mock_trunc(void *c, uint32_t new_pos) {
    ((tr_mock_t *)c)->pos = new_pos;
    return 0;
}

static void test_p6_5_token_recycling(void) {
    tr_mock_t tm = { 0U, 0U };
    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.ctx = &tm; be.vocab_size = 16U; be.h_dim = 0U;
    be.forward_batch = tr_mock_fb_noop;
    be.forward_batch_greedy_top3 = tr_mock_fb_top3;
    be.mtp_step_greedy_top3 = tr_mock_mtp_top3;
    be.state_truncate = tr_mock_trunc;

    sc_spec_config_t cfg = sc_spec_default_config();
    cfg.max_draft_k = 1U; cfg.pld_max_k = 3U; cfg.adaptive_k = false; cfg.enable_prompt_lookup = false;
    sc_spec_ctx_t *spec = NULL;
    CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p6-5 tr create");

    /* Seed prompt with repeated transitions only at hits=1 initially; after 2 observations TR takes over */
    const int32_t prompt[4] = { 0, 1, 2, 3 };
    CHECK(sc_spec_reset(spec, prompt, 4U, 4U, NULL) == 0, "p6-5 tr reset");
    tm.pos = 4U;

    sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
    int32_t cur = 4;
    int32_t emitted[40];
    uint32_t n_emit = 0U;
    while (n_emit < 32U) {
        int32_t step_out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;
        int n = sc_spec_step(spec, cur, &sp, step_out, &info);
        CHECK(n >= 1, "p6-5 tr step");
        for (int i = 0; i < n && n_emit < 32U; ++i) emitted[n_emit++] = step_out[i];
        cur = step_out[n - 1];
    }
    sc_spec_stats_t st;
    sc_spec_get_stats(spec, &st);
    for (uint32_t i = 0U; i < 32U; ++i) {
        CHECK(emitted[i] == (int32_t)((5U + i) & 7U), "p6-5 tr lossless mismatch at %u: got %d", i, emitted[i]);
    }
    CHECK(st.tr_drafted > 0ULL && st.tr_accepted == st.tr_drafted && st.avg_tokens_per_step > 2.5,
          "p6-5 expected TR hits & >2.5 tok/step (tr=%llu/%llu avg=%.2f mtp_calls=%u)",
          (unsigned long long)st.tr_accepted, (unsigned long long)st.tr_drafted, st.avg_tokens_per_step, tm.mtp_calls);
    sc_spec_free(spec);
    printf("PASS: P6-5 Token Recycling L3 <2MB Top-3 adjacency (tr=%llu/%llu, avg=%.2f tok/step, mtp_calls=%u, lossless)\n",
           (unsigned long long)st.tr_accepted, (unsigned long long)st.tr_drafted, st.avg_tokens_per_step, tm.mtp_calls);
}

typedef struct {
    uint32_t pos;
    uint32_t mtp_pos;
    float    margin;
} evict_mock_t;

static int evict_mock_fb(void *c, const int32_t *tokens, uint32_t n, float *out_logits, float *out_h) {
    evict_mock_t *em = (evict_mock_t *)c;
    const uint32_t V = 16U;
    for (uint32_t i = 0U; i < n; ++i) {
        if (out_logits) {
            for (uint32_t v = 0U; v < V; ++v) out_logits[i * V + v] = -5.0f;
            int32_t nxt = (tokens[i] + 1) & 15;
            out_logits[i * V + nxt] = 5.0f;
        }
        if (out_h) out_h[i] = (float)(tokens[i] & 15);
    }
    em->pos += n;
    return 0;
}

static int evict_mock_mtp_top3_margin(
    void    *c,
    int32_t  token,
    uint32_t step_idx,
    uint32_t h_sel,
    int32_t  out_top3[3],
    float   *out_margin
) {
    (void)step_idx; (void)h_sel;
    evict_mock_t *em = (evict_mock_t *)c;
    int32_t nxt = (token + 1) & 15;
    out_top3[0] = nxt; out_top3[1] = (nxt + 1) & 15; out_top3[2] = (nxt + 2) & 15;
    if (out_margin) *out_margin = em->margin;
    em->mtp_pos++;
    return 0;
}

static int evict_mock_fb_greedy(void *c, const int32_t *tokens, uint32_t n, int32_t *out_ids) {
    evict_mock_t *em = (evict_mock_t *)c;
    for (uint32_t i = 0U; i < n; ++i) out_ids[i] = (tokens[i] + 1) & 15;
    em->pos += n;
    return 0;
}

static int evict_mock_trunc(void *c, uint32_t new_pos) {
    evict_mock_t *em = (evict_mock_t *)c;
    if (new_pos < em->pos) {
        em->pos = new_pos;
        em->mtp_pos = (new_pos > 0U) ? (new_pos - 1U) : 0U;
    } else if (em->mtp_pos > new_pos) {
        em->mtp_pos = new_pos;
    }
    return 0;
}

static int evict_mock_mtp_logits(void *c, int32_t token, const float *h_in, float *out_logits, float *out_h) {
    (void)h_in;
    evict_mock_t *em = (evict_mock_t *)c;
    for (uint32_t v = 0U; v < 16U; ++v) out_logits[v] = 0.0f;
    int32_t nxt = (token + 1) & 15;
    out_logits[nxt] = em->margin;
    out_logits[(nxt + 1) & 15] = 0.0f;
    if (out_h) out_h[0] = 1.0f;
    em->mtp_pos++;
    return 0;
}

static void test_p7_1_evict_truncation(void) {
    evict_mock_t em = { 0U, 0U, 4.0f };
    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.ctx = &em; be.vocab_size = 16U; be.h_dim = 0U;
    be.forward_batch = evict_mock_fb;
    be.forward_batch_greedy = evict_mock_fb_greedy;
    be.mtp_step = evict_mock_mtp_logits;
    be.mtp_step_greedy_top3_margin = evict_mock_mtp_top3_margin;
    be.state_truncate = evict_mock_trunc;

    sc_spec_config_t cfg = sc_spec_default_config();
    cfg.max_draft_k = 3U; cfg.adaptive_k = false; cfg.enable_prompt_lookup = false;
    cfg.evict_miss_penalty = 0.35f;

    /* 1. High margin (4.0 -> conf~0.982): keeps K=3, 0 truncations */
    sc_spec_ctx_t *spec = NULL;
    CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p7-1 evict create");
    CHECK(sc_spec_reset(spec, NULL, 0U, 0U, NULL) == 0, "p7-1 reset high");
    sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
    int32_t out[1U + SC_SPEC_MAX_K];
    sc_spec_step_info_t info;
    int n_hi = sc_spec_step(spec, 0, &sp, out, &info);
    sc_spec_stats_t st;
    sc_spec_get_stats(spec, &st);
    CHECK(n_hi == 4 && info.k_drafted == 3U && st.evict_truncated == 0ULL,
          "p7-1 high margin should keep K=3 (n=%d kd=%u trunc=%llu)",
          n_hi, info.k_drafted, (unsigned long long)st.evict_truncated);
    CHECK(em.pos == 4U && em.mtp_pos == 3U, "p7-1 mtp_pos consistent after K=3 (%u/%u)", em.pos, em.mtp_pos);

    /* 2. Low margin (0.1 -> conf~0.525): truncates to K=1, evict_truncated > 0 */
    em.pos = 0U; em.mtp_pos = 0U; em.margin = 0.1f;
    sc_spec_reset_stats(spec);
    CHECK(sc_spec_reset(spec, NULL, 0U, 0U, NULL) == 0, "p7-1 reset low");
    int n_lo = sc_spec_step(spec, 0, &sp, out, &info);
    sc_spec_get_stats(spec, &st);
    CHECK(info.k_drafted == 1U && st.evict_truncated >= 2ULL,
          "p7-1 low margin should truncate to K=1 (kd=%u trunc=%llu)",
          info.k_drafted, (unsigned long long)st.evict_truncated);
    CHECK(n_lo == 2 && em.pos == 2U && em.mtp_pos == 2U, "p7-1 mtp_pos consistent after trunc (%u/%u)", em.pos, em.mtp_pos);

    /* 3. Bit-for-bit lossless equivalence vs K=0 (greedy and seeded stochastic) */
    sc_spec_config_t cfg_k0 = cfg;
    cfg_k0.max_draft_k = 0U; cfg_k0.evict_miss_penalty = 0.0f;
    sc_spec_ctx_t *s_k0 = NULL, *s_ev = NULL;
    evict_mock_t em0 = { 0U, 0U, 0.2f }, em1 = { 0U, 0U, 0.2f };
    sc_spec_backend_t be0 = be, be1 = be;
    be0.ctx = &em0; be1.ctx = &em1;
    CHECK(sc_spec_create(&s_k0, &be0, &cfg_k0) == 0 && sc_spec_create(&s_ev, &be1, &cfg) == 0, "p7-1 eq create");
    CHECK(sc_spec_reset(s_k0, NULL, 0U, 0U, NULL) == 0 && sc_spec_reset(s_ev, NULL, 0U, 0U, NULL) == 0, "p7-1 eq reset");
    sc_spec_sample_params_t sp_stoch = { 0.6f, 20, 0.95f };
    int32_t seq0[16], seq1[16];
    uint32_t c0 = 0U, c1 = 0U;
    int32_t cur0 = 0, cur1 = 0;
    while (c0 < 16U) {
        int n = sc_spec_step(s_k0, cur0, &sp_stoch, out, NULL);
        for (int i = 0; i < n && c0 < 16U; ++i) seq0[c0++] = out[i];
        cur0 = out[n - 1];
    }
    while (c1 < 16U) {
        int n = sc_spec_step(s_ev, cur1, &sp_stoch, out, NULL);
        for (int i = 0; i < n && c1 < 16U; ++i) seq1[c1++] = out[i];
        cur1 = out[n - 1];
    }
    /* Greedy lossless deterministic check */
    em0.pos = em0.mtp_pos = 0U; em1.pos = em1.mtp_pos = 0U;
    sc_spec_reset(s_k0, NULL, 0U, 0U, NULL); sc_spec_reset(s_ev, NULL, 0U, 0U, NULL);
    c0 = c1 = 0U; cur0 = cur1 = 0;
    while (c0 < 16U) {
        int n = sc_spec_step(s_k0, cur0, &sp, out, NULL);
        for (int i = 0; i < n && c0 < 16U; ++i) seq0[c0++] = out[i];
        cur0 = out[n - 1];
    }
    while (c1 < 16U) {
        int n = sc_spec_step(s_ev, cur1, &sp, out, NULL);
        for (int i = 0; i < n && c1 < 16U; ++i) seq1[c1++] = out[i];
        cur1 = out[n - 1];
    }
    for (uint32_t i = 0U; i < 16U; ++i) {
        CHECK(seq0[i] == seq1[i], "p7-1 greedy lossless mismatch at %u: %d vs %d", i, seq0[i], seq1[i]);
    }
    /* 4. Pure PLD (k_pld=8) must NOT be truncated by EVICT under evict_miss_penalty=0.35 */
    evict_mock_t em_pld = { 16U, 15U, 0.1f };
    sc_spec_backend_t be_pld = be;
    be_pld.ctx = &em_pld;
    sc_spec_config_t cfg_pld = sc_spec_default_config();
    cfg_pld.max_draft_k = 0U;
    cfg_pld.enable_prompt_lookup = true;
    cfg_pld.pld_max_k = 8U;
    cfg_pld.evict_miss_penalty = 0.35f;
    sc_spec_ctx_t *s_pld = NULL;
    CHECK(sc_spec_create(&s_pld, &be_pld, &cfg_pld) == 0, "p7-1 pld create");
    int32_t pld_prompt[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2, 3 };
    CHECK(sc_spec_reset(s_pld, pld_prompt, 16U, 16U, NULL) == 0, "p7-1 pld reset");
    sc_spec_reset_stats(s_pld);
    int n_pld = sc_spec_step(s_pld, 4, &sp, out, &info);
    sc_spec_get_stats(s_pld, &st);
    CHECK(n_pld == 9 && info.draft_source == SC_DRAFT_PLD && info.k_drafted == 8U && st.evict_truncated == 0ULL,
          "p7-1 pure PLD k=8 must not be truncated by EVICT (n=%d src=%d kd=%u trunc=%llu)",
          n_pld, (int)info.draft_source, info.k_drafted, (unsigned long long)st.evict_truncated);
    sc_spec_free(s_pld);

    sc_spec_free(s_k0);
    sc_spec_free(s_ev);
    sc_spec_free(spec);
    printf("PASS: P7-1 EVICT cost-aware draft truncation (high-margin K=3, low-margin K=1, PLD k=8 preserved, lossless)\n");
}

static int self_mock_fb_greedy(void *c, const int32_t *tokens, uint32_t n, int32_t *out_ids) {
    evict_mock_t *em = (evict_mock_t *)c;
    for (uint32_t i = 0U; i < n; ++i) out_ids[i] = (tokens[i] + 1) & 15;
    em->pos += n;
    return 0;
}

static int self_mock_rollout(
    void    *c,
    int32_t  seed_tok,
    uint32_t k_steps,
    float    evict_penalty,
    int32_t *out_ids,
    float   *out_confs
) {
    (void)c; (void)evict_penalty;
    int32_t cur = seed_tok;
    for (uint32_t j = 0U; j < k_steps; ++j) {
        cur = (cur + 1) & 15;
        out_ids[j]   = cur;
        out_confs[j] = 0.90f;
    }
    return (int)k_steps;
}

static void test_p7_2_self_cache_draft(void) {
    evict_mock_t em = { 0U, 0U, 4.0f };
    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.ctx = &em; be.vocab_size = 16U; be.h_dim = 0U;
    be.forward_batch = evict_mock_fb;
    be.forward_batch_greedy = self_mock_fb_greedy;
    be.mtp_step_greedy_top3_margin = evict_mock_mtp_top3_margin;
    be.self_draft_cache_only = self_mock_rollout;
    be.state_truncate = evict_mock_trunc;

    sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f };
    int32_t out[1U + SC_SPEC_MAX_K];
    sc_spec_step_info_t info;

    /* 1. Fallback when MTP=0 (pure self-cache drafting K=2) */
    sc_spec_config_t cfg_fb = sc_spec_default_config();
    cfg_fb.max_draft_k = 0U; cfg_fb.enable_prompt_lookup = false; cfg_fb.self_draft_k = 2U;
    sc_spec_ctx_t *s_fb = NULL;
    CHECK(sc_spec_create(&s_fb, &be, &cfg_fb) == 0, "p7-2 fb create");
    CHECK(sc_spec_reset(s_fb, NULL, 0U, 0U, NULL) == 0, "p7-2 fb reset");
    int n_fb = sc_spec_step(s_fb, 0, &sp, out, &info);
    sc_spec_stats_t st;
    sc_spec_get_stats(s_fb, &st);
    CHECK(n_fb == 3 && info.draft_source == SC_DRAFT_SELF_CACHE && st.self_drafted == 2ULL && st.self_accepted == 2ULL,
          "p7-2 fallback expected SC_DRAFT_SELF_CACHE 2/2 (n=%d src=%d sd=%llu/%llu)",
          n_fb, (int)info.draft_source, (unsigned long long)st.self_accepted, (unsigned long long)st.self_drafted);

    /* 2. Extension after MTP=1 up to self_draft_k=3 + bit-exact lossless check vs K=0 */
    evict_mock_t em_k0 = { 0U, 0U, 4.0f }, em_ext = { 0U, 0U, 4.0f };
    sc_spec_backend_t be0 = be, be1 = be;
    be0.ctx = &em_k0; be1.ctx = &em_ext;
    sc_spec_config_t cfg_k0 = sc_spec_default_config();
    cfg_k0.max_draft_k = 0U; cfg_k0.enable_prompt_lookup = false; cfg_k0.self_draft_k = 0U;
    sc_spec_config_t cfg_ext = cfg_k0;
    cfg_ext.max_draft_k = 1U; cfg_ext.adaptive_k = false; cfg_ext.self_draft_k = 3U;

    sc_spec_ctx_t *s0 = NULL, *s1 = NULL;
    CHECK(sc_spec_create(&s0, &be0, &cfg_k0) == 0 && sc_spec_create(&s1, &be1, &cfg_ext) == 0, "p7-2 ext create");
    CHECK(sc_spec_reset(s0, NULL, 0U, 0U, NULL) == 0 && sc_spec_reset(s1, NULL, 0U, 0U, NULL) == 0, "p7-2 ext reset");
    int32_t seq0[12], seq1[12];
    uint32_t c0 = 0U, c1 = 0U;
    int32_t cur0 = 0, cur1 = 0;
    while (c0 < 12U) {
        int n = sc_spec_step(s0, cur0, &sp, out, NULL);
        for (int i = 0; i < n && c0 < 12U; ++i) seq0[c0++] = out[i];
        cur0 = out[n - 1];
    }
    while (c1 < 12U) {
        int n = sc_spec_step(s1, cur1, &sp, out, NULL);
        for (int i = 0; i < n && c1 < 12U; ++i) seq1[c1++] = out[i];
        cur1 = out[n - 1];
    }
    sc_spec_get_stats(s1, &st);
    CHECK(st.mtp_drafted > 0ULL && st.self_drafted > 0ULL && st.self_accepted == st.self_drafted,
          "p7-2 extension expected mtp+self (mtp=%llu self=%llu/%llu)",
          (unsigned long long)st.mtp_drafted, (unsigned long long)st.self_accepted, (unsigned long long)st.self_drafted);
    for (uint32_t i = 0U; i < 12U; ++i) {
        CHECK(seq0[i] == seq1[i], "p7-2 lossless mismatch at %u: %d vs %d", i, seq0[i], seq1[i]);
    }
    sc_spec_free(s0);
    sc_spec_free(s1);
    sc_spec_free(s_fb);
    printf("PASS: P7-2 Cache-Only Self-Assisted Drafting SpecMoE (fallback, extension, lossless)\n");
}

/* ============================================================================
 * Test 11: P8-1 GPU Top-K + Penalty Bitset + Online Softmax Parity & Fallback
 * ========================================================================== */
#define P81_V 2056U

typedef struct {
    uint32_t pos;
    uint32_t fwd_cpu_calls;
    uint32_t fwd_topk_calls;
    uint32_t mtp_topk_calls;
    float    base_p[P81_V];
    float    base_q[P81_V];
} p81_mock_t;

static void p81_fill_logits(const float *base, uint32_t step_pos, float *out) {
    for (uint32_t i = 0U; i < P81_V; ++i) {
        out[i] = base[(i + step_pos * 3U) % P81_V];
    }
}

static void p81_build_row(
    const float                   *logits,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    uint32_t                       n_extra,
    int32_t                        draft_tok,
    sc_gpu_topk_row_t             *row
) {
    float pen_lg[P81_V];
    const float inv_t = 1.0f / sp->temperature;
    const float rp    = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
    const float pp    = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
    float max_v = -1e30f;
    for (uint32_t i = 0U; i < P81_V; ++i) {
        float v = logits[i];
        bool pen = pen_bits && ((pen_bits[i >> 5U] & (1U << (i & 31U))) != 0U);
        if (!pen && pen_extra) {
            for (uint32_t j = 0U; j < n_extra; ++j) if (pen_extra[j] == (int32_t)i) { pen = true; break; }
        }
        if (pen) {
            if (rp > 1.0f) v = (v > 0.0f) ? (v / rp) : (v * rp);
            if (pp > 0.0f) v -= pp;
        }
        pen_lg[i] = v;
        if (v > max_v) max_v = v;
    }
    float max_z = max_v * inv_t;
    double sum = 0.0;
    uint32_t used[P81_V] = {0};
    for (uint32_t i = 0U; i < P81_V; ++i) {
        float z = pen_lg[i] * inv_t;
        if (z > max_z - 21.0f) sum += (double)expf(z - max_z);
    }
    uint32_t kw = (sp->top_k > 0 && (uint32_t)sp->top_k <= SC_GPU_TOPK_MAX) ? (uint32_t)sp->top_k : SC_GPU_TOPK_MAX;
    if (kw > P81_V) kw = P81_V;
    memset(row, 0, sizeof(*row));
    for (uint32_t r = 0U; r < kw; ++r) {
        float bv = -1e30f;
        uint32_t bi = 0U;
        for (uint32_t i = 0U; i < P81_V; ++i) {
            if (!used[i] && pen_lg[i] > bv) { bv = pen_lg[i]; bi = i; }
        }
        used[bi] = 1U;
        row->ids[r]  = (int32_t)bi;
        row->vals[r] = bv;
    }
    row->k         = kw;
    row->max_z     = max_z;
    row->sum_exp   = (float)sum;
    row->draft_val = (draft_tok >= 0 && (uint32_t)draft_tok < P81_V) ? pen_lg[draft_tok] : -3.402823466e+38f;
}

static int p81_fb_cpu(void *ctx, const int32_t *tokens, uint32_t n, float *out_logits, float *out_h) {
    (void)tokens; (void)out_h;
    p81_mock_t *m = (p81_mock_t *)ctx;
    m->fwd_cpu_calls++;
    for (uint32_t i = 0U; i < n; ++i) {
        if (out_logits) p81_fill_logits(m->base_p, m->pos + i, out_logits + (size_t)i * P81_V);
    }
    m->pos += n;
    return 0;
}

static int p81_mtp_cpu(void *ctx, int32_t tok, const float *h_in, float *out_logits, float *out_h) {
    (void)tok; (void)h_in; (void)out_h;
    p81_mock_t *m = (p81_mock_t *)ctx;
    p81_fill_logits(m->base_q, m->pos, out_logits);
    return 0;
}

static int p81_fb_topk(
    void                          *ctx,
    const int32_t                 *tokens,
    uint32_t                       n,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    sc_gpu_topk_row_t             *out_rows
) {
    p81_mock_t *m = (p81_mock_t *)ctx;
    m->fwd_topk_calls++;
    float lg[P81_V];
    for (uint32_t i = 0U; i < n; ++i) {
        p81_fill_logits(m->base_p, m->pos + i, lg);
        int32_t dt = (i + 1U < n) ? tokens[i + 1U] : -1;
        p81_build_row(lg, sp, pen_bits, pen_extra, i, dt, &out_rows[i]);
    }
    m->pos += n;
    return 0;
}

static int p81_mtp_topk(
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
    (void)tok; (void)step_idx; (void)h_sel;
    p81_mock_t *m = (p81_mock_t *)ctx;
    m->mtp_topk_calls++;
    float lg[P81_V];
    p81_fill_logits(m->base_q, m->pos, lg);
    p81_build_row(lg, sp, pen_bits, pen_extra, n_extra, -1, out_row);
    return 0;
}

static int p81_trunc(void *ctx, uint32_t new_pos) {
    ((p81_mock_t *)ctx)->pos = new_pos;
    return 0;
}

static void test_p8_1_gpu_topk_spec(void) {
    p81_mock_t m0, m1;
    memset(&m0, 0, sizeof(m0));
    for (uint32_t i = 0U; i < P81_V; ++i) {
        /* Ranks 0..29 tightly packed (tail far below) so penalty pushes 20..29 into top-20! */
        m0.base_p[i] = (i < 40U) ? (4.0f - 0.03f * (float)i) : -4.0f;
        m0.base_q[i] = (i < 40U) ? (3.9f - 0.03f * (float)((i + 1U) % 40U)) : -4.0f;
    }
    m1 = m0;

    sc_spec_backend_t be0 = {
        .ctx = &m0, .vocab_size = P81_V, .h_dim = 0U,
        .forward_batch = p81_fb_cpu, .mtp_step = p81_mtp_cpu, .state_truncate = p81_trunc
    };
    sc_spec_backend_t be1 = {
        .ctx = &m1, .vocab_size = P81_V, .h_dim = 0U,
        .forward_batch = p81_fb_cpu, .mtp_step = p81_mtp_cpu, .state_truncate = p81_trunc,
        .forward_batch_topk = p81_fb_topk, .mtp_step_topk = p81_mtp_topk
    };
    sc_spec_config_t cfg = sc_spec_default_config();
    cfg.max_draft_k = 2U;
    cfg.adaptive_k = false;
    cfg.enable_prompt_lookup = false;
    cfg.rng_seed = 0x123456789ABCDEFULL;
    cfg.n_asd_protected = 1U;
    cfg.asd_protected[0] = 0; /* protected token 0 must never be penalized */

    sc_spec_ctx_t *s0 = NULL, *s1 = NULL;
    CHECK(sc_spec_create(&s0, &be0, &cfg) == 0 && sc_spec_create(&s1, &be1, &cfg) == 0, "p8-1 create");
    int32_t prompt[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }; /* includes protected token 0 + top-20 tokens */
    CHECK(sc_spec_reset(s0, prompt, 10U, 0U, NULL) == 0 && sc_spec_reset(s1, prompt, 10U, 0U, NULL) == 0, "p8-1 reset");

    sc_spec_sample_params_t sp = {
        .temperature = 0.6f, .top_k = 20, .top_p = 0.95f,
        .repeat_penalty = 1.08f, .presence_penalty = 0.4f
    };
    int32_t c0 = 1, c1 = 1;
    int32_t out0[SC_SPEC_MAX_K + 1U], out1[SC_SPEC_MAX_K + 1U];
    for (int step = 0; step < 16; ++step) {
        int n0 = sc_spec_step(s0, c0, &sp, out0, NULL);
        int n1 = sc_spec_step(s1, c1, &sp, out1, NULL);
        CHECK(n0 == n1 && n0 >= 1, "p8-1 step %d len mismatch %d vs %d", step, n0, n1);
        for (int i = 0; i < n0; ++i) {
            CHECK(out0[i] == out1[i], "p8-1 step %d[%d] tok mismatch %d vs %d", step, i, out0[i], out1[i]);
        }
        c0 = out0[n0 - 1];
        c1 = out1[n1 - 1];
    }
    CHECK(m1.fwd_cpu_calls == 0U && m1.fwd_topk_calls == 16U && m1.mtp_topk_calls > 0U,
          "p8-1 expected GPU top-K path (cpu=%u topk=%u mtp=%u)",
          m1.fwd_cpu_calls, m1.fwd_topk_calls, m1.mtp_topk_calls);

    /* top_k > 32 must fall back cleanly to CPU forward_batch */
    sc_spec_sample_params_t sp40 = sp;
    sp40.top_k = 40;
    uint32_t prev_cpu = m1.fwd_cpu_calls, prev_topk = m1.fwd_topk_calls;
    CHECK(sc_spec_step(s1, c1, &sp40, out1, NULL) >= 1, "p8-1 top_k=40 fallback step");
    CHECK(m1.fwd_cpu_calls == prev_cpu + 1U && m1.fwd_topk_calls == prev_topk,
          "p8-1 top_k=40 did not fall back to CPU");

    sc_spec_free(s0);
    sc_spec_free(s1);
    printf("PASS: P8-1 GPU top-K + penalty bitset + protected token parity & top_k>32 fallback\n");
}

typedef struct {
    float p_logits[STOCH_V];
    float q_logits[STOCH_V];
    uint32_t pos;
    uint32_t sd_calls;
} p83_stoch_t;

static void p83_make_row(
    const float                   *lg,
    const sc_spec_sample_params_t *sp,
    int32_t                        draft_tok,
    sc_gpu_topk_row_t             *row
) {
    memset(row, 0, sizeof(*row));
    const float inv_t = 1.0f / sp->temperature;
    float max_v = -1e30f;
    for (uint32_t i = 0U; i < STOCH_V; ++i) if (lg[i] > max_v) max_v = lg[i];
    float max_z = max_v * inv_t;
    double sum = 0.0;
    for (uint32_t i = 0U; i < STOCH_V; ++i) sum += (double)expf(lg[i] * inv_t - max_z);
    uint32_t used[STOCH_V] = { 0 };
    uint32_t kw = (sp->top_k > 0 && (uint32_t)sp->top_k < STOCH_V) ? (uint32_t)sp->top_k : STOCH_V;
    for (uint32_t r = 0U; r < kw; ++r) {
        float bv = -1e30f; uint32_t bi = 0U;
        for (uint32_t i = 0U; i < STOCH_V; ++i) if (!used[i] && lg[i] > bv) { bv = lg[i]; bi = i; }
        used[bi] = 1U;
        row->ids[r] = (int32_t)bi;
        row->vals[r] = bv;
    }
    row->k = kw;
    row->max_z = max_z;
    row->sum_exp = (float)sum;
    row->draft_val = (draft_tok >= 0 && draft_tok < (int32_t)STOCH_V) ? lg[draft_tok] : -3.402823466e+38f;
}

static int p83_fb_topk(
    void *ctx, const int32_t *tokens, uint32_t n,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    const int32_t *pen_extra, sc_gpu_topk_row_t *out_rows
) {
    (void)pen_bits; (void)pen_extra;
    p83_stoch_t *s = (p83_stoch_t *)ctx;
    for (uint32_t i = 0U; i < n; ++i) {
        int32_t dt = (i + 1U < n) ? tokens[i + 1U] : -1;
        p83_make_row(s->p_logits, sp, dt, &out_rows[i]);
    }
    s->pos += n;
    return 0;
}

static int p83_mtp_topk(
    void *ctx, int32_t tok, uint32_t step_idx, uint32_t h_sel,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    const int32_t *pen_extra, uint32_t n_extra, sc_gpu_topk_row_t *out_row
) {
    (void)tok; (void)step_idx; (void)h_sel; (void)pen_bits; (void)pen_extra; (void)n_extra;
    p83_stoch_t *s = (p83_stoch_t *)ctx;
    p83_make_row(s->q_logits, sp, -1, out_row);
    return 0;
}

static int p83_sd_topk(
    void *ctx, int32_t seed_tok, uint32_t k_steps, float evict_penalty,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    const int32_t *pen_extra, uint32_t n_extra,
    int32_t (*pick_fn)(void *, uint32_t, const sc_gpu_topk_row_t *, float *),
    void *pick_ctx, int32_t *out_ids, float *out_confs
) {
    (void)seed_tok; (void)evict_penalty; (void)pen_bits; (void)pen_extra; (void)n_extra;
    p83_stoch_t *s = (p83_stoch_t *)ctx;
    s->sd_calls++;
    for (uint32_t j = 0U; j < k_steps; ++j) {
        sc_gpu_topk_row_t row;
        p83_make_row(s->q_logits, sp, -1, &row);
        float conf = 0.0f;
        int32_t tok = pick_fn(pick_ctx, j, &row, &conf);
        if (tok < 0) return (int)j;
        out_ids[j] = tok;
        if (out_confs) out_confs[j] = conf;
    }
    return (int)k_steps;
}

static int p83_trunc(void *ctx, uint32_t new_pos) {
    ((p83_stoch_t *)ctx)->pos = new_pos;
    return 0;
}

static float g_p83_risk = 0.02f;
static float p83_risk(void *ctx, int32_t tok, uint32_t step_idx) {
    (void)ctx; (void)tok; (void)step_idx;
    return g_p83_risk;
}

static void test_p8_3_stoch_mtp_evict_self_draft_pld(void) {
    const uint64_t N_TRIALS = 200000ULL;
    p83_stoch_t sb = {
        .p_logits = { 2.1f, 1.4f, 0.9f, 0.4f, 0.1f, -0.3f, -1.2f, -2.5f },
        .q_logits = { 0.2f, 2.3f, -0.8f, 1.5f, 0.9f, 0.7f, 0.0f, -0.5f }
    };
    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.ctx = &sb; be.vocab_size = STOCH_V; be.h_dim = 0U;
    be.forward_batch = stoch_fwd;
    be.forward_batch_topk = p83_fb_topk;
    be.mtp_step_topk = p83_mtp_topk;
    be.self_draft_cache_only_topk = p83_sd_topk;
    be.state_truncate = p83_trunc;

    sc_spec_sample_params_t sp = { 0.85f, 6, 0.92f, 1.0f, 0.0f };
    double p_exact[STOCH_V];
    compute_exact_probs(sb.p_logits, sp.temperature, sp.top_k, sp.top_p, p_exact);

    /* A. Stochastic MTP K=2 + EVICT exact distribution invariance */
    {
        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 2U; cfg.adaptive_k = false; cfg.enable_prompt_lookup = false;
        cfg.evict_miss_penalty = 0.35f; cfg.rng_seed = 0x83A123456789ULL;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p8-3A create");
        uint64_t counts[STOCH_V] = { 0 };
        for (uint64_t t = 0; t < N_TRIALS; ++t) {
            int32_t out[1U + SC_SPEC_MAX_K];
            int n_em = sc_spec_step(spec, 0, &sp, out, NULL);
            CHECK(n_em >= 1, "p8-3A step");
            counts[out[0]]++;
            if ((t & 2047ULL) == 2047ULL) sc_spec_reset(spec, NULL, 0U, 0U, NULL);
        }
        double tvd = 0.0, chi2 = 0.0;
        for (uint32_t v = 0; v < STOCH_V; ++v) {
            double emp = (double)counts[v] / (double)N_TRIALS;
            tvd += 0.5 * fabs(emp - p_exact[v]);
            if (p_exact[v] > 0.0) {
                double ec = p_exact[v] * (double)N_TRIALS, df = (double)counts[v] - ec;
                chi2 += (df * df) / ec;
            } else {
                CHECK(counts[v] == 0ULL, "p8-3A masked tok %u emitted", v);
            }
        }
        CHECK(tvd < 0.005 && chi2 < 30.0, "p8-3A TVD=%.5f chi2=%.2f", tvd, chi2);
        printf("PASS: P8-3A stochastic MTP K=2 + EVICT invariance (N=%llu): TVD=%.5f, chi2=%.2f\n",
               (unsigned long long)N_TRIALS, tvd, chi2);
        sc_spec_free(spec);
    }

    /* B. Stochastic self_draft_cache_only_topk exact distribution invariance */
    {
        sb.sd_calls = 0U;
        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 0U; cfg.adaptive_k = false; cfg.enable_prompt_lookup = false;
        cfg.self_draft_k = 2U; cfg.rng_seed = 0x83B987654321ULL;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p8-3B create");
        uint64_t counts[STOCH_V] = { 0 };
        for (uint64_t t = 0; t < N_TRIALS; ++t) {
            int32_t out[1U + SC_SPEC_MAX_K];
            int n_em = sc_spec_step(spec, 0, &sp, out, NULL);
            CHECK(n_em >= 1, "p8-3B step");
            counts[out[0]]++;
            if ((t & 2047ULL) == 2047ULL) sc_spec_reset(spec, NULL, 0U, 0U, NULL);
        }
        double tvd = 0.0, chi2 = 0.0;
        for (uint32_t v = 0; v < STOCH_V; ++v) {
            double emp = (double)counts[v] / (double)N_TRIALS;
            tvd += 0.5 * fabs(emp - p_exact[v]);
            if (p_exact[v] > 0.0) {
                double ec = p_exact[v] * (double)N_TRIALS, df = (double)counts[v] - ec;
                chi2 += (df * df) / ec;
            } else {
                CHECK(counts[v] == 0ULL, "p8-3B masked tok %u emitted", v);
            }
        }
        CHECK(sb.sd_calls == N_TRIALS && tvd < 0.005 && chi2 < 30.0,
              "p8-3B sd=%u TVD=%.5f chi2=%.2f", sb.sd_calls, tvd, chi2);
        printf("PASS: P8-3B stochastic self_draft_cache_only_topk invariance (N=%llu): TVD=%.5f, chi2=%.2f\n",
               (unsigned long long)N_TRIALS, tvd, chi2);
        sc_spec_free(spec);
    }

    /* C. High-freq pld_corpus protection & 1-hit bypass when MTP active */
    {
        const char *cp = "scoria_test_p83_pld.bin";
        remove(cp);
        evict_mock_t em = { 0U, 0U, 4.0f };
        sc_spec_backend_t pbe;
        memset(&pbe, 0, sizeof(pbe));
        pbe.ctx = &em; pbe.vocab_size = 64U; pbe.h_dim = 0U;
        pbe.forward_batch = evict_mock_fb;
        pbe.forward_batch_greedy = evict_mock_fb_greedy;
        pbe.mtp_step_greedy_top3_margin = evict_mock_mtp_top3_margin;
        pbe.state_truncate = evict_mock_trunc;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 0U; cfg.pld_max_k = 4U; cfg.enable_prompt_lookup = true;
        sc_spec_ctx_t *s_rec = NULL;
        CHECK(sc_spec_create(&s_rec, &pbe, &cfg) == 0, "p8-3C rec create");
        CHECK(sc_spec_pld_cache_load(s_rec, cp) == 0, "p8-3C rec load");
        int32_t seq[] = {
            1, 2, 3, 4, 10, 11, 12,
            1, 2, 3, 4, 10, 11, 12,
            1, 2, 3, 4, 10, 11, 12,
            1, 2, 3, 4, 63,         /* single 1-hit noise after established 3-hit 4-gram */
            21, 22, 23, 24, 30, 31  /* 1-hit-only 4-gram */
        };
        CHECK(sc_spec_reset(s_rec, seq, sizeof(seq) / sizeof(seq[0]), 0U, NULL) == 0, "p8-3C rec reset");
        CHECK(sc_spec_pld_cache_save(s_rec, cp) > 0, "p8-3C save");
        sc_spec_free(s_rec);

        cfg.max_draft_k = 1U; cfg.adaptive_k = false;
        sc_spec_ctx_t *s_chk = NULL;
        CHECK(sc_spec_create(&s_chk, &pbe, &cfg) == 0, "p8-3C chk create");
        CHECK(sc_spec_pld_cache_load(s_chk, cp) > 0, "p8-3C chk load");
        int32_t p_hi[] = { 1, 2, 3 };
        sc_spec_sample_params_t gs = { 0.0f, 0, 1.0f, 1.0f, 0.0f };
        int32_t out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;
        CHECK(sc_spec_reset(s_chk, p_hi, 3U, 0U, NULL) == 0, "p8-3C hi reset");
        CHECK(sc_spec_step(s_chk, 4, &gs, out, &info) >= 1 && info.draft_source == SC_DRAFT_PLD && info.k_drafted >= 3U,
              "p8-3C high-freq corpus entry clobbered by 1-hit noise (src=%d kd=%u)",
              (int)info.draft_source, info.k_drafted);

        int32_t p_lo[] = { 21, 22, 23 };
        CHECK(sc_spec_reset(s_chk, p_lo, 3U, 0U, NULL) == 0, "p8-3C lo reset");
        CHECK(sc_spec_step(s_chk, 24, &gs, out, &info) >= 1 && info.draft_source == SC_DRAFT_MTP,
              "p8-3C 1-hit corpus entry should be bypassed when MTP active (src=%d)", (int)info.draft_source);
        sc_spec_free(s_chk);
        remove(cp);
        printf("PASS: P8-3C pld_corpus high-freq noise protection & 1-hit bypass\n");
    }

    /* D. Tier-aware draft depth via draft_miss_risk */
    {
        evict_mock_t em = { 0U, 0U, 0.4f }; /* conf = 1/(1+e^-0.4) = 0.5987 */
        sc_spec_backend_t tbe;
        memset(&tbe, 0, sizeof(tbe));
        tbe.ctx = &em; tbe.vocab_size = 16U; tbe.h_dim = 0U;
        tbe.forward_batch = evict_mock_fb;
        tbe.forward_batch_greedy = evict_mock_fb_greedy;
        tbe.mtp_step_greedy_top3_margin = evict_mock_mtp_top3_margin;
        tbe.state_truncate = evict_mock_trunc;
        tbe.draft_miss_risk = p83_risk;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 3U; cfg.adaptive_k = false; cfg.enable_prompt_lookup = false;
        cfg.evict_miss_penalty = 0.40f;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &tbe, &cfg) == 0, "p8-3D create");
        sc_spec_sample_params_t gs = { 0.0f, 0, 1.0f, 1.0f, 0.0f };
        int32_t out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info_hot, info_cold;
        sc_spec_stats_t st;

        g_p83_risk = 0.02f; /* hot GPU -> eff_penalty=0.276 -> opens K>=2 */
        CHECK(sc_spec_reset(spec, NULL, 0U, 0U, NULL) == 0, "p8-3D hot reset");
        CHECK(sc_spec_step(spec, 0, &gs, out, &info_hot) >= 2 && info_hot.k_drafted >= 2U,
              "p8-3D hot GPU should allow K>=2 (kd=%u)", info_hot.k_drafted);

        g_p83_risk = 0.25f; /* cold NVMe -> eff_penalty=0.690 -> holds K=1 */
        em.pos = 0U; em.mtp_pos = 0U;
        CHECK(sc_spec_reset(spec, NULL, 0U, 0U, NULL) == 0, "p8-3D cold reset");
        CHECK(sc_spec_step(spec, 0, &gs, out, &info_cold) >= 1 && info_cold.k_drafted == 1U,
              "p8-3D cold NVMe should hold K=1 (kd=%u)", info_cold.k_drafted);
        sc_spec_get_stats(spec, &st);
        CHECK(st.evict_truncated >= 2ULL, "p8-3D expected evict_truncated >= 2, got %llu",
              (unsigned long long)st.evict_truncated);
        sc_spec_free(spec);
        printf("PASS: P8-3D tier-aware draft depth (hot kd=%u, cold kd=%u)\n",
               info_hot.k_drafted, info_cold.k_drafted);
    }
}

static void test_p9_1_sam_and_m17(void) {
    const uint32_t spec_max_k = SC_SPEC_MAX_K;
    CHECK(spec_max_k == 16U, "P9-1 expected SC_SPEC_MAX_K=16, got %u", spec_max_k);

    /* 1. SAM exact suffix match length 1..16 (both PLD-only and long-range > SC_ST_MAX_CTX with suffix_tree) */
    for (int mode = 0; mode < 2; ++mode) {
        int32_t prompt[64];
        for (int i = 0; i < 64; ++i) prompt[i] = 1000 + i;
        /* Repeated 10-token anchor + 16 continuation tokens */
        for (int i = 0; i < 10; ++i) prompt[i] = 10 + i;
        for (int i = 0; i < 16; ++i) prompt[10 + i] = 200 + i;
        for (int i = 0; i < 10; ++i) prompt[54 + i] = 10 + i;

        for (uint32_t k = 1U; k <= SC_SPEC_MAX_K; ++k) {
            asd_mock_t am;
            memset(&am, 0, sizeof(am));
            for (uint32_t j = 0U; j < 8U && j < k; ++j) am.logits_top[j] = 200 + (int32_t)j;
            sc_spec_backend_t be;
            memset(&be, 0, sizeof(be));
            be.ctx = &am; be.vocab_size = 2048U; be.h_dim = 0U;
            be.forward_batch = asd_mock_fwd_logits;
            be.forward_batch_greedy = asd_mock_fwd_greedy;
            be.state_truncate = asd_mock_noop_trunc;

            sc_spec_config_t cfg = sc_spec_default_config();
            cfg.max_draft_k = 0U;
            cfg.pld_max_k = k;
            cfg.enable_prompt_lookup = true;
            cfg.enable_suffix_tree = (mode == 1);
            sc_spec_ctx_t *spec = NULL;
            CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p9-1 create mode=%d k=%u", mode, k);
            CHECK(sc_spec_reset(spec, prompt, 63U, 63U, NULL) == 0, "p9-1 reset mode=%d k=%u", mode, k);
            sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f, 1.0f, 0.0f };
            int32_t out[1U + SC_SPEC_MAX_K];
            sc_spec_step_info_t info;
            int ne = sc_spec_step(spec, prompt[63], &sp, out, &info);
            CHECK(ne >= 1 && info.draft_source == SC_DRAFT_PLD && info.k_drafted == k,
                  "p9-1 mode=%d k=%u got src=%d kd=%u ne=%d", mode, k, (int)info.draft_source, info.k_drafted, ne);
            sc_spec_free(spec);
        }
    }

    /* 2. SAM wrap/arena-full safety (> SC_SAM_MAX_STATES=24576) + post-wrap exact 16-tok recovery */
    {
        const size_t n_wrap = 25000U;
        int32_t *big = (int32_t *)malloc((n_wrap + 40U) * sizeof(int32_t));
        CHECK(big != NULL, "p9-1 wrap malloc");
        if (big) {
            for (size_t i = 0U; i < n_wrap; ++i) big[i] = (int32_t)(5000U + (i % 19999U));
            for (int i = 0; i < 6; ++i)  big[n_wrap + (size_t)i] = 300 + i;
            for (int i = 0; i < 16; ++i) big[n_wrap + 6U + (size_t)i] = 400 + i;
            for (int i = 0; i < 10; ++i) big[n_wrap + 22U + (size_t)i] = 900 + i;
            for (int i = 0; i < 6; ++i)  big[n_wrap + 32U + (size_t)i] = 300 + i;

            asd_mock_t am;
            memset(&am, 0, sizeof(am));
            for (int i = 0; i < 8; ++i) am.logits_top[i] = 400 + i;
            sc_spec_backend_t be;
            memset(&be, 0, sizeof(be));
            be.ctx = &am; be.vocab_size = 32768U; be.h_dim = 0U;
            be.forward_batch = asd_mock_fwd_logits;
            be.forward_batch_greedy = asd_mock_fwd_greedy;
            be.state_truncate = asd_mock_noop_trunc;

            sc_spec_config_t cfg = sc_spec_default_config();
            cfg.max_draft_k = 0U; cfg.pld_max_k = SC_SPEC_MAX_K;
            cfg.enable_prompt_lookup = true; cfg.enable_suffix_tree = false;
            sc_spec_ctx_t *spec = NULL;
            CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p9-1 wrap create");
            CHECK(sc_spec_reset(spec, big, n_wrap + 37U, (uint32_t)(n_wrap + 37U), NULL) == 0, "p9-1 wrap reset");
            sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f, 1.0f, 0.0f };
            int32_t out[1U + SC_SPEC_MAX_K];
            sc_spec_step_info_t info;
            int ne = sc_spec_step(spec, big[n_wrap + 37U], &sp, out, &info);
            CHECK(ne >= 1 && info.draft_source == SC_DRAFT_PLD && info.k_drafted == SC_SPEC_MAX_K,
                  "p9-1 post-wrap SAM expected k=%u, got src=%d kd=%u",
                  SC_SPEC_MAX_K, (int)info.draft_source, info.k_drafted);
            sc_spec_free(spec);
            free(big);
        }
    }

    /* 3. M=17 verify parity + lossless greedy check against unspeculated golden mock model */
    {
        int32_t prompt[48];
        for (int i = 0; i < 48; ++i) prompt[i] = 1 + (i % 13);
        for (int i = 0; i < 10; ++i) prompt[i] = 10 + i;
        for (int i = 0; i < 16; ++i) prompt[10 + i] = 20 + i;
        for (int i = 0; i < 10; ++i) prompt[38 + i] = 10 + i;

        mock_model_t *m_spec = mock_create();
        mock_model_t *m_gold = mock_create();
        m_spec->use_replay_mode = true;
        mock_reset(m_spec);
        mock_reset(m_gold);
        for (size_t i = 0; i < 47U; ++i) {
            mock_step_one(m_spec, prompt[i], NULL, NULL);
            mock_step_one(m_gold, prompt[i], NULL, NULL);
        }
        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m_spec; be.vocab_size = MOCK_VOCAB; be.h_dim = 0U; be.snap = &snap;
        be.forward_batch = mock_forward_batch; be.state_capture = mock_state_capture;
        be.state_restore = mock_state_restore; be.state_truncate = mock_state_truncate;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = 0U; cfg.pld_max_k = SC_SPEC_MAX_K;
        cfg.enable_prompt_lookup = true; cfg.enable_suffix_tree = true;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "p9-1 m17 create");
        CHECK(sc_spec_reset(spec, prompt, 47U, 47U, NULL) == 0, "p9-1 m17 reset");
        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f, 1.0f, 0.0f };
        int32_t out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;
        int ne = sc_spec_step(spec, prompt[47], &sp, out, &info);
        CHECK(ne >= 1 && info.k_drafted == SC_SPEC_MAX_K, "p9-1 m17 expected kd=16, got %u", info.k_drafted);

        float log_g[MOCK_VOCAB];
        mock_step_one(m_gold, prompt[47], log_g, NULL);
        for (int j = 0; j < ne; ++j) {
            int32_t g_tok = sc_spec_sample_logits(spec, log_g, &sp);
            CHECK(g_tok == out[j], "p9-1 m17 mismatch at %d: %d != %d", j, out[j], g_tok);
            if (j + 1 < ne) mock_step_one(m_gold, out[j], log_g, NULL);
        }
        CHECK(state_max_diff(&m_spec->st, &m_gold->st) == 0.0f, "p9-1 m17 rollback diff != 0");
        sc_spec_free(spec);
        mock_destroy(m_spec);
        mock_destroy(m_gold);
    }
    printf("PASS: P9-1 SAM-Decoding (k=1..16, wrap safety, M=17 lossless rollback=0.0e+00)\n");
}

static int mock_df2_govern_fb(void *ctx, uint32_t req_k, uint32_t *out_k_cap, bool *out_fallback) {
    (void)ctx;
    (void)req_k;
    *out_k_cap = 0U;
    *out_fallback = true;
    return 0;
}

static int mock_df2_draft_unused(void *ctx, int32_t anchor_tok, uint32_t max_k,
                                 uint32_t h_slot, int32_t *ids, float *confs, uint32_t *out_k) {
    (void)ctx; (void)anchor_tok; (void)max_k; (void)h_slot; (void)ids; (void)confs;
    if (out_k) *out_k = 0U;
    return -1;
}

static void test_df2_fb_adaptive_k(void) {
    for (int base_k = 0; base_k <= 1; ++base_k) {
        mock_model_t *m_spec = mock_create();
        mock_model_t *m_gold = mock_create();
        m_spec->mtp_mode = 1;
        mock_reset(m_spec);
        mock_reset(m_gold);

        int32_t prompt[4] = { 3, 7, 11, 15 };
        float h_last[MOCK_DIM];
        for (int i = 0; i < 3; ++i) {
            mock_step_one(m_spec, prompt[i], NULL, h_last);
            mock_step_one(m_gold, prompt[i], NULL, NULL);
        }
        mock_state_t snap;
        sc_spec_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx = m_spec; be.vocab_size = MOCK_VOCAB; be.h_dim = MOCK_DIM; be.snap = &snap;
        be.forward_batch = mock_forward_batch;
        be.mtp_step = mock_mtp_step;
        be.state_capture = mock_state_capture;
        be.state_restore = mock_state_restore;
        be.state_truncate = mock_state_truncate;
        be.dflash2_draft_block = mock_df2_draft_unused;
        be.dflash2_govern = mock_df2_govern_fb;

        sc_spec_config_t cfg = sc_spec_default_config();
        cfg.max_draft_k = (uint32_t)base_k;
        cfg.adaptive_k = false;
        cfg.enable_prompt_lookup = false;
        cfg.dflash2_max_k = 7U;
        cfg.dflash2_fb_max_k = 3U;
        sc_spec_ctx_t *spec = NULL;
        CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "df2-fb create");
        CHECK(sc_spec_reset(spec, prompt, 3U, 3U, h_last) == 0, "df2-fb reset");

        sc_spec_sample_params_t sp = { 0.0f, 0, 1.0f, 1.0f, 0.0f };
        int32_t cur = prompt[3], out[1U + SC_SPEC_MAX_K];
        sc_spec_step_info_t info;
        uint32_t max_seen = 0U;
        for (int s = 0; s < 8; ++s) {
            m_spec->mtp_draft_step = 0U;
            int ne = sc_spec_step(spec, cur, &sp, out, &info);
            CHECK(ne >= 1, "df2-fb step >= 1");
            if (info.k_drafted > max_seen) max_seen = info.k_drafted;
            float log_g[MOCK_VOCAB];
            mock_step_one(m_gold, cur, log_g, NULL);
            for (int j = 0; j < ne; ++j) {
                int32_t g = sc_spec_sample_logits(spec, log_g, &sp);
                CHECK(out[j] == g, "df2-fb base_k=%d step=%d tok[%d] mismatch: %d != %d", base_k, s, j, out[j], g);
                if (j + 1 < ne) mock_step_one(m_gold, out[j], log_g, NULL);
            }
            cur = out[ne - 1];
        }
        CHECK(max_seen == 3U, "df2-fb base_k=%d expected ramp to k=3, got max=%u", base_k, max_seen);
        CHECK(state_max_diff(&m_spec->st, &m_gold->st) == 0.0f, "df2-fb base_k=%d accept state diff != 0", base_k);

        m_spec->mtp_mode = 2; /* Force rejects: must drop back to k=1 and stay bit-exact */
        uint32_t min_seen = 99U;
        for (int s = 0; s < 10; ++s) {
            m_spec->mtp_draft_step = 0U;
            int ne = sc_spec_step(spec, cur, &sp, out, &info);
            CHECK(ne == 1, "df2-fb reject expected ne=1, got %d", ne);
            if (info.k_drafted < min_seen) min_seen = info.k_drafted;
            float log_g[MOCK_VOCAB];
            mock_step_one(m_gold, cur, log_g, NULL);
            int32_t g = sc_spec_sample_logits(spec, log_g, &sp);
            CHECK(out[0] == g, "df2-fb reject base_k=%d step=%d mismatch", base_k, s);
            cur = out[0];
        }
        CHECK(min_seen == 1U, "df2-fb base_k=%d expected drop to k=1, got min=%u", base_k, min_seen);
        CHECK(state_max_diff(&m_spec->st, &m_gold->st) == 0.0f, "df2-fb base_k=%d reject rollback diff != 0", base_k);

        sc_spec_stats_t st;
        sc_spec_get_stats(spec, &st);
        CHECK(fabsf(st.ema_accept_rate - 0.6f) < 1e-6f, "df2-fb polluted ctx->ema_accept: %.4f", st.ema_accept_rate);

        sc_spec_free(spec);
        mock_destroy(m_spec);
        mock_destroy(m_gold);
    }
    printf("PASS: DF-4 adaptive blk.40 fallback (base_k=0/1, ramp 1->3->1, lossless diff=0.0e+00)\n");
}

static const float g_df2_5a_q[8] = { 0.30f, 0.25f, 0.15f, 0.10f, 0.08f, 0.05f, 0.04f, 0.03f };
static int mock_df2_draft_sp_5a(
    void *ctx, int32_t anchor_tok, uint32_t max_k, uint32_t h_slot,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits, uint64_t *rng_state,
    int32_t *out_ids, float *out_confs, int32_t *out_q_ids, float *out_q_probs,
    uint32_t *out_q_n, uint32_t *out_k
) {
    (void)ctx; (void)anchor_tok; (void)h_slot; (void)sp; (void)pen_bits;
    if (max_k == 0U) { *out_k = 0U; return -1; }
    uint64_t z = (*rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    double u = (double)((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    double acc = 0.0;
    uint32_t pick = 7U;
    for (uint32_t c = 0U; c < 8U; ++c) {
        out_q_ids[c]   = (int32_t)c;
        out_q_probs[c] = g_df2_5a_q[c];
        acc += (double)g_df2_5a_q[c];
        if (pick == 7U && u < acc) pick = c;
    }
    out_q_n[0]   = 8U;
    out_ids[0]   = (int32_t)pick;
    out_confs[0] = g_df2_5a_q[pick];
    *out_k       = 1U;
    return 0;
}

static uint32_t mock_df2_select_k_1(void *ctx, const float *p, uint32_t k, float t) {
    (void)ctx; (void)p; (void)t;
    return k ? 1U : 0U;
}

static float g_5a_logits[MOCK_VOCAB];
static int mock_fb_5a(void *ctx, const int32_t *tokens, uint32_t n_tokens, float *out_logits, float *out_h) {
    (void)ctx; (void)tokens; (void)out_h;
    for (uint32_t i = 0U; i < n_tokens; ++i) {
        memcpy(out_logits + (size_t)i * MOCK_VOCAB, g_5a_logits, sizeof(g_5a_logits));
    }
    return 0;
}
static int mock_noop_snap(void *ctx, void *snap) { (void)ctx; (void)snap; return 0; }
static int mock_noop_trunc(void *ctx, uint32_t pos) { (void)ctx; (void)pos; return 0; }

static void test_df2_5a_stochastic_dist(void) {
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) g_5a_logits[v] = -10.0f;
    g_5a_logits[0] = 1.8f; g_5a_logits[1] = 1.4f; g_5a_logits[2] = 0.9f; g_5a_logits[3] = 0.5f;
    g_5a_logits[4] = 0.2f; g_5a_logits[5] = -0.3f; g_5a_logits[8] = 1.1f; g_5a_logits[9] = 0.6f;

    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.vocab_size = MOCK_VOCAB;
    be.forward_batch = mock_fb_5a;
    be.state_capture = mock_noop_snap;
    be.state_restore = mock_noop_snap;
    be.state_truncate = mock_noop_trunc;
    be.dflash2_draft_block = mock_df2_draft_unused;
    be.dflash2_draft_block_sp = mock_df2_draft_sp_5a;
    be.dflash2_select_k = mock_df2_select_k_1;

    sc_spec_config_t cfg = sc_spec_default_config();
    cfg.max_draft_k = 0U;
    cfg.adaptive_k = false;
    cfg.enable_prompt_lookup = false;
    cfg.dflash2_max_k = 1U;
    cfg.rng_seed = 0xD5A02026ULL;
    sc_spec_ctx_t *spec = NULL;
    CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "df2-5a create");

    sc_spec_sample_params_t sp = { 0.6f, 20, 0.95f, 1.0f, 0.0f };
    double p_exact[MOCK_VOCAB];
    memset(p_exact, 0, sizeof(p_exact));
    float scaled[MOCK_VOCAB], mx = -1e30f;
    uint32_t ord[MOCK_VOCAB];
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) {
        scaled[v] = g_5a_logits[v] / sp.temperature;
        if (scaled[v] > mx) mx = scaled[v];
        ord[v] = v;
    }
    double sum = 0.0;
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) { p_exact[v] = exp((double)(scaled[v] - mx)); sum += p_exact[v]; }
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) p_exact[v] /= sum;
    for (uint32_t a = 0U; a < MOCK_VOCAB; ++a) {
        for (uint32_t b = a + 1U; b < MOCK_VOCAB; ++b) {
            if (p_exact[ord[b]] > p_exact[ord[a]]) { uint32_t t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
        }
    }
    double cum = 0.0; uint32_t keep = 0U;
    for (uint32_t i = 0U; i < 20U && i < MOCK_VOCAB; ++i) {
        cum += p_exact[ord[i]]; keep++;
        if (cum >= (double)sp.top_p) break;
    }
    double mask_p[MOCK_VOCAB]; memset(mask_p, 0, sizeof(mask_p));
    double ksum = 0.0;
    for (uint32_t i = 0U; i < keep; ++i) { mask_p[ord[i]] = p_exact[ord[i]]; ksum += mask_p[ord[i]]; }
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) mask_p[v] /= ksum;

    const int N = 200000;
    uint32_t counts[MOCK_VOCAB];
    memset(counts, 0, sizeof(counts));
    int32_t out[1U + SC_SPEC_MAX_K];
    sc_spec_step_info_t info;
    for (int i = 0; i < N; ++i) {
        sc_spec_reset(spec, NULL, 0U, 0U, NULL);
        int ne = sc_spec_step(spec, 0, &sp, out, &info);
        CHECK(ne >= 1 && info.draft_source == SC_DRAFT_DFLASH2, "df2-5a step fail");
        counts[out[0]]++;
    }
    double tvd = 0.0, chi2 = 0.0; int df = 0;
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) {
        double emp = (double)counts[v] / (double)N;
        tvd += fabs(emp - mask_p[v]);
        double exp_c = mask_p[v] * (double)N;
        if (exp_c >= 5.0) {
            double d = (double)counts[v] - exp_c;
            chi2 += (d * d) / exp_c;
            df++;
        }
    }
    tvd *= 0.5;
    double chi2_red = (df > 1) ? (chi2 / (double)(df - 1)) : chi2;
    CHECK(tvd < 0.004 && chi2_red < 3.0, "df2-5a TVD=%.5f chi2_red=%.2f", tvd, chi2_red);
    sc_spec_free(spec);
    printf("PASS: DF-5A stochastic DFlash2 sparse-Q rejection (N=%d, temp=0.6, top_k=20, top_p=0.95): TVD=%.5f, chi2/df=%.2f\n",
           N, tvd, chi2_red);
}

static int mock_5b_draft_tree_sp(
    void *ctx, int32_t anchor_tok, uint32_t max_nodes,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    int32_t *out_tokens, int32_t *out_parents, uint32_t *out_depths,
    uint8_t *out_anc_mask, float *out_node_prob, uint32_t *out_n_nodes
) {
    (void)ctx; (void)max_nodes; (void)sp; (void)pen_bits;
    /* 4-node tree: root(anchor) -> {1, 8, 3}; node 1 has no extra child (1-step TVD check) */
    out_tokens[0] = anchor_tok; out_parents[0] = -1; out_depths[0] = 0U; out_anc_mask[0] = 1U; out_node_prob[0] = 1.0f;
    out_tokens[1] = 1;          out_parents[1] = 0;  out_depths[1] = 1U; out_anc_mask[1] = 3U; out_node_prob[1] = 0.30f;
    out_tokens[2] = 8;          out_parents[2] = 0;  out_depths[2] = 1U; out_anc_mask[2] = 5U; out_node_prob[2] = 0.25f;
    out_tokens[3] = 3;          out_parents[3] = 0;  out_depths[3] = 1U; out_anc_mask[3] = 9U; out_node_prob[3] = 0.15f;
    *out_n_nodes = 4U;
    return 0;
}

static int mock_5b_forward_tree_topk(
    void *ctx, const int32_t *tokens, const int32_t *parents,
    const uint32_t *depths, const uint8_t *anc_mask, uint32_t n_nodes,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    sc_gpu_topk_row_t *out_rows
) {
    (void)ctx; (void)tokens; (void)parents; (void)depths; (void)anc_mask; (void)pen_bits;
    const float inv_t = 1.0f / sp->temperature;
    uint32_t ord[MOCK_VOCAB];
    for (uint32_t i = 0U; i < MOCK_VOCAB; ++i) ord[i] = i;
    for (uint32_t i = 1U; i < MOCK_VOCAB; ++i) {
        uint32_t ki = ord[i]; float kv = g_5a_logits[ki]; uint32_t j = i;
        while (j > 0U && g_5a_logits[ord[j - 1U]] < kv) { ord[j] = ord[j - 1U]; j--; }
        ord[j] = ki;
    }
    uint32_t k = (MOCK_VOCAB < SC_GPU_TOPK_MAX) ? MOCK_VOCAB : SC_GPU_TOPK_MAX;
    sc_gpu_topk_row_t row;
    memset(&row, 0, sizeof(row));
    row.k = k;
    row.max_z = g_5a_logits[ord[0]] * inv_t;
    double se = 0.0;
    for (uint32_t i = 0U; i < k; ++i) {
        row.ids[i] = (int32_t)ord[i];
        row.vals[i] = g_5a_logits[ord[i]];
        se += exp((double)(row.vals[i] * inv_t - row.max_z));
    }
    row.sum_exp = (float)se;
    for (uint32_t n = 0U; n < n_nodes; ++n) out_rows[n] = row;
    return 0;
}

static int mock_5b_commit_tree(
    void *ctx, const int32_t *tokens, const int32_t *parents,
    const uint32_t *depths, uint32_t n_nodes, uint32_t pre_pos,
    const uint32_t *path_nodes, uint32_t n_path
) {
    (void)ctx; (void)tokens; (void)parents; (void)depths; (void)n_nodes;
    (void)pre_pos; (void)path_nodes; (void)n_path;
    return 0;
}

static int mock_5b_fb_topk_unused(
    void *ctx, const int32_t *tokens, uint32_t n,
    const sc_spec_sample_params_t *sp, const uint32_t *pen_bits,
    const int32_t *pen_extra, sc_gpu_topk_row_t *out_rows
) {
    (void)ctx; (void)tokens; (void)n; (void)sp; (void)pen_bits; (void)pen_extra; (void)out_rows;
    return -99;
}

static void test_df2_5b_stoch_tree(void) {
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) g_5a_logits[v] = -10.0f;
    g_5a_logits[0] = 1.8f; g_5a_logits[1] = 1.4f; g_5a_logits[2] = 0.9f; g_5a_logits[3] = 0.5f;
    g_5a_logits[4] = 0.2f; g_5a_logits[5] = -0.3f; g_5a_logits[8] = 1.1f; g_5a_logits[9] = 0.6f;

    sc_spec_backend_t be;
    memset(&be, 0, sizeof(be));
    be.vocab_size = MOCK_VOCAB;
    be.forward_batch = mock_fb_5a;
    be.forward_batch_topk = mock_5b_fb_topk_unused;
    be.state_capture = mock_noop_snap;
    be.state_restore = mock_noop_snap;
    be.state_truncate = mock_noop_trunc;
    be.dflash2_draft_block = mock_df2_draft_unused;
    be.dflash2_draft_tree_sp = mock_5b_draft_tree_sp;
    be.forward_tree_topk = mock_5b_forward_tree_topk;
    be.commit_tree_path = mock_5b_commit_tree;

    sc_spec_config_t cfg = sc_spec_default_config();
    cfg.max_draft_k = 0U;
    cfg.adaptive_k = false;
    cfg.enable_prompt_lookup = false;
    cfg.dflash2_max_k = 3U;
    cfg.dflash2_tree = true;
    cfg.rng_seed = 0xD5B02026ULL;
    sc_spec_ctx_t *spec = NULL;
    CHECK(sc_spec_create(&spec, &be, &cfg) == 0, "df2-5b create");

    sc_spec_sample_params_t sp = { 0.6f, 20, 0.95f, 1.0f, 0.0f };
    double p_exact[MOCK_VOCAB];
    memset(p_exact, 0, sizeof(p_exact));
    float scaled[MOCK_VOCAB], mx = -1e30f;
    uint32_t ord[MOCK_VOCAB];
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) {
        scaled[v] = g_5a_logits[v] / sp.temperature;
        if (scaled[v] > mx) mx = scaled[v];
        ord[v] = v;
    }
    double sum = 0.0;
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) sum += exp((double)(scaled[v] - mx));
    for (uint32_t i = 1U; i < MOCK_VOCAB; ++i) {
        uint32_t ki = ord[i]; float kv = scaled[ki]; uint32_t j = i;
        while (j > 0U && scaled[ord[j - 1U]] < kv) { ord[j] = ord[j - 1U]; j--; }
        ord[j] = ki;
    }
    double cum = 0.0, kept = 0.0;
    for (int i = 0; i < sp.top_k && i < (int)MOCK_VOCAB; ++i) {
        double p = exp((double)(scaled[ord[i]] - mx)) / sum;
        if (p <= 1e-8) continue;
        p_exact[ord[i]] = p;
        kept += p;
        cum += p;
        if (cum >= (double)sp.top_p) break;
    }
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) p_exact[v] /= kept;

    int counts[MOCK_VOCAB];
    memset(counts, 0, sizeof(counts));
    const int N = 200000;
    for (int i = 0; i < N; ++i) {
        sc_spec_reset(spec, NULL, 0U, 0U, NULL);
        int32_t out[16];
        sc_spec_step_info_t info;
        int n_em = sc_spec_step(spec, 2, &sp, out, &info);
        CHECK(n_em >= 1 && info.draft_source == SC_DRAFT_DFLASH2, "df2-5b step");
        CHECK(out[0] >= 0 && out[0] < (int32_t)MOCK_VOCAB, "df2-5b range");
        counts[out[0]]++;
    }
    double tvd = 0.0, chi2 = 0.0;
    int df = 0;
    for (uint32_t v = 0U; v < MOCK_VOCAB; ++v) {
        double e = p_exact[v] * (double)N;
        double obs = (double)counts[v];
        tvd += fabs(obs / (double)N - p_exact[v]);
        if (e >= 5.0) { double d = obs - e; chi2 += (d * d) / e; df++; }
    }
    tvd *= 0.5;
    double chi2_red = (df > 1) ? (chi2 / (double)(df - 1)) : chi2;
    CHECK(tvd < 0.004 && chi2_red < 3.0, "df2-5b TVD=%.5f chi2_red=%.2f", tvd, chi2_red);
    sc_spec_free(spec);
    printf("PASS: DF-5B stochastic DDTree deterministic-set verify (N=%d, temp=0.6, top_k=20, top_p=0.95): TVD=%.5f, chi2/df=%.2f\n",
           N, tvd, chi2_red);
}

int main(void) {
    printf("=== Scoria Phase 5-6 MTP + Prompt-Lookup Verification Suite ===\n");
    test_prompt_lookup_unit();
    test_mock_greedy_and_rollback();
    test_real_cpu_ref_4l_mtp();
    test_stochastic_distribution();
    test_pld_persistent_corpus();
    test_unified_pld_mtp_fallback();
    test_p4_4_asd_and_suffix_tree();
    test_p6_5_token_recycling();
    test_p7_1_evict_truncation();
    test_p7_2_self_cache_draft();
    test_p8_1_gpu_topk_spec();
    test_p8_3_stoch_mtp_evict_self_draft_pld();
    test_p9_1_sam_and_m17();
    test_df2_fb_adaptive_k();
    test_df2_5a_stochastic_dist();
    test_df2_5b_stoch_tree();

    if (g_fails != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    printf("ALL MTP & PROMPT-LOOKUP TESTS PASSED (0 failures)\n");
    return 0;
}
