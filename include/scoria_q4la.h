#ifndef SCORIA_Q4LA_H
#define SCORIA_Q4LA_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define SC_Q4LA_MAGIC       0x4C345153U /* "SQ4L" */
#define SC_Q4LA_VERSION     1U
#define SC_Q4LA_N_LAYERS    40U
#define SC_Q4LA_PACKED      39U         /* target layers 1..39 */
#define SC_Q4LA_RANK        64U
#define SC_Q4LA_HC          4U
#define SC_Q4LA_HIDDEN      2048U
#define SC_Q4LA_EXPERTS     256U
#define SC_Q4LA_FEAT_DIM    8448U
#define SC_Q4LA_DEFAULT_TAU 0.70f

#define SC_Q4LA_CB_WINDOW      64U
#define SC_Q4LA_CB_MIN_STEPS   8U
#define SC_Q4LA_CB_MIN_PF      128U
#define SC_Q4LA_CB_MIN_PREC    0.65f
#define SC_Q4LA_CB_HARD_BYPASS 0.50f
#define SC_Q4LA_CB_RECOVER     0.75f
#define SC_Q4LA_CB_TAU_STEP    0.08f
#define SC_Q4LA_CB_MAX_TAU     0.95f
#define SC_Q4LA_CB_COOLDOWN    64U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t rank;
    uint32_t hc_count;
    uint32_t hidden;
    uint32_t n_experts;
    uint32_t feat_dim;
    uint64_t payload_bytes;
    uint64_t meta_bytes;
    uint64_t pad0;
    uint64_t pad1;
} sc_q4la_hdr_t;

typedef struct {
    float x_scale;
    float cal_scale;
    float cal_bias;
    float valid;
} sc_q4la_meta_t;

typedef struct {
    float    base_tau;
    float    active_tau;
    bool     bypassed;
    bool     escalated;
    uint32_t cooldown_left;
    uint32_t win_h[SC_Q4LA_CB_WINDOW];
    uint32_t win_w[SC_Q4LA_CB_WINDOW];
    uint32_t win_head;
    uint32_t win_len;
    uint32_t cur_h;
    uint32_t cur_w;
    uint64_t escalations;
    uint64_t bypass_trips;
    uint64_t bypassed_steps;
    uint64_t recoveries;
} sc_q4la_cb_t;

static inline void sc_q4la_cb_init(sc_q4la_cb_t *cb, float base_tau) {
    memset(cb, 0, sizeof(*cb));
    float t = (base_tau > 0.0f && isfinite(base_tau)) ? base_tau : SC_Q4LA_DEFAULT_TAU;
    if (t < 0.05f) t = 0.05f;
    if (t > SC_Q4LA_CB_MAX_TAU) t = SC_Q4LA_CB_MAX_TAU;
    cb->base_tau   = t;
    cb->active_tau = t;
}

static inline void sc_q4la_cb_clear_win(sc_q4la_cb_t *cb) {
    cb->win_head = 0U;
    cb->win_len  = 0U;
}

static inline void sc_q4la_cb_record(sc_q4la_cb_t *cb, uint32_t hits, uint32_t wasted) {
    cb->cur_h += hits;
    cb->cur_w += wasted;
}

static inline void sc_q4la_cb_on_step(sc_q4la_cb_t *cb) {
    if (cb->bypassed) {
        cb->cur_h = 0U;
        cb->cur_w = 0U;
        cb->bypassed_steps++;
        if (cb->cooldown_left > 0U) cb->cooldown_left--;
        if (cb->cooldown_left == 0U) {
            cb->bypassed = false;
            sc_q4la_cb_clear_win(cb);
            float nt = cb->base_tau + SC_Q4LA_CB_TAU_STEP;
            if (nt > SC_Q4LA_CB_MAX_TAU) nt = SC_Q4LA_CB_MAX_TAU;
            cb->active_tau = nt;
            cb->escalated  = true;
        }
        return;
    }

    if (cb->cur_h > 0U || cb->cur_w > 0U) {
        uint32_t idx = (cb->win_head + cb->win_len) % SC_Q4LA_CB_WINDOW;
        if (cb->win_len == SC_Q4LA_CB_WINDOW) {
            idx = cb->win_head;
            cb->win_head = (cb->win_head + 1U) % SC_Q4LA_CB_WINDOW;
        } else {
            cb->win_len++;
        }
        cb->win_h[idx] = cb->cur_h;
        cb->win_w[idx] = cb->cur_w;
        cb->cur_h = 0U;
        cb->cur_w = 0U;
    }

    if (cb->win_len < SC_Q4LA_CB_MIN_STEPS) return;
    uint64_t tot_h = 0ULL, tot_w = 0ULL;
    for (uint32_t i = 0U; i < cb->win_len; ++i) {
        uint32_t idx = (cb->win_head + i) % SC_Q4LA_CB_WINDOW;
        tot_h += cb->win_h[idx];
        tot_w += cb->win_w[idx];
    }
    uint64_t tot = tot_h + tot_w;
    if (tot < SC_Q4LA_CB_MIN_PF) return;

    float prec = (float)((double)tot_h / (double)tot);
    if (prec < SC_Q4LA_CB_HARD_BYPASS) {
        cb->bypassed      = true;
        cb->cooldown_left = SC_Q4LA_CB_COOLDOWN;
        cb->bypass_trips++;
        sc_q4la_cb_clear_win(cb);
        return;
    }
    if (prec < SC_Q4LA_CB_MIN_PREC) {
        if (!cb->escalated && cb->active_tau < SC_Q4LA_CB_MAX_TAU - 1e-6f) {
            float nt = cb->active_tau + SC_Q4LA_CB_TAU_STEP;
            if (nt > SC_Q4LA_CB_MAX_TAU) nt = SC_Q4LA_CB_MAX_TAU;
            cb->active_tau = nt;
            cb->escalated  = true;
            cb->escalations++;
            sc_q4la_cb_clear_win(cb);
        } else {
            cb->bypassed      = true;
            cb->cooldown_left = SC_Q4LA_CB_COOLDOWN;
            cb->bypass_trips++;
            sc_q4la_cb_clear_win(cb);
        }
        return;
    }
    if (cb->escalated && prec >= SC_Q4LA_CB_RECOVER) {
        float nt = cb->active_tau - SC_Q4LA_CB_TAU_STEP;
        if (nt <= cb->base_tau + 1e-6f) {
            cb->active_tau = cb->base_tau;
            cb->escalated  = false;
            cb->recoveries++;
        } else {
            cb->active_tau = nt;
        }
    }
}

static inline float sc_q4la_margin_thresh(float tau, float cal_scale, float cal_bias) {
    float tc = tau;
    if (tc < 1e-4f) tc = 1e-4f;
    if (tc > 1.0f - 1e-4f) tc = 1.0f - 1e-4f;
    float cs = (cal_scale > 1e-6f) ? cal_scale : 1e-6f;
    return (logf(tc / (1.0f - tc)) - cal_bias) / cs;
}

static inline float sc_q4la_platt_prob(float logit, float cutoff, float cal_scale, float cal_bias) {
    float x = (logit - cutoff) * cal_scale + cal_bias;
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

/* Extract top-9 descending from 256 logits, returning midpoint cutoff = 0.5*(v[7]+v[8]). */
static inline float sc_q4la_top9(const float logits[SC_Q4LA_EXPERTS], uint32_t out_ids[9], float out_vals[9]) {
    for (uint32_t i = 0U; i < 9U; ++i) {
        out_ids[i]  = 0U;
        out_vals[i] = -3.402823466e+38f;
    }
    for (uint32_t e = 0U; e < SC_Q4LA_EXPERTS; ++e) {
        float v = logits[e];
        if (v <= out_vals[8]) continue;
        uint32_t pos = 8U;
        while (pos > 0U && v > out_vals[pos - 1U]) {
            out_vals[pos] = out_vals[pos - 1U];
            out_ids[pos]  = out_ids[pos - 1U];
            pos--;
        }
        out_vals[pos] = v;
        out_ids[pos]  = e;
    }
    return 0.5f * (out_vals[7] + out_vals[8]);
}

#endif /* SCORIA_Q4LA_H */
