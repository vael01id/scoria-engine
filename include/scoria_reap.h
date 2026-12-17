#ifndef SCORIA_REAP_H
#define SCORIA_REAP_H

#include "scoria_types.h"

#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SC_REAP_MAGIC   0x50414552U /* "REAP" */
#define SC_REAP_VERSION 1U

typedef struct {
    uint64_t count;        /* |X_j|: routed activation count */
    double   sum_reap;     /* sum_{x in X_j} || g_j(x) * E_j(x) ||_2 */
    double   sum_act_norm; /* sum_{x in X_j} || E_j(x) ||_2 */
    double   sum_rw;       /* sum_{x in X_j} g_j(x) */
} sc_reap_expert_stat_t;

_Static_assert(sizeof(sc_reap_expert_stat_t) == 32, "sc_reap_expert_stat_t must be 32 bytes");

typedef struct {
    uint32_t              magic;
    uint32_t              version;
    uint32_t              n_layers;
    uint32_t              n_experts;
    uint32_t              n_trunk;
    uint32_t              top_k;
    uint64_t              total_tokens;
    uint64_t              reserved[4];
    sc_reap_expert_stat_t stats[SC_N_LAYERS][SC_N_EXPERTS];
} sc_reap_calib_file_t;

_Static_assert(sizeof(sc_reap_calib_file_t) == 64U + (size_t)SC_N_LAYERS * SC_N_EXPERTS * 32U,
               "sc_reap_calib_file_t layout size");

static inline double sc_reap_score(const sc_reap_expert_stat_t *s) {
    return (s && s->count > 0ULL) ? (s->sum_reap / (double)s->count) : 0.0;
}

static inline double sc_reap_mean_act_norm(const sc_reap_expert_stat_t *s) {
    return (s && s->count > 0ULL) ? (s->sum_act_norm / (double)s->count) : 0.0;
}

static inline double sc_reap_mean_rw(const sc_reap_expert_stat_t *s) {
    return (s && s->count > 0ULL) ? (s->sum_rw / (double)s->count) : 0.0;
}

void sc_reap_calib_init(
    sc_reap_calib_file_t *cf,
    uint32_t              n_layers,
    uint32_t              n_experts,
    uint32_t              n_trunk,
    uint32_t              top_k
);

typedef struct {
    uint32_t orig_n;
    uint32_t keep_n;
    uint32_t active_count;
    uint32_t dead_count;
    double   min_kept_score;
    double   max_pruned_score;
} sc_reap_layer_summary_t;

int sc_reap_calib_load(const char *path, sc_reap_calib_file_t *out);
int sc_reap_calib_save_merge(const sc_reap_calib_file_t *cur, const char *path);
void sc_reap_calib_summarize(const sc_reap_calib_file_t *cf, FILE *fp);

int sc_reap_select_kept_experts(
    const sc_reap_calib_file_t *cf,
    uint32_t                    layer,
    uint32_t                    orig_n,
    uint32_t                    keep_n,
    const double               *tie_scores,
    uint32_t                   *out_kept_ids,
    sc_reap_layer_summary_t    *out_summary
);

/*
 * Extract per-layer normalized mean L2 activation proxies [n_trunk, stride_experts] (P5-2 ACE).
 * Falls back to 1.0f for missing/invalid path or uncalibrated experts.
 * Maps 256-expert .reap stats onto pruned models (cf->n_experts > n_experts) automatically.
 */
int sc_reap_load_proxies(
    const char *path,
    uint32_t    n_trunk,
    uint32_t    n_experts,
    uint32_t    stride_experts,
    float      *out_proxies
);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_REAP_H */
