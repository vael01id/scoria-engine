#include "scoria_reap.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void sc_reap_calib_init(
    sc_reap_calib_file_t *cf,
    uint32_t              n_layers,
    uint32_t              n_experts,
    uint32_t              n_trunk,
    uint32_t              top_k
) {
    if (!cf) return;
    memset(cf, 0, sizeof(*cf));
    cf->magic     = SC_REAP_MAGIC;
    cf->version   = SC_REAP_VERSION;
    cf->n_layers  = n_layers;
    cf->n_experts = n_experts;
    cf->n_trunk   = n_trunk;
    cf->top_k     = top_k;
}

static bool reap_calib_valid(const sc_reap_calib_file_t *cf) {
    if (!cf) return false;
    if (cf->magic != SC_REAP_MAGIC || cf->version != SC_REAP_VERSION) return false;
    if (cf->n_layers == 0U || cf->n_layers > SC_N_LAYERS) return false;
    if (cf->n_experts == 0U || cf->n_experts > SC_N_EXPERTS) return false;
    if (cf->n_trunk == 0U || cf->n_trunk > cf->n_layers) return false;
    if (cf->top_k == 0U || cf->top_k > 16U) return false;
    for (uint32_t l = 0U; l < cf->n_layers; ++l) {
        for (uint32_t e = 0U; e < cf->n_experts; ++e) {
            const sc_reap_expert_stat_t *s = &cf->stats[l][e];
            if (!isfinite(s->sum_reap) || s->sum_reap < 0.0 ||
                !isfinite(s->sum_act_norm) || s->sum_act_norm < 0.0 ||
                !isfinite(s->sum_rw) || s->sum_rw < 0.0) {
                return false;
            }
        }
    }
    return true;
}

int sc_reap_calib_load(const char *path, sc_reap_calib_file_t *out) {
    if (!path || path[0] == '\0' || !out) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    size_t n = fread(out, 1U, sizeof(*out), fp);
    int extra = fgetc(fp);
    fclose(fp);
    if (n != sizeof(*out) || extra != EOF || !reap_calib_valid(out)) {
        memset(out, 0, sizeof(*out));
        return -3;
    }
    return 0;
}

int sc_reap_calib_save_merge(const sc_reap_calib_file_t *cur, const char *path) {
    if (!path || path[0] == '\0' || !reap_calib_valid(cur)) return -1;
    sc_reap_calib_file_t *acc = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    if (!acc) return -2;

    if (sc_reap_calib_load(path, acc) == 0 &&
        acc->n_layers == cur->n_layers &&
        acc->n_experts == cur->n_experts &&
        acc->n_trunk == cur->n_trunk &&
        acc->top_k == cur->top_k) {
        acc->total_tokens += cur->total_tokens;
        for (uint32_t l = 0U; l < cur->n_layers; ++l) {
            for (uint32_t e = 0U; e < cur->n_experts; ++e) {
                acc->stats[l][e].count        += cur->stats[l][e].count;
                acc->stats[l][e].sum_reap     += cur->stats[l][e].sum_reap;
                acc->stats[l][e].sum_act_norm += cur->stats[l][e].sum_act_norm;
                acc->stats[l][e].sum_rw       += cur->stats[l][e].sum_rw;
            }
        }
    } else {
        *acc = *cur;
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        free(acc);
        return -3;
    }
    bool ok = (fwrite(acc, 1U, sizeof(*acc), fp) == sizeof(*acc));
    if (fclose(fp) != 0) ok = false;
    free(acc);
    return ok ? 0 : -4;
}

void sc_reap_calib_summarize(const sc_reap_calib_file_t *cf, FILE *fp) {
    if (!cf || !fp || !reap_calib_valid(cf)) return;
    uint32_t dead = 0U, active = 0U;
    double s_min = 1e30, s_max = 0.0, s_sum = 0.0;
    for (uint32_t l = 0U; l < cf->n_trunk; ++l) {
        for (uint32_t e = 0U; e < cf->n_experts; ++e) {
            const sc_reap_expert_stat_t *st = &cf->stats[l][e];
            if (st->count == 0ULL) {
                dead++;
            } else {
                double sc = sc_reap_score(st);
                if (sc < s_min) s_min = sc;
                if (sc > s_max) s_max = sc;
                s_sum += sc;
                active++;
            }
        }
    }
    uint32_t total = cf->n_trunk * cf->n_experts;
    double mean = (active > 0U) ? (s_sum / (double)active) : 0.0;
    if (active == 0U) s_min = 0.0;
    fprintf(fp,
            "[scoria reap] tokens=%llu | trunk=%ux%u | dead=%u/%u (%.1f%%) | reap_score min=%.4g mean=%.4g max=%.4g\n",
            (unsigned long long)cf->total_tokens, cf->n_trunk, cf->n_experts,
            dead, total, total > 0U ? (100.0 * (double)dead / (double)total) : 0.0,
            s_min, mean, s_max);
}

typedef struct {
    uint32_t eid;
    uint64_t count;
    double   score;
    double   tie;
} sc_reap_rank_item_t;

static int cmp_reap_rank_desc(const void *pa, const void *pb) {
    const sc_reap_rank_item_t *a = (const sc_reap_rank_item_t *)pa;
    const sc_reap_rank_item_t *b = (const sc_reap_rank_item_t *)pb;
    int a_act = (a->count > 0ULL) ? 1 : 0;
    int b_act = (b->count > 0ULL) ? 1 : 0;
    if (a_act != b_act) return (a_act > b_act) ? -1 : 1;
    if (a_act) {
        if (a->score != b->score) return (a->score > b->score) ? -1 : 1;
        if (a->count != b->count) return (a->count > b->count) ? -1 : 1;
    }
    if (a->tie != b->tie) return (a->tie > b->tie) ? -1 : 1;
    return (a->eid < b->eid) ? -1 : (a->eid > b->eid ? 1 : 0);
}

static int cmp_u32_asc(const void *pa, const void *pb) {
    uint32_t a = *(const uint32_t *)pa;
    uint32_t b = *(const uint32_t *)pb;
    return (a < b) ? -1 : (a > b ? 1 : 0);
}

int sc_reap_select_kept_experts(
    const sc_reap_calib_file_t *cf,
    uint32_t                    layer,
    uint32_t                    orig_n,
    uint32_t                    keep_n,
    const double               *tie_scores,
    uint32_t                   *out_kept_ids,
    sc_reap_layer_summary_t    *out_summary
) {
    if (!cf || !reap_calib_valid(cf) || !out_kept_ids) return -1;
    if (layer >= cf->n_layers || orig_n == 0U || orig_n > SC_N_EXPERTS || orig_n > cf->n_experts) return -2;
    if (keep_n == 0U || keep_n > orig_n) return -3;

    sc_reap_rank_item_t items[SC_N_EXPERTS];
    uint32_t active = 0U, dead = 0U;
    for (uint32_t e = 0U; e < orig_n; ++e) {
        const sc_reap_expert_stat_t *st = &cf->stats[layer][e];
        items[e].eid   = e;
        items[e].count = st->count;
        items[e].score = sc_reap_score(st);
        items[e].tie   = (tie_scores && isfinite(tie_scores[e])) ? tie_scores[e] : 0.0;
        if (st->count > 0ULL) active++;
        else                  dead++;
    }

    qsort(items, orig_n, sizeof(items[0]), cmp_reap_rank_desc);
    for (uint32_t k = 0U; k < keep_n; ++k) {
        out_kept_ids[k] = items[k].eid;
    }
    qsort(out_kept_ids, keep_n, sizeof(uint32_t), cmp_u32_asc);

    if (out_summary) {
        memset(out_summary, 0, sizeof(*out_summary));
        out_summary->orig_n           = orig_n;
        out_summary->keep_n           = keep_n;
        out_summary->active_count     = active;
        out_summary->dead_count       = dead;
        out_summary->min_kept_score   = items[keep_n - 1U].score;
        out_summary->max_pruned_score = (keep_n < orig_n) ? items[keep_n].score : 0.0;
    }
    return 0;
}

int sc_reap_load_proxies(
    const char *path,
    uint32_t    n_trunk,
    uint32_t    n_experts,
    uint32_t    stride_experts,
    float      *out_proxies
) {
    if (!out_proxies || n_trunk == 0U || n_experts == 0U || stride_experts < n_experts) return -1;
    const size_t total = (size_t)n_trunk * (size_t)stride_experts;
    for (size_t i = 0; i < total; ++i) out_proxies[i] = 1.0f;
    if (!path || path[0] == '\0') return 0;

    sc_reap_calib_file_t *cf = (sc_reap_calib_file_t *)malloc(sizeof(sc_reap_calib_file_t));
    if (!cf) return -2;
    if (sc_reap_calib_load(path, cf) != 0 || cf->n_trunk < n_trunk || cf->n_experts < n_experts) {
        free(cf);
        return -3;
    }

    uint32_t kept_ids[SC_N_EXPERTS];
    for (uint32_t l = 0U; l < n_trunk; ++l) {
        const bool remap = (cf->n_experts > n_experts);
        if (remap) {
            if (sc_reap_select_kept_experts(cf, l, cf->n_experts, n_experts, NULL, kept_ids, NULL) != 0) {
                continue;
            }
        }
        double raw[SC_N_EXPERTS];
        double sum = 0.0;
        uint32_t cnt = 0U;
        for (uint32_t e = 0U; e < n_experts; ++e) {
            uint32_t src_e = remap ? kept_ids[e] : e;
            double v = sc_reap_mean_act_norm(&cf->stats[l][src_e]);
            raw[e] = v;
            if (v > 0.0 && isfinite(v)) {
                sum += v;
                cnt++;
            }
        }
        if (cnt == 0U || sum <= 0.0) continue;
        double inv_mean = (double)cnt / sum;
        float *dst = out_proxies + (size_t)l * stride_experts;
        for (uint32_t e = 0U; e < n_experts; ++e) {
            if (raw[e] > 0.0 && isfinite(raw[e])) {
                dst[e] = (float)(raw[e] * inv_mean);
            }
        }
    }
    free(cf);
    return 0;
}
