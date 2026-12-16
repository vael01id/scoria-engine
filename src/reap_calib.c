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
