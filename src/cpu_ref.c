#include "scoria_cpu_ref.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <malloc.h>
#include <windows.h>
#else
#include <pthread.h>
#endif

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0U) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *aligned_alloc_4k(size_t nbytes) {
    if (nbytes == 0U) return NULL;
#ifdef _WIN32
    return _aligned_malloc(nbytes, (size_t)SC_SECTOR_SIZE);
#else
    void *p = NULL;
    if (posix_memalign(&p, (size_t)SC_SECTOR_SIZE, nbytes) != 0) return NULL;
    return p;
#endif
}

static void aligned_free_4k(void *p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* ---- Minimal Win32 thread pool for parallel matvec ---- */

typedef struct {
    const sc_mat_t *w;
    const float    *x;
    float          *y;
    size_t          row_bytes;
    uint32_t        rows;
} sc_mv_job_t;

#ifdef _WIN32
typedef struct {
    uint32_t           n_threads;
    HANDLE            *threads;
    SRWLOCK            lock;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    uint64_t           gen;
    uint32_t           active;
    bool               stop;
    sc_mv_job_t        job;
} sc_tpool_t;

static void mv_run_range(const sc_mv_job_t *j, uint32_t r0, uint32_t r1) {
    const uint8_t *base = (const uint8_t *)j->w->data;
    const uint32_t type = j->w->type;
    const size_t   ne0  = (size_t)j->w->ne0;
    const size_t   rb   = j->row_bytes;
    const float   *x    = j->x;
    float         *y    = j->y;
    for (uint32_t r = r0; r < r1; ++r) {
        y[r] = sc_vec_dot(type, base + (size_t)r * rb, x, ne0);
    }
}

typedef struct {
    sc_tpool_t *pool;
    uint32_t    tid;
} sc_tpool_arg_t;

static DWORD WINAPI tpool_worker(LPVOID arg_p) {
    sc_tpool_arg_t arg = *(sc_tpool_arg_t *)arg_p;
    free(arg_p);
    sc_tpool_t *p = arg.pool;
    uint64_t seen = 0;

    AcquireSRWLockExclusive(&p->lock);
    for (;;) {
        while (!p->stop && p->gen == seen) {
            SleepConditionVariableSRW(&p->cv_start, &p->lock, INFINITE, 0);
        }
        if (p->stop) break;
        seen = p->gen;
        sc_mv_job_t job = p->job;
        ReleaseSRWLockExclusive(&p->lock);

        uint32_t chunk = (job.rows + p->n_threads - 1U) / p->n_threads;
        uint32_t r0 = arg.tid * chunk;
        uint32_t r1 = r0 + chunk;
        if (r1 > job.rows) r1 = job.rows;
        if (r0 < r1) mv_run_range(&job, r0, r1);

        AcquireSRWLockExclusive(&p->lock);
        if (--p->active == 0U) {
            WakeConditionVariable(&p->cv_done);
        }
    }
    ReleaseSRWLockExclusive(&p->lock);
    return 0;
}

static void tpool_init(sc_tpool_t *p, uint32_t n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1U) n_threads = 1U;
    if (n_threads > 16U) n_threads = 16U;
    p->n_threads = n_threads;
    InitializeSRWLock(&p->lock);
    InitializeConditionVariable(&p->cv_start);
    InitializeConditionVariable(&p->cv_done);
    if (n_threads > 1U) {
        p->threads = (HANDLE *)calloc((size_t)(n_threads - 1U), sizeof(HANDLE));
        for (uint32_t i = 1U; i < n_threads; ++i) {
            sc_tpool_arg_t *a = (sc_tpool_arg_t *)malloc(sizeof(sc_tpool_arg_t));
            a->pool = p;
            a->tid  = i;
            p->threads[i - 1U] = CreateThread(NULL, 0, tpool_worker, a, 0, NULL);
        }
    }
}

static void tpool_destroy(sc_tpool_t *p) {
    if (p->n_threads > 1U && p->threads) {
        AcquireSRWLockExclusive(&p->lock);
        p->stop = true;
        WakeAllConditionVariable(&p->cv_start);
        ReleaseSRWLockExclusive(&p->lock);
        WaitForMultipleObjects((DWORD)(p->n_threads - 1U), p->threads, TRUE, INFINITE);
        for (uint32_t i = 0; i < p->n_threads - 1U; ++i) {
            CloseHandle(p->threads[i]);
        }
        free(p->threads);
        p->threads = NULL;
    }
}

static void matvec_pool(sc_tpool_t *p, const sc_mat_t *w, const float *x, float *y) {
    sc_mv_job_t job;
    job.w         = w;
    job.x         = x;
    job.y         = y;
    job.row_bytes = sc_quant_row_bytes(w->type, (size_t)w->ne0);
    job.rows      = w->ne1;

    if (!p || p->n_threads <= 1U || job.rows < 256U) {
        mv_run_range(&job, 0U, job.rows);
        return;
    }

    AcquireSRWLockExclusive(&p->lock);
    p->job    = job;
    p->active = p->n_threads - 1U;
    p->gen++;
    WakeAllConditionVariable(&p->cv_start);
    ReleaseSRWLockExclusive(&p->lock);

    uint32_t chunk = (job.rows + p->n_threads - 1U) / p->n_threads;
    uint32_t r1 = chunk < job.rows ? chunk : job.rows;
    mv_run_range(&job, 0U, r1);

    AcquireSRWLockExclusive(&p->lock);
    while (p->active > 0U) {
        SleepConditionVariableSRW(&p->cv_done, &p->lock, INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&p->lock);
}
#else
typedef struct { uint32_t n_threads; } sc_tpool_t;
static void tpool_init(sc_tpool_t *p, uint32_t n_threads) { p->n_threads = n_threads ? n_threads : 1U; }
static void tpool_destroy(sc_tpool_t *p) { (void)p; }
static void matvec_pool(sc_tpool_t *p, const sc_mat_t *w, const float *x, float *y) {
    (void)p;
    const uint8_t *base = (const uint8_t *)w->data;
    const size_t rb = sc_quant_row_bytes(w->type, (size_t)w->ne0);
    for (uint32_t r = 0; r < w->ne1; ++r) {
        y[r] = sc_vec_dot(w->type, base + (size_t)r * rb, x, (size_t)w->ne0);
    }
}
#endif

/* ---- Public math primitives ---- */

void sc_rms_norm_f32(float *dst, const float *x, const float *w, uint32_t n, float eps) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double v = (double)x[i];
        sum += v * v;
    }
    const float scale = 1.0f / sqrtf((float)(sum / (double)n) + eps);
    if (w) {
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = x[i] * scale * w[i];
        }
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = x[i] * scale;
        }
    }
}

/* Matches llama.cpp build_gdn_l2_norm: scale(rms_norm(x, eps/n), 1/sqrt(n)) == x / sqrt(sum(x^2) + eps) */
void sc_l2_norm_f32(float *dst, const float *x, uint32_t n, float eps) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double v = (double)x[i];
        sum += v * v;
    }
    const float inv = 1.0f / sqrtf((float)sum + eps);
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = x[i] * inv;
    }
}

/* Matches ggml_mrope_cache_init(is_imrope=true) + rotate_pairs(n_dims, n_dims/2) (NeoX pair layout) */
void sc_imrope_f32(
    float         *vec,
    uint32_t       head_dim,
    uint32_t       rope_dim,
    const int32_t  sections[4],
    float          freq_base,
    int32_t        pos_t,
    int32_t        pos_h,
    int32_t        pos_w,
    int32_t        pos_e
) {
    (void)head_dim;
    const uint32_t half = rope_dim / 2U;
    const float theta_scale = powf(freq_base, -2.0f / (float)rope_dim);
    float theta_t = (float)pos_t;
    float theta_h = (float)pos_h;
    float theta_w = (float)pos_w;
    float theta_e = (float)pos_e;

    const int32_t s0 = sections[0];
    const int32_t s1 = sections[1];
    const int32_t s2 = sections[2];
    const int32_t s3 = sections[3];
    const int32_t sect_dims = s0 + s1 + s2 + s3;

    for (uint32_t i = 0; i < half; ++i) {
        float theta = theta_t;
        if (sect_dims > 0) {
            const int32_t sector = (int32_t)(i % (uint32_t)sect_dims);
            if ((sector % 3) == 1 && sector < 3 * s1) {
                theta = theta_h;
            } else if ((sector % 3) == 2 && sector < 3 * s2) {
                theta = theta_w;
            } else if ((sector % 3) == 0 && sector < 3 * s0) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        }
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;

        theta_t *= theta_scale;
        theta_h *= theta_scale;
        theta_w *= theta_scale;
        theta_e *= theta_scale;
    }
}

/* Exact match to llm_graph_input_qwen4exp_ple::set_input (qwen4exp.cpp:1461-1487) */
void sc_ple_compute_rows(
    const sc_hparams_t *hp,
    int32_t             tok_cur,
    int32_t             tok_prev1,
    int32_t             tok_prev2,
    uint32_t           *out_rows
) {
    const uint32_t n_gram   = hp->ple_ngram_size;
    const uint32_t per_gram = hp->ple_heads_per_ngram;
    const int64_t  eos      = (int64_t)hp->ple_eos_token_id;
    int32_t prev[2] = { tok_prev1, tok_prev2 };

    int64_t ctx[SC_PLE_NGRAM_SIZE];
    ctx[0] = (int64_t)tok_cur;
    bool cut = false;
    for (uint32_t s = 1U; s < n_gram; ++s) {
        int32_t t = cut ? -1 : prev[s - 1U];
        cut = cut || (t < 0) || ((int64_t)t == eos);
        ctx[s] = cut ? eos : (int64_t)t;
    }

    for (uint32_t n = 2U; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * hp->ple_layer_multipliers[0];
        for (uint32_t j = 1U; j < n; ++j) {
            mixed ^= (uint64_t)ctx[j] * hp->ple_layer_multipliers[j];
        }
        const uint32_t base = (n - 2U) * per_gram;
        for (uint32_t g = 0U; g < per_gram; ++g) {
            const uint32_t h = base + g;
            out_rows[h] = (uint32_t)((mixed % hp->ple_head_vocab_sizes[h]) + hp->ple_head_offsets[h]);
        }
    }
}

/* Exact match to ggml_compute_forward_gated_delta_net_one_chunk (ops.cpp:11375-11484) */
void sc_deltanet_step_f32(
    float       *state,
    const float *q,
    const float *k,
    const float *v,
    const float *gate,
    const float *beta,
    float       *out,
    uint32_t     n_k_heads,
    uint32_t     n_v_heads,
    uint32_t     head_dim
) {
    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t s_stride = (size_t)head_dim * (size_t)head_dim;
    float delta[256]; /* head_dim <= 256 (128 in qwen4exp) */

    for (uint32_t iv = 0; iv < n_v_heads; ++iv) {
        /* Exact ggml mapping: iq1 = iv1 % neq1, ik1 = iv1 % nek1 */
        const uint32_t iq = iv % n_k_heads;
        const uint32_t ik = iv % n_k_heads;
        const float *q_d = q + (size_t)iq * head_dim;
        const float *k_d = k + (size_t)ik * head_dim;
        const float *v_d = v + (size_t)iv * head_dim;
        float       *M   = state + (size_t)iv * s_stride;
        float       *o_d = out + (size_t)iv * head_dim;

        const float dec = expf(gate[iv]);
        for (size_t idx = 0; idx < s_stride; ++idx) {
            M[idx] *= dec;
        }

        const float b = beta[iv];
        for (uint32_t j = 0; j < head_dim; ++j) {
            float sum = sc_vec_dot_f32(M + (size_t)j * head_dim, k_d, head_dim);
            delta[j] = (v_d[j] - sum) * b;
        }

        for (uint32_t j = 0; j < head_dim; ++j) {
            float *row = M + (size_t)j * head_dim;
            const float dj = delta[j];
            for (uint32_t i = 0; i < head_dim; ++i) {
                row[i] += dj * k_d[i];
            }
        }

        for (uint32_t j = 0; j < head_dim; ++j) {
            float sum = sc_vec_dot_f32(M + (size_t)j * head_dim, q_d, head_dim);
            o_d[j] = sum * scale;
        }
    }
}

/* ---- Context & Runtime State ---- */

typedef struct {
    /* Either F16 (uint16_t) or Q8_0 (sc_block_q8_0_t) per [max_ctx][n_heads_kv][head_dim] */
    void     *k_cache;
    void     *v_cache;
    size_t    kv_head_bytes;
    uint16_t *idx_k_raw;   /* [max_ctx][idx_dim] F16 */
    uint16_t *idx_k_pool;  /* [max_pools][idx_dim] F16 */
} sc_qsa_cache_t;

typedef struct {
    float *ssm_state;      /* [n_v_heads * head_dim * head_dim] */
    float *conv_hist;      /* [(conv_k - 1) * conv_dim] */
} sc_recr_state_t;

struct sc_cpu_ctx {
    sc_hparams_t     hp;
    uint32_t         max_ctx;
    bool             kv_f16;
    bool             is_gguf;

    sc_gguf_index_t *gguf;
#ifdef _WIN32
    HANDLE           h_shard[SC_MAX_SHARDS];
#else
    FILE            *fp_shard[SC_MAX_SHARDS];
#endif
    uint8_t         *resident_arena; /* Owned single contiguous allocation in GGUF mode */
    void            *ple_conv_owned; /* Dequantized BF16->F32 ple_conv1d in GGUF mode */

    /* Aligned direct-I/O bounce buffers (4KB-aligned, zero OS cache bloat) */
    uint8_t         *io_buf[3];
    size_t           io_cap[3];

    /* Weights */
    sc_mat_t         tok_embd;       /* In-memory for synthetic, NULL data for GGUF */
    sc_mat_t         ple_table;      /* In-memory for synthetic, NULL data for GGUF */
    uint64_t         tok_embd_off;
    uint32_t         tok_embd_type;
    size_t           tok_embd_row_bytes;

    const float     *output_hc_norm;
    sc_mat_t         output_hc_down;
    sc_mat_t         output_hc_up;
    sc_mat_t         output_weight;

    sc_cpu_layer_t  *layers;         /* [hp.n_layers] */
    sc_cpu_mtp_t     mtp;
    bool             has_mtp;

    /* Layer -> cache slot indices (-1 if unused) */
    int32_t          recr_slot[SC_N_LAYERS];
    int32_t          qsa_slot[SC_N_LAYERS];
    uint32_t         n_recr;
    uint32_t         n_qsa;

    sc_recr_state_t *recr;           /* [n_recr] */
    sc_qsa_cache_t  *qsa;            /* [n_qsa] */

    /* PLE state */
    float           *ple_conv_hist;  /* [ple_hist * hc_dim] */
    int32_t          ple_prev_tok[2];

    /* Reusable scratch buffers */
    float           *scratch;
    size_t           scratch_floats;
    int32_t         *sel_cells;
    float           *attn_scores;
    float           *pool_scores;
    uint32_t        *pool_order;

    sc_tpool_t       pool;
    sc_cpu_dump_cb_t dump_cb;
    void            *dump_user;
};

static inline void emit_dump(const sc_cpu_ctx_t *ctx, const char *name, int il, const float *data, size_t n) {
    if (ctx->dump_cb) {
        ctx->dump_cb(name, il, data, n, ctx->dump_user);
    }
}

/* ---- Direct 4KB-aligned slice reader (ZERO mmap) ---- */

static bool ensure_io_buf(sc_cpu_ctx_t *ctx, int slot, size_t need) {
    size_t aligned = (need + (size_t)SC_SECTOR_SIZE - 1U) & ~((size_t)SC_SECTOR_SIZE - 1U);
    if (ctx->io_cap[slot] >= aligned) return true;
    aligned_free_4k(ctx->io_buf[slot]);
    ctx->io_buf[slot] = (uint8_t *)aligned_alloc_4k(aligned);
    ctx->io_cap[slot] = ctx->io_buf[slot] ? aligned : 0U;
    return ctx->io_buf[slot] != NULL;
}

const void *sc_cpu_pread_slice_nb(
    void          *file_handle,
    sc_slice_loc_t loc,
    void          *aligned_buf,
    size_t         buf_cap
) {
    if (!aligned_buf || buf_cap < (size_t)loc.aligned_len) return NULL;
#ifdef _WIN32
    HANDLE h = (HANDLE)file_handle;
    if (h == INVALID_HANDLE_VALUE || h == NULL) return NULL;
    uint8_t *dst = (uint8_t *)aligned_buf;
    uint64_t off = loc.aligned_off;
    uint32_t rem = loc.aligned_len;
    uint32_t total_got = 0U;
    const uint32_t need = (uint32_t)loc.head_pad + loc.logical_len;
    while (rem > 0U) {
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.Offset     = (DWORD)(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, dst + total_got, (DWORD)rem, &got, &ov)) {
            return NULL;
        }
        total_got += (uint32_t)got;
        /* Break on EOF or full payload so we never issue an unaligned second NO_BUFFERING ReadFile */
        if (got == 0 || (uint32_t)got < rem || total_got >= need) {
            break;
        }
        off += (uint64_t)got;
        rem -= (uint32_t)got;
    }
    if (total_got < need) return NULL;
    return dst + loc.head_pad;
#else
    FILE *fp = (FILE *)file_handle;
    if (!fp) return NULL;
    if (fseeko(fp, (off_t)loc.file_off, SEEK_SET) != 0) return NULL;
    if (fread(aligned_buf, 1U, (size_t)loc.logical_len, fp) != (size_t)loc.logical_len) return NULL;
    return aligned_buf;
#endif
}

static const void *read_slice_direct(sc_cpu_ctx_t *ctx, int slot, sc_slice_loc_t loc) {
    if (!ensure_io_buf(ctx, slot, (size_t)loc.aligned_len)) return NULL;
#ifdef _WIN32
    return sc_cpu_pread_slice_nb((void *)ctx->h_shard[loc.shard_id], loc, ctx->io_buf[slot], ctx->io_cap[slot]);
#else
    return sc_cpu_pread_slice_nb((void *)ctx->fp_shard[loc.shard_id], loc, ctx->io_buf[slot], ctx->io_cap[slot]);
#endif
}

static bool read_token_embd_row(sc_cpu_ctx_t *ctx, int32_t tok_id, float *dst) {
    const uint32_t n_embd = ctx->hp.hidden_size;
    if (tok_id < 0 || (uint32_t)tok_id >= ctx->hp.vocab_size) return false;
    if (ctx->tok_embd.data) {
        const size_t rb = sc_quant_row_bytes(ctx->tok_embd.type, n_embd);
        return sc_dequant_row(ctx->tok_embd.type,
                              (const uint8_t *)ctx->tok_embd.data + (size_t)tok_id * rb,
                              dst, n_embd);
    }
    uint64_t file_off = ctx->tok_embd_off + (uint64_t)(uint32_t)tok_id * (uint64_t)ctx->tok_embd_row_bytes;
    sc_slice_loc_t loc = sc_make_slice_loc(file_off, (uint32_t)ctx->tok_embd_row_bytes, 0U, (uint8_t)ctx->tok_embd_type);
    const void *row = read_slice_direct(ctx, 0, loc);
    if (!row) return false;
    return sc_dequant_row(ctx->tok_embd_type, row, dst, n_embd);
}

static bool read_ple_rows(sc_cpu_ctx_t *ctx, const uint32_t *row_ids, uint32_t n_heads, float *dst) {
    const uint32_t ple_dim = ctx->hp.ple_dim;
    if (ctx->ple_table.data) {
        const size_t rb = sc_quant_row_bytes(ctx->ple_table.type, ple_dim);
        for (uint32_t h = 0; h < n_heads; ++h) {
            if (!sc_dequant_row(ctx->ple_table.type,
                                (const uint8_t *)ctx->ple_table.data + (size_t)row_ids[h] * rb,
                                dst + (size_t)h * ple_dim, ple_dim)) {
                return false;
            }
        }
        return true;
    }
    for (uint32_t h = 0; h < n_heads; ++h) {
        sc_slice_loc_t loc = sc_gguf_ple_row_loc(ctx->gguf, row_ids[h]);
        const void *row = read_slice_direct(ctx, 0, loc);
        if (!row) return false;
        if (!sc_dequant_row(loc.ggml_type, row, dst + (size_t)h * ple_dim, ple_dim)) return false;
    }
    return true;
}

/* ---- Core qwen4exp blocks ---- */

static void run_hc_mix(
    sc_cpu_ctx_t   *ctx,
    const float    *res_hc,      /* [hc * n_embd] */
    const float    *w_norm,      /* [hc * n_embd] */
    const sc_mat_t *w_down_inj,  /* [hc * n_embd, hc_lr + hc] OR NULL */
    const sc_mat_t *w_down,      /* [hc * n_embd, hc_lr] when w_down_inj == NULL */
    const sc_mat_t *w_up,        /* [hc_lr, hc * n_embd] */
    float          *out_mixed,   /* [n_embd] */
    float          *out_inject,  /* [hc] or NULL */
    float          *tmp_xn,      /* [hc * n_embd] */
    float          *tmp_lo,      /* [hc_lr + hc] */
    float          *tmp_gate     /* [hc * n_embd] */
) {
    const uint32_t n_embd = ctx->hp.hidden_size;
    const uint32_t hc     = ctx->hp.hc_count;
    const uint32_t hc_lr  = ctx->hp.hc_low_rank;
    const float    eps    = ctx->hp.rms_eps;
    const float    inv_hc = 1.0f / (float)hc;

    for (uint32_t s = 0; s < hc; ++s) {
        sc_rms_norm_f32(tmp_xn + (size_t)s * n_embd,
                        res_hc + (size_t)s * n_embd,
                        w_norm + (size_t)s * n_embd,
                        n_embd, eps);
    }

    if (w_down_inj && w_down_inj->data) {
        matvec_pool(&ctx->pool, w_down_inj, tmp_xn, tmp_lo);
        for (uint32_t i = 0; i < hc_lr; ++i) {
            tmp_lo[i] = silu_f32(tmp_lo[i] * inv_hc);
        }
        if (out_inject) {
            for (uint32_t s = 0; s < hc; ++s) {
                out_inject[s] = tmp_lo[hc_lr + s] * inv_hc;
            }
        }
    } else {
        matvec_pool(&ctx->pool, w_down, tmp_xn, tmp_lo);
        for (uint32_t i = 0; i < hc_lr; ++i) {
            tmp_lo[i] = silu_f32(tmp_lo[i] * inv_hc);
        }
    }

    matvec_pool(&ctx->pool, w_up, tmp_lo, tmp_gate);

    memset(out_mixed, 0, (size_t)n_embd * sizeof(float));
    for (uint32_t s = 0; s < hc; ++s) {
        const float *xn_s = tmp_xn   + (size_t)s * n_embd;
        const float *gt_s = tmp_gate + (size_t)s * n_embd;
        for (uint32_t d = 0; d < n_embd; ++d) {
            out_mixed[d] += xn_s[d] * sigmoid_f32(gt_s[d]);
        }
    }
    for (uint32_t d = 0; d < n_embd; ++d) {
        out_mixed[d] *= inv_hc;
    }
}

static void run_hc_combine(
    float       *res_hc,
    const float *block_out,
    const float *inject,
    uint32_t     n_embd,
    uint32_t     hc
) {
    for (uint32_t s = 0; s < hc; ++s) {
        const float w = 2.0f * sigmoid_f32(inject[s]);
        float *dst = res_hc + (size_t)s * n_embd;
        for (uint32_t d = 0; d < n_embd; ++d) {
            dst[d] += block_out[d] * w;
        }
    }
}

static void run_ple_block(
    sc_cpu_ctx_t         *ctx,
    const sc_cpu_layer_t *L,
    int                   il,
    const float          *ple_emb, /* [ple_n_heads * ple_dim] */
    float                *res_hc,  /* [hc * n_embd] in-place */
    float                *buf0,    /* [hc * n_embd] */
    float                *buf1,    /* [hc * n_embd] */
    float                *buf2,    /* [hc * n_embd] */
    float                *buf3     /* [hc * n_embd] */
) {
    const uint32_t n_embd = ctx->hp.hidden_size;
    const uint32_t hc     = ctx->hp.hc_count;
    const uint32_t hc_dim = hc * n_embd;
    const float    eps    = ctx->hp.rms_eps;

    float *key    = buf0; /* [hc_dim] */
    float *query  = buf1; /* [hc_dim] */
    float *gated  = buf2; /* [hc_dim] */
    float *normed = buf3; /* [hc_dim] */
    float *value  = buf3; /* temp [n_embd], overwritten after gated */

    matvec_pool(&ctx->pool, &L->ple_key, ple_emb, key);
    matvec_pool(&ctx->pool, &L->ple_value, ple_emb, value);

    for (uint32_t s = 0; s < hc; ++s) {
        sc_rms_norm_f32(key   + (size_t)s * n_embd, key    + (size_t)s * n_embd, L->ple_norm_key   + (size_t)s * n_embd, n_embd, eps);
        sc_rms_norm_f32(query + (size_t)s * n_embd, res_hc + (size_t)s * n_embd, L->ple_norm_query + (size_t)s * n_embd, n_embd, eps);
    }

    float gate_s[16];
    const float inv_sqrt_d = 1.0f / sqrtf((float)n_embd);
    for (uint32_t s = 0; s < hc; ++s) {
        float dot = sc_vec_dot_f32(key + (size_t)s * n_embd, query + (size_t)s * n_embd, n_embd) * inv_sqrt_d;
        float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        gate_s[s] = sigmoid_f32(sgn * mag);
        float *g_dst = gated + (size_t)s * n_embd;
        for (uint32_t d = 0; d < n_embd; ++d) {
            g_dst[d] = value[d] * gate_s[s];
        }
    }
    emit_dump(ctx, "ple_gate", il, gate_s, hc);
    emit_dump(ctx, "ple_gated_value", il, gated, hc_dim);

    for (uint32_t s = 0; s < hc; ++s) {
        sc_rms_norm_f32(normed + (size_t)s * n_embd, gated + (size_t)s * n_embd,
                        L->ple_norm_conv + (size_t)s * n_embd, n_embd, eps);
    }

    /* Dilated causal depthwise Conv1D: kern = ple_conv_kernel (4), dil = ple_ngram_size (3), hist = (kern-1)*dil (9) */
    const uint32_t kern = ctx->hp.ple_conv_kernel;
    const uint32_t dil  = ctx->hp.ple_ngram_size;
    const uint32_t hist = (kern - 1U) * dil;
    float *conv_out = buf0; /* reuse buf0 */

    for (uint32_t c = 0; c < hc_dim; ++c) {
        const float *w = L->ple_conv1d + (size_t)c * kern;
        float acc = 0.0f;
        for (uint32_t k = 0; k < kern - 1U; ++k) {
            acc += w[k] * ctx->ple_conv_hist[(size_t)(k * dil) * hc_dim + c];
        }
        acc += w[kern - 1U] * normed[c];
        conv_out[c] = silu_f32(acc);
    }

    /* Shift conv history by 1 token */
    if (hist > 1U) {
        memmove(ctx->ple_conv_hist,
                ctx->ple_conv_hist + hc_dim,
                (size_t)(hist - 1U) * hc_dim * sizeof(float));
    }
    if (hist > 0U) {
        memcpy(ctx->ple_conv_hist + (size_t)(hist - 1U) * hc_dim,
               normed, (size_t)hc_dim * sizeof(float));
    }

    emit_dump(ctx, "ple_conv_out", il, conv_out, hc_dim);

    for (uint32_t c = 0; c < hc_dim; ++c) {
        res_hc[c] = res_hc[c] + gated[c] + conv_out[c];
    }
}

static void run_deltanet_layer(
    sc_cpu_ctx_t         *ctx,
    const sc_cpu_layer_t *L,
    int                   il,
    const float          *cur,      /* [n_embd] */
    float                *out_attn, /* [n_embd] */
    float                *qkvz_buf, /* [conv_dim + value_dim] */
    float                *conv_buf, /* [conv_dim] */
    float                *ssm_out_b /* [value_dim] */
) {
    const uint32_t head_dim  = ctx->hp.ssm_state_size;
    const uint32_t n_k_heads = ctx->hp.ssm_group_count;
    const uint32_t n_v_heads = ctx->hp.ssm_time_step_rank;
    const uint32_t key_dim   = head_dim * n_k_heads;
    const uint32_t val_dim   = head_dim * n_v_heads;
    const uint32_t conv_dim  = key_dim * 2U + val_dim;
    const uint32_t conv_k    = ctx->hp.ssm_conv_kernel;
    const uint32_t n_hist    = conv_k - 1U;
    const float    eps       = ctx->hp.rms_eps;

    sc_recr_state_t *rs = &ctx->recr[ctx->recr_slot[il]];

    matvec_pool(&ctx->pool, &L->attn_qkv_gate, cur, qkvz_buf);
    const float *qkv_in = qkvz_buf;
    const float *z_in   = qkvz_buf + conv_dim;

    float ba[128]; /* 2 * n_v_heads <= 128 */
    sc_mat_t ba_w = L->ssm_beta_alpha;
    matvec_pool(&ctx->pool, &ba_w, cur, ba);

    float beta[64], gate[64];
    for (uint32_t h = 0; h < n_v_heads; ++h) {
        beta[h] = sigmoid_f32(ba[h]);
        gate[h] = softplus_f32(ba[n_v_heads + h] + L->ssm_dt[h]) * L->ssm_a[h];
    }

    /* Causal Conv1D (k=4) + SiLU */
    for (uint32_t c = 0; c < conv_dim; ++c) {
        const float *w = L->ssm_conv1d + (size_t)c * conv_k;
        float acc = 0.0f;
        for (uint32_t k = 0; k < n_hist; ++k) {
            acc += w[k] * rs->conv_hist[(size_t)k * conv_dim + c];
        }
        acc += w[n_hist] * qkv_in[c];
        conv_buf[c] = silu_f32(acc);
    }

    if (n_hist > 1U) {
        memmove(rs->conv_hist, rs->conv_hist + conv_dim, (size_t)(n_hist - 1U) * conv_dim * sizeof(float));
    }
    if (n_hist > 0U) {
        memcpy(rs->conv_hist + (size_t)(n_hist - 1U) * conv_dim, qkv_in, (size_t)conv_dim * sizeof(float));
    }

    float *q_conv = conv_buf;
    float *k_conv = conv_buf + key_dim;
    float *v_conv = conv_buf + 2U * key_dim;

    for (uint32_t h = 0; h < n_k_heads; ++h) {
        sc_l2_norm_f32(q_conv + (size_t)h * head_dim, q_conv + (size_t)h * head_dim, head_dim, eps);
        sc_l2_norm_f32(k_conv + (size_t)h * head_dim, k_conv + (size_t)h * head_dim, head_dim, eps);
    }

    sc_deltanet_step_f32(rs->ssm_state, q_conv, k_conv, v_conv, gate, beta,
                         ssm_out_b, n_k_heads, n_v_heads, head_dim);

    /* Gated RMSNorm with SIGMOID (qwen4exp.cpp:724-728) */
    for (uint32_t h = 0; h < n_v_heads; ++h) {
        float *oh = ssm_out_b + (size_t)h * head_dim;
        const float *zh = z_in + (size_t)h * head_dim;
        sc_rms_norm_f32(oh, oh, L->ssm_norm, head_dim, eps);
        for (uint32_t d = 0; d < head_dim; ++d) {
            oh[d] *= sigmoid_f32(zh[d]);
        }
    }

    matvec_pool(&ctx->pool, &L->ssm_out, ssm_out_b, out_attn);
    emit_dump(ctx, "linear_attn_out", il, out_attn, ctx->hp.hidden_size);
}

/* Partial top-k selection by descending score (tie-break smaller index) */
static void select_top_k_desc(const float *scores, uint32_t n, uint32_t k, uint32_t *out_idx) {
    /* Maintain min-heap or insertion for small k; for n <= 16384 and k <= 512, binary min-heap is O(n log k) */
    uint32_t heap_sz = 0U;
    for (uint32_t i = 0; i < n; ++i) {
        float s = scores[i];
        if (heap_sz < k) {
            uint32_t pos = heap_sz++;
            out_idx[pos] = i;
            while (pos > 0U) {
                uint32_t par = (pos - 1U) >> 1;
                uint32_t ip = out_idx[par], ic = out_idx[pos];
                /* Min-heap: smaller score (or equal score with LARGER index) bubbles up */
                if (scores[ic] < scores[ip] || (scores[ic] == scores[ip] && ic > ip)) {
                    out_idx[par] = ic;
                    out_idx[pos] = ip;
                    pos = par;
                } else {
                    break;
                }
            }
        } else {
            uint32_t root = out_idx[0];
            if (s > scores[root] || (s == scores[root] && i < root)) {
                out_idx[0] = i;
                uint32_t pos = 0U;
                for (;;) {
                    uint32_t l = pos * 2U + 1U, r = l + 1U, smallest = pos;
                    if (l < k) {
                        uint32_t il = out_idx[l], is = out_idx[smallest];
                        if (scores[il] < scores[is] || (scores[il] == scores[is] && il > is)) smallest = l;
                    }
                    if (r < k) {
                        uint32_t ir = out_idx[r], is = out_idx[smallest];
                        if (scores[ir] < scores[is] || (scores[ir] == scores[is] && ir > is)) smallest = r;
                    }
                    if (smallest == pos) break;
                    uint32_t tmp = out_idx[pos];
                    out_idx[pos] = out_idx[smallest];
                    out_idx[smallest] = tmp;
                    pos = smallest;
                }
            }
        }
    }
}

static void run_qsa_layer(
    sc_cpu_ctx_t         *ctx,
    const sc_cpu_layer_t *L,
    int                   il,
    uint32_t              pos,
    const float          *cur,      /* [n_embd] */
    float                *out_attn, /* [n_embd] */
    float                *qfull_b,  /* [n_heads_q * head_dim * 2] */
    float                *q_b,      /* [n_heads_q * head_dim] */
    float                *gate_b,   /* [n_heads_q * head_dim] */
    float                *kv_b,     /* [n_heads_kv * head_dim * 2] */
    float                *aout_b    /* [n_heads_q * head_dim] */
) {
    const uint32_t n_hq     = ctx->hp.n_heads_q;
    const uint32_t n_hkv    = ctx->hp.n_heads_kv;
    const uint32_t head_dim = ctx->hp.key_length;
    const uint32_t rope_dim = ctx->hp.rope_dim;
    const float    eps      = ctx->hp.rms_eps;
    const uint32_t kpool    = (uint32_t)ctx->hp.compress_ratios[il];
    const uint32_t idx_dim  = ctx->hp.idx_key_length;
    const uint32_t n_idx_h  = ctx->hp.idx_head_count;
    sc_qsa_cache_t *qc      = &ctx->qsa[ctx->qsa_slot[il]];

    /* 1. Lightning Indexer + Chunk-4 Pooling */
    uint32_t n_sel = 0U;
    if (kpool > 0U && L->idx_k_proj.data && L->idx_q_proj.data) {
        float k_raw[256];
        matvec_pool(&ctx->pool, &L->idx_k_proj, cur, k_raw);
        sc_quantize_row_f16(k_raw, qc->idx_k_raw + (size_t)pos * idx_dim, idx_dim);

        if (((pos + 1U) % kpool) == 0U) {
            const uint32_t p = pos / kpool;
            float mean_k[256];
            float tmp_k[256];
            memset(mean_k, 0, (size_t)idx_dim * sizeof(float));
            for (uint32_t m = 0; m < kpool; ++m) {
                sc_dequant_row_f16(qc->idx_k_raw + (size_t)(p * kpool + m) * idx_dim, tmp_k, idx_dim);
                for (uint32_t d = 0; d < idx_dim; ++d) mean_k[d] += tmp_k[d];
            }
            const float inv_kp = 1.0f / (float)kpool;
            for (uint32_t d = 0; d < idx_dim; ++d) mean_k[d] *= inv_kp;
            sc_rms_norm_f32(mean_k, mean_k, L->idx_k_norm, idx_dim, eps);
            const int32_t p_first = (int32_t)(p * kpool);
            sc_imrope_f32(mean_k, idx_dim, rope_dim, ctx->hp.rope_sections, ctx->hp.rope_freq_base,
                          p_first, p_first, p_first, p_first);
            sc_quantize_row_f16(mean_k, qc->idx_k_pool + (size_t)p * idx_dim, idx_dim);
        }

        float q_idx[1024]; /* n_idx_h * idx_dim <= 1024 (512 in qwen4exp) */
        matvec_pool(&ctx->pool, &L->idx_q_proj, cur, q_idx);
        for (uint32_t h = 0; h < n_idx_h; ++h) {
            float *qh = q_idx + (size_t)h * idx_dim;
            sc_rms_norm_f32(qh, qh, L->idx_q_norm, idx_dim, eps);
            sc_imrope_f32(qh, idx_dim, rope_dim, ctx->hp.rope_sections, ctx->hp.rope_freq_base,
                          (int32_t)pos, (int32_t)pos, (int32_t)pos, (int32_t)pos);
        }

        const uint32_t n_vis_pools = (pos + 1U) / kpool;
        const uint32_t n_tail      = (pos + 1U) % kpool;
        const uint32_t max_pools   = ctx->hp.idx_top_k / kpool;

        if (n_vis_pools <= max_pools) {
            for (uint32_t c = 0; c <= pos; ++c) {
                ctx->sel_cells[n_sel++] = (int32_t)c;
            }
        } else {
            const float inv_sqrt_idx = 1.0f / sqrtf((float)idx_dim);
            float kp_f32[256];
            for (uint32_t p = 0; p < n_vis_pools; ++p) {
                sc_dequant_row_f16(qc->idx_k_pool + (size_t)p * idx_dim, kp_f32, idx_dim);
                float score = 0.0f;
                for (uint32_t h = 0; h < n_idx_h; ++h) {
                    float qk = sc_vec_dot_f32(q_idx + (size_t)h * idx_dim, kp_f32, idx_dim);
                    if (qk > 0.0f) score += qk * inv_sqrt_idx;
                }
                ctx->pool_scores[p] = score;
            }
            emit_dump(ctx, "indexer_score", il, ctx->pool_scores, n_vis_pools);
            select_top_k_desc(ctx->pool_scores, n_vis_pools, max_pools, ctx->pool_order);
            for (uint32_t j = 0; j < max_pools; ++j) {
                const uint32_t base_c = ctx->pool_order[j] * kpool;
                for (uint32_t m = 0; m < kpool; ++m) {
                    ctx->sel_cells[n_sel++] = (int32_t)(base_c + m);
                }
            }
            const uint32_t tail_base = n_vis_pools * kpool;
            for (uint32_t m = 0; m < n_tail; ++m) {
                ctx->sel_cells[n_sel++] = (int32_t)(tail_base + m);
            }
        }
    } else {
        for (uint32_t c = 0; c <= pos; ++c) {
            ctx->sel_cells[n_sel++] = (int32_t)c;
        }
    }

    /* 2. Q (interleaved [Q_d | gate_d]), K, V projections */
    matvec_pool(&ctx->pool, &L->attn_q, cur, qfull_b);
    float *k_cur = kv_b;
    float *v_cur = kv_b + (size_t)n_hkv * head_dim;
    matvec_pool(&ctx->pool, &L->attn_k, cur, k_cur);
    matvec_pool(&ctx->pool, &L->attn_v, cur, v_cur);

    for (uint32_t h = 0; h < n_hq; ++h) {
        const float *src = qfull_b + (size_t)h * (head_dim * 2U);
        float *qd = q_b    + (size_t)h * head_dim;
        float *gd = gate_b + (size_t)h * head_dim;
        memcpy(gd, src + head_dim, (size_t)head_dim * sizeof(float));
        sc_rms_norm_f32(qd, src, L->attn_q_norm, head_dim, eps);
        sc_imrope_f32(qd, head_dim, rope_dim, ctx->hp.rope_sections, ctx->hp.rope_freq_base,
                      (int32_t)pos, (int32_t)pos, (int32_t)pos, (int32_t)pos);
    }

    for (uint32_t kh = 0; kh < n_hkv; ++kh) {
        float *kd = k_cur + (size_t)kh * head_dim;
        sc_rms_norm_f32(kd, kd, L->attn_k_norm, head_dim, eps);
        sc_imrope_f32(kd, head_dim, rope_dim, ctx->hp.rope_sections, ctx->hp.rope_freq_base,
                      (int32_t)pos, (int32_t)pos, (int32_t)pos, (int32_t)pos);

        uint8_t *kc_dst = (uint8_t *)qc->k_cache + ((size_t)pos * n_hkv + kh) * qc->kv_head_bytes;
        uint8_t *vc_dst = (uint8_t *)qc->v_cache + ((size_t)pos * n_hkv + kh) * qc->kv_head_bytes;
        const float *vd = v_cur + (size_t)kh * head_dim;
        if (ctx->kv_f16) {
            sc_quantize_row_f16(kd, (uint16_t *)kc_dst, head_dim);
            sc_quantize_row_f16(vd, (uint16_t *)vc_dst, head_dim);
        } else {
            sc_quantize_row_q8_0(kd, (sc_block_q8_0_t *)kc_dst, head_dim);
            sc_quantize_row_q8_0(vd, (sc_block_q8_0_t *)vc_dst, head_dim);
        }
    }

    /* 3. Sparse GQA attention over sel_cells[0..n_sel-1] */
    const float    kq_scale = 1.0f / sqrtf((float)head_dim);
    const uint32_t gqa_rep  = n_hq / n_hkv;
    const uint32_t kv_type  = ctx->kv_f16 ? SC_TYPE_F16 : SC_TYPE_Q8_0;
    float v_tmp[512];

    for (uint32_t h = 0; h < n_hq; ++h) {
        const uint32_t kh = h / gqa_rep;
        const float *qh   = q_b + (size_t)h * head_dim;
        float max_s = -FLT_MAX;

        for (uint32_t m = 0; m < n_sel; ++m) {
            const uint32_t cell = (uint32_t)ctx->sel_cells[m];
            const uint8_t *kc = (const uint8_t *)qc->k_cache + ((size_t)cell * n_hkv + kh) * qc->kv_head_bytes;
            float s = sc_vec_dot(kv_type, kc, qh, head_dim) * kq_scale;
            ctx->attn_scores[m] = s;
            if (s > max_s) max_s = s;
        }

        double sum_exp = 0.0;
        for (uint32_t m = 0; m < n_sel; ++m) {
            float e = expf(ctx->attn_scores[m] - max_s);
            ctx->attn_scores[m] = e;
            sum_exp += (double)e;
        }
        const float inv_sum = 1.0f / (float)sum_exp;

        float *oh = aout_b + (size_t)h * head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        for (uint32_t m = 0; m < n_sel; ++m) {
            const float w = ctx->attn_scores[m] * inv_sum;
            const uint32_t cell = (uint32_t)ctx->sel_cells[m];
            const uint8_t *vc = (const uint8_t *)qc->v_cache + ((size_t)cell * n_hkv + kh) * qc->kv_head_bytes;
            sc_dequant_row(kv_type, vc, v_tmp, head_dim);
            for (uint32_t d = 0; d < head_dim; ++d) {
                oh[d] += w * v_tmp[d];
            }
        }

        /* Output sigmoid gate */
        const float *gh = gate_b + (size_t)h * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
            oh[d] *= sigmoid_f32(gh[d]);
        }
    }

    matvec_pool(&ctx->pool, &L->attn_output, aout_b, out_attn);
    emit_dump(ctx, "attn_output", il, out_attn, ctx->hp.hidden_size);
}

static bool run_moe_layer(
    sc_cpu_ctx_t         *ctx,
    const sc_cpu_layer_t *L,
    int                   il,
    const float          *cur,     /* [n_embd] */
    float                *out_ffn, /* [n_embd] */
    float                *exp_g,   /* [moe_ff_dim] */
    float                *exp_u,   /* [moe_ff_dim] */
    float                *exp_o    /* [n_embd] */
) {
    const uint32_t n_embd = ctx->hp.hidden_size;
    const uint32_t n_exp  = (L->ffn_gate_inp.ne1 > 0U) ? L->ffn_gate_inp.ne1 : ctx->hp.n_experts;
    const uint32_t n_used = ctx->hp.n_experts_used;
    const uint32_t ff_exp = ctx->hp.moe_ff_dim;

    float router_logits[SC_N_EXPERTS];
    float probs[SC_N_EXPERTS];
    matvec_pool(&ctx->pool, &L->ffn_gate_inp, cur, router_logits);

    float max_l = router_logits[0];
    for (uint32_t e = 1U; e < n_exp; ++e) {
        if (router_logits[e] > max_l) max_l = router_logits[e];
    }
    double sum_e = 0.0;
    for (uint32_t e = 0; e < n_exp; ++e) {
        probs[e] = expf(router_logits[e] - max_l);
        sum_e += (double)probs[e];
    }
    const float inv_se = 1.0f / (float)sum_e;
    for (uint32_t e = 0; e < n_exp; ++e) probs[e] *= inv_se;

    /* Select top n_used experts (descending prob, tie-break smaller id) */
    uint32_t top_id[16];
    float    top_w[16];
    for (uint32_t k = 0; k < n_used; ++k) {
        uint32_t best = 0U;
        float best_p = -1.0f;
        for (uint32_t e = 0; e < n_exp; ++e) {
            bool used = false;
            for (uint32_t prev = 0; prev < k; ++prev) {
                if (top_id[prev] == e) { used = true; break; }
            }
            if (!used && probs[e] > best_p) {
                best_p = probs[e];
                best = e;
            }
        }
        top_id[k] = best;
        top_w[k]  = best_p;
    }

    float w_sum = 0.0f;
    for (uint32_t k = 0; k < n_used; ++k) w_sum += top_w[k];
    if (w_sum < 6.103515625e-5f) w_sum = 6.103515625e-5f; /* exact llama-graph.cpp:2563 */
    for (uint32_t k = 0; k < n_used; ++k) top_w[k] /= w_sum;

    memset(out_ffn, 0, (size_t)n_embd * sizeof(float));

    for (uint32_t k = 0; k < n_used; ++k) {
        const uint32_t e = top_id[k];
        sc_mat_t mg, mu, md;

        if (L->mem_exp_gate) {
            mg = L->mem_exp_gate[e];
            mu = L->mem_exp_up[e];
            md = L->mem_exp_down[e];
        } else {
            sc_slice_loc_t lg = ctx->gguf->expert_loc[il][e][SC_EXP_GATE];
            sc_slice_loc_t lu = ctx->gguf->expert_loc[il][e][SC_EXP_UP];
            sc_slice_loc_t ld = ctx->gguf->expert_loc[il][e][SC_EXP_DOWN];
            const void *pg = read_slice_direct(ctx, 0, lg);
            const void *pu = read_slice_direct(ctx, 1, lu);
            const void *pd = read_slice_direct(ctx, 2, ld);
            if (!pg || !pu || !pd) return false;
            mg = (sc_mat_t){ pg, lg.ggml_type, n_embd, ff_exp };
            mu = (sc_mat_t){ pu, lu.ggml_type, n_embd, ff_exp };
            md = (sc_mat_t){ pd, ld.ggml_type, ff_exp, n_embd };
        }

        matvec_pool(&ctx->pool, &mg, cur, exp_g);
        matvec_pool(&ctx->pool, &mu, cur, exp_u);
        for (uint32_t j = 0; j < ff_exp; ++j) {
            exp_g[j] = silu_f32(exp_g[j]) * exp_u[j];
        }
        matvec_pool(&ctx->pool, &md, exp_g, exp_o);

        const float wk = top_w[k];
        for (uint32_t d = 0; d < n_embd; ++d) {
            out_ffn[d] += wk * exp_o[d];
        }
    }
    emit_dump(ctx, "ffn_moe_out", il, out_ffn, n_embd);

    /* Shared expert with scalar sigmoid gate */
    if (L->ffn_up_shexp.data) {
        const uint32_t ff_sh = ctx->hp.shared_ff_dim;
        matvec_pool(&ctx->pool, &L->ffn_gate_shexp, cur, exp_g);
        matvec_pool(&ctx->pool, &L->ffn_up_shexp,   cur, exp_u);
        for (uint32_t j = 0; j < ff_sh; ++j) {
            exp_g[j] = silu_f32(exp_g[j]) * exp_u[j];
        }
        matvec_pool(&ctx->pool, &L->ffn_down_shexp, exp_g, exp_o);

        const float sg = sigmoid_f32(sc_vec_dot_f32(L->ffn_gate_inp_shexp, cur, n_embd));
        for (uint32_t d = 0; d < n_embd; ++d) {
            out_ffn[d] += sg * exp_o[d];
        }
    }
    emit_dump(ctx, "ffn_out", il, out_ffn, n_embd);
    return true;
}

/* ---- Shared context state allocator ---- */

static int alloc_runtime_state(sc_cpu_ctx_t *ctx, uint32_t max_ctx, bool kv_f16, uint32_t n_threads) {
    const sc_hparams_t *hp = &ctx->hp;
    ctx->max_ctx = max_ctx;
    ctx->kv_f16  = kv_f16;

    ctx->n_recr = 0U;
    ctx->n_qsa  = 0U;
    for (uint32_t il = 0; il < hp->n_layers; ++il) {
        if (hp->recurrent_layers[il]) {
            ctx->recr_slot[il] = (int32_t)(ctx->n_recr++);
            ctx->qsa_slot[il]  = -1;
        } else {
            ctx->recr_slot[il] = -1;
            ctx->qsa_slot[il]  = (int32_t)(ctx->n_qsa++);
        }
    }

    if (ctx->n_recr > 0U) {
        ctx->recr = (sc_recr_state_t *)calloc(ctx->n_recr, sizeof(sc_recr_state_t));
        if (!ctx->recr) return -1;
        const size_t s_elems = (size_t)hp->ssm_time_step_rank * hp->ssm_state_size * hp->ssm_state_size;
        const size_t conv_dim = (size_t)hp->ssm_state_size * hp->ssm_group_count * 2U
                              + (size_t)hp->ssm_state_size * hp->ssm_time_step_rank;
        const size_t c_elems = (size_t)(hp->ssm_conv_kernel - 1U) * conv_dim;
        for (uint32_t i = 0; i < ctx->n_recr; ++i) {
            ctx->recr[i].ssm_state = (float *)calloc(s_elems, sizeof(float));
            ctx->recr[i].conv_hist = (float *)calloc(c_elems, sizeof(float));
            if (!ctx->recr[i].ssm_state || !ctx->recr[i].conv_hist) return -1;
        }
    }

    if (ctx->n_qsa > 0U) {
        ctx->qsa = (sc_qsa_cache_t *)calloc(ctx->n_qsa, sizeof(sc_qsa_cache_t));
        if (!ctx->qsa) return -1;
        const size_t kv_hb = kv_f16
            ? sc_quant_row_bytes(SC_TYPE_F16,  hp->key_length)
            : sc_quant_row_bytes(SC_TYPE_Q8_0, hp->key_length);
        const size_t kv_bytes = (size_t)max_ctx * hp->n_heads_kv * kv_hb;
        const size_t raw_elems = (size_t)max_ctx * hp->idx_key_length;
        uint32_t kpool = SC_QSA_COMPRESS_RATIO;
        for (uint32_t il = 0; il < hp->n_layers; ++il) {
            if (hp->compress_ratios[il] > 0) {
                kpool = (uint32_t)hp->compress_ratios[il];
                break;
            }
        }
        const size_t max_pools = ((size_t)max_ctx + kpool) / kpool;
        const size_t pool_elems = max_pools * hp->idx_key_length;
        for (uint32_t i = 0; i < ctx->n_qsa; ++i) {
            ctx->qsa[i].kv_head_bytes = kv_hb;
            ctx->qsa[i].k_cache    = calloc(1U, kv_bytes);
            ctx->qsa[i].v_cache    = calloc(1U, kv_bytes);
            ctx->qsa[i].idx_k_raw  = (uint16_t *)calloc(raw_elems > 0U ? raw_elems : 1U, sizeof(uint16_t));
            ctx->qsa[i].idx_k_pool = (uint16_t *)calloc(pool_elems > 0U ? pool_elems : 1U, sizeof(uint16_t));
            if (!ctx->qsa[i].k_cache || !ctx->qsa[i].v_cache || !ctx->qsa[i].idx_k_raw || !ctx->qsa[i].idx_k_pool) {
                return -1;
            }
        }
    }

    if (hp->n_ple_layers > 0U) {
        const size_t hist = (size_t)(hp->ple_conv_kernel - 1U) * hp->ple_ngram_size;
        const size_t hc_dim = (size_t)hp->hc_count * hp->hidden_size;
        ctx->ple_conv_hist = (float *)calloc(hist * hc_dim, sizeof(float));
        if (!ctx->ple_conv_hist) return -1;
    }

    /* Generous single scratch allocation for all temporaries */
    const size_t n_embd   = hp->hidden_size;
    const size_t hc_dim   = (size_t)hp->hc_count * n_embd;
    const size_t qkvz_sz  = (size_t)hp->ssm_state_size * hp->ssm_group_count * 2U
                          + (size_t)hp->ssm_state_size * hp->ssm_time_step_rank * 2U;
    const size_t qfull_sz = (size_t)hp->n_heads_q * hp->key_length * 2U;
    const size_t ff_max   = hp->moe_ff_dim > hp->shared_ff_dim ? hp->moe_ff_dim : hp->shared_ff_dim;
    size_t max_buf = hc_dim;
    if (qkvz_sz > max_buf)  max_buf = qkvz_sz;
    if (qfull_sz > max_buf) max_buf = qfull_sz;
    if (ff_max > max_buf)   max_buf = ff_max;
    const size_t ple_emb_sz = (size_t)(hp->ple_ngram_size > 1U ? (hp->ple_ngram_size - 1U) * hp->ple_heads_per_ngram : 0U)
                            * hp->ple_dim;

    ctx->scratch_floats = hc_dim + 6U * max_buf + 4U * n_embd + ple_emb_sz + 1024U;
    ctx->scratch = (float *)calloc(ctx->scratch_floats, sizeof(float));
    ctx->sel_cells   = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
    ctx->attn_scores = (float *)malloc((size_t)max_ctx * sizeof(float));
    ctx->pool_scores = (float *)malloc((size_t)max_ctx * sizeof(float));
    ctx->pool_order  = (uint32_t *)malloc((size_t)max_ctx * sizeof(uint32_t));
    if (!ctx->scratch || !ctx->sel_cells || !ctx->attn_scores || !ctx->pool_scores || !ctx->pool_order) {
        return -1;
    }

    ctx->ple_prev_tok[0] = -1;
    ctx->ple_prev_tok[1] = -1;
    tpool_init(&ctx->pool, n_threads);
    return 0;
}

/* ---- GGUF resident loader (ZERO mmap) ---- */

static bool is_streamed_tensor(const char *name) {
    if (strcmp(name, "token_embd.weight") == 0) return true;
    if (strcmp(name, "per_layer_token_embd.weight") == 0) return true;
    if (strstr(name, ".ffn_gate_exps.weight") != NULL) return true;
    if (strstr(name, ".ffn_up_exps.weight") != NULL) return true;
    if (strstr(name, ".ffn_down_exps.weight") != NULL) return true;
    return false;
}

typedef struct {
    const sc_gguf_index_t *idx;
    uint8_t               *arena;
    uint64_t              *t_off; /* byte offset in arena for each tensor[i], UINT64_MAX if streamed */
} sc_arena_map_t;

static const void *find_res_ptr(const sc_arena_map_t *am, const char *name, sc_mat_t *out_mat) {
    const sc_tensor_info_t *t = sc_gguf_find_tensor(am->idx, name);
    if (!t) return NULL;
    size_t ti = (size_t)(t - am->idx->tensors);
    if (am->t_off[ti] == UINT64_MAX) return NULL;
    const void *ptr = am->arena + am->t_off[ti];
    if (out_mat) {
        out_mat->data = ptr;
        out_mat->type = t->ggml_type;
        out_mat->ne0  = (uint32_t)t->dims[0];
        out_mat->ne1  = (t->n_dims >= 2U) ? (uint32_t)t->dims[1] : 1U;
    }
    return ptr;
}

int sc_cpu_load_gguf(
    sc_cpu_ctx_t **out_ctx,
    const char    *shard1_path,
    const char    *shard2_path,
    uint32_t       max_ctx,
    bool           kv_f16,
    uint32_t       n_threads,
    char          *err_buf,
    size_t         err_cap
) {
    *out_ctx = NULL;
    sc_cpu_ctx_t *ctx = (sc_cpu_ctx_t *)calloc(1U, sizeof(sc_cpu_ctx_t));
    if (!ctx) {
        set_err(err_buf, err_cap, "OOM allocating sc_cpu_ctx_t");
        return -1;
    }
    ctx->is_gguf = true;
#ifdef _WIN32
    for (int s = 0; s < SC_MAX_SHARDS; ++s) ctx->h_shard[s] = INVALID_HANDLE_VALUE;
#endif

    if (sc_gguf_load(&ctx->gguf, shard1_path, shard2_path, false, err_buf, err_cap) != 0) {
        sc_cpu_free(ctx);
        return -2;
    }
    ctx->hp = ctx->gguf->hp;
    ctx->layers = (sc_cpu_layer_t *)calloc(ctx->hp.n_layers, sizeof(sc_cpu_layer_t));
    if (!ctx->layers) {
        set_err(err_buf, err_cap, "OOM allocating layers");
        sc_cpu_free(ctx);
        return -3;
    }

    /* Record token_embd streamed slice metadata */
    const sc_tensor_info_t *te = sc_gguf_find_tensor(ctx->gguf, "token_embd.weight");
    if (!te) {
        set_err(err_buf, err_cap, "missing token_embd.weight");
        sc_cpu_free(ctx);
        return -4;
    }
    ctx->tok_embd_off       = te->file_off;
    ctx->tok_embd_type      = te->ggml_type;
    ctx->tok_embd_row_bytes = sc_quant_row_bytes(te->ggml_type, ctx->hp.hidden_size);

    /* Compute single resident arena size for all non-streamed Shard 1 tensors */
    uint64_t *t_off = (uint64_t *)malloc(ctx->gguf->n_tensors * sizeof(uint64_t));
    if (!t_off) { sc_cpu_free(ctx); return -5; }
    uint64_t arena_bytes = 0ULL;
    for (uint32_t i = 0; i < ctx->gguf->n_tensors; ++i) {
        const sc_tensor_info_t *t = &ctx->gguf->tensors[i];
        if (t->shard_id != 0U || is_streamed_tensor(t->name)) {
            t_off[i] = UINT64_MAX;
            continue;
        }
        arena_bytes = (arena_bytes + 63ULL) & ~63ULL;
        t_off[i] = arena_bytes;
        arena_bytes += t->nbytes;
    }

    ctx->resident_arena = (uint8_t *)aligned_alloc_4k((size_t)((arena_bytes + 4095ULL) & ~4095ULL));
    if (!ctx->resident_arena) {
        free(t_off);
        set_err(err_buf, err_cap, "OOM allocating resident arena (%llu bytes)", (unsigned long long)arena_bytes);
        sc_cpu_free(ctx);
        return -6;
    }

    /* Load resident tensors using standard buffered FILE* (ZERO mmap!) */
    FILE *fp1 = fopen(shard1_path, "rb");
    if (!fp1) {
        free(t_off);
        set_err(err_buf, err_cap, "failed to open shard1: %s", shard1_path);
        sc_cpu_free(ctx);
        return -7;
    }
    for (uint32_t i = 0; i < ctx->gguf->n_tensors; ++i) {
        if (t_off[i] == UINT64_MAX) continue;
        const sc_tensor_info_t *t = &ctx->gguf->tensors[i];
#ifdef _WIN32
        if (_fseeki64(fp1, (int64_t)t->file_off, SEEK_SET) != 0) {
#else
        if (fseeko(fp1, (off_t)t->file_off, SEEK_SET) != 0) {
#endif
            fclose(fp1); free(t_off);
            set_err(err_buf, err_cap, "seek failed for %s", t->name);
            sc_cpu_free(ctx);
            return -8;
        }
        if (fread(ctx->resident_arena + t_off[i], 1U, (size_t)t->nbytes, fp1) != (size_t)t->nbytes) {
            fclose(fp1); free(t_off);
            set_err(err_buf, err_cap, "read failed for %s", t->name);
            sc_cpu_free(ctx);
            return -9;
        }
    }
    fclose(fp1);

    /* Bind all resident tensor pointers */
    sc_arena_map_t am = { ctx->gguf, ctx->resident_arena, t_off };
    ctx->output_hc_norm = (const float *)find_res_ptr(&am, "output_hc_norm.weight", NULL);
    find_res_ptr(&am, "output_hc_down.weight", &ctx->output_hc_down);
    find_res_ptr(&am, "output_hc_up.weight",   &ctx->output_hc_up);
    find_res_ptr(&am, "output.weight",         &ctx->output_weight);
    if (!ctx->output_hc_norm || !ctx->output_hc_down.data || !ctx->output_hc_up.data || !ctx->output_weight.data) {
        free(t_off);
        set_err(err_buf, err_cap, "missing global output_hc or output.weight tensors");
        sc_cpu_free(ctx);
        return -10;
    }

    char nm[96];
    for (uint32_t il = 0; il < ctx->hp.n_layers; ++il) {
        sc_cpu_layer_t *L = &ctx->layers[il];

        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_norm.weight", il);
        L->hc_attn_norm = (const float *)find_res_ptr(&am, nm, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_down_inject.weight", il);
        find_res_ptr(&am, nm, &L->hc_attn_down_inj);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_up.weight", il);
        find_res_ptr(&am, nm, &L->hc_attn_up);

        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_norm.weight", il);
        L->hc_ffn_norm = (const float *)find_res_ptr(&am, nm, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_down_inject.weight", il);
        find_res_ptr(&am, nm, &L->hc_ffn_down_inj);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_up.weight", il);
        find_res_ptr(&am, nm, &L->hc_ffn_up);

        if (ctx->hp.recurrent_layers[il]) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv_gate.weight", il);
            find_res_ptr(&am, nm, &L->attn_qkv_gate);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta_alpha.weight", il);
            find_res_ptr(&am, nm, &L->ssm_beta_alpha);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", il);
            L->ssm_conv1d = (const float *)find_res_ptr(&am, nm, NULL);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", il);
            L->ssm_dt = (const float *)find_res_ptr(&am, nm, NULL);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", il);
            L->ssm_a = (const float *)find_res_ptr(&am, nm, NULL);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", il);
            L->ssm_norm = (const float *)find_res_ptr(&am, nm, NULL);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", il);
            find_res_ptr(&am, nm, &L->ssm_out);
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", il);
            find_res_ptr(&am, nm, &L->attn_q);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", il);
            find_res_ptr(&am, nm, &L->attn_k);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", il);
            find_res_ptr(&am, nm, &L->attn_v);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il);
            find_res_ptr(&am, nm, &L->attn_output);
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il);
            L->attn_q_norm = (const float *)find_res_ptr(&am, nm, NULL);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il);
            L->attn_k_norm = (const float *)find_res_ptr(&am, nm, NULL);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_proj.weight", il);
            find_res_ptr(&am, nm, &L->idx_q_proj);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_proj.weight", il);
            find_res_ptr(&am, nm, &L->idx_k_proj);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_norm.weight", il);
            L->idx_q_norm = (const float *)find_res_ptr(&am, nm, NULL);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_norm.weight", il);
            L->idx_k_norm = (const float *)find_res_ptr(&am, nm, NULL);
        }

        for (uint32_t p = 0; p < ctx->hp.n_ple_layers; ++p) {
            if ((uint32_t)ctx->hp.ple_layers[p] == il) {
                L->has_ple = true;
                snprintf(nm, sizeof(nm), "blk.%u.ple_key.weight", il);
                find_res_ptr(&am, nm, &L->ple_key);
                snprintf(nm, sizeof(nm), "blk.%u.ple_value.weight", il);
                find_res_ptr(&am, nm, &L->ple_value);
                snprintf(nm, sizeof(nm), "blk.%u.ple_norm_key.weight", il);
                L->ple_norm_key = (const float *)find_res_ptr(&am, nm, NULL);
                snprintf(nm, sizeof(nm), "blk.%u.ple_norm_query.weight", il);
                L->ple_norm_query = (const float *)find_res_ptr(&am, nm, NULL);
                snprintf(nm, sizeof(nm), "blk.%u.ple_norm_conv.weight", il);
                L->ple_norm_conv = (const float *)find_res_ptr(&am, nm, NULL);

                snprintf(nm, sizeof(nm), "blk.%u.ple_conv1d.weight", il);
                sc_mat_t pc;
                memset(&pc, 0, sizeof(pc));
                if (find_res_ptr(&am, nm, &pc)) {
                    size_t n_el = (size_t)pc.ne0 * pc.ne1;
                    float *f32 = (float *)malloc(n_el * sizeof(float));
                    if (!f32) { free(t_off); sc_cpu_free(ctx); return -11; }
                    sc_dequant_row(pc.type, pc.data, f32, n_el);
                    ctx->ple_conv_owned = f32;
                    L->ple_conv1d = f32;
                }
            }
        }

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", il);
        find_res_ptr(&am, nm, &L->ffn_gate_inp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", il);
        L->ffn_gate_inp_shexp = (const float *)find_res_ptr(&am, nm, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", il);
        find_res_ptr(&am, nm, &L->ffn_gate_shexp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", il);
        find_res_ptr(&am, nm, &L->ffn_up_shexp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", il);
        find_res_ptr(&am, nm, &L->ffn_down_shexp);
    }

    if (ctx->hp.nextn_predict_layers > 0U && ctx->hp.n_layers > SC_N_LAYERS_MAIN) {
        const uint32_t il = ctx->hp.n_layers - 1U;
        ctx->has_mtp = true;
        snprintf(nm, sizeof(nm), "blk.%u.nextn.eh_proj.weight", il);
        find_res_ptr(&am, nm, &ctx->mtp.eh_proj);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.enorm.weight", il);
        ctx->mtp.enorm = (const float *)find_res_ptr(&am, nm, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hnorm.weight", il);
        ctx->mtp.hnorm = (const float *)find_res_ptr(&am, nm, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_norm.weight", il);
        ctx->mtp.hc_head_norm = (const float *)find_res_ptr(&am, nm, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_down.weight", il);
        find_res_ptr(&am, nm, &ctx->mtp.hc_head_down);
        snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_up.weight", il);
        find_res_ptr(&am, nm, &ctx->mtp.hc_head_up);
    }
    free(t_off);

    /* Open Shard 1 & Shard 2 for unbuffered direct ReadFile streaming */
#ifdef _WIN32
    ctx->h_shard[0] = CreateFileA(shard1_path, GENERIC_READ, FILE_SHARE_READ, NULL,
                                  OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, NULL);
    ctx->h_shard[1] = CreateFileA(shard2_path, GENERIC_READ, FILE_SHARE_READ, NULL,
                                  OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, NULL);
    if (ctx->h_shard[0] == INVALID_HANDLE_VALUE || ctx->h_shard[1] == INVALID_HANDLE_VALUE) {
        set_err(err_buf, err_cap, "CreateFileA(NO_BUFFERING) failed on shard 1 or 2");
        sc_cpu_free(ctx);
        return -12;
    }
#else
    ctx->fp_shard[0] = fopen(shard1_path, "rb");
    ctx->fp_shard[1] = fopen(shard2_path, "rb");
    if (!ctx->fp_shard[0] || !ctx->fp_shard[1]) {
        set_err(err_buf, err_cap, "fopen failed on shard 1 or 2");
        sc_cpu_free(ctx);
        return -12;
    }
#endif

    if (alloc_runtime_state(ctx, max_ctx, kv_f16, n_threads) != 0) {
        set_err(err_buf, err_cap, "OOM allocating runtime KV/SSM/scratch state");
        sc_cpu_free(ctx);
        return -13;
    }

    *out_ctx = ctx;
    return 0;
}

int sc_cpu_create_synthetic(
    sc_cpu_ctx_t        **out_ctx,
    const sc_hparams_t   *hp,
    uint32_t              max_ctx,
    bool                  kv_f16,
    uint32_t              n_threads,
    const sc_mat_t       *tok_embd,
    const sc_mat_t       *ple_table,
    const float          *output_hc_norm,
    const sc_mat_t       *output_hc_down,
    const sc_mat_t       *output_hc_up,
    const sc_mat_t       *output_weight,
    const sc_cpu_layer_t *layers,
    const sc_cpu_mtp_t   *mtp
) {
    *out_ctx = NULL;
    sc_cpu_ctx_t *ctx = (sc_cpu_ctx_t *)calloc(1U, sizeof(sc_cpu_ctx_t));
    if (!ctx) return -1;
#ifdef _WIN32
    for (int s = 0; s < SC_MAX_SHARDS; ++s) ctx->h_shard[s] = INVALID_HANDLE_VALUE;
#endif
    ctx->hp = *hp;
    ctx->tok_embd = *tok_embd;
    if (ple_table) ctx->ple_table = *ple_table;
    ctx->output_hc_norm = output_hc_norm;
    ctx->output_hc_down = *output_hc_down;
    ctx->output_hc_up   = *output_hc_up;
    ctx->output_weight  = *output_weight;

    ctx->layers = (sc_cpu_layer_t *)malloc(hp->n_layers * sizeof(sc_cpu_layer_t));
    if (!ctx->layers) { sc_cpu_free(ctx); return -2; }
    memcpy(ctx->layers, layers, hp->n_layers * sizeof(sc_cpu_layer_t));

    if (mtp) {
        ctx->mtp = *mtp;
        ctx->has_mtp = true;
    }

    if (alloc_runtime_state(ctx, max_ctx, kv_f16, n_threads) != 0) {
        sc_cpu_free(ctx);
        return -3;
    }
    *out_ctx = ctx;
    return 0;
}

void sc_cpu_free(sc_cpu_ctx_t *ctx) {
    if (!ctx) return;
    tpool_destroy(&ctx->pool);
    if (ctx->recr) {
        for (uint32_t i = 0; i < ctx->n_recr; ++i) {
            free(ctx->recr[i].ssm_state);
            free(ctx->recr[i].conv_hist);
        }
        free(ctx->recr);
    }
    if (ctx->qsa) {
        for (uint32_t i = 0; i < ctx->n_qsa; ++i) {
            free(ctx->qsa[i].k_cache);
            free(ctx->qsa[i].v_cache);
            free(ctx->qsa[i].idx_k_raw);
            free(ctx->qsa[i].idx_k_pool);
        }
        free(ctx->qsa);
    }
    free(ctx->ple_conv_hist);
    free(ctx->scratch);
    free(ctx->sel_cells);
    free(ctx->attn_scores);
    free(ctx->pool_scores);
    free(ctx->pool_order);
    free(ctx->layers);
    free(ctx->ple_conv_owned);
    aligned_free_4k(ctx->resident_arena);
    for (int s = 0; s < 3; ++s) aligned_free_4k(ctx->io_buf[s]);
#ifdef _WIN32
    for (int s = 0; s < SC_MAX_SHARDS; ++s) {
        if (ctx->h_shard[s] != INVALID_HANDLE_VALUE) CloseHandle(ctx->h_shard[s]);
    }
#else
    for (int s = 0; s < SC_MAX_SHARDS; ++s) {
        if (ctx->fp_shard[s]) fclose(ctx->fp_shard[s]);
    }
#endif
    sc_gguf_free(ctx->gguf);
    free(ctx);
}

void sc_cpu_reset_state(sc_cpu_ctx_t *ctx) {
    const sc_hparams_t *hp = &ctx->hp;
    if (ctx->recr) {
        const size_t s_elems  = (size_t)hp->ssm_time_step_rank * hp->ssm_state_size * hp->ssm_state_size;
        const size_t conv_dim = (size_t)hp->ssm_state_size * hp->ssm_group_count * 2U
                              + (size_t)hp->ssm_state_size * hp->ssm_time_step_rank;
        const size_t c_elems  = (size_t)(hp->ssm_conv_kernel - 1U) * conv_dim;
        for (uint32_t i = 0; i < ctx->n_recr; ++i) {
            memset(ctx->recr[i].ssm_state, 0, s_elems * sizeof(float));
            memset(ctx->recr[i].conv_hist, 0, c_elems * sizeof(float));
        }
    }
    if (ctx->ple_conv_hist) {
        const size_t hist = (size_t)(hp->ple_conv_kernel - 1U) * hp->ple_ngram_size;
        memset(ctx->ple_conv_hist, 0, hist * (size_t)hp->hc_count * hp->hidden_size * sizeof(float));
    }
    ctx->ple_prev_tok[0] = -1;
    ctx->ple_prev_tok[1] = -1;
}

void sc_cpu_set_dump_cb(sc_cpu_ctx_t *ctx, sc_cpu_dump_cb_t cb, void *user) {
    ctx->dump_cb   = cb;
    ctx->dump_user = user;
}

const sc_hparams_t *sc_cpu_hparams(const sc_cpu_ctx_t *ctx) {
    return &ctx->hp;
}

/* ---- Forward Pass (Trunk + MTP) ---- */

static int run_transformer_layer(
    sc_cpu_ctx_t *ctx,
    uint32_t      il,
    uint32_t      pos,
    const float  *ple_emb,
    float        *res_hc,
    float        *b0,
    float        *b1,
    float        *b2,
    float        *b3,
    float        *b4,
    float        *b5,
    float        *cur_buf,
    float        *out_buf
) {
    const sc_cpu_layer_t *L = &ctx->layers[il];
    const uint32_t n_embd = ctx->hp.hidden_size;
    const uint32_t hc     = ctx->hp.hc_count;
    float inject[16];

    if (L->has_ple && ple_emb) {
        run_ple_block(ctx, L, (int)il, ple_emb, res_hc, b0, b1, b2, b3);
    }

    run_hc_mix(ctx, res_hc, L->hc_attn_norm, &L->hc_attn_down_inj, NULL, &L->hc_attn_up,
               cur_buf, inject, b0, b1, b2);

    if (ctx->hp.recurrent_layers[il]) {
        run_deltanet_layer(ctx, L, (int)il, cur_buf, out_buf, b0, b1, b2);
    } else {
        run_qsa_layer(ctx, L, (int)il, pos, cur_buf, out_buf, b0, b1, b2, b3, b4);
    }

    run_hc_combine(res_hc, out_buf, inject, n_embd, hc);

    run_hc_mix(ctx, res_hc, L->hc_ffn_norm, &L->hc_ffn_down_inj, NULL, &L->hc_ffn_up,
               cur_buf, inject, b0, b1, b2);

    if (!run_moe_layer(ctx, L, (int)il, cur_buf, out_buf, b3, b4, b5)) {
        return -1;
    }

    run_hc_combine(res_hc, out_buf, inject, n_embd, hc);
    emit_dump(ctx, "l_last", (int)il, res_hc, (size_t)hc * n_embd);
    return 0;
}

int sc_cpu_forward_token(
    sc_cpu_ctx_t *ctx,
    int32_t       tok_id,
    uint32_t      pos,
    bool          compute_logits,
    float        *out_logits,
    float        *out_h_nextn
) {
    if (pos >= ctx->max_ctx) return -1;
    const sc_hparams_t *hp = &ctx->hp;
    const uint32_t n_embd   = hp->hidden_size;
    const uint32_t hc       = hp->hc_count;
    const uint32_t hc_dim   = hc * n_embd;
    const uint32_t n_trunk  = hp->n_layers - hp->nextn_predict_layers;

    const size_t qkvz_sz  = (size_t)hp->ssm_state_size * hp->ssm_group_count * 2U
                          + (size_t)hp->ssm_state_size * hp->ssm_time_step_rank * 2U;
    const size_t qfull_sz = (size_t)hp->n_heads_q * hp->key_length * 2U;
    const size_t ff_max   = hp->moe_ff_dim > hp->shared_ff_dim ? hp->moe_ff_dim : hp->shared_ff_dim;
    size_t max_buf = hc_dim;
    if (qkvz_sz > max_buf)  max_buf = qkvz_sz;
    if (qfull_sz > max_buf) max_buf = qfull_sz;
    if (ff_max > max_buf)   max_buf = ff_max;

    float *p       = ctx->scratch;
    float *res_hc  = p; p += hc_dim;
    float *b0      = p; p += max_buf;
    float *b1      = p; p += max_buf;
    float *b2      = p; p += max_buf;
    float *b3      = p; p += max_buf;
    float *b4      = p; p += max_buf;
    float *b5      = p; p += max_buf;
    float *cur_buf = p; p += n_embd;
    float *out_buf = p; p += n_embd;
    float *emb_buf = p; p += n_embd;
    float *ple_emb = p;

    /* Gather PLE rows before updating token history */
    if (hp->n_ple_layers > 0U) {
        const uint32_t ple_heads = (hp->ple_ngram_size - 1U) * hp->ple_heads_per_ngram;
        uint32_t rows[SC_PLE_N_HEADS];
        sc_ple_compute_rows(hp, tok_id, ctx->ple_prev_tok[0], ctx->ple_prev_tok[1], rows);
        if (!read_ple_rows(ctx, rows, ple_heads, ple_emb)) return -2;
        emit_dump(ctx, "ple_embd", -1, ple_emb, (size_t)ple_heads * hp->ple_dim);
        ctx->ple_prev_tok[1] = ctx->ple_prev_tok[0];
        ctx->ple_prev_tok[0] = tok_id;
    }

    /* Embedding lookup + repeat_4 */
    if (!read_token_embd_row(ctx, tok_id, emb_buf)) return -3;
    emit_dump(ctx, "model.input_embed", -1, emb_buf, n_embd);
    for (uint32_t s = 0; s < hc; ++s) {
        memcpy(res_hc + (size_t)s * n_embd, emb_buf, (size_t)n_embd * sizeof(float));
    }
    emit_dump(ctx, "hc_init", -1, res_hc, hc_dim);

    for (uint32_t il = 0; il < n_trunk; ++il) {
        if (run_transformer_layer(ctx, il, pos, hp->n_ple_layers > 0U ? ple_emb : NULL,
                                  res_hc, b0, b1, b2, b3, b4, b5, cur_buf, out_buf) != 0) {
            return -4;
        }
    }

    emit_dump(ctx, "h_nextn", -1, res_hc, hc_dim);
    if (out_h_nextn) {
        memcpy(out_h_nextn, res_hc, (size_t)hc_dim * sizeof(float));
    }

    if (compute_logits && out_logits) {
        run_hc_mix(ctx, res_hc, ctx->output_hc_norm, NULL, &ctx->output_hc_down, &ctx->output_hc_up,
                   cur_buf, NULL, b0, b1, b2);
        emit_dump(ctx, "result_norm", -1, cur_buf, n_embd);
        matvec_pool(&ctx->pool, &ctx->output_weight, cur_buf, out_logits);
        emit_dump(ctx, "result_output", -1, out_logits, hp->vocab_size);
    }
    return 0;
}

int sc_cpu_forward_mtp(
    sc_cpu_ctx_t *ctx,
    int32_t       tok_next,
    const float  *h_nextn_in,
    uint32_t      pos,
    bool          compute_logits,
    float        *out_logits,
    float        *out_h_nextn
) {
    if (!ctx->has_mtp || pos >= ctx->max_ctx) return -1;
    const sc_hparams_t *hp = &ctx->hp;
    const uint32_t n_embd = hp->hidden_size;
    const uint32_t hc     = hp->hc_count;
    const uint32_t hc_dim = hc * n_embd;
    const uint32_t il     = hp->n_layers - 1U;

    const size_t qkvz_sz  = (size_t)hp->ssm_state_size * hp->ssm_group_count * 2U
                          + (size_t)hp->ssm_state_size * hp->ssm_time_step_rank * 2U;
    const size_t qfull_sz = (size_t)hp->n_heads_q * hp->key_length * 2U;
    const size_t ff_max   = hp->moe_ff_dim > hp->shared_ff_dim ? hp->moe_ff_dim : hp->shared_ff_dim;
    size_t max_buf = hc_dim;
    if (qkvz_sz > max_buf)  max_buf = qkvz_sz;
    if (qfull_sz > max_buf) max_buf = qfull_sz;
    if (ff_max > max_buf)   max_buf = ff_max;

    float *p       = ctx->scratch;
    float *res_hc  = p; p += hc_dim;
    float *b0      = p; p += max_buf;
    float *b1      = p; p += max_buf;
    float *b2      = p; p += max_buf;
    float *b3      = p; p += max_buf;
    float *b4      = p; p += max_buf;
    float *b5      = p; p += max_buf;
    float *cur_buf = p; p += n_embd;
    float *out_buf = p; p += n_embd;
    float *emb_buf = p; p += n_embd;

    if (!read_token_embd_row(ctx, tok_next, emb_buf)) return -2;

    /* Single RMSNorm over ALL hc * n_embd elements (qwen4exp.cpp:330-331, 643) */
    sc_rms_norm_f32(b0, h_nextn_in, ctx->mtp.hnorm, hc_dim, hp->rms_eps);
    sc_rms_norm_f32(cur_buf, emb_buf, ctx->mtp.enorm, n_embd, hp->rms_eps);

    /* eh_in[s] = [e_norm (n_embd) | h_norm[s] (n_embd)] -> eh_proj -> res_hc[s] */
    for (uint32_t s = 0; s < hc; ++s) {
        memcpy(b1,          cur_buf,                    (size_t)n_embd * sizeof(float));
        memcpy(b1 + n_embd, b0 + (size_t)s * n_embd,    (size_t)n_embd * sizeof(float));
        matvec_pool(&ctx->pool, &ctx->mtp.eh_proj, b1, res_hc + (size_t)s * n_embd);
    }
    emit_dump(ctx, "mtp_eh_proj", (int)il, res_hc, hc_dim);

    if (run_transformer_layer(ctx, il, pos, NULL, res_hc, b0, b1, b2, b3, b4, b5, cur_buf, out_buf) != 0) {
        return -3;
    }

    emit_dump(ctx, "h_nextn", (int)il, res_hc, hc_dim);
    if (out_h_nextn) {
        memcpy(out_h_nextn, res_hc, (size_t)hc_dim * sizeof(float));
    }

    if (compute_logits && out_logits) {
        run_hc_mix(ctx, res_hc, ctx->mtp.hc_head_norm, NULL, &ctx->mtp.hc_head_down, &ctx->mtp.hc_head_up,
                   cur_buf, NULL, b0, b1, b2);
        emit_dump(ctx, "mtp_result_norm", (int)il, cur_buf, n_embd);
        matvec_pool(&ctx->pool, &ctx->output_weight, cur_buf, out_logits);
        emit_dump(ctx, "mtp_result_output", (int)il, out_logits, hp->vocab_size);
    }
    return 0;
}
