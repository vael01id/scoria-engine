#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winioctl.h>

#include "scoria_cpu_ref.h"
#include "scoria_engine.h"
#include "scoria_gguf.h"
#include "scoria_quant.h"
#include "scoria_types.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Deterministic PRNG & Quant Generators ---- */

static uint64_t g_rng = 0x5C012A123456789BULL;

static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static float rng_f32(float lo, float hi) {
    float u = (float)(rng_u32() & 0x00FFFFFFU) / (float)0x01000000U;
    return lo + u * (hi - lo);
}

static void fill_f32(float *dst, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) dst[i] = rng_f32(lo, hi);
}

static void fill_bf16(uint16_t *dst, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) dst[i] = sc_fp32_to_bf16(rng_f32(lo, hi));
}

static void fill_q8_0(sc_block_q8_0_t *dst, size_t n_blocks, float d_scale) {
    for (size_t i = 0; i < n_blocks; ++i) {
        float d = rng_f32(d_scale * 0.4f, d_scale);
        if (d < 7.0e-5f) d = 7.0e-5f; /* stay strictly normal FP16 */
        dst[i].d = sc_fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            dst[i].qs[j] = (int8_t)((int)(rng_u32() % 251U) - 125);
        }
    }
}

static void fill_q4_1(sc_block_q4_1_t *dst, size_t n_blocks, float d_scale) {
    for (size_t i = 0; i < n_blocks; ++i) {
        dst[i].d = sc_fp32_to_fp16(rng_f32(d_scale * 0.3f, d_scale));
        dst[i].m = sc_fp32_to_fp16(rng_f32(-d_scale * 7.5f, -d_scale * 3.5f));
        for (int j = 0; j < 16; ++j) dst[i].qs[j] = (uint8_t)(rng_u32() & 0xFFU);
    }
}

static void fill_q4_k(sc_block_q4_k_t *dst, size_t n_blocks, float d_scale) {
    for (size_t i = 0; i < n_blocks; ++i) {
        float d = rng_f32(d_scale * 0.5f, d_scale);
        dst[i].d    = sc_fp32_to_fp16(d);
        dst[i].dmin = sc_fp32_to_fp16(d * 7.5f); /* zero-mean: E[d*sc*q - dmin*m] ~ 0 */
        for (int j = 0; j < 4; ++j) {
            uint8_t s = (uint8_t)(1U + (rng_u32() & 7U));
            dst[i].scales[j]     = s;
            dst[i].scales[j + 4] = s;
        }
        for (int j = 8; j < 12; ++j) {
            uint8_t s = (uint8_t)(1U + (rng_u32() & 7U));
            dst[i].scales[j] = (uint8_t)(s | (s << 4));
        }
        for (int j = 0; j < 128; ++j) dst[i].qs[j] = (uint8_t)(rng_u32() & 0xFFU);
    }
}

static void fill_q5_k(sc_block_q5_k_t *dst, size_t n_blocks, float d_scale) {
    for (size_t i = 0; i < n_blocks; ++i) {
        float d = rng_f32(d_scale * 0.5f, d_scale);
        dst[i].d    = sc_fp32_to_fp16(d);
        dst[i].dmin = sc_fp32_to_fp16(d * 15.5f); /* zero-mean: E[d*sc*q - dmin*m] ~ 0 */
        for (int j = 0; j < 4; ++j) {
            uint8_t s = (uint8_t)(1U + (rng_u32() & 7U));
            dst[i].scales[j]     = s;
            dst[i].scales[j + 4] = s;
        }
        for (int j = 8; j < 12; ++j) {
            uint8_t s = (uint8_t)(1U + (rng_u32() & 7U));
            dst[i].scales[j] = (uint8_t)(s | (s << 4));
        }
        for (int j = 0; j < 32; ++j)  dst[i].qh[j] = (uint8_t)(rng_u32() & 0xFFU);
        for (int j = 0; j < 128; ++j) dst[i].qs[j] = (uint8_t)(rng_u32() & 0xFFU);
    }
}

static void fill_iq4_xs(sc_block_iq4_xs_t *dst, size_t n_blocks, float d_scale) {
    for (size_t i = 0; i < n_blocks; ++i) {
        dst[i].d        = sc_fp32_to_fp16(rng_f32(d_scale * 0.6f, d_scale));
        dst[i].scales_h = 0xAAAAU; /* (ls - 32) in [1..3] for Xavier std ~ 0.02 */
        for (int j = 0; j < 4; ++j)   dst[i].scales_l[j] = (uint8_t)(0x11U + (rng_u32() & 0x22U));
        for (int j = 0; j < 128; ++j) dst[i].qs[j]       = (uint8_t)(rng_u32() & 0xFFU);
    }
}

/* ---- Metrics ---- */

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return (na == nb) ? 1.0 : 0.0;
    return dot / sqrt(na * nb);
}

static float max_abs_err(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (isnan(a[i]) || isinf(a[i]) || isnan(b[i]) || isinf(b[i])) return 9999.0f;
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int32_t argmax_f32(const float *x, uint32_t n) {
    int32_t best = 0;
    float   bv   = x[0];
    for (uint32_t i = 1U; i < n; ++i) {
        if (x[i] > bv) { bv = x[i]; best = (int32_t)i; }
    }
    return best;
}

static void top3_f32(const float *x, uint32_t n, int32_t out[3]) {
    float v[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
    int32_t idx[3] = { -1, -1, -1 };
    for (uint32_t i = 0U; i < n; ++i) {
        float val = x[i];
        int32_t id = (int32_t)i;
        if (idx[0] < 0 || val > v[0] || (val == v[0] && id < idx[0])) {
            v[2] = v[1]; idx[2] = idx[1];
            v[1] = v[0]; idx[1] = idx[0];
            v[0] = val;  idx[0] = id;
        } else if (idx[1] < 0 || val > v[1] || (val == v[1] && id < idx[1])) {
            v[2] = v[1]; idx[2] = idx[1];
            v[1] = val;  idx[1] = id;
        } else if (idx[2] < 0 || val > v[2] || (val == v[2] && id < idx[2])) {
            v[2] = val;  idx[2] = id;
        }
    }
    out[0] = idx[0]; out[1] = idx[1]; out[2] = idx[2];
}

/* ---- Minimal GGUF v3 Writer (Sparse NTFS Support for Fast Compact 4L+MTP Test Shards) ---- */

enum {
    GW_U8 = 0, GW_I32 = 5, GW_U32 = 4, GW_F32 = 6, GW_BOOL = 7, GW_STR = 8, GW_ARR = 9, GW_U64 = 10
};

typedef struct {
    uint8_t *buf;
    size_t   len, cap;
} wbuf_t;

static void wb_put(wbuf_t *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2U : 65536U;
        while (nc < b->len + n) nc *= 2U;
        b->buf = (uint8_t *)realloc(b->buf, nc);
        b->cap = nc;
    }
    memcpy(b->buf + b->len, p, n);
    b->len += n;
}
static void wb_u32(wbuf_t *b, uint32_t v) { wb_put(b, &v, 4); }
static void wb_i32(wbuf_t *b, int32_t v)  { wb_put(b, &v, 4); }
static void wb_u64(wbuf_t *b, uint64_t v) { wb_put(b, &v, 8); }
static void wb_f32(wbuf_t *b, float v)    { wb_put(b, &v, 4); }
static void wb_str(wbuf_t *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    wb_u64(b, n);
    wb_put(b, s, (size_t)n);
}
static void kv_str(wbuf_t *b, uint64_t *nk, const char *k, const char *v) {
    wb_str(b, k); wb_u32(b, GW_STR); wb_str(b, v); (*nk)++;
}
static void kv_u32(wbuf_t *b, uint64_t *nk, const char *k, uint32_t v) {
    wb_str(b, k); wb_u32(b, GW_U32); wb_u32(b, v); (*nk)++;
}
static void kv_f32(wbuf_t *b, uint64_t *nk, const char *k, float v) {
    wb_str(b, k); wb_u32(b, GW_F32); wb_f32(b, v); (*nk)++;
}
static void kv_i32_arr(wbuf_t *b, uint64_t *nk, const char *k, const int32_t *v, uint32_t n) {
    wb_str(b, k); wb_u32(b, GW_ARR); wb_u32(b, GW_I32); wb_u64(b, n);
    for (uint32_t i = 0; i < n; ++i) wb_i32(b, v[i]);
    (*nk)++;
}
static void kv_u64_arr(wbuf_t *b, uint64_t *nk, const char *k, const uint64_t *v, uint32_t n) {
    wb_str(b, k); wb_u32(b, GW_ARR); wb_u32(b, GW_U64); wb_u64(b, n);
    for (uint32_t i = 0; i < n; ++i) wb_u64(b, v[i]);
    (*nk)++;
}
static void kv_bool_arr(wbuf_t *b, uint64_t *nk, const char *k, const uint8_t *v, uint32_t n) {
    wb_str(b, k); wb_u32(b, GW_ARR); wb_u32(b, GW_BOOL); wb_u64(b, n);
    wb_put(b, v, n);
    (*nk)++;
}
static void kv_tok_arr(wbuf_t *b, uint64_t *nk, uint32_t vocab) {
    wb_str(b, "tokenizer.ggml.tokens"); wb_u32(b, GW_ARR); wb_u32(b, GW_STR); wb_u64(b, vocab);
    char tok[16];
    for (uint32_t i = 0; i < vocab; ++i) {
        snprintf(tok, sizeof(tok), "t%u", i);
        wb_str(b, tok);
    }
    (*nk)++;
}

typedef struct {
    char     name[64];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t rel_off;
    uint64_t nbytes;
    void    *data;        /* full tensor data if !sparse_exp, or first active_exps slices if sparse_exp */
    uint32_t active_exps; /* >0 -> only first active_exps slices stored in data; rest sparse zero */
    uint64_t slice_bytes;
} synth_t_t;

#define SYNTH_N_LAYERS       5U  /* 4 trunk (L0..2 DeltaNet, L1+PLE, L3 QSA) + 1 MTP (L4 QSA) */
#define SYNTH_VOCAB          256U
#define SYNTH_PLE_ROWS       512U
#define SYNTH_ACTIVE_EXPS    24U /* populated experts 0..23; 24..255 sparse zeros on NTFS */

typedef struct {
    sc_hparams_t   hp;
    synth_t_t      s1[256];
    uint32_t       n_s1;
    synth_t_t      s2[2];
    uint32_t       n_s2;

    /* CPU reference bindings */
    sc_mat_t       tok_embd;
    sc_mat_t       ple_table;
    float         *out_hc_norm;
    sc_mat_t       out_hc_down, out_hc_up, out_weight;
    sc_cpu_layer_t layers[SYNTH_N_LAYERS];
    sc_cpu_mtp_t   mtp;
    float         *ple_conv_f32;
    void          *zero_exp_slice;
} synth_model_t;

static synth_t_t *add_s1_tensor(synth_model_t *m, const char *name, uint32_t type,
                                uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2,
                                uint32_t active_exps) {
    synth_t_t *t = &m->s1[m->n_s1++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->n_dims  = nd;
    t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2;
    t->type    = type;
    t->nbytes  = sc_tensor_nbytes(type, t->dims, nd);
    t->active_exps = active_exps;
    if (active_exps > 0U && nd == 3U) {
        t->slice_bytes = t->nbytes / d2;
        t->data = calloc(active_exps, (size_t)t->slice_bytes);
    } else {
        t->data = calloc(1U, (size_t)t->nbytes);
    }
    return t;
}

static sc_mat_t as_mat(const synth_t_t *t) {
    return (sc_mat_t){ t->data, t->type, (uint32_t)t->dims[0], t->n_dims >= 2U ? (uint32_t)t->dims[1] : 1U };
}

static void fill_tensor_quant(synth_t_t *t, float d_scale) {
    size_t bytes = t->active_exps ? (size_t)(t->active_exps * t->slice_bytes) : (size_t)t->nbytes;
    switch (t->type) {
        case SC_TYPE_F32:    fill_f32((float *)t->data, bytes / 4U, -d_scale, d_scale); break;
        case SC_TYPE_BF16:   fill_bf16((uint16_t *)t->data, bytes / 2U, -d_scale, d_scale); break;
        case SC_TYPE_Q8_0:   fill_q8_0((sc_block_q8_0_t *)t->data, bytes / sizeof(sc_block_q8_0_t), d_scale); break;
        case SC_TYPE_Q4_1:   fill_q4_1((sc_block_q4_1_t *)t->data, bytes / sizeof(sc_block_q4_1_t), d_scale); break;
        case SC_TYPE_Q4_K:   fill_q4_k((sc_block_q4_k_t *)t->data, bytes / sizeof(sc_block_q4_k_t), d_scale); break;
        case SC_TYPE_Q5_K:   fill_q5_k((sc_block_q5_k_t *)t->data, bytes / sizeof(sc_block_q5_k_t), d_scale); break;
        case SC_TYPE_IQ4_XS: fill_iq4_xs((sc_block_iq4_xs_t *)t->data, bytes / sizeof(sc_block_iq4_xs_t), d_scale); break;
        default: break;
    }
}

static void fill_ones_f32(float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = 1.0f;
}

static bool write_all_win32(HANDLE h, const void *buf, uint64_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    uint64_t done = 0;
    while (done < len) {
        DWORD chunk = (len - done > 32U * 1024U * 1024U) ? (32U * 1024U * 1024U) : (DWORD)(len - done);
        DWORD wr = 0;
        if (!WriteFile(h, p + done, chunk, &wr, NULL) || wr != chunk) return false;
        done += wr;
    }
    return true;
}

static bool write_gguf_file(const char *path, const wbuf_t *kv, uint64_t n_kv,
                            synth_t_t *tensors, uint32_t n_tensors, bool use_sparse) {
    wbuf_t hdr = {0};
    wb_put(&hdr, "GGUF", 4);
    wb_u32(&hdr, 3U);
    wb_u64(&hdr, n_tensors);
    wb_u64(&hdr, n_kv);
    wb_put(&hdr, kv->buf, kv->len);

    uint64_t rel = 0;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        rel = (rel + 31ULL) & ~31ULL;
        tensors[i].rel_off = rel;
        wb_str(&hdr, tensors[i].name);
        wb_u32(&hdr, tensors[i].n_dims);
        for (uint32_t d = 0; d < tensors[i].n_dims; ++d) wb_u64(&hdr, tensors[i].dims[d]);
        wb_u32(&hdr, tensors[i].type);
        wb_u64(&hdr, tensors[i].rel_off);
        rel += tensors[i].nbytes;
    }

    uint64_t data_off = (hdr.len + 31ULL) & ~31ULL;
    uint64_t total_sz = ((data_off + rel) + 4095ULL) & ~4095ULL;

    HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { free(hdr.buf); return false; }

    if (use_sparse) {
        DWORD br = 0;
        DeviceIoControl(h, FSCTL_SET_SPARSE, NULL, 0, NULL, 0, &br, NULL);
    }

    /* Set exact 4KB-aligned EOF first (sparse zero-filled) */
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)total_sz;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN) || !SetEndOfFile(h)) {
        CloseHandle(h); free(hdr.buf); return false;
    }
    li.QuadPart = 0;
    SetFilePointerEx(h, li, NULL, FILE_BEGIN);
    if (!write_all_win32(h, hdr.buf, hdr.len)) { CloseHandle(h); free(hdr.buf); return false; }

    for (uint32_t i = 0; i < n_tensors; ++i) {
        li.QuadPart = (LONGLONG)(data_off + tensors[i].rel_off);
        SetFilePointerEx(h, li, NULL, FILE_BEGIN);
        uint64_t wr_bytes = tensors[i].active_exps
                          ? (uint64_t)tensors[i].active_exps * tensors[i].slice_bytes
                          : tensors[i].nbytes;
        if (!write_all_win32(h, tensors[i].data, wr_bytes)) {
            CloseHandle(h); free(hdr.buf); return false;
        }
    }

    CloseHandle(h);
    free(hdr.buf);
    return true;
}

static bool build_synth_model(synth_model_t *m, const char *s1_path, const char *s2_path) {
    memset(m, 0, sizeof(*m));
    g_rng = 0x5C012A123456789BULL;

    sc_hparams_t *hp = &m->hp;
    snprintf(hp->arch, sizeof(hp->arch), "qwen4exp");
    hp->alignment            = 32ULL;
    hp->n_layers             = SYNTH_N_LAYERS;
    hp->context_length       = 4096U;
    hp->hidden_size          = SC_HIDDEN_SIZE;      /* 2048 */
    hp->n_heads_q            = SC_N_HEADS_Q;        /* 16 */
    hp->n_heads_kv           = SC_N_HEADS_KV;       /* 2 */
    hp->key_length           = SC_HEAD_DIM;         /* 256 */
    hp->value_length         = SC_HEAD_DIM;         /* 256 */
    hp->n_experts            = SC_N_EXPERTS;        /* 256 */
    hp->n_experts_used       = SC_N_EXPERTS_USED;   /* 8 */
    hp->moe_ff_dim           = SC_MOE_FF_DIM;       /* 512 */
    hp->shared_ff_dim        = SC_SHARED_FF_DIM;    /* 512 */
    hp->nextn_predict_layers = 1U;
    hp->full_attn_interval   = 4U;
    hp->hc_count             = SC_HC_COUNT;         /* 4 */
    hp->hc_low_rank          = SC_HC_LOW_RANK;      /* 256 */
    hp->rope_dim             = SC_ROPE_DIM;         /* 64 */
    hp->rope_sections[0]     = 11; hp->rope_sections[1] = 11; hp->rope_sections[2] = 10; hp->rope_sections[3] = 0;
    hp->rope_freq_base       = 1e7f;
    hp->rms_eps              = 1e-6f;
    hp->idx_head_count       = SC_QSA_IDX_HEADS;    /* 4 */
    hp->idx_key_length       = SC_QSA_IDX_DIM;      /* 128 */
    hp->idx_top_k            = SC_QSA_TOP_K;        /* 2048 */
    hp->ssm_conv_kernel      = SC_SSM_CONV_KERNEL;  /* 4 */
    hp->ssm_state_size       = SC_SSM_D_STATE;      /* 128 */
    hp->ssm_group_count      = SC_SSM_K_HEADS;      /* 16 */
    hp->ssm_time_step_rank   = SC_SSM_V_HEADS;      /* 32 */
    hp->ssm_inner_size       = SC_SSM_INNER_SIZE;   /* 4096 */
    hp->recurrent_layers[0]  = 1U; hp->compress_ratios[0] = 0;
    hp->recurrent_layers[1]  = 1U; hp->compress_ratios[1] = 0;
    hp->recurrent_layers[2]  = 1U; hp->compress_ratios[2] = 0;
    hp->recurrent_layers[3]  = 0U; hp->compress_ratios[3] = 4;
    hp->recurrent_layers[4]  = 0U; hp->compress_ratios[4] = 4;

    hp->n_ple_layers         = 1U;
    hp->ple_layers[0]        = 1;
    hp->ple_ngram_size       = SC_PLE_NGRAM_SIZE;       /* 3 */
    hp->ple_heads_per_ngram  = SC_PLE_HEADS_PER_NGRAM;  /* 8 */
    hp->ple_conv_kernel      = SC_PLE_CONV_KERNEL;      /* 4 */
    hp->ple_dim              = SC_PLE_DIM;              /* 128 */
    hp->ple_eos_token_id     = 250U;
    hp->ple_image_token_id   = 251U;
    hp->ple_layer_multipliers[0] = 1000003ULL;
    hp->ple_layer_multipliers[1] = 2000003ULL;
    hp->ple_layer_multipliers[2] = 3000017ULL;
    for (uint32_t h = 0; h < SC_PLE_N_HEADS; ++h) {
        hp->ple_head_offsets[h]     = (uint64_t)h * 32ULL;
        hp->ple_head_vocab_sizes[h] = 32ULL; /* 16 * 32 = 512 rows */
    }
    hp->vocab_size   = SYNTH_VOCAB;
    hp->bos_token_id = 1U;
    hp->eos_token_id = 250U;
    hp->pad_token_id = 0U;

    const uint32_t D = SC_HIDDEN_SIZE, HC = SC_HC_COUNT, HCD = SC_HC_WIDTH, LR = SC_HC_LOW_RANK;
    m->zero_exp_slice = calloc(1U, SC_EXP_CLASS_C_BYTES);

    /* Global tensors */
    synth_t_t *t_emb = add_s1_tensor(m, "token_embd.weight",     SC_TYPE_Q8_0, 2, D, SYNTH_VOCAB, 0, 0);
    fill_tensor_quant(t_emb, 0.010f);
    m->tok_embd = as_mat(t_emb);

    synth_t_t *t_ohn = add_s1_tensor(m, "output_hc_norm.weight", SC_TYPE_F32,  1, HCD, 0, 0, 0);
    fill_ones_f32((float *)t_ohn->data, HCD);
    m->out_hc_norm = (float *)t_ohn->data;

    synth_t_t *t_ohd = add_s1_tensor(m, "output_hc_down.weight", SC_TYPE_Q8_0, 2, HCD, LR, 0, 0);
    fill_tensor_quant(t_ohd, 0.0002f);
    m->out_hc_down = as_mat(t_ohd);

    synth_t_t *t_ohu = add_s1_tensor(m, "output_hc_up.weight",   SC_TYPE_Q8_0, 2, LR, HCD, 0, 0);
    fill_tensor_quant(t_ohu, 0.0005f);
    m->out_hc_up = as_mat(t_ohu);

    synth_t_t *t_out = add_s1_tensor(m, "output.weight",         SC_TYPE_Q8_0, 2, D, SYNTH_VOCAB, 0, 0);
    fill_tensor_quant(t_out, 0.00008f);
    for (uint32_t v = 0; v < SYNTH_VOCAB; ++v) {
        sc_block_q8_0_t *row = (sc_block_q8_0_t *)t_out->data + (size_t)v * (D / 32U);
        int div = ((v % 37U) == 0U) ? 2 : 5; /* realistic LLM peaked logit margin, normal FP16 d */
        for (uint32_t b = 0; b < D / 32U; ++b) {
            row[b].d = sc_fp32_to_fp16(0.00008f);
            for (int j = 0; j < 32; ++j) row[b].qs[j] = (int8_t)(row[b].qs[j] / div);
        }
    }
    m->out_weight = as_mat(t_out);

    /* Per-layer tensors (L0..2 DeltaNet Class B, L1+PLE, L3 QSA Class A, L4 MTP QSA Class C) */
    char nm[64];
    for (uint32_t il = 0; il < SYNTH_N_LAYERS; ++il) {
        sc_cpu_layer_t *L = &m->layers[il];

        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_norm.weight", il);
        synth_t_t *t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, HCD, 0, 0, 0);
        fill_ones_f32((float *)t->data, HCD); L->hc_attn_norm = (float *)t->data;

        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_down_inject.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, HCD, LR + HC, 0, 0);
        fill_tensor_quant(t, 0.0004f); L->hc_attn_down_inj = as_mat(t);

        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_up.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, LR, HCD, 0, 0);
        fill_tensor_quant(t, 0.001f); L->hc_attn_up = as_mat(t);

        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_norm.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, HCD, 0, 0, 0);
        fill_ones_f32((float *)t->data, HCD); L->hc_ffn_norm = (float *)t->data;

        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_down_inject.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, HCD, LR + HC, 0, 0);
        fill_tensor_quant(t, 0.0004f); L->hc_ffn_down_inj = as_mat(t);

        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_up.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, LR, HCD, 0, 0);
        fill_tensor_quant(t, 0.001f); L->hc_ffn_up = as_mat(t);

        if (hp->recurrent_layers[il]) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv_gate.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, 8192U + 4096U, 0, 0);
            fill_tensor_quant(t, 0.0003f); L->attn_qkv_gate = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta_alpha.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, 64U, 0, 0);
            fill_tensor_quant(t, 0.0005f); L->ssm_beta_alpha = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 2, 4U, 8192U, 0, 0);
            fill_tensor_quant(t, 0.25f); L->ssm_conv1d = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, 32U, 0, 0, 0);
            fill_tensor_quant(t, 0.2f); L->ssm_dt = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, 32U, 0, 0, 0);
            for (uint32_t h = 0; h < 32U; ++h) ((float *)t->data)[h] = -0.15f - 0.02f * (float)h;
            L->ssm_a = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, 128U, 0, 0, 0);
            fill_ones_f32((float *)t->data, 128U); L->ssm_norm = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, 4096U, D, 0, 0);
            fill_tensor_quant(t, 0.0003f); L->ssm_out = as_mat(t);
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, 16U * 256U * 2U, 0, 0);
            fill_tensor_quant(t, 0.0004f); L->attn_q = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, 2U * 256U, 0, 0);
            fill_tensor_quant(t, 0.0004f); L->attn_k = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, 2U * 256U, 0, 0);
            fill_tensor_quant(t, 0.0004f); L->attn_v = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, 16U * 256U, D, 0, 0);
            fill_tensor_quant(t, 0.00022f); L->attn_output = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, 256U, 0, 0, 0);
            fill_ones_f32((float *)t->data, 256U); L->attn_q_norm = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, 256U, 0, 0, 0);
            fill_ones_f32((float *)t->data, 256U); L->attn_k_norm = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_proj.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_BF16, 2, D, 512U, 0, 0);
            fill_tensor_quant(t, 0.02f); L->idx_q_proj = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_proj.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_BF16, 2, D, 128U, 0, 0);
            fill_tensor_quant(t, 0.02f); L->idx_k_proj = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_norm.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, 128U, 0, 0, 0);
            fill_ones_f32((float *)t->data, 128U); L->idx_q_norm = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_norm.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, 128U, 0, 0, 0);
            fill_ones_f32((float *)t->data, 128U); L->idx_k_norm = (float *)t->data;
        }

        if (il == 1U) {
            L->has_ple = true;
            snprintf(nm, sizeof(nm), "blk.%u.ple_key.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, HCD, 0, 0);
            fill_tensor_quant(t, 0.0004f); L->ple_key = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.ple_value.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, D, 0, 0);
            fill_tensor_quant(t, 0.0004f); L->ple_value = as_mat(t);

            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_key.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, HCD, 0, 0, 0);
            fill_ones_f32((float *)t->data, HCD); L->ple_norm_key = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_query.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, HCD, 0, 0, 0);
            fill_ones_f32((float *)t->data, HCD); L->ple_norm_query = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_conv.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, HCD, 0, 0, 0);
            fill_ones_f32((float *)t->data, HCD); L->ple_norm_conv = (float *)t->data;

            snprintf(nm, sizeof(nm), "blk.%u.ple_conv1d.weight", il);
            t = add_s1_tensor(m, nm, SC_TYPE_BF16, 2, 4U, HCD, 0, 0);
            fill_tensor_quant(t, 0.25f);
            m->ple_conv_f32 = (float *)malloc((size_t)HCD * 4U * sizeof(float));
            sc_dequant_row_bf16((const uint16_t *)t->data, m->ple_conv_f32, (size_t)HCD * 4U);
            L->ple_conv1d = m->ple_conv_f32;
        }

        /* MoE Router: populated experts 0..SYNTH_ACTIVE_EXPS-1 have distinct random projections;
         * unpopulated sparse experts 24..255 are zero-weighted (never beat positive active logits). */
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_F32, 2, D, SC_N_EXPERTS, 0, 0);
        float *rw = (float *)t->data;
        for (uint32_t e = 0; e < SYNTH_ACTIVE_EXPS; ++e) {
            fill_f32(rw + (size_t)e * D, D, -0.08f, 0.08f);
        }
        L->ffn_gate_inp = as_mat(t);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_F32, 1, D, 0, 0, 0);
        fill_tensor_quant(t, 0.03f); L->ffn_gate_inp_shexp = (float *)t->data;

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, 512U, 0, 0);
        fill_tensor_quant(t, 0.0004f); L->ffn_gate_shexp = as_mat(t);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, D, 512U, 0, 0);
        fill_tensor_quant(t, 0.0004f); L->ffn_up_shexp = as_mat(t);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", il);
        t = add_s1_tensor(m, nm, SC_TYPE_Q8_0, 2, 512U, D, 0, 0);
        fill_tensor_quant(t, 0.0004f); L->ffn_down_shexp = as_mat(t);

        /* Routed experts: L0..2 Class B (Q5_K), L3 Class A (IQ4_XS+Q4_K), L4 MTP Class C (Q8_0) */
        uint32_t g_type = (il == 4U) ? SC_TYPE_Q8_0 : ((il == 3U) ? SC_TYPE_IQ4_XS : SC_TYPE_Q5_K);
        uint32_t d_type = (il == 4U) ? SC_TYPE_Q8_0 : ((il == 3U) ? SC_TYPE_Q4_K   : SC_TYPE_Q5_K);
        float    dsc_g  = (il == 4U) ? 0.00025f : ((il == 3U) ? 0.00012f : 0.00020f);
        float    dsc_d  = (il == 4U) ? 0.00025f : ((il == 3U) ? 0.00030f : 0.00020f);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", il);
        synth_t_t *tg = add_s1_tensor(m, nm, g_type, 3, D, 512U, SC_N_EXPERTS, SYNTH_ACTIVE_EXPS);
        fill_tensor_quant(tg, dsc_g);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", il);
        synth_t_t *tu = add_s1_tensor(m, nm, g_type, 3, D, 512U, SC_N_EXPERTS, SYNTH_ACTIVE_EXPS);
        fill_tensor_quant(tu, dsc_g);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", il);
        synth_t_t *td = add_s1_tensor(m, nm, d_type, 3, 512U, D, SC_N_EXPERTS, SYNTH_ACTIVE_EXPS);
        fill_tensor_quant(td, dsc_d);

        L->mem_exp_gate = (sc_mat_t *)calloc(SC_N_EXPERTS, sizeof(sc_mat_t));
        L->mem_exp_up   = (sc_mat_t *)calloc(SC_N_EXPERTS, sizeof(sc_mat_t));
        L->mem_exp_down = (sc_mat_t *)calloc(SC_N_EXPERTS, sizeof(sc_mat_t));
        for (uint32_t e = 0; e < SC_N_EXPERTS; ++e) {
            const void *pg = (e < SYNTH_ACTIVE_EXPS) ? ((const uint8_t *)tg->data + e * tg->slice_bytes) : m->zero_exp_slice;
            const void *pu = (e < SYNTH_ACTIVE_EXPS) ? ((const uint8_t *)tu->data + e * tu->slice_bytes) : m->zero_exp_slice;
            const void *pd = (e < SYNTH_ACTIVE_EXPS) ? ((const uint8_t *)td->data + e * td->slice_bytes) : m->zero_exp_slice;
            L->mem_exp_gate[e] = (sc_mat_t){ pg, g_type, D, 512U };
            L->mem_exp_up[e]   = (sc_mat_t){ pu, g_type, D, 512U };
            L->mem_exp_down[e] = (sc_mat_t){ pd, d_type, 512U, D };
        }
    }

    /* MTP extras (blk.4.nextn.*) */
    synth_t_t *tehp = add_s1_tensor(m, "blk.4.nextn.eh_proj.weight",      SC_TYPE_Q8_0, 2, 2U * D, D, 0, 0);
    fill_tensor_quant(tehp, 0.0004f); m->mtp.eh_proj = as_mat(tehp);

    synth_t_t *ten  = add_s1_tensor(m, "blk.4.nextn.enorm.weight",        SC_TYPE_F32,  1, D, 0, 0, 0);
    fill_ones_f32((float *)ten->data, D); m->mtp.enorm = (float *)ten->data;

    synth_t_t *thn  = add_s1_tensor(m, "blk.4.nextn.hnorm.weight",        SC_TYPE_F32,  1, HCD, 0, 0, 0);
    fill_ones_f32((float *)thn->data, HCD); m->mtp.hnorm = (float *)thn->data;

    synth_t_t *thhn = add_s1_tensor(m, "blk.4.nextn.hc_head_norm.weight", SC_TYPE_F32,  1, HCD, 0, 0, 0);
    fill_ones_f32((float *)thhn->data, HCD); m->mtp.hc_head_norm = (float *)thhn->data;

    synth_t_t *thhd = add_s1_tensor(m, "blk.4.nextn.hc_head_down.weight", SC_TYPE_Q8_0, 2, HCD, LR, 0, 0);
    fill_tensor_quant(thhd, 0.0005f); m->mtp.hc_head_down = as_mat(thhd);

    synth_t_t *thhu = add_s1_tensor(m, "blk.4.nextn.hc_head_up.weight",   SC_TYPE_Q8_0, 2, LR, HCD, 0, 0);
    fill_tensor_quant(thhu, 0.001f); m->mtp.hc_head_up = as_mat(thhu);

    /* Shard 2: per_layer_token_embd.weight [128, 512] Q4_1 (80 B/row) */
    synth_t_t *t_ple = &m->s2[m->n_s2++];
    memset(t_ple, 0, sizeof(*t_ple));
    snprintf(t_ple->name, sizeof(t_ple->name), "per_layer_token_embd.weight");
    t_ple->n_dims = 2; t_ple->dims[0] = SC_PLE_DIM; t_ple->dims[1] = SYNTH_PLE_ROWS;
    t_ple->type   = SC_TYPE_Q4_1;
    t_ple->nbytes = sc_tensor_nbytes(SC_TYPE_Q4_1, t_ple->dims, 2);
    t_ple->data   = calloc(1U, (size_t)t_ple->nbytes);
    fill_tensor_quant(t_ple, 0.05f);
    m->ple_table = as_mat(t_ple);

    /* Write Shard 1 GGUF */
    wbuf_t kv1 = {0}; uint64_t nk1 = 0;
    kv_str(&kv1, &nk1, "general.architecture", "qwen4exp");
    kv_u32(&kv1, &nk1, "general.alignment", 32U);
    kv_u32(&kv1, &nk1, "split.no", 0U);
    kv_u32(&kv1, &nk1, "split.count", 2U);
    kv_u32(&kv1, &nk1, "split.tensors.count", m->n_s1 + m->n_s2);
    kv_u32(&kv1, &nk1, "qwen4exp.block_count", hp->n_layers);
    kv_u32(&kv1, &nk1, "qwen4exp.context_length", hp->context_length);
    kv_u32(&kv1, &nk1, "qwen4exp.embedding_length", hp->hidden_size);
    kv_u32(&kv1, &nk1, "qwen4exp.attention.head_count", hp->n_heads_q);
    kv_u32(&kv1, &nk1, "qwen4exp.attention.head_count_kv", hp->n_heads_kv);
    kv_u32(&kv1, &nk1, "qwen4exp.attention.key_length", hp->key_length);
    kv_u32(&kv1, &nk1, "qwen4exp.attention.value_length", hp->value_length);
    kv_u32(&kv1, &nk1, "qwen4exp.expert_count", hp->n_experts);
    kv_u32(&kv1, &nk1, "qwen4exp.expert_used_count", hp->n_experts_used);
    kv_u32(&kv1, &nk1, "qwen4exp.expert_feed_forward_length", hp->moe_ff_dim);
    kv_u32(&kv1, &nk1, "qwen4exp.expert_shared_feed_forward_length", hp->shared_ff_dim);
    kv_u32(&kv1, &nk1, "qwen4exp.nextn_predict_layers", hp->nextn_predict_layers);
    kv_u32(&kv1, &nk1, "qwen4exp.full_attention_interval", hp->full_attn_interval);
    kv_u32(&kv1, &nk1, "qwen4exp.hyper_connection.count", hp->hc_count);
    kv_u32(&kv1, &nk1, "qwen4exp.hyper_connection.low_rank", hp->hc_low_rank);
    kv_u32(&kv1, &nk1, "qwen4exp.rope.dimension_count", hp->rope_dim);
    kv_i32_arr(&kv1, &nk1, "qwen4exp.rope.dimension_sections", hp->rope_sections, 4U);
    kv_f32(&kv1, &nk1, "qwen4exp.rope.freq_base", hp->rope_freq_base);
    kv_f32(&kv1, &nk1, "qwen4exp.attention.layer_norm_rms_epsilon", hp->rms_eps);
    kv_u32(&kv1, &nk1, "qwen4exp.attention.indexer.head_count", hp->idx_head_count);
    kv_u32(&kv1, &nk1, "qwen4exp.attention.indexer.key_length", hp->idx_key_length);
    kv_u32(&kv1, &nk1, "qwen4exp.attention.indexer.top_k", hp->idx_top_k);
    kv_u32(&kv1, &nk1, "qwen4exp.ssm.conv_kernel", hp->ssm_conv_kernel);
    kv_u32(&kv1, &nk1, "qwen4exp.ssm.state_size", hp->ssm_state_size);
    kv_u32(&kv1, &nk1, "qwen4exp.ssm.group_count", hp->ssm_group_count);
    kv_u32(&kv1, &nk1, "qwen4exp.ssm.time_step_rank", hp->ssm_time_step_rank);
    kv_u32(&kv1, &nk1, "qwen4exp.ssm.inner_size", hp->ssm_inner_size);
    kv_bool_arr(&kv1, &nk1, "qwen4exp.attention.recurrent_layers", hp->recurrent_layers, hp->n_layers);
    kv_i32_arr(&kv1, &nk1, "qwen4exp.attention.compress_ratios", hp->compress_ratios, hp->n_layers);
    kv_i32_arr(&kv1, &nk1, "qwen4exp.ple.layers", hp->ple_layers, 1U);
    kv_u32(&kv1, &nk1, "qwen4exp.ple.ngram_size", hp->ple_ngram_size);
    kv_u32(&kv1, &nk1, "qwen4exp.ple.heads_per_ngram", hp->ple_heads_per_ngram);
    kv_u32(&kv1, &nk1, "qwen4exp.ple.conv_kernel", hp->ple_conv_kernel);
    kv_u32(&kv1, &nk1, "qwen4exp.embedding_length_per_layer_input", hp->ple_dim);
    kv_u32(&kv1, &nk1, "qwen4exp.ple.eos_token_id", hp->ple_eos_token_id);
    kv_u32(&kv1, &nk1, "qwen4exp.ple.image_token_id", hp->ple_image_token_id);
    kv_u64_arr(&kv1, &nk1, "qwen4exp.ple.layer_multipliers", hp->ple_layer_multipliers, SC_PLE_NGRAM_SIZE);
    kv_u64_arr(&kv1, &nk1, "qwen4exp.ple.head_offsets", hp->ple_head_offsets, SC_PLE_N_HEADS);
    kv_u64_arr(&kv1, &nk1, "qwen4exp.ple.head_vocab_sizes", hp->ple_head_vocab_sizes, SC_PLE_N_HEADS);
    kv_u32(&kv1, &nk1, "tokenizer.ggml.bos_token_id", hp->bos_token_id);
    kv_u32(&kv1, &nk1, "tokenizer.ggml.eos_token_id", hp->eos_token_id);
    kv_u32(&kv1, &nk1, "tokenizer.ggml.padding_token_id", hp->pad_token_id);
    kv_tok_arr(&kv1, &nk1, hp->vocab_size);

    bool ok1 = write_gguf_file(s1_path, &kv1, nk1, m->s1, m->n_s1, true);
    free(kv1.buf);
    if (!ok1) return false;

    /* Write Shard 2 GGUF */
    wbuf_t kv2 = {0}; uint64_t nk2 = 0;
    kv_u32(&kv2, &nk2, "split.no", 1U);
    kv_u32(&kv2, &nk2, "split.count", 2U);
    kv_u32(&kv2, &nk2, "split.tensors.count", m->n_s1 + m->n_s2);
    bool ok2 = write_gguf_file(s2_path, &kv2, nk2, m->s2, m->n_s2, false);
    free(kv2.buf);
    return ok2;
}

static void free_synth_model(synth_model_t *m) {
    for (uint32_t i = 0; i < m->n_s1; ++i) free(m->s1[i].data);
    for (uint32_t i = 0; i < m->n_s2; ++i) free(m->s2[i].data);
    for (uint32_t il = 0; il < SYNTH_N_LAYERS; ++il) {
        free(m->layers[il].mem_exp_gate);
        free(m->layers[il].mem_exp_up);
        free(m->layers[il].mem_exp_down);
    }
    free(m->ple_conv_f32);
    free(m->zero_exp_slice);
}

/* ---- Mode 1: Deterministic Synthetic Self-Test ---- */

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); \
        goto fail; \
    } \
} while (0)

typedef struct {
    float    p;
    uint32_t id;
} p81_item_t;

static int cmp_p81_desc(const void *a, const void *b) {
    const p81_item_t *pa = (const p81_item_t *)a;
    const p81_item_t *pb = (const p81_item_t *)b;
    if (pa->p > pb->p) return -1;
    if (pa->p < pb->p) return  1;
    return (pa->id < pb->id) ? -1 : ((pa->id > pb->id) ? 1 : 0);
}

static uint32_t p81_cpu_ref_probs(
    const float                   *logits,
    uint32_t                       V,
    const sc_spec_sample_params_t *sp,
    const uint32_t                *pen_bits,
    const int32_t                 *pen_extra,
    uint32_t                       n_extra,
    int32_t                       *out_ids,
    float                         *out_p
) {
    const float inv_t = 1.0f / sp->temperature;
    const float rp    = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
    const float pp    = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
    float max_v = -FLT_MAX;
    for (uint32_t i = 0U; i < V; ++i) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        bool pen = pen_bits && ((pen_bits[i >> 5U] & (1U << (i & 31U))) != 0U);
        if (!pen && pen_extra) {
            for (uint32_t j = 0U; j < n_extra; ++j) if (pen_extra[j] == (int32_t)i) { pen = true; break; }
        }
        if (pen) {
            if (rp > 1.0f) v = (v > 0.0f) ? (v / rp) : (v * rp);
            if (pp > 0.0f) v -= pp;
        }
        if (v > max_v) max_v = v;
    }
    const float max_z = max_v * inv_t;
    p81_item_t *cand = (p81_item_t *)malloc((size_t)V * sizeof(p81_item_t));
    double sum = 0.0;
    uint32_t nc = 0U;
    for (uint32_t i = 0U; i < V; ++i) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        bool pen = pen_bits && ((pen_bits[i >> 5U] & (1U << (i & 31U))) != 0U);
        if (!pen && pen_extra) {
            for (uint32_t j = 0U; j < n_extra; ++j) if (pen_extra[j] == (int32_t)i) { pen = true; break; }
        }
        if (pen) {
            if (rp > 1.0f) v = (v > 0.0f) ? (v / rp) : (v * rp);
            if (pp > 0.0f) v -= pp;
        }
        float z = v * inv_t;
        if (z < max_z - 21.0f) continue;
        float e = expf(z - max_z);
        if (e > 0.0f) {
            cand[nc].p  = e;
            cand[nc].id = i;
            sum += (double)e;
            nc++;
        }
    }
    uint32_t nf = 0U;
    double inv_sum = 1.0 / sum;
    for (uint32_t i = 0U; i < nc; ++i) {
        float p = (float)((double)cand[i].p * inv_sum);
        if (p > 1e-8f) {
            cand[nf].p  = p;
            cand[nf].id = cand[i].id;
            nf++;
        }
    }
    qsort(cand, nf, sizeof(p81_item_t), cmp_p81_desc);
    if ((uint32_t)sp->top_k < nf) nf = (uint32_t)sp->top_k;
    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        double cum = 0.0;
        uint32_t keep = 0U;
        for (uint32_t i = 0U; i < nf; ++i) {
            cum += (double)cand[i].p;
            keep = i + 1U;
            if (cum >= (double)sp->top_p) break;
        }
        nf = keep ? keep : 1U;
    }
    double ksum = 0.0;
    for (uint32_t i = 0U; i < nf; ++i) ksum += (double)cand[i].p;
    for (uint32_t i = 0U; i < nf; ++i) {
        out_ids[i] = (int32_t)cand[i].id;
        out_p[i]   = (float)((double)cand[i].p / ksum);
    }
    free(cand);
    return nf;
}

static uint32_t p81_gpu_row_probs(
    const sc_gpu_topk_row_t       *row,
    const sc_spec_sample_params_t *sp,
    int32_t                       *out_ids,
    float                         *out_p
) {
    const float  inv_t   = 1.0f / sp->temperature;
    const double inv_sum = 1.0 / (double)row->sum_exp;
    uint32_t k_lim = row->k;
    if ((uint32_t)sp->top_k < k_lim) k_lim = (uint32_t)sp->top_k;
    uint32_t nf = 0U;
    for (uint32_t i = 0U; i < k_lim; ++i) {
        float p = (float)((double)expf(row->vals[i] * inv_t - row->max_z) * inv_sum);
        if (p > 1e-8f) {
            out_ids[nf] = row->ids[i];
            out_p[nf]   = p;
            nf++;
        }
    }
    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        double cum = 0.0;
        uint32_t keep = 0U;
        for (uint32_t i = 0U; i < nf; ++i) {
            cum += (double)out_p[i];
            keep = i + 1U;
            if (cum >= (double)sp->top_p) break;
        }
        nf = keep ? keep : 1U;
    }
    double ksum = 0.0;
    for (uint32_t i = 0U; i < nf; ++i) ksum += (double)out_p[i];
    for (uint32_t i = 0U; i < nf; ++i) out_p[i] = (float)((double)out_p[i] / ksum);
    return nf;
}

static int p81_check_engine_topk(sc_engine_t *eng, const char *label, const int32_t *toks, uint32_t n_tok) {
    const uint32_t V = sc_engine_hparams(eng)->vocab_size;
    const uint32_t pen_words = (V + 31U) >> 5U;
    sc_spec_sample_params_t sp = {
        .temperature      = 0.6f,
        .top_k            = 20,
        .top_p            = 0.95f,
        .repeat_penalty   = 1.08f,
        .presence_penalty = 0.4f
    };
    float *lg = (float *)malloc((size_t)n_tok * V * sizeof(float));
    uint32_t *pen_bits = (uint32_t *)calloc((size_t)pen_words, sizeof(uint32_t));
    sc_gpu_topk_row_t rows[12];
    int32_t pen_extra[12];
    if (!lg || !pen_bits) { free(lg); free(pen_bits); return -1; }

    sc_engine_reset_state(eng);
    if (sc_engine_forward(eng, toks, n_tok, lg, NULL) != 0) { free(lg); free(pen_bits); return -2; }

    /* Penalize half of the top-20 tokens at row 0 so rank 21..30 shift up into top-20! */
    p81_item_t *ord = (p81_item_t *)malloc((size_t)V * sizeof(p81_item_t));
    for (uint32_t i = 0U; i < V; ++i) { ord[i].p = lg[i]; ord[i].id = i; }
    qsort(ord, V, sizeof(p81_item_t), cmp_p81_desc);
    for (uint32_t i = 0U; i < 10U; ++i) {
        uint32_t tid = ord[i * 2U].id;
        pen_bits[tid >> 5U] |= (1U << (tid & 31U));
    }
    for (uint32_t j = 0U; j + 1U < n_tok; ++j) {
        pen_extra[j] = (j < 3U) ? (int32_t)ord[1U + j * 2U].id : toks[j + 1U];
    }
    /* Also include the draft token toks[1] in rank check */
    free(ord);

    sc_engine_reset_state(eng);
    if (sc_engine_forward_topk(eng, toks, n_tok, &sp, pen_bits, (n_tok > 1U) ? pen_extra : NULL, rows) != 0) {
        free(lg); free(pen_bits); return -3;
    }

    float max_pdiff = 0.0f, max_ddiff = 0.0f;
    for (uint32_t m = 0U; m < n_tok; ++m) {
        int32_t cid[32], gid[32];
        float cp[32], gp[32];
        uint32_t nc = p81_cpu_ref_probs(lg + (size_t)m * V, V, &sp, pen_bits, pen_extra, m, cid, cp);
        uint32_t ng = p81_gpu_row_probs(&rows[m], &sp, gid, gp);
        if (nc != ng) {
            fprintf(stderr, "[P8-1 %s M=%u m=%u] count mismatch cpu=%u gpu=%u\n", label, n_tok, m, nc, ng);
            free(lg); free(pen_bits); return -4;
        }
        for (uint32_t k = 0U; k < nc; ++k) {
            if (cid[k] != gid[k]) {
                fprintf(stderr, "[P8-1 %s M=%u m=%u k=%u] id mismatch cpu=%d gpu=%d (cp=%.7f gp=%.7f)\n",
                        label, n_tok, m, k, cid[k], gid[k], cp[k], gp[k]);
                free(lg); free(pen_bits); return -5;
            }
            float pd = fabsf(cp[k] - gp[k]);
            if (pd > max_pdiff) max_pdiff = pd;
            if (pd >= 1e-5f) {
                fprintf(stderr, "[P8-1 %s M=%u m=%u k=%u] p diff %.3e (cpu=%.7f gpu=%.7f)\n",
                        label, n_tok, m, k, pd, cp[k], gp[k]);
                free(lg); free(pen_bits); return -6;
            }
        }
        if (m + 1U < n_tok) {
            int32_t dt = toks[m + 1U];
            float dv_cpu = lg[(size_t)m * V + (uint32_t)dt];
            bool dpen = ((pen_bits[(uint32_t)dt >> 5U] & (1U << ((uint32_t)dt & 31U))) != 0U);
            if (!dpen) {
                for (uint32_t j = 0U; j < m; ++j) if (pen_extra[j] == dt) { dpen = true; break; }
            }
            if (dpen) {
                dv_cpu = (dv_cpu > 0.0f) ? (dv_cpu / sp.repeat_penalty) : (dv_cpu * sp.repeat_penalty);
                dv_cpu -= sp.presence_penalty;
            }
            float dd = fabsf(rows[m].draft_val - dv_cpu);
            if (dd > max_ddiff) max_ddiff = dd;
            if (dd >= 1e-4f) {
                fprintf(stderr, "[P8-1 %s M=%u m=%u] draft_val diff %.3e (got=%.6f exp=%.6f)\n",
                        label, n_tok, m, dd, rows[m].draft_val, dv_cpu);
                free(lg); free(pen_bits); return -7;
            }
        }
    }

    /* Also test MTP step_topk (j=0 and j=1 with pen_extra) when n_tok == 4 */
    if (n_tok == 4U && sc_engine_has_mtp(eng)) {
        const uint32_t hc_dim = sc_engine_hparams(eng)->hc_count * sc_engine_hparams(eng)->hidden_size;
        float *h_tmp = (float *)malloc((size_t)hc_dim * sizeof(float));
        float *h_nxt = (float *)malloc((size_t)hc_dim * sizeof(float));
        float *m_lg  = (float *)malloc((size_t)V * sizeof(float));
        sc_engine_reset_state(eng);
        if (sc_engine_forward(eng, toks, 1U, NULL, h_tmp) != 0 ||
            sc_engine_mtp_step(eng, toks[1], h_tmp, m_lg, h_nxt) != 0 ||
            sc_engine_mtp_step(eng, toks[2], h_nxt, m_lg, NULL) != 0) {
            free(h_tmp); free(h_nxt); free(m_lg); free(lg); free(pen_bits); return -8;
        }
        sc_engine_reset_state(eng);
        sc_gpu_topk_row_t mr, mr0;
        int32_t gt3[3], me[1] = { toks[2] };
        sc_spec_sample_params_t sp_nopen = sp;
        sp_nopen.repeat_penalty = 1.0f; sp_nopen.presence_penalty = 0.0f;
        if (sc_engine_forward_topk(eng, toks, 1U, &sp, pen_bits, NULL, rows) != 0 ||
            sc_engine_mtp_step_greedy_top3(eng, toks[1], 0U, 0U, gt3) != 0) {
            free(h_tmp); free(h_nxt); free(m_lg); free(lg); free(pen_bits); return -9;
        }
        sc_engine_reset_state(eng);
        if (sc_engine_forward_topk(eng, toks, 1U, &sp, pen_bits, NULL, rows) != 0 ||
            sc_engine_mtp_step_topk(eng, toks[1], 0U, 0U, &sp_nopen, NULL, NULL, 0U, &mr0) != 0 ||
            sc_engine_mtp_step_topk(eng, toks[2], 1U, 0U, &sp, pen_bits, me, 1U, &mr) != 0) {
            free(h_tmp); free(h_nxt); free(m_lg); free(lg); free(pen_bits); return -9;
        }
        if (mr0.ids[0] != gt3[0] || mr0.ids[1] != gt3[1] || mr0.ids[2] != gt3[2]) {
            fprintf(stderr, "[P8-1 %s MTP j=0] top3 vs greedy_top3 mismatch (%d,%d,%d) vs (%d,%d,%d)\n",
                    label, mr0.ids[0], mr0.ids[1], mr0.ids[2], gt3[0], gt3[1], gt3[2]);
            free(h_tmp); free(h_nxt); free(m_lg); free(lg); free(pen_bits); return -10;
        }
        int32_t cid[32], gid[32];
        float cp[32], gp[32];
        uint32_t nc = p81_cpu_ref_probs(m_lg, V, &sp, pen_bits, me, 1U, cid, cp);
        uint32_t ng = p81_gpu_row_probs(&mr, &sp, gid, gp);
        if (nc != ng) {
            fprintf(stderr, "[P8-1 %s MTP j=1] count mismatch cpu=%u gpu=%u\n", label, nc, ng);
            free(h_tmp); free(h_nxt); free(m_lg); free(lg); free(pen_bits); return -10;
        }
        float mtp_pdiff = 0.0f;
        /* Compare GPU probs vs CPU ref (GPU enorm/hnorm uses inversesqrt so ~1e-6 logit delta can swap near-ties) */
        for (uint32_t k = 0U; k < ng; ++k) {
            float ref_p = -1.0f;
            for (uint32_t c = 0U; c < nc; ++c) {
                if (cid[c] == gid[k]) { ref_p = cp[c]; break; }
            }
            if (ref_p < 0.0f) {
                fprintf(stderr, "[P8-1 %s MTP j=1 k=%u] token %d missing from CPU top-K set\n", label, k, gid[k]);
                free(h_tmp); free(h_nxt); free(m_lg); free(lg); free(pen_bits); return -11;
            }
            float pd = fabsf(ref_p - gp[k]);
            if (pd > mtp_pdiff) mtp_pdiff = pd;
            if (pd >= 1e-4f) {
                fprintf(stderr, "[P8-1 %s MTP j=1 k=%u] tok=%d pdiff=%.3e (cpu=%.7f gpu=%.7f)\n",
                        label, k, gid[k], pd, ref_p, gp[k]);
                free(h_tmp); free(h_nxt); free(m_lg); free(lg); free(pen_bits); return -11;
            }
        }
        printf("      [P8-1] %s MTP j=0 top3 exact + j=1 set+probs exact (max_pdiff=%.2e, GPU rsqrt enorm/hnorm)\n", label, mtp_pdiff);
        free(h_tmp); free(h_nxt); free(m_lg);
    }

    printf("      [P8-1] %s M=%u top-K+pen+onlineZ exact (max_pdiff=%.2e, max_ddiff=%.2e)\n",
           label, n_tok, max_pdiff, max_ddiff);
    free(lg); free(pen_bits);
    return 0;
}

typedef struct {
    uint32_t off;
    uint32_t n;
    float   *dst;
} t6_ev_ctx_t;

static void t6_logits_cb(uint32_t pos0, uint32_t count, const float *logits, void *user) {
    t6_ev_ctx_t *ev = (t6_ev_ctx_t *)user;
    for (uint32_t i = 0U; i < count; ++i) {
        uint32_t p = pos0 + i;
        if (p >= ev->off && p < ev->off + ev->n) {
            memcpy(ev->dst + (size_t)(p - ev->off) * SYNTH_VOCAB,
                   logits + (size_t)i * SYNTH_VOCAB,
                   (size_t)SYNTH_VOCAB * sizeof(float));
        }
    }
}

static int run_self_test(bool validate) {
    char tmp_dir[MAX_PATH], s1_path[MAX_PATH], s2_path[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp_dir);
    snprintf(s1_path, sizeof(s1_path), "%sscoria_synth_s1_%lu.gguf", tmp_dir, (unsigned long)GetCurrentProcessId());
    snprintf(s2_path, sizeof(s2_path), "%sscoria_synth_s2_%lu.gguf", tmp_dir, (unsigned long)GetCurrentProcessId());

    printf("=== test_vk_vs_cpu --self-test (validate=%d) ===\n", validate ? 1 : 0);
    synth_model_t sm;
    sc_cpu_ctx_t *cpu = NULL;
    sc_engine_t  *vk  = NULL;
    sc_engine_t  *vk_mk = NULL;
    sc_engine_state_snap_t *snap = NULL;
    float (*cpu_lg)[SYNTH_VOCAB]      = NULL;
    float (*vk_lg)[SYNTH_VOCAB]       = NULL;
    float (*vk_batch_lg)[SYNTH_VOCAB] = NULL;
    float (*cpu_h)[SC_HC_WIDTH]       = NULL;
    float (*vk_h)[SC_HC_WIDTH]        = NULL;
    float (*vk_batch_h)[SC_HC_WIDTH]  = NULL;
    float *h_cpu_m = NULL, *h_vk_m = NULL, *hc_nxt = NULL, *hv_nxt = NULL;
    int ret = 1;

    if (!build_synth_model(&sm, s1_path, s2_path)) {
        fprintf(stderr, "FAIL: build_synth_model failed\n");
        goto fail;
    }
    printf("Built synthetic 4L+1MTP GGUF (real dims D=2048, Class A/B/C experts, Q4_1 PLE, BF16->F16).\n");

    CHECK(sc_cpu_create_synthetic(&cpu, &sm.hp, 256U, false, 4U,
                                  &sm.tok_embd, &sm.ple_table,
                                  sm.out_hc_norm, &sm.out_hc_down, &sm.out_hc_up, &sm.out_weight,
                                  sm.layers, &sm.mtp) == 0,
          "sc_cpu_create_synthetic failed");

    char err[256] = {0};
    sc_engine_config_t cfg = sc_engine_default_config();
    cfg.shard1_path       = s1_path;
    cfg.shard2_path       = s2_path;
    cfg.max_ctx           = 256U;
    cfg.kv_f16            = false;
    cfg.enable_validation = validate;
    cfg.enable_profile    = true;
    cfg.max_cache_mib     = 64.0; /* compact cache to force T1A/T1B/T2 hits, demotions & NVMe misses! */

    CHECK(sc_engine_create(&vk, &cfg, err, sizeof(err)) == 0, "sc_engine_create failed: %s", err);

    const int32_t toks[10] = { 5, 17, 42, 99, 250 /* EOS PLE reset! */, 11, 23, 77, 130, 17 };
    cpu_lg      = (float (*)[SYNTH_VOCAB])calloc(10U, sizeof(*cpu_lg));
    vk_lg       = (float (*)[SYNTH_VOCAB])calloc(10U, sizeof(*vk_lg));
    vk_batch_lg = (float (*)[SYNTH_VOCAB])calloc(10U, sizeof(*vk_batch_lg));
    cpu_h       = (float (*)[SC_HC_WIDTH])calloc(10U, sizeof(*cpu_h));
    vk_h        = (float (*)[SC_HC_WIDTH])calloc(10U, sizeof(*vk_h));
    vk_batch_h  = (float (*)[SC_HC_WIDTH])calloc(10U, sizeof(*vk_batch_h));
    h_cpu_m     = (float *)calloc(SC_HC_WIDTH, sizeof(float));
    h_vk_m      = (float *)calloc(SC_HC_WIDTH, sizeof(float));
    hc_nxt      = (float *)calloc(SC_HC_WIDTH, sizeof(float));
    hv_nxt      = (float *)calloc(SC_HC_WIDTH, sizeof(float));
    CHECK(cpu_lg && vk_lg && vk_batch_lg && cpu_h && vk_h && vk_batch_h && h_cpu_m && h_vk_m && hc_nxt && hv_nxt, "OOM test bufs");

    /* 1. M=1 Parity across 10 tokens (incl. PLE EOS reset at t=4) + MTP blk.4 parity */
    double min_cos = 1.0, max_err = 0.0;
    for (uint32_t t = 0; t < 10U; ++t) {
        CHECK(sc_cpu_forward_token(cpu, toks[t], t, true, cpu_lg[t], cpu_h[t]) == 0, "cpu fwd t=%u", t);
        int vrc = sc_engine_forward(vk, &toks[t], 1U, vk_lg[t], vk_h[t]);
        CHECK(vrc == 0, "vk fwd M=1 t=%u rc=%d", t, vrc);

        double c = cosine_sim(cpu_lg[t], vk_lg[t], SYNTH_VOCAB);
        float  e = max_abs_err(cpu_lg[t], vk_lg[t], SYNTH_VOCAB);
        int32_t g_cpu = argmax_f32(cpu_lg[t], SYNTH_VOCAB);
        int32_t g_vk  = argmax_f32(vk_lg[t],  SYNTH_VOCAB);
        if (c < min_cos) min_cos = c;
        if (e > max_err) max_err = e;
        CHECK(c > 0.9999 && e < 5e-3f && g_cpu == g_vk,
              "M=1 t=%u mismatch: cos=%.6f err=%.6f greedy cpu=%d vk=%d", t, c, e, g_cpu, g_vk);
    }

    /* MTP blk.4 parity (3 iterative draft steps) */
    double min_mtp_cos = 1.0, max_mtp_err = 0.0;
    float lg_cpu_m[SYNTH_VOCAB], lg_vk_m[SYNTH_VOCAB];
    int32_t mtp_ref_top3[3][3];
    memcpy(h_cpu_m, cpu_h[9], SC_HC_WIDTH * sizeof(float));
    memcpy(h_vk_m,  vk_h[9],  SC_HC_WIDTH * sizeof(float));
    for (uint32_t k = 0; k < 3U; ++k) {
        int32_t mt = (int32_t)(30 + k * 7);
        CHECK(sc_cpu_forward_mtp(cpu, mt, h_cpu_m, k, true, lg_cpu_m, hc_nxt) == 0, "cpu mtp k=%u", k);
        CHECK(sc_engine_mtp_step(vk, mt, h_vk_m, lg_vk_m, hv_nxt) == 0, "vk mtp k=%u", k);
        top3_f32(lg_vk_m, SYNTH_VOCAB, mtp_ref_top3[k]);
        double c = cosine_sim(lg_cpu_m, lg_vk_m, SYNTH_VOCAB);
        float  e = max_abs_err(lg_cpu_m, lg_vk_m, SYNTH_VOCAB);
        int32_t gc = argmax_f32(lg_cpu_m, SYNTH_VOCAB);
        int32_t gv = argmax_f32(lg_vk_m,  SYNTH_VOCAB);
        if (c < min_mtp_cos) min_mtp_cos = c;
        if (e > max_mtp_err) max_mtp_err = e;
        CHECK(c > 0.9999 && e < 5e-3f && gc == gv,
              "MTP k=%u mismatch: cos=%.6f err=%.6f greedy cpu=%d vk=%d", k, c, e, gc, gv);
        memcpy(h_cpu_m, hc_nxt, SC_HC_WIDTH * sizeof(float));
        memcpy(h_vk_m,  hv_nxt, SC_HC_WIDTH * sizeof(float));
    }
    printf("PASS [1/5]: M=1 10-tok parity (min_cos=%.6f, max_err=%.2e, greedy 10/10) + MTP 3-step (min_cos=%.6f, max_err=%.2e, greedy 3/3)\n",
           min_cos, max_err, min_mtp_cos, max_mtp_err);

    /* 2. M=4 and M=6 Batched Forward Parity vs CPU & M=1 GPU */
    sc_engine_reset_state(vk);
    CHECK(sc_engine_forward(vk, toks,     4U, vk_batch_lg[0], vk_batch_h[0]) == 0, "vk fwd M=4");
    CHECK(sc_engine_forward(vk, toks + 4, 6U, vk_batch_lg[4], vk_batch_h[4]) == 0, "vk fwd M=6");
    double min_bcos = 1.0, max_berr = 0.0;
    float  max_m1_vs_m4 = 0.0f;
    for (uint32_t t = 0; t < 10U; ++t) {
        double c = cosine_sim(cpu_lg[t], vk_batch_lg[t], SYNTH_VOCAB);
        float  e = max_abs_err(cpu_lg[t], vk_batch_lg[t], SYNTH_VOCAB);
        float  d = max_abs_err(vk_lg[t],  vk_batch_lg[t], SYNTH_VOCAB);
        int32_t gc = argmax_f32(cpu_lg[t], SYNTH_VOCAB);
        int32_t gv = argmax_f32(vk_batch_lg[t], SYNTH_VOCAB);
        if (c < min_bcos) min_bcos = c;
        if (e > max_berr) max_berr = e;
        if (d > max_m1_vs_m4) max_m1_vs_m4 = d;
        CHECK(c > 0.9999 && e < 5e-3f && gc == gv,
              "M=4/6 t=%u mismatch: cos=%.6f err=%.6f greedy cpu=%d vk=%d", t, c, e, gc, gv);
    }
    printf("PASS [2/5]: Batched M=4 & M=6 parity (min_cos=%.6f, max_err=%.2e, M1-vs-batch=%.2e, greedy 10/10)\n",
           min_bcos, max_berr, max_m1_vs_m4);

    /* 2b. Expert-Grouped Batched Prefill (P=10) Bit-Exact Parity vs M=1 GPU & CPU */
    sc_engine_reset_state(vk);
    float pf_lg[SYNTH_VOCAB];
    CHECK(sc_engine_prefill(vk, toks, 10U, pf_lg, h_vk_m) == 0, "vk prefill P=10");
    {
        double pf_cos = cosine_sim(cpu_lg[9], pf_lg, SYNTH_VOCAB);
        float  pf_err = max_abs_err(cpu_lg[9], pf_lg, SYNTH_VOCAB);
        float  pf_m1  = max_abs_err(vk_lg[9],  pf_lg, SYNTH_VOCAB);
        float  pf_h   = max_abs_err(vk_h[9],   h_vk_m, SC_HC_WIDTH);
        printf("      [2b] Prefill P=10 vs CPU (cos=%.6f, err=%.2e) | vs M=1 GPU (logits=%.2e, h=%.2e)\n",
               pf_cos, pf_err, pf_m1, pf_h);
        CHECK(pf_cos > 0.9999 && pf_err < 5e-3f && pf_m1 < 1e-5f && pf_h < 1e-5f,
              "Prefill P=10 parity FAILED: cos=%.6f err=%.2e m1_diff=%.2e h_diff=%.2e",
              pf_cos, pf_err, pf_m1, pf_h);
    }

    /* 2c. P4-1a GPU Greedy Top-3 Parity (M=1, M=4, and MTP blk.4 3-step) */
    {
        sc_engine_reset_state(vk);
        int32_t g_m1_top3[10][3];
        for (uint32_t t = 0; t < 10U; ++t) {
            int32_t ref[3];
            top3_f32(vk_lg[t], SYNTH_VOCAB, ref);
            CHECK(sc_engine_forward_greedy_top3(vk, &toks[t], 1U, g_m1_top3[t]) == 0, "greedy_top3 M=1 t=%u", t);
            CHECK(g_m1_top3[t][0] == ref[0] && g_m1_top3[t][1] == ref[1] && g_m1_top3[t][2] == ref[2],
                  "M=1 Top-3 mismatch t=%u: got (%d,%d,%d) vs (%d,%d,%d)", t,
                  g_m1_top3[t][0], g_m1_top3[t][1], g_m1_top3[t][2], ref[0], ref[1], ref[2]);
        }
        for (uint32_t k = 0; k < 3U; ++k) {
            int32_t mt = (int32_t)(30 + k * 7);
            int32_t mtp_t3[3];
            CHECK(sc_engine_mtp_step_greedy_top3(vk, mt, k, 0U, mtp_t3) == 0, "mtp_greedy_top3 k=%u", k);
            CHECK(mtp_t3[0] == mtp_ref_top3[k][0] && mtp_t3[1] == mtp_ref_top3[k][1] && mtp_t3[2] == mtp_ref_top3[k][2],
                  "MTP Top-3 mismatch k=%u: got (%d,%d,%d) vs (%d,%d,%d)", k,
                  mtp_t3[0], mtp_t3[1], mtp_t3[2],
                  mtp_ref_top3[k][0], mtp_ref_top3[k][1], mtp_ref_top3[k][2]);
        }
        sc_engine_reset_state(vk);
        int32_t g_m4_top3[4][3];
        CHECK(sc_engine_forward_greedy_top3(vk, toks, 4U, &g_m4_top3[0][0]) == 0, "greedy_top3 M=4");
        for (uint32_t t = 0; t < 4U; ++t) {
            int32_t ref[3];
            top3_f32(vk_batch_lg[t], SYNTH_VOCAB, ref);
            CHECK(g_m4_top3[t][0] == ref[0] && g_m4_top3[t][1] == ref[1] && g_m4_top3[t][2] == ref[2],
                  "M=4 Top-3 mismatch t=%u: got (%d,%d,%d) vs (%d,%d,%d)", t,
                  g_m4_top3[t][0], g_m4_top3[t][1], g_m4_top3[t][2], ref[0], ref[1], ref[2]);
        }
        printf("      [2c] P4-1a Top-3 greedy parity: M=1 (30/30), M=4 (12/12), MTP 3-step (9/9) EXACT\n");
    }

    /* 3. State Snapshot Capture / Restore / Truncate Bit-Determinism */
    sc_engine_reset_state(vk);
    snap = sc_engine_state_snap_create(vk);
    CHECK(snap != NULL, "snap_create failed");
    CHECK(sc_engine_forward(vk, toks, 4U, NULL, NULL) == 0, "snap prefix 4");
    CHECK(sc_engine_state_snap_capture(vk, snap) == 0, "snap_capture failed");

    /* Run divergent branch (polluting KV, DeltaNet, Conv1D, PLE history) */
    const int32_t bad_toks[3] = { 200, 201, 202 };
    CHECK(sc_engine_forward(vk, bad_toks, 3U, NULL, NULL) == 0, "snap bad branch");
    CHECK(sc_engine_pos(vk) == 7U, "pos expected 7");

    /* Restore snapshot & run clean continuation [toks[4..6]] -> must be bit-identical to vk_lg[4..6]! */
    CHECK(sc_engine_state_snap_restore(vk, snap) == 0, "snap_restore failed");
    CHECK(sc_engine_pos(vk) == 4U, "restored pos expected 4");
    float rest_lg[3][SYNTH_VOCAB];
    for (uint32_t k = 0; k < 3U; ++k) {
        CHECK(sc_engine_forward(vk, &toks[4U + k], 1U, rest_lg[k], NULL) == 0, "restored fwd k=%u", k);
        float diff = max_abs_err(vk_lg[4U + k], rest_lg[k], SYNTH_VOCAB);
        CHECK(diff == 0.0f, "snapshot restore not bit-exact at k=%u: diff=%.6e", k, diff);
    }
    CHECK(sc_engine_state_truncate(vk, 5U) == 0 && sc_engine_pos(vk) == 5U, "state_truncate failed");

    /* 3b. Zero-Replay GPU Per-Position Checkpoint Rollback (M=6 -> truncate to pos=4 -> bit-exact!) */
    sc_engine_reset_state(vk);
    sc_engine_reset_telemetry(vk);
    CHECK(sc_engine_forward(vk, toks, 2U, NULL, NULL) == 0, "ckpt prefix 2");
    const int32_t spec6[6] = { toks[2], toks[3], 200, 201, 202, 203 };
    CHECK(sc_engine_forward(vk, spec6, 6U, NULL, NULL) == 0, "ckpt spec6");
    CHECK(sc_engine_pos(vk) == 8U, "ckpt pos expected 8");
    for (uint32_t p = 3U; p <= 7U; ++p) {
        CHECK(sc_engine_has_checkpoint(vk, p), "missing GPU checkpoint at pos=%u", p);
    }
    CHECK(sc_engine_state_truncate(vk, 4U) == 0 && sc_engine_pos(vk) == 4U, "gpu ckpt truncate to 4 failed");
    for (uint32_t k = 0; k < 3U; ++k) {
        CHECK(sc_engine_forward(vk, &toks[4U + k], 1U, rest_lg[k], NULL) == 0, "ckpt cont k=%u", k);
        float diff = max_abs_err(vk_lg[4U + k], rest_lg[k], SYNTH_VOCAB);
        CHECK(diff == 0.0f, "GPU ckpt rollback not bit-exact at k=%u: diff=%.6e", k, diff);
    }
    sc_engine_telemetry_t ck_tel;
    sc_engine_get_telemetry(vk, &ck_tel);
    CHECK(ck_tel.decode_tokens == 7ULL && ck_tel.decode_forwarded_tokens == 11ULL,
          "emitted/fwd telemetry mismatch: emitted=%llu fwd=%llu",
          (unsigned long long)ck_tel.decode_tokens, (unsigned long long)ck_tel.decode_forwarded_tokens);
    printf("PASS [3/5]: State snap + zero-replay GPU M=6 checkpoint rollback bit-exact (diff=0.00e+00, emitted=7/fwd=11)\n");

    /* 3c. P4-3 M=8 & M=12 Prefill-Path Verify: Top-3 Greedy Parity + Pre-Ckpt0 Replay + Zero-Replay Truncate */
    {
        sc_engine_reset_state(vk);
        int32_t m12_toks[12];
        float   m1_ref[12][SYNTH_VOCAB];
        for (uint32_t t = 0U; t < 12U; ++t) {
            m12_toks[t] = toks[t % 10U];
            CHECK(sc_engine_forward(vk, &m12_toks[t], 1U, m1_ref[t], NULL) == 0, "m12 ref t=%u", t);
        }
        sc_engine_reset_state(vk);
        int32_t m12_top3[12][3];
        CHECK(sc_engine_forward_greedy_top3(vk, m12_toks, 12U, &m12_top3[0][0]) == 0, "m12 greedy_top3");
        for (uint32_t t = 0U; t < 12U; ++t) {
            int32_t ref[3];
            top3_f32(m1_ref[t], SYNTH_VOCAB, ref);
            CHECK(m12_top3[t][0] == ref[0] && m12_top3[t][1] == ref[1] && m12_top3[t][2] == ref[2],
                  "M=12 Top-3 mismatch t=%u", t);
        }
        CHECK(sc_engine_has_checkpoint(vk, 0U), "missing ckpt0 pre_pos for M=12");
        CHECK(sc_engine_has_checkpoint(vk, 4U), "missing ckpt pos=4 for M=12");
        CHECK(sc_engine_state_truncate(vk, sc_engine_ckpt_pre_pos(vk)) == 0 && sc_engine_pos(vk) == 0U,
              "M=12 pre_pos truncate failed");
        float m12_re[SYNTH_VOCAB];
        CHECK(sc_engine_forward(vk, m12_toks, 8U, NULL, NULL) == 0 && sc_engine_pos(vk) == 8U, "M=8 fwd");
        CHECK(sc_engine_state_truncate(vk, 4U) == 0 && sc_engine_pos(vk) == 4U, "M=8 ckpt truncate to 4");
        CHECK(sc_engine_forward(vk, &m12_toks[4], 1U, m12_re, NULL) == 0, "M=8 post-ckpt fwd");
        CHECK(max_abs_err(m1_ref[4], m12_re, SYNTH_VOCAB) == 0.0f, "M=8 rollback not bit-exact");
        sc_engine_reset_state(vk);
        int32_t r12_ids[12];
        float   r12_reg[12];
        CHECK(sc_engine_forward_greedy_regret(vk, m12_toks, 12U, r12_ids, r12_reg) == 0, "m12 greedy_regret");
        for (uint32_t t = 0U; t < 12U; ++t) {
            int32_t top1 = argmax_f32(m1_ref[t], SYNTH_VOCAB);
            CHECK(r12_ids[t] == top1, "m12 regret top1 mismatch t=%u", t);
            if (t + 1U < 12U) {
                float exp_r = m1_ref[t][top1] - m1_ref[t][m12_toks[t + 1U]];
                if (exp_r < 0.0f) exp_r = 0.0f;
                CHECK(fabsf(r12_reg[t] - exp_r) < 1e-4f, "m12 regret diff t=%u: got=%.6f exp=%.6f", t, r12_reg[t], exp_r);
            }
        }
        printf("      [3c] P4-3 M=12 Top-3 (36/36) + P4-4 M=12 regret + M=8 ckpt/ckpt0 rollback bit-exact (diff=0.00e+00)\n");
    }

    /* 3d. DDTree M=6 Forked-Tree Exact Parity vs Sequential M=1 (incl. non-contiguous branch commit) */
    {
        const int32_t pfx[3] = { 11, 23, 37 };
        const int32_t cont[2] = { 101, 109 };
        sc_df2_tree_t tr;
        memset(&tr, 0, sizeof(tr));
        tr.n_nodes = 6U;
        const int32_t t_toks[6]  = { 41, 53, 67, 79, 83, 97 };
        const int32_t pars[6]  = { -1, 0, 1, 0, 3, 2 };
        const uint32_t deps[6] = { 0U, 1U, 2U, 1U, 2U, 3U };
        const uint8_t msks[6]  = { 0x01U, 0x03U, 0x07U, 0x09U, 0x19U, 0x27U };
        memcpy(tr.tokens, t_toks, sizeof(t_toks));
        memcpy(tr.parents, pars, sizeof(pars));
        memcpy(tr.depths, deps, sizeof(deps));
        memcpy(tr.anc_mask, msks, sizeof(msks));

        int32_t ref_top3[6][3];
        float   ref_cont[2][SYNTH_VOCAB];
        for (uint32_t u = 0U; u < 6U; ++u) {
            int32_t seq[4];
            uint32_t len = 0U;
            int32_t cur = (int32_t)u;
            while (cur >= 0) { seq[len++] = tr.tokens[cur]; cur = tr.parents[cur]; }
            sc_engine_reset_state(vk);
            for (uint32_t i = 0U; i < 3U; ++i) CHECK(sc_engine_forward(vk, &pfx[i], 1U, NULL, NULL) == 0, "ddt ref pfx");
            for (uint32_t i = len; i > 0U; --i) {
                CHECK(sc_engine_forward_greedy_top3(vk, &seq[i - 1U], 1U, ref_top3[u]) == 0, "ddt ref node");
            }
            if (u == 4U) {
                for (uint32_t c = 0U; c < 2U; ++c) {
                    CHECK(sc_engine_forward(vk, &cont[c], 1U, ref_cont[c], NULL) == 0, "ddt ref cont");
                }
            }
        }

        sc_engine_reset_state(vk);
        for (uint32_t i = 0U; i < 3U; ++i) CHECK(sc_engine_forward(vk, &pfx[i], 1U, NULL, NULL) == 0, "ddt pfx");
        int32_t tr_top3[18];
        memset(tr_top3, 0, sizeof(tr_top3));
        CHECK(sc_engine_forward_tree_greedy_top3(vk, &tr, tr_top3) == 0, "ddt tree fwd");
        for (uint32_t u = 0U; u < 6U; ++u) {
            for (uint32_t k = 0U; k < 3U; ++k) {
                CHECK(tr_top3[u * 3U + k] == ref_top3[u][k],
                      "ddt top3 mismatch node=%u r=%u: got=%d exp=%d", u, k, tr_top3[u * 3U + k], ref_top3[u][k]);
            }
        }
        const uint32_t path_b[3] = { 0U, 3U, 4U };
        CHECK(sc_engine_commit_tree_path(vk, &tr, 3U, path_b, 3U) == 0 && sc_engine_pos(vk) == 6U, "ddt commit branch");
        float got_cont[2][SYNTH_VOCAB];
        float max_cd = 0.0f;
        for (uint32_t c = 0U; c < 2U; ++c) {
            CHECK(sc_engine_forward(vk, &cont[c], 1U, got_cont[c], NULL) == 0, "ddt got cont");
            float d = max_abs_err(ref_cont[c], got_cont[c], SYNTH_VOCAB);
            if (d > max_cd) max_cd = d;
        }
        CHECK(max_cd == 0.0f, "ddt branch commit cont diff=%.3e", max_cd);
        printf("      [3d] DDTree M=6 forked-tree top3 (18/18) + branch [0,3,4] commit cont EXACT (diff=0.00e+00)\n");
    }

    /* 3e. MoE-Spec anchor exactness: m == 0 logits bit-exact against budget = 0 */
    {
        sc_engine_config_t ms_cfg = cfg;
        ms_cfg.moe_spec_budget = 4U;
        sc_engine_t *vk_ms = NULL;
        CHECK(sc_engine_create(&vk_ms, &ms_cfg, err, sizeof(err)) == 0, "vk_ms create failed: %s", err);
        float lg_base[6 * SYNTH_VOCAB], lg_ms[6 * SYNTH_VOCAB];
        sc_engine_reset_state(vk);
        sc_engine_reset_state(vk_ms);
        CHECK(sc_engine_forward(vk,    toks, 6U, lg_base, NULL) == 0, "ms base fwd");
        CHECK(sc_engine_forward(vk_ms, toks, 6U, lg_ms,   NULL) == 0, "ms cap fwd");
        float d0 = max_abs_err(lg_base, lg_ms, SYNTH_VOCAB);
        sc_engine_telemetry_t tm_ms;
        sc_engine_get_telemetry(vk_ms, &tm_ms);
        CHECK(d0 == 0.0f, "moe_spec_budget=4 altered anchor m=0 logits: diff=%.3e", d0);
        CHECK(tm_ms.vk_validation_errors == 0U && tm_ms.vk_validation_warnings == 0U,
              "vk_ms validation err=%u warn=%u", tm_ms.vk_validation_errors, tm_ms.vk_validation_warnings);
        sc_engine_destroy(vk_ms);
        printf("      [3e] MoE-Spec budget=4 anchor m=0 logits EXACT (diff=0.00e+00, val=0/0)\n");
    }

    /* 4. Phase 6 --prefetch-markov Lossless Parity (2 passes so Markov learns cnt>=2 & actually prefetches!) */
    sc_engine_config_t mk_cfg = cfg;
    mk_cfg.prefetch_markov = true;
    CHECK(sc_engine_create(&vk_mk, &mk_cfg, err, sizeof(err)) == 0, "vk_mk create failed: %s", err);
    float mk_max_diff = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass > 0) sc_engine_reset_state(vk_mk);
        for (uint32_t t = 0; t < 10U; ++t) {
            float lg[SYNTH_VOCAB];
            CHECK(sc_engine_forward(vk_mk, &toks[t], 1U, lg, NULL) == 0, "vk_mk fwd p=%d t=%u", pass, t);
            float d = max_abs_err(vk_lg[t], lg, SYNTH_VOCAB);
            if (d > mk_max_diff) mk_max_diff = d;
            CHECK(d < 1e-5f && argmax_f32(vk_lg[t], SYNTH_VOCAB) == argmax_f32(lg, SYNTH_VOCAB),
                  "prefetch-markov drift at p=%d t=%u: diff=%.6e", pass, t, d);
        }
    }
    sc_engine_telemetry_t tm;
    sc_engine_get_telemetry(vk_mk, &tm);
    CHECK(tm.vk_validation_errors == 0U && tm.vk_validation_warnings == 0U,
          "vk_mk validation err=%u warn=%u", tm.vk_validation_errors, tm.vk_validation_warnings);
    printf("PASS [4/5]: --prefetch-markov lossless parity (max_diff=%.2e, pf_hits=%llu/%llu)\n",
           mk_max_diff, (unsigned long long)tm.markov_prefetch_hits,
           (unsigned long long)tm.markov_prefetch_submitted);

    /* 5. Check Vulkan Validation (0 errors / 0 warnings) & Telemetry */
    sc_engine_telemetry_t tel;
    sc_engine_get_telemetry(vk, &tel);
    sc_engine_print_telemetry(vk, stdout);
    CHECK(tel.vk_validation_errors == 0U && tel.vk_validation_warnings == 0U,
          "Vulkan validation non-zero: errors=%u warnings=%u",
          tel.vk_validation_errors, tel.vk_validation_warnings);
    CHECK(tel.total_mem_gb <= 10.0, "memory ceiling exceeded: %.2f GB", tel.total_mem_gb);
    printf("PASS [5/5]: Vulkan Validation 0 errors / 0 warnings | Memory %.3f GB <= 10.0 GB\n", tel.total_mem_gb);

#ifdef SCORIA_HAS_REQUANT
    /* Bonus check: --backbone-hybrid-q4 end-to-end on synthetic GGUF */
    {
        sc_engine_config_t hcfg = cfg;
        hcfg.backbone_hybrid_q4 = true;
        sc_engine_t *vkh = NULL;
        CHECK(sc_engine_create(&vkh, &hcfg, err, sizeof(err)) == 0, "hybrid-q4 create failed: %s", err);
        float hlg[SYNTH_VOCAB];
        CHECK(sc_engine_forward(vkh, toks, 1U, hlg, NULL) == 0, "hybrid-q4 fwd failed");
        double hc = cosine_sim(cpu_lg[0], hlg, SYNTH_VOCAB);
        sc_engine_telemetry_t htel;
        sc_engine_get_telemetry(vkh, &htel);
        CHECK(htel.backbone_mib < tel.backbone_mib && hc > 0.99 && htel.vk_validation_errors == 0U,
              "hybrid-q4 check failed: cos=%.4f bb=%.1f vs %.1f val=%u",
              hc, htel.backbone_mib, tel.backbone_mib, htel.vk_validation_errors);
        printf("PASS [Bonus]: --backbone-hybrid-q4 (%.1f MiB -> %.1f MiB in %.1f ms, cos=%.5f, val=0)\n",
               tel.backbone_mib, htel.backbone_mib, htel.requant_ms, hc);
        /* Also verify P=20 hybrid-q4 batched prefill is bit-exact vs M=1 hybrid-q4! */
        int32_t p20[20];
        for (uint32_t k = 0U; k < 20U; ++k) p20[k] = toks[k % 10U];
        sc_engine_reset_state(vkh);
        float h_m1[SYNTH_VOCAB], h_p20[SYNTH_VOCAB];
        for (uint32_t k = 0U; k < 20U; ++k) {
            CHECK(sc_engine_forward(vkh, &p20[k], 1U, (k == 19U) ? h_m1 : NULL, NULL) == 0, "hybrid M=1 k=%u", k);
        }
        sc_engine_reset_state(vkh);
        CHECK(sc_engine_prefill(vkh, p20, 20U, h_p20, NULL) == 0, "hybrid prefill P=20");
        float hp_diff = max_abs_err(h_m1, h_p20, SYNTH_VOCAB);
        printf("      [Bonus-PF] Hybrid-Q4 P=20 prefill vs M=1 GPU: max_diff=%.2e\n", hp_diff);
        CHECK(hp_diff < 1e-5f, "Hybrid-Q4 P=20 prefill MISMATCH vs M=1: max_diff=%.6e", hp_diff);

        /* P4-4: verify fused Q4_K lm_head_argmax_q4k M=4 greedy regret extraction vs full logits */
        float q4_lg[4][SYNTH_VOCAB];
        sc_engine_reset_state(vkh);
        CHECK(sc_engine_forward(vkh, toks, 4U, &q4_lg[0][0], NULL) == 0, "hybrid M=4 full logits");
        sc_engine_reset_state(vkh);
        int32_t q4_ids[4];
        float   q4_reg[4];
        CHECK(sc_engine_forward_greedy_regret(vkh, toks, 4U, q4_ids, q4_reg) == 0, "hybrid M=4 greedy_regret");
        for (uint32_t t = 0U; t < 4U; ++t) {
            int32_t top1 = argmax_f32(q4_lg[t], SYNTH_VOCAB);
            CHECK(q4_ids[t] == top1, "hybrid M=4 regret top1 mismatch t=%u", t);
            if (t + 1U < 4U) {
                float exp_r = q4_lg[t][top1] - q4_lg[t][toks[t + 1U]];
                if (exp_r < 0.0f) exp_r = 0.0f;
                CHECK(fabsf(q4_reg[t] - exp_r) < 1e-4f, "hybrid M=4 regret diff t=%u: got=%.6f exp=%.6f", t, q4_reg[t], exp_r);
            }
        }
        sc_engine_get_telemetry(vkh, &htel);
        CHECK(htel.vk_validation_errors == 0U && htel.vk_validation_warnings == 0U,
              "hybrid-q4 validation after regret err=%u warn=%u",
              htel.vk_validation_errors, htel.vk_validation_warnings);
        printf("      [Bonus-ASD] Hybrid-Q4 M=4 lm_head_argmax_q4k regret exact (<1e-4, val=0/0)\n");
        /* P8-1: verify fused lm_head_topk_q4k (Q4_K M=1..4, MTP j=0..1) + mode0/1 (Q4_K M=6, Q8_0 M=1..4,6) */
        for (uint32_t tkm = 1U; tkm <= 4U; ++tkm) {
            CHECK(p81_check_engine_topk(vkh, "Q4_K-fused", toks, tkm) == 0, "P8-1 Q4_K M=%u", tkm);
        }
        CHECK(p81_check_engine_topk(vkh, "Q4_K-M6", toks, 6U) == 0, "P8-1 Q4_K M=6");
        CHECK(p81_check_engine_topk(vk, "Q8_0-M1", toks, 1U) == 0, "P8-1 Q8_0 M=1");
        CHECK(p81_check_engine_topk(vk, "Q8_0-M4", toks, 4U) == 0, "P8-1 Q8_0 M=4");
        CHECK(p81_check_engine_topk(vk, "Q8_0-M6", toks, 6U) == 0, "P8-1 Q8_0 M=6");
        sc_engine_get_telemetry(vkh, &htel);
        CHECK(htel.vk_validation_errors == 0U && htel.vk_validation_warnings == 0U,
              "P8-1 hybrid-q4 validation err=%u warn=%u",
              htel.vk_validation_errors, htel.vk_validation_warnings);
        sc_engine_get_telemetry(vk, &tel);
        CHECK(tel.vk_validation_errors == 0U && tel.vk_validation_warnings == 0U,
              "P8-1 q8_0 validation err=%u warn=%u",
              tel.vk_validation_errors, tel.vk_validation_warnings);
        sc_engine_destroy(vkh);
    }
#endif

    /* P8-2: Verify idx_raw 1024-tok ring wrap + borrowable KV chunks (8k -> 12k -> 16k) vs upfront KV */
    {
        const uint32_t TEST_CTX   = 16384U;
        const uint32_t PROBE_POS[4] = { 1028U, 4100U, 8196U, 12292U };
        int32_t *seq = (int32_t *)malloc((size_t)12300U * sizeof(int32_t));
        float (*ref_lg)[SYNTH_VOCAB] = (float (*)[SYNTH_VOCAB])calloc(4U, sizeof(*ref_lg));
        float (*got_lg)[SYNTH_VOCAB] = (float (*)[SYNTH_VOCAB])calloc(4U, sizeof(*got_lg));
        float *tmp_lg = (float *)calloc(SYNTH_VOCAB, sizeof(float));
        CHECK(seq && ref_lg && got_lg && tmp_lg, "P8-2 alloc");
        for (uint32_t i = 0U; i < 12300U; ++i) seq[i] = (int32_t)(1U + ((i * 37U + 13U) % (SYNTH_VOCAB - 2U)));

        sc_engine_config_t cb = sc_engine_default_config();
        cb.shard1_path       = s1_path;
        cb.shard2_path       = s2_path;
        cb.max_ctx           = TEST_CTX;
        cb.kv_f16            = false;
        cb.enable_validation = validate;
        cb.max_cache_mib     = 256.0; /* borrowable KV enabled: 8k init + 2 borrowed chunks -> 16k */

        sc_engine_config_t cu = cb;
        cu.max_cache_mib     = 128.0; /* tiny_kv_test: upfront all 4 KV chunks (0 borrows) */

        sc_engine_t *eb = NULL, *eu = NULL;
        CHECK(sc_engine_create(&eb, &cb, err, sizeof(err)) == 0, "P8-2 borrow engine: %s", err);
        CHECK(sc_engine_create(&eu, &cu, err, sizeof(err)) == 0, "P8-2 upfront engine: %s", err);

        for (int pass = 0; pass < 3; ++pass) {
            sc_engine_t *e = (pass == 0) ? eu : eb;
            float (*dst)[SYNTH_VOCAB] = (pass == 0) ? ref_lg : got_lg;
            if (pass == 2) sc_engine_reset_state(eb); /* return borrowed chunks & re-grow */
            uint32_t cur = 0U;
            for (int p = 0; p < 4; ++p) {
                uint32_t target = PROBE_POS[p];
                /* On pass 0 use P=512 chunks; on pass 1/2 split awkwardly across 1024 to force ring wrap mid-dispatch */
                while (cur < target) {
                    uint32_t rem = target - cur;
                    uint32_t step = (pass == 0) ? (rem > 512U ? 512U : rem)
                                                : ((cur < 1000U && cur + 512U > 1000U) ? (1000U - cur)
                                                  : (cur == 1000U ? 64U : (rem > 512U ? 512U : rem)));
                    if (step > rem) step = rem;
                    if (cur + step == target && step > 1U) {
                        CHECK(sc_engine_prefill(e, seq + cur, step - 1U, NULL, NULL) == 0, "P8-2 pf pass=%d", pass);
                        cur += step - 1U;
                    } else if (cur + step == target) {
                        CHECK(sc_engine_forward(e, seq + cur, 1U, dst[p], NULL) == 0, "P8-2 probe pass=%d p=%d", pass, p);
                        cur += 1U;
                    } else {
                        CHECK(sc_engine_prefill(e, seq + cur, step, NULL, NULL) == 0, "P8-2 pf2 pass=%d", pass);
                        cur += step;
                    }
                }
            }
            if (pass >= 1) {
                for (int p = 0; p < 4; ++p) {
                    float d = max_abs_err(ref_lg[p], got_lg[p], SYNTH_VOCAB);
                    double c = cosine_sim(ref_lg[p], got_lg[p], SYNTH_VOCAB);
                    CHECK(d < 1e-3f && c > 0.99995, "P8-2 pass=%d pos=%u diff=%.6e cos=%.7f", pass, PROBE_POS[p], d, c);
                }
            }
        }
        sc_engine_telemetry_t tb, tu;
        sc_engine_get_telemetry(eb, &tb);
        sc_engine_get_telemetry(eu, &tu);
        CHECK(tb.vk_validation_errors == 0U && tb.vk_validation_warnings == 0U,
              "P8-2 borrow vk_val=%u/%u", tb.vk_validation_errors, tb.vk_validation_warnings);
        CHECK(tu.vk_validation_errors == 0U && tu.vk_validation_warnings == 0U,
              "P8-2 upfront vk_val=%u/%u", tu.vk_validation_errors, tu.vk_validation_warnings);
        printf("PASS [P8-2]: idx_raw ring wrap (1024) + borrowable KV (8k->12k->16k) + reset/re-grow exact (val=0/0)\n");
        sc_engine_destroy(eb);
        sc_engine_destroy(eu);
        free(seq); free(ref_lg); free(got_lg); free(tmp_lg);
    }

    /* P8-6: Verify single-chunk P=1024 & P=2048 prefill (SC_PF_MAX_CONC=64, Bank1/T2 overlap, PLE sort/dedup) */
    {
        const uint32_t N_TOK = 2048U;
        const uint32_t HALF  = 1024U;
        int32_t *seq    = (int32_t *)malloc((size_t)N_TOK * sizeof(int32_t));
        float   *ref_lg = (float *)calloc(SYNTH_VOCAB, sizeof(float));
        float   *got_lg = (float *)calloc(SYNTH_VOCAB, sizeof(float));
        float   *got_f  = (float *)calloc(SYNTH_VOCAB, sizeof(float));
        float   *got512 = (float *)calloc(SYNTH_VOCAB, sizeof(float));
        float   *got2k  = (float *)calloc(SYNTH_VOCAB, sizeof(float));
        float   *ref2k  = (float *)calloc(SYNTH_VOCAB, sizeof(float));
        CHECK(seq && ref_lg && got_lg && got_f && got512 && got2k && ref2k, "P8-6 alloc");
        /* Mix repeating n-grams (exercises PLE sort/dedup) with varied tokens (exercises Bank0/1 + T2 + GPU hits) */
        for (uint32_t i = 0U; i < N_TOK; ++i) {
            seq[i] = (i % 17U < 5U) ? (int32_t)(1U + (i % 5U))
                                    : (int32_t)(1U + ((i * 53U + 7U) % (SYNTH_VOCAB - 2U)));
        }

        sc_engine_config_t cp = sc_engine_default_config();
        cp.shard1_path       = s1_path;
        cp.shard2_path       = s2_path;
        cp.max_ctx           = 4096U;
        cp.kv_f16            = false;
        cp.enable_validation = validate;
        cp.max_cache_mib     = 64.0;

        sc_engine_t *ep = NULL;
        CHECK(sc_engine_create(&ep, &cp, err, sizeof(err)) == 0, "P8-6 engine: %s", err);

        /* Reference: M=1 token-by-token (first 1024) */
        for (uint32_t i = 0U; i < HALF; ++i) {
            CHECK(sc_engine_forward(ep, &seq[i], 1U, (i + 1U == HALF) ? ref_lg : NULL, NULL) == 0,
                  "P8-6 M=1 ref i=%u", i);
        }

        /* Single-chunk P=1024 vs 2x P=512 vs M=1 */
        sc_engine_reset_state(ep);
        CHECK(sc_engine_prefill(ep, seq, HALF, got_lg, NULL) == 0, "P8-6 prefill P=1024");
        float  d1024 = max_abs_err(ref_lg, got_lg, SYNTH_VOCAB);
        double c1024 = cosine_sim(ref_lg, got_lg, SYNTH_VOCAB);

        sc_engine_reset_state(ep);
        CHECK(sc_engine_prefill(ep, seq, 512U, NULL, NULL) == 0, "P8-6 pf 512a");
        CHECK(sc_engine_prefill(ep, seq + 512U, 512U, got512, NULL) == 0, "P8-6 pf 512b");
        float d512_vs_m1   = max_abs_err(ref_lg, got512, SYNTH_VOCAB);
        float d1024_vs_512 = max_abs_err(got512, got_lg, SYNTH_VOCAB);

        sc_engine_reset_state(ep);
        CHECK(sc_engine_prefill(ep, seq, HALF - 1U, NULL, NULL) == 0, "P8-6 prefill P=1023");
        CHECK(sc_engine_forward(ep, &seq[HALF - 1U], 1U, got_f, NULL) == 0, "P8-6 tail M=1");
        float d1023        = max_abs_err(ref_lg, got_f, SYNTH_VOCAB);
        float d1023_vs_512 = max_abs_err(got512, got_f, SYNTH_VOCAB);

        /* Single-chunk P=2048 vs 4x P=512 */
        sc_engine_reset_state(ep);
        for (uint32_t c = 0U; c < N_TOK; c += 512U) {
            CHECK(sc_engine_prefill(ep, seq + c, 512U, (c + 512U == N_TOK) ? ref2k : NULL, NULL) == 0, "P8-6 4x512");
        }
        sc_engine_reset_state(ep);
        CHECK(sc_engine_prefill(ep, seq, N_TOK, got2k, NULL) == 0, "P8-6 prefill P=2048");
        float d2048_vs_512 = max_abs_err(ref2k, got2k, SYNTH_VOCAB);

        int32_t am_m1   = argmax_f32(ref_lg, SYNTH_VOCAB);
        int32_t am_1024 = argmax_f32(got_lg, SYNTH_VOCAB);
        int32_t am_1023 = argmax_f32(got_f,  SYNTH_VOCAB);
        CHECK(d1024_vs_512 < 1e-4f, "P8-6 P=1024 vs 2x512 max_diff=%.6e (>=1e-4)", d1024_vs_512);
        CHECK(d1023_vs_512 < 1e-3f, "P8-6 P=1023+1 vs 2x512 max_diff=%.6e (>=1e-3)", d1023_vs_512);
        CHECK(d2048_vs_512 < 1e-4f, "P8-6 P=2048 vs 4x512 max_diff=%.6e (>=1e-4)", d2048_vs_512);
        CHECK(c1024 > 0.99995 && d1024 <= d512_vs_m1 + 1e-5f,
              "P8-6 P=1024 vs M=1 drift d1024=%.3e d512=%.3e cos=%.7f", d1024, d512_vs_m1, c1024);
        CHECK(am_1024 == am_m1 && am_1023 == am_m1,
              "P8-6 argmax mismatch m1=%d p1024=%d p1023=%d", am_m1, am_1024, am_1023);

        sc_engine_telemetry_t tp;
        sc_engine_get_telemetry(ep, &tp);
        CHECK(tp.vk_validation_errors == 0U && tp.vk_validation_warnings == 0U,
              "P8-6 vk_val=%u/%u", tp.vk_validation_errors, tp.vk_validation_warnings);
        printf("PASS [P8-6]: P=1024/2048 vs 512 (d1k=%.2e, d2k=%.2e, d1023=%.2e) | vs M=1 (d=%.2e, d1023=%.2e, cos=%.7f, argmax=%d), PLE sort/dedup, val=0/0\n",
               d1024_vs_512, d2048_vs_512, d1023_vs_512, d1024, d1023, c1024, am_1024);

        /* P8-7C: Persistent full-state prefix cache save / reset / restore parity + negative checks */
        const char *pfx_path = "scoria_test_p87.pfx";
        float *p87_ref = (float *)malloc(SYNTH_VOCAB * sizeof(float));
        float *p87_got = (float *)malloc(SYNTH_VOCAB * sizeof(float));
        CHECK(p87_ref && p87_got, "P8-7C alloc");
        sc_engine_reset_state(ep);
        CHECK(sc_engine_prefill(ep, seq, 530U, NULL, NULL) == 0, "P8-7C save prefill");
        CHECK(sc_engine_prefix_save_file(ep, pfx_path) == 0, "P8-7C save");
        CHECK(sc_engine_prefill(ep, seq + 530U, 10U, p87_ref, NULL) == 0, "P8-7C uncached suffix");

        /* Negative check 1: mismatched prefix must reject without restoring */
        int32_t bad_tok = seq[17] ^ 1;
        int32_t saved_t = seq[17];
        seq[17] = bad_tok;
        uint32_t rpos = 999U;
        sc_engine_reset_state(ep);
        CHECK(sc_engine_prefix_load_file(ep, pfx_path, seq, 540U, &rpos) == 1 && rpos == 0U,
              "P8-7C mismatch reject");
        seq[17] = saved_t;

        /* Positive check: exact restore after reset matches uncached suffix (< 1e-4, expecting 0.0) */
        CHECK(sc_engine_prefix_load_file(ep, pfx_path, seq, 540U, &rpos) == 0 && rpos == 530U,
              "P8-7C load");
        CHECK(sc_engine_prefill(ep, seq + 530U, 10U, p87_got, NULL) == 0, "P8-7C restored suffix");
        float d_pfx = max_abs_err(p87_ref, p87_got, SYNTH_VOCAB);
        CHECK(d_pfx < 1e-4f, "P8-7C restore diff=%.6e (>=1e-4)", d_pfx);

        /* Negative check 2: corrupted byte fails checksum */
        FILE *cfp = fopen(pfx_path, "r+b");
        CHECK(cfp != NULL, "P8-7C corrupt open");
        fseek(cfp, -1, SEEK_END);
        int cb = fgetc(cfp);
        fseek(cfp, -1, SEEK_END);
        fputc(cb ^ 0xFF, cfp);
        fclose(cfp);
        sc_engine_reset_state(ep);
        CHECK(sc_engine_prefix_load_file(ep, pfx_path, seq, 540U, &rpos) < 0 && sc_engine_pos(ep) == 0U,
              "P8-7C corrupt reject");
        DeleteFileA(pfx_path);
        /* INF-3: Multi-checkpoint rolling LPM + corrupt fallback (exact bit-for-bit) */
        {
            const char *b_base = "scoria_test_inf3.pfx";
            const char *b0 = "scoria_test_inf3.pfx.b0";
            const char *b1 = "scoria_test_inf3.pfx.b1";
            sc_engine_reset_state(ep);
            CHECK(sc_engine_prefill(ep, seq, 200U, NULL, NULL) == 0 &&
                  sc_engine_prefix_save_file(ep, b0) == 0, "INF-3 save b0");
            CHECK(sc_engine_prefill(ep, seq + 200U, 200U, NULL, NULL) == 0 &&
                  sc_engine_prefix_save_file(ep, b1) == 0, "INF-3 save b1");
            CHECK(sc_engine_prefill(ep, seq + 400U, 130U, NULL, NULL) == 0 &&
                  sc_engine_prefix_save_file(ep, b_base) == 0, "INF-3 save base");
            /* Case 1: edit token at 420 -> LPM skips base(530), hits b1(400) exact! */
            int32_t saved_420 = seq[420];
            seq[420] = saved_420 ^ 3;
            uint32_t br = 0U;
            sc_engine_reset_state(ep);
            CHECK(sc_engine_prefix_load_best(ep, b_base, seq, 540U, 0U, &br) == 0 && br == 400U,
                  "INF-3 edit fallback expected 400 got %u", br);
            seq[420] = saved_420;
            /* Case 2: min_pos=450 skips b1(400), loads base(530) -> exact parity vs uncached! */
            sc_engine_reset_state(ep);
            CHECK(sc_engine_prefix_load_best(ep, b_base, seq, 540U, 450U, &br) == 0 && br == 530U,
                  "INF-3 min_pos expected 530 got %u", br);
            CHECK(sc_engine_prefill(ep, seq + 530U, 10U, p87_got, NULL) == 0, "INF-3 suffix");
            float d_inf3 = max_abs_err(p87_ref, p87_got, SYNTH_VOCAB);
            CHECK(d_inf3 < 1e-3f && cosine_sim(p87_ref, p87_got, SYNTH_VOCAB) > 0.99995, "INF-3 diff=%.6e", d_inf3);
            /* Case 3: corrupt b1 + edit at 420 -> skips corrupt b1, cleanly falls back to b0(200)! */
            FILE *bfp = fopen(b1, "r+b");
            CHECK(bfp != NULL, "INF-3 corrupt open");
            fseek(bfp, -1, SEEK_END); int bb = fgetc(bfp); fseek(bfp, -1, SEEK_END); fputc(bb ^ 0xFF, bfp); fclose(bfp);
            seq[420] = saved_420 ^ 3;
            sc_engine_reset_state(ep);
            CHECK(sc_engine_prefix_load_best(ep, b_base, seq, 540U, 0U, &br) == 0 && br == 200U,
                  "INF-3 corrupt fallback expected 200 got %u", br);
            seq[420] = saved_420;
            DeleteFileA(b_base); DeleteFileA(b0); DeleteFileA(b1);
            printf("PASS [INF-3]: rolling LPM (edit->400, min_pos->530 diff=%.2e, corrupt->200)\n", d_inf3);
        }
        free(p87_ref); free(p87_got);

        sc_engine_get_telemetry(ep, &tp);
        CHECK(tp.vk_validation_errors == 0U && tp.vk_validation_warnings == 0U,
              "P8-7C vk_val=%u/%u", tp.vk_validation_errors, tp.vk_validation_warnings);
        printf("PASS [P8-7C]: prefix save/reset/restore (pos=530+10, diff=%.2e), mismatch+corrupt rejected, val=0/0\n",
               d_pfx);

        sc_engine_destroy(ep);
        free(seq); free(ref_lg); free(got_lg); free(got_f); free(got512); free(got2k); free(ref2k);
    }

    /* Track 6: Lossless Burst Speculative Editing (K=64 fast DeltaNet+PLE replay + K=128 chunked LM + fallback) */
    {
        sc_engine_config_t bcfg = sc_engine_default_config();
        bcfg.shard1_path       = s1_path;
        bcfg.shard2_path       = s2_path;
        bcfg.max_ctx           = 512U;
        bcfg.kv_f16            = false;
        bcfg.enable_validation = validate;
        bcfg.max_cache_mib     = 64.0;
        bcfg.max_ckpt_slots    = 8;
        sc_engine_t *eb = NULL;
        CHECK(sc_engine_create(&eb, &bcfg, err, sizeof(err)) == 0, "Track6 engine create failed: %s", err);

        const uint32_t pref_len = 24U;
        int32_t pref_toks[24];
        for (uint32_t i = 0U; i < pref_len; ++i) pref_toks[i] = (int32_t)((i * 19U + 7U) % SYNTH_VOCAB);

        /* Build exact prefill-path greedy sequence (validate=false for speed, then verify all cases under validate) */
        const uint32_t total_gt = 130U;
        int32_t gt_toks[130];
        float *lg_tmp  = (float *)malloc((size_t)SYNTH_VOCAB * sizeof(float));
        float *lg_ref  = (float *)malloc((size_t)SYNTH_VOCAB * sizeof(float));
        float *h_tmp   = (float *)malloc((size_t)SC_HC_WIDTH * sizeof(float));
        float *h_ref   = (float *)malloc((size_t)SC_HC_WIDTH * sizeof(float));
        float *pf_all  = (float *)malloc((size_t)total_gt * (size_t)SYNTH_VOCAB * sizeof(float));
        CHECK(lg_tmp && lg_ref && h_tmp && h_ref && pf_all, "Track6 OOM");

        sc_engine_config_t gcfg = bcfg;
        gcfg.enable_validation = false;
        sc_engine_t *eg = NULL;
        CHECK(sc_engine_create(&eg, &gcfg, err, sizeof(err)) == 0, "Track6 gen engine failed: %s", err);
        sc_engine_reset_state(eg);
        CHECK(sc_engine_prefill(eg, pref_toks, pref_len, lg_tmp, NULL) == 0, "Track6 gt prefill");
        gt_toks[0] = argmax_f32(lg_tmp, SYNTH_VOCAB);
        int32_t seq_all[24 + 130];
        memcpy(seq_all, pref_toks, pref_len * sizeof(int32_t));
        for (uint32_t i = 0U; i + 1U < total_gt; ++i) {
            seq_all[pref_len + i] = gt_toks[i];
            t6_ev_ctx_t ev = { pref_len + i, 1U, pf_all };
            CHECK(sc_engine_eval_logits(eg, seq_all, pref_len + i + 1U, t6_logits_cb, &ev) == 0,
                  "Track6 gen eval %u", i);
            gt_toks[i + 1U] = argmax_f32(pf_all, SYNTH_VOCAB);
        }
        /* Confirm final single-pass eval_logits agrees across all 129 rows */
        for (uint32_t i = 0U; i < total_gt; ++i) seq_all[pref_len + i] = gt_toks[i];
        t6_ev_ctx_t ev_full = { pref_len, 129U, pf_all };
        for (int pass = 0; pass < 16; ++pass) {
            CHECK(sc_engine_eval_logits(eg, seq_all, pref_len + 129U, t6_logits_cb, &ev_full) == 0,
                  "Track6 align eval");
            bool ch = false;
            for (uint32_t j = 0U; j < 129U; ++j) {
                int32_t pg = argmax_f32(pf_all + (size_t)j * SYNTH_VOCAB, SYNTH_VOCAB);
                if (pg != gt_toks[j + 1U]) {
                    gt_toks[j + 1U] = pg;
                    seq_all[pref_len + j + 1U] = pg;
                    ch = true;
                    break;
                }
            }
            if (!ch) break;
        }
        sc_engine_destroy(eg);
        free(pf_all);

        const uint32_t test_k[]   = { 64U, 64U, 64U, 64U, 64U, 64U, 128U };
        const int32_t  test_rej[] = { 0,   1,   15,  33,  63,  64,  100  };
        float max_ld = 0.0f, max_hd = 0.0f;
        for (size_t ci = 0U; ci < sizeof(test_k) / sizeof(test_k[0]); ++ci) {
            const uint32_t K = test_k[ci];
            const int32_t rej = test_rej[ci];
            int32_t batch[129];
            for (uint32_t j = 0U; j <= K; ++j) batch[j] = gt_toks[j];
            if (rej < (int32_t)K) batch[rej + 1] = (batch[rej + 1] + 1) % SYNTH_VOCAB;

            sc_engine_reset_state(eb);
            CHECK(sc_engine_prefill(eb, pref_toks, pref_len, NULL, NULL) == 0, "Track6 case %zu prefill", ci);
            uint32_t acc = 0U;
            int32_t  nxt = -1;
            CHECK(sc_engine_burst_verify(eb, batch, K + 1U, NULL, NULL, NULL, NULL, h_tmp, &acc, &nxt) == 0,
                  "Track6 burst_verify case %zu (K=%u rej=%d)", ci, K, rej);
            CHECK(acc == (uint32_t)rej, "Track6 case %zu acc=%u != rej=%d", ci, acc, rej);
            CHECK(nxt == gt_toks[acc + 1U], "Track6 case %zu nxt=%d != gt=%d", ci, nxt, gt_toks[acc + 1U]);
            CHECK(sc_engine_pos(eb) == pref_len + acc + 1U, "Track6 case %zu pos mismatch", ci);

            /* Advance 1 more token post-burst to verify exact DeltaNet+Conv+PLE+QSA state */
            CHECK(sc_engine_forward(eb, &nxt, 1U, lg_tmp, h_tmp) == 0, "Track6 post-burst fwd %zu", ci);

            sc_engine_reset_state(eb);
            CHECK(sc_engine_prefill(eb, pref_toks, pref_len, NULL, NULL) == 0, "Track6 ref prefill %zu", ci);
            CHECK(sc_engine_prefill(eb, gt_toks, acc + 1U, NULL, NULL) == 0, "Track6 ref cont %zu", ci);
            CHECK(sc_engine_forward(eb, &nxt, 1U, lg_ref, h_ref) == 0, "Track6 ref fwd %zu", ci);

            float ld = max_abs_err(lg_ref, lg_tmp, SYNTH_VOCAB);
            float hd = max_abs_err(h_ref, h_tmp, SC_HC_WIDTH);
            if (ld > max_ld) max_ld = ld;
            if (hd > max_hd) max_hd = hd;
            CHECK(ld < 1e-4f && hd < 1e-4f && argmax_f32(lg_ref, SYNTH_VOCAB) == argmax_f32(lg_tmp, SYNTH_VOCAB),
                  "Track6 case %zu (K=%u rej=%d) state mismatch: ld=%.3e hd=%.3e", ci, K, rej, ld, hd);
        }

        sc_engine_telemetry_t tb;
        sc_engine_get_telemetry(eb, &tb);
        CHECK(tb.vk_validation_errors == 0U && tb.vk_validation_warnings == 0U,
              "Track6 vk_val=%u/%u", tb.vk_validation_errors, tb.vk_validation_warnings);
        printf("PASS [Track6]: burst_verify K=64 (rej=0,1,15,33,63,full) + K=128 (rej=100) exact DeltaNet+PLE replay (max_ld=%.2e, max_hd=%.2e, val=0/0)\n",
               max_ld, max_hd);

        free(lg_tmp); free(lg_ref); free(h_tmp); free(h_ref);
        sc_engine_destroy(eb);
    }

    printf("=== ALL test_vk_vs_cpu --self-test PASSED ===\n");
    ret = 0;

fail:
    free(cpu_lg); free(vk_lg); free(vk_batch_lg);
    free(cpu_h);  free(vk_h);  free(vk_batch_h);
    free(h_cpu_m); free(h_vk_m); free(hc_nxt); free(hv_nxt);
    sc_engine_state_snap_free(snap);
    sc_engine_destroy(vk_mk);
    sc_engine_destroy(vk);
    sc_cpu_free(cpu);
    free_synth_model(&sm);
    DeleteFileA(s1_path);
    DeleteFileA(s2_path);
    return ret;
}

/* ---- Mode 2: Full Real-Shard Runner & CPU Comparator ---- */

static int parse_csv_tokens(const char *csv, int32_t *out, uint32_t cap) {
    uint32_t n = 0;
    const char *p = csv;
    while (*p && n < cap) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int32_t)v;
        p = end;
        if (*p == ',') p++;
    }
    return (int)n;
}

static int run_real_shards(int argc, char **argv) {
    sc_engine_config_t cfg = sc_engine_default_config();
    const char *tok_csv     = "1,2,3,4";
    const char *dump_logits = NULL;
    uint32_t n_gen = 4U;
    bool compare_cpu = true;
    bool check_pf_m4 = false;
    bool check_top3  = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--run") == 0 && i + 2 < argc) {
            cfg.shard1_path = argv[++i];
            cfg.shard2_path = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tok_csv = argv[++i];
        } else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) {
            n_gen = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            cfg.max_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--validate") == 0) {
            cfg.enable_validation = true;
        } else if (strcmp(argv[i], "--kv-f16") == 0) {
            cfg.kv_f16 = true;
        } else if (strcmp(argv[i], "--backbone-hybrid-q4") == 0) {
            cfg.backbone_hybrid_q4 = true;
        } else if (strcmp(argv[i], "--ssm-q5k-fallback") == 0) {
            cfg.ssm_q5k_fallback = true;
        } else if (strcmp(argv[i], "--profile") == 0) {
            cfg.enable_profile = true;
        } else if (strcmp(argv[i], "--prefetch-markov") == 0) {
            cfg.prefetch_markov = true;
        } else if (strcmp(argv[i], "--prune-miss-thresh") == 0 && i + 1 < argc) {
            cfg.prune_miss_thresh = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--max-cache-mib") == 0 && i + 1 < argc) {
            cfg.max_cache_mib = atof(argv[++i]);
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits = argv[++i];
        } else if (strcmp(argv[i], "--no-cpu") == 0) {
            compare_cpu = false;
        } else if (strcmp(argv[i], "--check-pf-vs-m4") == 0) {
            check_pf_m4 = true;
        } else if (strcmp(argv[i], "--check-top3") == 0) {
            check_top3 = true;
        } else if (strcmp(argv[i], "--expert-stripe") == 0 && i + 2 < argc) {
            cfg.expert_stripe_even_path = argv[++i];
            cfg.expert_stripe_odd_path  = argv[++i];
        }
    }
    if (!cfg.shard1_path || !cfg.shard2_path) {
        fprintf(stderr, "Usage: test_vk_vs_cpu --self-test [--validate]\n"
                        "       test_vk_vs_cpu --run <s1> <s2> --tokens <csv> --gen <n> [--validate] [--kv-f16] [--backbone-hybrid-q4] [--max-cache-mib <f>] [--dump-logits <path>] [--profile] [--no-cpu]\n");
        return 1;
    }

    int32_t prompt[1024];
    int n_prompt = parse_csv_tokens(tok_csv, prompt, 1024U);
    if (n_prompt <= 0) { fprintf(stderr, "No valid tokens in --tokens\n"); return 1; }

    char err[256] = {0};
    sc_engine_t *vk = NULL;
    if (sc_engine_create(&vk, &cfg, err, sizeof(err)) != 0) {
        fprintf(stderr, "sc_engine_create failed: %s\n", err);
        return 1;
    }
    sc_cpu_ctx_t *cpu = NULL;
    if (compare_cpu) {
        if (sc_cpu_load_gguf(&cpu, cfg.shard1_path, cfg.shard2_path,
                             cfg.max_ctx ? cfg.max_ctx : 2048U, cfg.kv_f16, 0U, err, sizeof(err)) != 0) {
            fprintf(stderr, "sc_cpu_load_gguf failed: %s\n", err);
            sc_engine_destroy(vk);
            return 1;
        }
    }

    const uint32_t vocab = sc_engine_hparams(vk)->vocab_size;
    float *vk_lg  = (float *)malloc((size_t)vocab * sizeof(float));
    float *cpu_lg = compare_cpu ? (float *)malloc((size_t)vocab * sizeof(float)) : NULL;

    if (sc_engine_prefill(vk, prompt, (uint32_t)n_prompt, vk_lg, NULL) != 0) {
        fprintf(stderr, "vk prefill failed\n");
        return 1;
    }
    if (check_pf_m4) {
        float *m4_lg = (float *)malloc((size_t)vocab * sizeof(float));
        sc_engine_reset_state(vk);
        for (int off = 0; off < n_prompt; off += 4) {
            uint32_t ch = (uint32_t)((n_prompt - off > 4) ? 4 : (n_prompt - off));
            bool last = (off + (int)ch == n_prompt);
            float *tmp = last ? (float *)malloc((size_t)ch * vocab * sizeof(float)) : NULL;
            if (sc_engine_forward(vk, prompt + off, ch, tmp, NULL) != 0) { fprintf(stderr, "m4 fwd failed\n"); return 1; }
            if (last) { memcpy(m4_lg, tmp + (size_t)(ch - 1U) * vocab, (size_t)vocab * sizeof(float)); free(tmp); }
        }
        float diff = max_abs_err(vk_lg, m4_lg, vocab);
        double cs  = cosine_sim(vk_lg, m4_lg, vocab);
        int32_t g1 = argmax_f32(vk_lg, vocab), g2 = argmax_f32(m4_lg, vocab);
        printf("[check-pf-vs-m4] n_prompt=%d cos=%.7f max_abs=%.4e greedy pf=%d m4=%d (%s)\n",
               n_prompt, cs, diff, g1, g2, g1 == g2 ? "MATCH" : "DIFF");
        free(m4_lg);
    }
    if (cpu) {
        for (int i = 0; i < n_prompt; ++i) {
            bool last = (i == n_prompt - 1);
            if (sc_cpu_forward_token(cpu, prompt[i], (uint32_t)i, last, last ? cpu_lg : NULL, NULL) != 0) {
                fprintf(stderr, "cpu prefill failed at %d\n", i);
                return 1;
            }
        }
    }

    if (dump_logits) {
        FILE *df = fopen(dump_logits, "wb");
        if (df) {
            fwrite(vk_lg, sizeof(float), (size_t)vocab, df);
            fclose(df);
            printf("[dump-logits] wrote %u f32 logits to %s\n", vocab, dump_logits);
        } else {
            fprintf(stderr, "failed opening --dump-logits %s\n", dump_logits);
        }
    }

    int32_t next_tok = argmax_f32(vk_lg, vocab);
    if (cpu) {
        int32_t c_tok = argmax_f32(cpu_lg, vocab);
        printf("[prefill] cos=%.6f max_err=%.4e greedy vk=%d cpu=%d %s\n",
               cosine_sim(cpu_lg, vk_lg, vocab), max_abs_err(cpu_lg, vk_lg, vocab),
               next_tok, c_tok, next_tok == c_tok ? "MATCH" : "DIFF");
    } else {
        printf("[prefill] next_tok=%d\n", next_tok);
    }

    if (check_top3) {
        const sc_hparams_t *ehp = sc_engine_hparams(vk);
        uint32_t hc_dim = ehp->hc_count * ehp->hidden_size;
        sc_engine_state_snap_t *snap = sc_engine_state_snap_create(vk);
        float *h_buf     = (float *)malloc((size_t)hc_dim * sizeof(float));
        float *batch4_lg = (float *)malloc(4U * (size_t)vocab * sizeof(float));
        if (!snap || !h_buf || !batch4_lg || sc_engine_state_snap_capture(vk, snap) != 0) {
            fprintf(stderr, "[check-top3] setup failed\n");
            return 1;
        }
        int32_t ref1[3], got1[3];
        if (sc_engine_forward(vk, &next_tok, 1U, vk_lg, h_buf) != 0) return 1;
        top3_f32(vk_lg, vocab, ref1);
        if (sc_engine_state_snap_restore(vk, snap) != 0) return 1;
        if (sc_engine_forward_greedy_top3(vk, &next_tok, 1U, got1) != 0) return 1;
        bool ok = (got1[0] == ref1[0] && got1[1] == ref1[1] && got1[2] == ref1[2]);
        printf("[check-top3] M=1 got=(%d,%d,%d) ref=(%d,%d,%d) %s\n",
               got1[0], got1[1], got1[2], ref1[0], ref1[1], ref1[2], ok ? "MATCH" : "DIFF");
        if (!ok) return 1;

        if (sc_engine_has_mtp(vk)) {
            int32_t probes[2] = { (got1[0] < 96000) ? got1[0] : 1000, 100000 };
            for (int pi = 0; pi < 2; ++pi) {
                int32_t pt = probes[pi], ref_m[3], got_m[3];
                if (sc_engine_state_snap_restore(vk, snap) != 0) return 1;
                if (sc_engine_forward_greedy_top3(vk, &next_tok, 1U, got1) != 0) return 1;
                if (sc_engine_mtp_step_greedy_top3(vk, pt, 0U, 0U, got_m) != 0) return 1;
                if (sc_engine_state_snap_restore(vk, snap) != 0) return 1;
                if (sc_engine_forward(vk, &next_tok, 1U, NULL, h_buf) != 0) return 1;
                if (sc_engine_mtp_step(vk, pt, h_buf, vk_lg, NULL) != 0) return 1;
                top3_f32(vk_lg, vocab, ref_m);
                bool mok = (got_m[0] == ref_m[0] && got_m[1] == ref_m[1] && got_m[2] == ref_m[2]);
                printf("[check-top3] MTP(%s tok=%d) got=(%d,%d,%d) ref=(%d,%d,%d) %s\n",
                       pi == 0 ? "pruned" : "full", pt,
                       got_m[0], got_m[1], got_m[2], ref_m[0], ref_m[1], ref_m[2], mok ? "MATCH" : "DIFF");
                if (!mok) return 1;
            }
        }

        int32_t b4[4] = { next_tok, got1[0], got1[1], got1[2] };
        int32_t got4[4][3];
        if (sc_engine_state_snap_restore(vk, snap) != 0) return 1;
        if (sc_engine_forward(vk, b4, 4U, batch4_lg, NULL) != 0) return 1;
        if (sc_engine_state_snap_restore(vk, snap) != 0) return 1;
        if (sc_engine_forward_greedy_top3(vk, b4, 4U, &got4[0][0]) != 0) return 1;
        for (int m = 0; m < 4; ++m) {
            int32_t ref_m4[3];
            top3_f32(batch4_lg + (size_t)m * vocab, vocab, ref_m4);
            bool m4ok = (got4[m][0] == ref_m4[0] && got4[m][1] == ref_m4[1] && got4[m][2] == ref_m4[2]);
            printf("[check-top3] M=4[%d] got=(%d,%d,%d) ref=(%d,%d,%d) %s\n", m,
                   got4[m][0], got4[m][1], got4[m][2], ref_m4[0], ref_m4[1], ref_m4[2], m4ok ? "MATCH" : "DIFF");
            if (!m4ok) return 1;
        }
        if (sc_engine_state_snap_restore(vk, snap) != 0) return 1;
        sc_engine_state_snap_free(snap);
        free(h_buf);
        free(batch4_lg);
    }

    for (uint32_t g = 0; g < n_gen; ++g) {
        int32_t cur = next_tok;
        if (sc_engine_forward(vk, &cur, 1U, vk_lg, NULL) != 0) {
            fprintf(stderr, "vk gen failed at %u\n", g);
            break;
        }
        next_tok = argmax_f32(vk_lg, vocab);
        if (cpu) {
            sc_cpu_forward_token(cpu, cur, (uint32_t)n_prompt + g, true, cpu_lg, NULL);
            int32_t c_tok = argmax_f32(cpu_lg, vocab);
            printf("[gen %u] in=%d -> vk=%d cpu=%d cos=%.6f max_err=%.4e %s\n",
                   g, cur, next_tok, c_tok, cosine_sim(cpu_lg, vk_lg, vocab),
                   max_abs_err(cpu_lg, vk_lg, vocab), next_tok == c_tok ? "MATCH" : "DIFF");
        } else {
            printf("[gen %u] in=%d -> out=%d\n", g, cur, next_tok);
        }
    }

    sc_engine_print_telemetry(vk, stdout);
    free(vk_lg);
    free(cpu_lg);
    sc_cpu_free(cpu);
    sc_engine_destroy(vk);
    return 0;
}

int main(int argc, char **argv) {
    bool self_test = false, validate = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--self-test") == 0) self_test = true;
        if (strcmp(argv[i], "--validate") == 0)  validate  = true;
    }
    if (self_test || argc == 1) return run_self_test(validate);
    return run_real_shards(argc, argv);
}
