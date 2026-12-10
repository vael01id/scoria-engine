#include "scoria_cpu_ref.h"
#include "scoria_quant.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <direct.h>
#include <malloc.h>
#include <windows.h>
#define sc_mkdir(p) _mkdir(p)
#else
#include <sys/stat.h>
#define sc_mkdir(p) mkdir(p, 0755)
#endif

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

static int g_fails = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fails++; \
    } \
} while (0)

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static float cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0f;
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}

static float ref_sigmoid(float x)  { return 1.0f / (1.0f + expf(-x)); }
static float ref_silu(float x)     { return x / (1.0f + expf(-x)); }
static float ref_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static void ref_rmsnorm(float *dst, const float *x, const float *w, uint32_t n, float eps) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += (double)x[i] * (double)x[i];
    float sc = 1.0f / sqrtf((float)(s / (double)n) + eps);
    for (uint32_t i = 0; i < n; ++i) dst[i] = x[i] * sc * (w ? w[i] : 1.0f);
}

static void ref_matvec_f32(const float *w, const float *x, float *y, uint32_t ne0, uint32_t ne1) {
    for (uint32_t r = 0; r < ne1; ++r) {
        double s = 0.0;
        const float *row = w + (size_t)r * ne0;
        for (uint32_t c = 0; c < ne0; ++c) s += (double)row[c] * (double)x[c];
        y[r] = (float)s;
    }
}

/* ---- Allocation tracker for synthetic models ---- */
typedef struct {
    void **ptrs;
    size_t n;
    size_t cap;
} ptr_list_t;

static void *track_alloc(ptr_list_t *pl, size_t nbytes) {
    void *p = calloc(1U, nbytes);
    if (pl->n == pl->cap) {
        pl->cap = pl->cap ? pl->cap * 2U : 128U;
        pl->ptrs = (void **)realloc(pl->ptrs, pl->cap * sizeof(void *));
    }
    pl->ptrs[pl->n++] = p;
    return p;
}

static void track_free_all(ptr_list_t *pl) {
    for (size_t i = 0; i < pl->n; ++i) free(pl->ptrs[i]);
    free(pl->ptrs);
    memset(pl, 0, sizeof(*pl));
}

static float *make_rand_f32(ptr_list_t *pl, size_t n, float amp) {
    float *p = (float *)track_alloc(pl, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) p[i] = rng_f32(-amp, amp);
    return p;
}

static float *make_ones_f32(ptr_list_t *pl, size_t n) {
    float *p = (float *)track_alloc(pl, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) p[i] = 1.0f + rng_f32(-0.05f, 0.05f);
    return p;
}

static sc_mat_t make_mat_f32(ptr_list_t *pl, uint32_t ne0, uint32_t ne1, float amp) {
    return (sc_mat_t){ make_rand_f32(pl, (size_t)ne0 * ne1, amp), SC_TYPE_F32, ne0, ne1 };
}

static sc_mat_t make_mat_q8_0(ptr_list_t *pl, uint32_t ne0, uint32_t ne1, float amp) {
    const size_t rb = sc_quant_row_bytes(SC_TYPE_Q8_0, ne0);
    uint8_t *buf = (uint8_t *)track_alloc(pl, rb * ne1);
    float *tmp = (float *)malloc((size_t)ne0 * sizeof(float));
    for (uint32_t r = 0; r < ne1; ++r) {
        for (uint32_t c = 0; c < ne0; ++c) tmp[c] = rng_f32(-amp, amp);
        sc_quantize_row_q8_0(tmp, (sc_block_q8_0_t *)(buf + (size_t)r * rb), ne0);
    }
    free(tmp);
    return (sc_mat_t){ buf, SC_TYPE_Q8_0, ne0, ne1 };
}

/* Dump capture helper for exact block-by-block oracle checks inside self-tests */
typedef struct {
    const char *want_name;
    int         want_layer;
    float      *dst;
    size_t      cap;
    size_t      got;
} cap_t;

static void cap_cb(const char *name, int il, const float *data, size_t n, void *user) {
    cap_t *c = (cap_t *)user;
    if (strcmp(name, c->want_name) == 0 && il == c->want_layer) {
        size_t cp = n < c->cap ? n : c->cap;
        memcpy(c->dst, data, cp * sizeof(float));
        c->got = n;
    }
}

/* ---- Unit Test 1: PLE exact int64 XOR hash & EOS 248044 window reset ---- */
static void test_ple_hash(void) {
    sc_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.ple_ngram_size      = 3U;
    hp.ple_heads_per_ngram = 8U;
    hp.ple_eos_token_id    = 248044U;
    hp.ple_layer_multipliers[0] = 23703573157769ULL;
    hp.ple_layer_multipliers[1] = 20109073645365ULL;
    hp.ple_layer_multipliers[2] = 8052911324071ULL;
    const uint64_t offs[16] = {
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    };
    const uint64_t vocs[16] = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    };
    memcpy(hp.ple_head_offsets, offs, sizeof(offs));
    memcpy(hp.ple_head_vocab_sizes, vocs, sizeof(vocs));

    uint32_t r_start[16], r_eos_prev[16], r_mid_eos[16], r_cur_eos[16], r_normal[16];
    sc_ple_compute_rows(&hp, 1234, -1, -1, r_start);
    sc_ple_compute_rows(&hp, 1234, 248044, 248044, r_eos_prev);
    CHECK(memcmp(r_start, r_eos_prev, sizeof(r_start)) == 0, "PLE start-of-seq != (EOS, EOS)");

    sc_ple_compute_rows(&hp, 1234, 248044, 9999, r_mid_eos);
    CHECK(memcmp(r_start, r_mid_eos, sizeof(r_start)) == 0, "PLE prev1==EOS failed to cut prev2");

    sc_ple_compute_rows(&hp, 248044, 42, 77, r_cur_eos);
    uint64_t m2 = (248044ULL * hp.ple_layer_multipliers[0]) ^ (42ULL * hp.ple_layer_multipliers[1]);
    uint64_t m3 = m2 ^ (77ULL * hp.ple_layer_multipliers[2]);
    CHECK(r_cur_eos[0]  == (uint32_t)(m2 % vocs[0]  + offs[0]),  "PLE cur==EOS bigram mismatch");
    CHECK(r_cur_eos[15] == (uint32_t)(m3 % vocs[15] + offs[15]), "PLE cur==EOS trigram mismatch");

    sc_ple_compute_rows(&hp, 500, 300, 100, r_normal);
    for (int h = 0; h < 16; ++h) {
        CHECK(r_normal[h] >= offs[h] && r_normal[h] < offs[h] + vocs[h], "PLE row out of head range");
    }
    printf("PASS: PLE int64 XOR bigram+trigram hash & EOS 248044 reset\n");
}

/* ---- Unit Test 2: IMRoPE exact NeoX layout & interleaved sections ---- */
static void test_imrope(void) {
    const int32_t sec[4] = { 11, 11, 10, 0 };
    float v[256], ref[256];
    for (int i = 0; i < 256; ++i) v[i] = ref[i] = rng_f32(-1.0f, 1.0f);

    sc_imrope_f32(v, 256U, 64U, sec, 1e7f, 10, 20, 30, 0);
    CHECK(max_abs_diff(v + 64, ref + 64, 192U) == 0.0f, "IMRoPE mutated unrotated tail");

    const float theta_scale = powf(1e7f, -2.0f / 64.0f);
    for (int i = 0; i < 32; ++i) {
        int pos = (i % 3 == 0) ? 10 : ((i % 3 == 1) ? 20 : 30);
        float th = (float)pos * powf(theta_scale, (float)i);
        float c = cosf(th), s = sinf(th);
        float y0 = ref[i] * c - ref[i + 32] * s;
        float y1 = ref[i] * s + ref[i + 32] * c;
        CHECK(fabsf(v[i] - y0) < 1e-5f && fabsf(v[i + 32] - y1) < 1e-5f,
              "IMRoPE mismatch at pair %d", i);
    }
    printf("PASS: IMRoPE (rope_dim=64, sections=[11,11,10,0], theta=1e7, NeoX pairs)\n");
}

/* ---- Unit Test 3: Exact mathematical verification of HC + PLE dilated conv + DeltaNet sigmoid gate + MoE + MTP ---- */
static void test_exact_block_math(void) {
    ptr_list_t pl;
    memset(&pl, 0, sizeof(pl));

    /* Single-layer exact math verification harness:
     * Layer 0 has PLE (k=4, dil=3, hist=9) + HC + DeltaNet (sigmoid gate!) + MoE+Shared,
     * Layer 1 is MTP (full-width hnorm + [enorm|hnorm] -> eh_proj). */
    sc_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.n_layers             = 2U;
    hp.nextn_predict_layers = 1U;
    hp.hidden_size          = 32U;
    hp.hc_count             = 4U;
    hp.hc_low_rank          = 8U;
    hp.n_heads_q            = 2U;
    hp.n_heads_kv           = 2U;
    hp.key_length           = 16U;
    hp.value_length         = 16U;
    hp.rope_dim             = 8U;
    hp.rope_sections[0]     = 2; hp.rope_sections[1] = 1; hp.rope_sections[2] = 1; hp.rope_sections[3] = 0;
    hp.rope_freq_base       = 1e7f;
    hp.rms_eps              = 1e-6f;
    hp.idx_head_count       = 2U;
    hp.idx_key_length       = 16U;
    hp.idx_top_k            = 16U;
    hp.n_experts            = 8U;
    hp.n_experts_used       = 4U;
    hp.moe_ff_dim           = 16U;
    hp.shared_ff_dim        = 16U;
    hp.ssm_conv_kernel      = 4U;
    hp.ssm_state_size       = 8U;
    hp.ssm_group_count      = 2U;
    hp.ssm_time_step_rank   = 4U;
    hp.ssm_inner_size       = 32U;
    hp.vocab_size           = 16U;
    hp.recurrent_layers[0]  = 1U; hp.compress_ratios[0] = 0;
    hp.recurrent_layers[1]  = 0U; hp.compress_ratios[1] = 4;

    hp.n_ple_layers         = 1U;
    hp.ple_layers[0]        = 0;
    hp.ple_ngram_size       = 3U;
    hp.ple_heads_per_ngram  = 2U; /* 4 heads * 8 dim = 32 */
    hp.ple_conv_kernel      = 4U;
    hp.ple_dim              = 8U;
    hp.ple_eos_token_id     = 15U;
    hp.ple_layer_multipliers[0] = 101ULL;
    hp.ple_layer_multipliers[1] = 211ULL;
    hp.ple_layer_multipliers[2] = 307ULL;
    for (uint32_t h = 0; h < 4U; ++h) {
        hp.ple_head_offsets[h]     = (uint64_t)h * 8ULL;
        hp.ple_head_vocab_sizes[h] = 8ULL;
    }

    const uint32_t D = 32U, HC = 4U, HCD = 128U, LR = 8U;
    sc_mat_t tok_embd  = make_mat_f32(&pl, D, hp.vocab_size, 0.5f);
    sc_mat_t ple_table = make_mat_f32(&pl, hp.ple_dim, 32U, 0.5f);
    float   *out_hc_n  = make_ones_f32(&pl, HCD);
    sc_mat_t out_hc_d  = make_mat_f32(&pl, HCD, LR, 0.1f);
    sc_mat_t out_hc_u  = make_mat_f32(&pl, LR, HCD, 0.1f);
    sc_mat_t out_w     = make_mat_f32(&pl, D, hp.vocab_size, 0.1f);

    sc_cpu_layer_t layers[2];
    memset(layers, 0, sizeof(layers));
    for (uint32_t il = 0; il < 2U; ++il) {
        sc_cpu_layer_t *L = &layers[il];
        L->hc_attn_norm     = make_ones_f32(&pl, HCD);
        L->hc_attn_down_inj = make_mat_f32(&pl, HCD, LR + HC, 0.15f);
        L->hc_attn_up       = make_mat_f32(&pl, LR, HCD, 0.15f);
        L->hc_ffn_norm      = make_ones_f32(&pl, HCD);
        L->hc_ffn_down_inj  = make_mat_f32(&pl, HCD, LR + HC, 0.15f);
        L->hc_ffn_up        = make_mat_f32(&pl, LR, HCD, 0.15f);

        if (il == 0U) {
            uint32_t conv_dim = 8U * 2U * 2U + 32U; /* 64 */
            L->attn_qkv_gate  = make_mat_f32(&pl, D, conv_dim + 32U, 0.15f);
            L->ssm_beta_alpha = make_mat_f32(&pl, D, 8U, 0.2f);
            L->ssm_conv1d     = make_rand_f32(&pl, (size_t)conv_dim * 4U, 0.3f);
            L->ssm_dt         = make_rand_f32(&pl, 4U, 0.2f);
            float *a          = (float *)track_alloc(&pl, 4U * sizeof(float));
            for (int h = 0; h < 4; ++h) a[h] = -0.1f * (float)(h + 1);
            L->ssm_a          = a;
            L->ssm_norm       = make_ones_f32(&pl, 8U);
            L->ssm_out        = make_mat_f32(&pl, 32U, D, 0.15f);

            L->has_ple        = true;
            L->ple_key        = make_mat_f32(&pl, 32U, HCD, 0.15f);
            L->ple_value      = make_mat_f32(&pl, 32U, D, 0.15f);
            L->ple_norm_key   = make_ones_f32(&pl, HCD);
            L->ple_norm_query = make_ones_f32(&pl, HCD);
            L->ple_norm_conv  = make_ones_f32(&pl, HCD);
            L->ple_conv1d     = make_rand_f32(&pl, (size_t)HCD * 4U, 0.25f);
        } else {
            L->attn_q      = make_mat_f32(&pl, D, 2U * 16U * 2U, 0.1f);
            L->attn_k      = make_mat_f32(&pl, D, 2U * 16U, 0.1f);
            L->attn_v      = make_mat_f32(&pl, D, 2U * 16U, 0.1f);
            L->attn_output = make_mat_f32(&pl, 2U * 16U, D, 0.1f);
            L->attn_q_norm = make_ones_f32(&pl, 16U);
            L->attn_k_norm = make_ones_f32(&pl, 16U);
            L->idx_q_proj  = make_mat_f32(&pl, D, 32U, 0.1f);
            L->idx_k_proj  = make_mat_f32(&pl, D, 16U, 0.1f);
            L->idx_q_norm  = make_ones_f32(&pl, 16U);
            L->idx_k_norm  = make_ones_f32(&pl, 16U);
        }

        L->ffn_gate_inp       = make_mat_f32(&pl, D, 8U, 0.3f);
        L->ffn_gate_inp_shexp = make_rand_f32(&pl, D, 0.3f);
        L->ffn_gate_shexp     = make_mat_f32(&pl, D, 16U, 0.15f);
        L->ffn_up_shexp       = make_mat_f32(&pl, D, 16U, 0.15f);
        L->ffn_down_shexp     = make_mat_f32(&pl, 16U, D, 0.15f);
        L->mem_exp_gate       = (sc_mat_t *)track_alloc(&pl, 8U * sizeof(sc_mat_t));
        L->mem_exp_up         = (sc_mat_t *)track_alloc(&pl, 8U * sizeof(sc_mat_t));
        L->mem_exp_down       = (sc_mat_t *)track_alloc(&pl, 8U * sizeof(sc_mat_t));
        for (uint32_t e = 0; e < 8U; ++e) {
            L->mem_exp_gate[e] = make_mat_f32(&pl, D, 16U, 0.15f);
            L->mem_exp_up[e]   = make_mat_f32(&pl, D, 16U, 0.15f);
            L->mem_exp_down[e] = make_mat_f32(&pl, 16U, D, 0.15f);
        }
    }

    sc_cpu_mtp_t mtp;
    mtp.eh_proj      = make_mat_f32(&pl, 2U * D, D, 0.15f);
    mtp.enorm        = make_ones_f32(&pl, D);
    mtp.hnorm        = make_ones_f32(&pl, HCD);
    mtp.hc_head_norm = make_ones_f32(&pl, HCD);
    mtp.hc_head_down = make_mat_f32(&pl, HCD, LR, 0.1f);
    mtp.hc_head_up   = make_mat_f32(&pl, LR, HCD, 0.1f);

    sc_cpu_ctx_t *ctx = NULL;
    CHECK(sc_cpu_create_synthetic(&ctx, &hp, 32U, true, 1U, &tok_embd, &ple_table,
                                  out_hc_n, &out_hc_d, &out_hc_u, &out_w, layers, &mtp) == 0,
          "create exact block test ctx");

    /* Run 12 tokens and independently track PLE dilated conv (k=4, dil=3, hist=9),
     * HC mix/combine, DeltaNet (with sigmoid z gate!), MoE+shared, and MTP eh_proj! */
    float ple_hist[9][128];
    float dn_conv_hist[3][64];
    float dn_state[4][8][8];
    memset(ple_hist, 0, sizeof(ple_hist));
    memset(dn_conv_hist, 0, sizeof(dn_conv_hist));
    memset(dn_state, 0, sizeof(dn_state));
    int32_t prev[2] = { -1, -1 };

    const int32_t toks[12] = { 1, 2, 3, 4, 15, 5, 6, 7, 8, 9, 10, 11 };
    float got_h[128], got_logits[16];
    float max_l0_err = 0.0f, max_mtp_err = 0.0f;

    for (uint32_t t = 0; t < 12U; ++t) {
        CHECK(sc_cpu_forward_token(ctx, toks[t], t, true, got_logits, got_h) == 0, "exact fwd t=%u", t);

        /* Independent scalar reference of Layer 0 */
        const float *emb = (const float *)tok_embd.data + (size_t)toks[t] * D;
        float res[128];
        for (uint32_t s = 0; s < HC; ++s) memcpy(res + s * D, emb, D * sizeof(float));

        /* 1) PLE */
        uint32_t ple_rows[4];
        sc_ple_compute_rows(&hp, toks[t], prev[0], prev[1], ple_rows);
        prev[1] = prev[0]; prev[0] = toks[t];
        float ple_emb[32];
        for (int h = 0; h < 4; ++h) {
            memcpy(ple_emb + h * 8, (const float *)ple_table.data + ple_rows[h] * 8, 8 * sizeof(float));
        }
        const sc_cpu_layer_t *L = &layers[0];
        float pk[128], pv[32], pq[128], pg[128], pn[128], pc[128];
        ref_matvec_f32((const float *)L->ple_key.data,   ple_emb, pk, 32U, 128U);
        ref_matvec_f32((const float *)L->ple_value.data, ple_emb, pv, 32U, 32U);
        for (uint32_t s = 0; s < HC; ++s) {
            ref_rmsnorm(pk + s * D, pk  + s * D, L->ple_norm_key   + s * D, D, hp.rms_eps);
            ref_rmsnorm(pq + s * D, res + s * D, L->ple_norm_query + s * D, D, hp.rms_eps);
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) dot += pk[s * D + d] * pq[s * D + d];
            float sv = dot / sqrtf((float)D);
            float mg = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            float sg = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
            float gt = ref_sigmoid(sg * mg);
            for (uint32_t d = 0; d < D; ++d) pg[s * D + d] = pv[d] * gt;
            ref_rmsnorm(pn + s * D, pg + s * D, L->ple_norm_conv + s * D, D, hp.rms_eps);
        }
        for (uint32_t c = 0; c < HCD; ++c) {
            const float *w = L->ple_conv1d + c * 4U;
            float acc = w[0] * ple_hist[0][c] + w[1] * ple_hist[3][c] + w[2] * ple_hist[6][c] + w[3] * pn[c];
            pc[c] = ref_silu(acc);
            res[c] = res[c] + pg[c] + pc[c];
        }
        memmove(ple_hist[0], ple_hist[1], 8U * 128U * sizeof(float));
        memcpy(ple_hist[8], pn, 128U * sizeof(float));

        /* 2) HC attn mix */
        float xn[128], loi[12], gt[128], mixed[32], inj[4];
        for (uint32_t s = 0; s < HC; ++s) ref_rmsnorm(xn + s * D, res + s * D, L->hc_attn_norm + s * D, D, hp.rms_eps);
        ref_matvec_f32((const float *)L->hc_attn_down_inj.data, xn, loi, HCD, LR + HC);
        for (uint32_t i = 0; i < LR; ++i) loi[i] = ref_silu(loi[i] * 0.25f);
        for (uint32_t s = 0; s < HC; ++s) inj[s] = loi[LR + s] * 0.25f;
        ref_matvec_f32((const float *)L->hc_attn_up.data, loi, gt, LR, HCD);
        for (uint32_t d = 0; d < D; ++d) {
            float m = 0.0f;
            for (uint32_t s = 0; s < HC; ++s) m += xn[s * D + d] * ref_sigmoid(gt[s * D + d]);
            mixed[d] = m * 0.25f;
        }

        /* 3) DeltaNet full layer with SIGMOID(z) gate */
        float qkvz[96], ba[8], c_out[64], ssm_o[32], attn_o[32];
        ref_matvec_f32((const float *)L->attn_qkv_gate.data, mixed, qkvz, D, 96U);
        ref_matvec_f32((const float *)L->ssm_beta_alpha.data, mixed, ba, D, 8U);
        float beta[4], gate[4];
        for (int h = 0; h < 4; ++h) {
            beta[h] = ref_sigmoid(ba[h]);
            gate[h] = ref_softplus(ba[4 + h] + L->ssm_dt[h]) * L->ssm_a[h];
        }
        for (uint32_t c = 0; c < 64U; ++c) {
            const float *w = L->ssm_conv1d + c * 4U;
            c_out[c] = ref_silu(w[0] * dn_conv_hist[0][c] + w[1] * dn_conv_hist[1][c]
                              + w[2] * dn_conv_hist[2][c] + w[3] * qkvz[c]);
        }
        memmove(dn_conv_hist[0], dn_conv_hist[1], 2U * 64U * sizeof(float));
        memcpy(dn_conv_hist[2], qkvz, 64U * sizeof(float));
        for (int h = 0; h < 2; ++h) {
            sc_l2_norm_f32(c_out + h * 8,      c_out + h * 8,      8U, hp.rms_eps);
            sc_l2_norm_f32(c_out + 16 + h * 8, c_out + 16 + h * 8, 8U, hp.rms_eps);
        }
        sc_deltanet_step_f32(&dn_state[0][0][0], c_out, c_out + 16, c_out + 32, gate, beta, ssm_o, 2U, 4U, 8U);
        for (int h = 0; h < 4; ++h) {
            ref_rmsnorm(ssm_o + h * 8, ssm_o + h * 8, L->ssm_norm, 8U, hp.rms_eps);
            for (int d = 0; d < 8; ++d) ssm_o[h * 8 + d] *= ref_sigmoid(qkvz[64 + h * 8 + d]);
        }
        ref_matvec_f32((const float *)L->ssm_out.data, ssm_o, attn_o, 32U, D);
        for (uint32_t s = 0; s < HC; ++s) {
            float w = 2.0f * ref_sigmoid(inj[s]);
            for (uint32_t d = 0; d < D; ++d) res[s * D + d] += attn_o[d] * w;
        }

        /* 4) HC FFN mix + MoE + Shared */
        for (uint32_t s = 0; s < HC; ++s) ref_rmsnorm(xn + s * D, res + s * D, L->hc_ffn_norm + s * D, D, hp.rms_eps);
        ref_matvec_f32((const float *)L->hc_ffn_down_inj.data, xn, loi, HCD, LR + HC);
        for (uint32_t i = 0; i < LR; ++i) loi[i] = ref_silu(loi[i] * 0.25f);
        for (uint32_t s = 0; s < HC; ++s) inj[s] = loi[LR + s] * 0.25f;
        ref_matvec_f32((const float *)L->hc_ffn_up.data, loi, gt, LR, HCD);
        for (uint32_t d = 0; d < D; ++d) {
            float m = 0.0f;
            for (uint32_t s = 0; s < HC; ++s) m += xn[s * D + d] * ref_sigmoid(gt[s * D + d]);
            mixed[d] = m * 0.25f;
        }
        float rl[8], rp[8];
        ref_matvec_f32((const float *)L->ffn_gate_inp.data, mixed, rl, D, 8U);
        float mxl = rl[0];
        for (int e = 1; e < 8; ++e) if (rl[e] > mxl) mxl = rl[e];
        double se = 0.0;
        for (int e = 0; e < 8; ++e) { rp[e] = expf(rl[e] - mxl); se += rp[e]; }
        for (int e = 0; e < 8; ++e) rp[e] /= (float)se;
        int top[4]; float tw[4]; float tws = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int bi = -1; float bp = -1.0f;
            for (int e = 0; e < 8; ++e) {
                bool u = false;
                for (int p = 0; p < k; ++p) if (top[p] == e) u = true;
                if (!u && rp[e] > bp) { bp = rp[e]; bi = e; }
            }
            top[k] = bi; tw[k] = bp; tws += bp;
        }
        float ffn_o[32];
        memset(ffn_o, 0, sizeof(ffn_o));
        for (int k = 0; k < 4; ++k) {
            float eg[16], eu[16], eo[32];
            ref_matvec_f32((const float *)L->mem_exp_gate[top[k]].data, mixed, eg, D, 16U);
            ref_matvec_f32((const float *)L->mem_exp_up[top[k]].data,   mixed, eu, D, 16U);
            for (int j = 0; j < 16; ++j) eg[j] = ref_silu(eg[j]) * eu[j];
            ref_matvec_f32((const float *)L->mem_exp_down[top[k]].data, eg, eo, 16U, D);
            for (uint32_t d = 0; d < D; ++d) ffn_o[d] += (tw[k] / tws) * eo[d];
        }
        {
            float sg[16], su[16], so[32], sdot = 0.0f;
            ref_matvec_f32((const float *)L->ffn_gate_shexp.data, mixed, sg, D, 16U);
            ref_matvec_f32((const float *)L->ffn_up_shexp.data,   mixed, su, D, 16U);
            for (int j = 0; j < 16; ++j) sg[j] = ref_silu(sg[j]) * su[j];
            ref_matvec_f32((const float *)L->ffn_down_shexp.data, sg, so, 16U, D);
            for (uint32_t d = 0; d < D; ++d) sdot += L->ffn_gate_inp_shexp[d] * mixed[d];
            float sw = ref_sigmoid(sdot);
            for (uint32_t d = 0; d < D; ++d) ffn_o[d] += sw * so[d];
        }
        for (uint32_t s = 0; s < HC; ++s) {
            float w = 2.0f * ref_sigmoid(inj[s]);
            for (uint32_t d = 0; d < D; ++d) res[s * D + d] += ffn_o[d] * w;
        }

        float err0 = max_abs_diff(got_h, res, HCD);
        if (err0 > max_l0_err) max_l0_err = err0;
        CHECK(err0 < 1e-5f, "Layer 0 exact math mismatch at t=%u: %g", t, err0);

        /* 5) Verify MTP eh_proj with full-width hnorm over all 128 elems + [enorm | hnorm[s]] */
        float cap_eh[128];
        cap_t cap = { "mtp_eh_proj", 1, cap_eh, 128U, 0U };
        sc_cpu_set_dump_cb(ctx, cap_cb, &cap);
        int32_t nxt = toks[(t + 1U) % 12U];
        CHECK(sc_cpu_forward_mtp(ctx, nxt, got_h, t, false, NULL, NULL) == 0, "mtp t=%u", t);
        sc_cpu_set_dump_cb(ctx, NULL, NULL);
        CHECK(cap.got == 128U, "did not capture mtp_eh_proj");

        float ref_hn[128], ref_en[32], ref_eh[128];
        ref_rmsnorm(ref_hn, got_h, mtp.hnorm, HCD, hp.rms_eps); /* FULL 128-elem RMS! */
        ref_rmsnorm(ref_en, (const float *)tok_embd.data + (size_t)nxt * D, mtp.enorm, D, hp.rms_eps);
        for (uint32_t s = 0; s < HC; ++s) {
            float cat[64];
            memcpy(cat, ref_en, D * sizeof(float));
            memcpy(cat + D, ref_hn + s * D, D * sizeof(float));
            ref_matvec_f32((const float *)mtp.eh_proj.data, cat, ref_eh + s * D, 2U * D, D);
        }
        float errm = max_abs_diff(cap_eh, ref_eh, HCD);
        if (errm > max_mtp_err) max_mtp_err = errm;
        CHECK(errm < 1e-5f, "MTP eh_proj mismatch at t=%u: %g", t, errm);
    }

    sc_cpu_free(ctx);
    track_free_all(&pl);
    printf("PASS: Exact scalar oracle match for PLE(dil=3) + HC + DeltaNet(sigmoid) + MoE+Shared (max_err=%.2e) & MTP eh_proj (max_err=%.2e)\n",
           max_l0_err, max_mtp_err);
}

/* ---- Unit Test 4: End-to-End Synthetic qwen4exp (4 Trunk + MTP, 1t==4t, KV-Q8) ---- */
static void test_synthetic_end_to_end(void) {
    ptr_list_t pl;
    memset(&pl, 0, sizeof(pl));

    sc_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.n_layers             = 5U;
    hp.nextn_predict_layers = 1U;
    hp.full_attn_interval   = 4U;
    hp.hidden_size          = 64U;
    hp.hc_count             = 4U;
    hp.hc_low_rank          = 16U;
    hp.n_heads_q            = 4U;
    hp.n_heads_kv           = 2U;
    hp.key_length           = 32U;
    hp.value_length         = 32U;
    hp.rope_dim             = 16U;
    hp.rope_sections[0]     = 3; hp.rope_sections[1] = 3; hp.rope_sections[2] = 2; hp.rope_sections[3] = 0;
    hp.rope_freq_base       = 1e7f;
    hp.rms_eps              = 1e-6f;
    hp.idx_head_count       = 2U;
    hp.idx_key_length       = 32U;
    hp.idx_top_k            = 16U;
    hp.n_experts            = 12U;
    hp.n_experts_used       = 4U;
    hp.moe_ff_dim           = 32U;
    hp.shared_ff_dim        = 32U;
    hp.ssm_conv_kernel      = 4U;
    hp.ssm_state_size       = 16U;
    hp.ssm_group_count      = 2U;
    hp.ssm_time_step_rank   = 4U;
    hp.ssm_inner_size       = 64U;
    hp.vocab_size           = 128U;

    hp.recurrent_layers[0] = 1U; hp.compress_ratios[0] = 0;
    hp.recurrent_layers[1] = 1U; hp.compress_ratios[1] = 0;
    hp.recurrent_layers[2] = 1U; hp.compress_ratios[2] = 0;
    hp.recurrent_layers[3] = 0U; hp.compress_ratios[3] = 4;
    hp.recurrent_layers[4] = 0U; hp.compress_ratios[4] = 4;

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
    sc_mat_t tok_embd  = make_mat_q8_0(&pl, D, hp.vocab_size, 0.5f);
    sc_mat_t ple_table = make_mat_f32(&pl, hp.ple_dim, 128U, 0.4f);
    float   *out_hc_n  = make_ones_f32(&pl, HCD);
    sc_mat_t out_hc_d  = make_mat_q8_0(&pl, HCD, LR, 0.1f);
    sc_mat_t out_hc_u  = make_mat_f32(&pl, LR, HCD, 0.1f);
    sc_mat_t out_w     = make_mat_q8_0(&pl, D, hp.vocab_size, 0.1f);

    sc_cpu_layer_t layers[5];
    memset(layers, 0, sizeof(layers));
    for (uint32_t il = 0; il < 5U; ++il) {
        sc_cpu_layer_t *L = &layers[il];
        L->hc_attn_norm     = make_ones_f32(&pl, HCD);
        L->hc_attn_down_inj = make_mat_q8_0(&pl, HCD, LR + HC, 0.1f);
        L->hc_attn_up       = make_mat_f32(&pl, LR, HCD, 0.1f);
        L->hc_ffn_norm      = make_ones_f32(&pl, HCD);
        L->hc_ffn_down_inj  = make_mat_q8_0(&pl, HCD, LR + HC, 0.1f);
        L->hc_ffn_up        = make_mat_f32(&pl, LR, HCD, 0.1f);

        if (hp.recurrent_layers[il]) {
            uint32_t conv_dim = hp.ssm_state_size * hp.ssm_group_count * 2U + hp.ssm_inner_size;
            L->attn_qkv_gate  = make_mat_q8_0(&pl, D, conv_dim + hp.ssm_inner_size, 0.1f);
            L->ssm_beta_alpha = make_mat_q8_0(&pl, D, hp.ssm_time_step_rank * 2U, 0.1f);
            L->ssm_conv1d     = make_rand_f32(&pl, (size_t)conv_dim * hp.ssm_conv_kernel, 0.25f);
            L->ssm_dt         = make_rand_f32(&pl, hp.ssm_time_step_rank, 0.2f);
            float *a          = (float *)track_alloc(&pl, hp.ssm_time_step_rank * sizeof(float));
            for (uint32_t h = 0; h < hp.ssm_time_step_rank; ++h) a[h] = -rng_f32(0.05f, 0.3f);
            L->ssm_a          = a;
            L->ssm_norm       = make_ones_f32(&pl, hp.ssm_state_size);
            L->ssm_out        = make_mat_q8_0(&pl, hp.ssm_inner_size, D, 0.1f);
        } else {
            L->attn_q      = make_mat_q8_0(&pl, D, hp.n_heads_q * hp.key_length * 2U, 0.1f);
            L->attn_k      = make_mat_q8_0(&pl, D, hp.n_heads_kv * hp.key_length, 0.1f);
            L->attn_v      = make_mat_q8_0(&pl, D, hp.n_heads_kv * hp.key_length, 0.1f);
            L->attn_output = make_mat_q8_0(&pl, hp.n_heads_q * hp.key_length, D, 0.1f);
            L->attn_q_norm = make_ones_f32(&pl, hp.key_length);
            L->attn_k_norm = make_ones_f32(&pl, hp.key_length);
            L->idx_q_proj  = make_mat_f32(&pl, D, hp.idx_head_count * hp.idx_key_length, 0.15f);
            L->idx_k_proj  = make_mat_f32(&pl, D, hp.idx_key_length, 0.15f);
            L->idx_q_norm  = make_ones_f32(&pl, hp.idx_key_length);
            L->idx_k_norm  = make_ones_f32(&pl, hp.idx_key_length);
        }

        if (il == 1U) {
            L->has_ple        = true;
            L->ple_key        = make_mat_q8_0(&pl, 8U * hp.ple_dim, HCD, 0.1f);
            L->ple_value      = make_mat_q8_0(&pl, 8U * hp.ple_dim, D, 0.1f);
            L->ple_norm_key   = make_ones_f32(&pl, HCD);
            L->ple_norm_query = make_ones_f32(&pl, HCD);
            L->ple_norm_conv  = make_ones_f32(&pl, HCD);
            L->ple_conv1d     = make_rand_f32(&pl, (size_t)HCD * hp.ple_conv_kernel, 0.2f);
        }

        L->ffn_gate_inp       = make_mat_f32(&pl, D, hp.n_experts, 0.2f);
        L->ffn_gate_inp_shexp = make_rand_f32(&pl, D, 0.2f);
        L->ffn_gate_shexp     = make_mat_q8_0(&pl, D, hp.shared_ff_dim, 0.1f);
        L->ffn_up_shexp       = make_mat_q8_0(&pl, D, hp.shared_ff_dim, 0.1f);
        L->ffn_down_shexp     = make_mat_q8_0(&pl, hp.shared_ff_dim, D, 0.1f);

        L->mem_exp_gate = (sc_mat_t *)track_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
        L->mem_exp_up   = (sc_mat_t *)track_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
        L->mem_exp_down = (sc_mat_t *)track_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
        for (uint32_t e = 0; e < hp.n_experts; ++e) {
            L->mem_exp_gate[e] = make_mat_q8_0(&pl, D, hp.moe_ff_dim, 0.1f);
            L->mem_exp_up[e]   = make_mat_q8_0(&pl, D, hp.moe_ff_dim, 0.1f);
            L->mem_exp_down[e] = make_mat_q8_0(&pl, hp.moe_ff_dim, D, 0.1f);
        }
    }

    sc_cpu_mtp_t mtp;
    mtp.eh_proj      = make_mat_q8_0(&pl, 2U * D, D, 0.1f);
    mtp.enorm        = make_ones_f32(&pl, D);
    mtp.hnorm        = make_ones_f32(&pl, HCD);
    mtp.hc_head_norm = make_ones_f32(&pl, HCD);
    mtp.hc_head_down = make_mat_q8_0(&pl, HCD, LR, 0.1f);
    mtp.hc_head_up   = make_mat_f32(&pl, LR, HCD, 0.1f);

    sc_cpu_ctx_t *c_f16_1t = NULL, *c_f16_4t = NULL, *c_q8_4t = NULL;
    CHECK(sc_cpu_create_synthetic(&c_f16_1t, &hp, 64U, true,  1U, &tok_embd, &ple_table, out_hc_n, &out_hc_d, &out_hc_u, &out_w, layers, &mtp) == 0, "create f16 1t");
    CHECK(sc_cpu_create_synthetic(&c_f16_4t, &hp, 64U, true,  4U, &tok_embd, &ple_table, out_hc_n, &out_hc_d, &out_hc_u, &out_w, layers, &mtp) == 0, "create f16 4t");
    CHECK(sc_cpu_create_synthetic(&c_q8_4t,  &hp, 64U, false, 4U, &tok_embd, &ple_table, out_hc_n, &out_hc_d, &out_hc_u, &out_w, layers, &mtp) == 0, "create q8 4t");

    const int32_t seq[25] = {
        5, 12, 33, 44, 127, 7, 19, 25, 88, 91,
        14, 2, 67, 73, 101, 4, 11, 55, 62, 127,
        8, 9, 10, 15, 22
    };
    float log1[128], log4[128], logq[128];
    float hn1[256], hn4[256], hnq[256];
    float mtp1[128], mtp4[128], mtpq[128];

    for (uint32_t p = 0; p < 25U; ++p) {
        bool need = (p == 24U);
        CHECK(sc_cpu_forward_token(c_f16_1t, seq[p], p, need, log1, hn1) == 0, "fwd f16 1t p=%u", p);
        CHECK(sc_cpu_forward_token(c_f16_4t, seq[p], p, need, log4, hn4) == 0, "fwd f16 4t p=%u", p);
        CHECK(sc_cpu_forward_token(c_q8_4t,  seq[p], p, need, logq, hnq) == 0, "fwd q8 4t p=%u",  p);
        int32_t nxt = seq[(p + 1U) % 25U];
        CHECK(sc_cpu_forward_mtp(c_f16_1t, nxt, hn1, p, need, mtp1, NULL) == 0, "mtp f16 1t p=%u", p);
        CHECK(sc_cpu_forward_mtp(c_f16_4t, nxt, hn4, p, need, mtp4, NULL) == 0, "mtp f16 4t p=%u", p);
        CHECK(sc_cpu_forward_mtp(c_q8_4t,  nxt, hnq, p, need, mtpq, NULL) == 0, "mtp q8 4t p=%u",  p);
    }

    for (int i = 0; i < 128; ++i) CHECK(isfinite(log1[i]) && isfinite(mtp1[i]), "non-finite output at %d", i);
    float d_thr = max_abs_diff(log1, log4, 128U);
    float d_mtp_thr = max_abs_diff(mtp1, mtp4, 128U);
    float cos_q8 = cosine_sim(log1, logq, 128U);
    float cos_mtp_q8 = cosine_sim(mtp1, mtpq, 128U);

    CHECK(d_thr < 1e-6f, "1t vs 4t trunk diff too large: %g", d_thr);
    CHECK(d_mtp_thr < 1e-6f, "1t vs 4t MTP diff too large: %g", d_mtp_thr);
    CHECK(cos_q8 > 0.999f, "KV F16 vs Q8_0 trunk cosine too low: %.6f", cos_q8);
    CHECK(cos_mtp_q8 > 0.999f, "KV F16 vs Q8_0 MTP cosine too low: %.6f", cos_mtp_q8);

    float log_repeat[128];
    sc_cpu_reset_state(c_f16_1t);
    for (uint32_t p = 0; p < 25U; ++p) {
        CHECK(sc_cpu_forward_token(c_f16_1t, seq[p], p, p == 24U, log_repeat, NULL) == 0, "repeat p=%u", p);
    }
    CHECK(max_abs_diff(log1, log_repeat, 128U) == 0.0f, "reset_state not bit-deterministic");

    sc_cpu_free(c_f16_1t);
    sc_cpu_free(c_f16_4t);
    sc_cpu_free(c_q8_4t);
    track_free_all(&pl);

    printf("PASS: End-to-end synthetic qwen4exp (4L+PLE+DN+QSA+MoE+MTP, 1t==4t diff=%.1e, KV-Q8 cos=%.6f, MTP cos=%.6f)\n",
           d_thr, cos_q8, cos_mtp_q8);
}

/* ---- Unit Test 5: Full-scale QSA > 2048 tokens (2060 tokens, top-512 pools + tail) ---- */
static void test_qsa_over_2048(void) {
    ptr_list_t pl;
    memset(&pl, 0, sizeof(pl));

    sc_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.n_layers             = 1U;
    hp.nextn_predict_layers = 0U;
    hp.hidden_size          = 32U;
    hp.hc_count             = 2U;
    hp.hc_low_rank          = 8U;
    hp.n_heads_q            = 4U;
    hp.n_heads_kv           = 2U;
    hp.key_length           = 32U;
    hp.value_length         = 32U;
    hp.rope_dim             = 16U;
    hp.rope_sections[0]     = 3; hp.rope_sections[1] = 3; hp.rope_sections[2] = 2; hp.rope_sections[3] = 0;
    hp.rope_freq_base       = 1e7f;
    hp.rms_eps              = 1e-6f;
    hp.idx_head_count       = 4U;
    hp.idx_key_length       = 32U;
    hp.idx_top_k            = 2048U;
    hp.n_experts            = 4U;
    hp.n_experts_used       = 2U;
    hp.moe_ff_dim           = 16U;
    hp.shared_ff_dim        = 16U;
    hp.ssm_conv_kernel      = 4U;
    hp.ssm_state_size       = 16U;
    hp.ssm_group_count      = 1U;
    hp.ssm_time_step_rank   = 1U;
    hp.ssm_inner_size       = 16U;
    hp.vocab_size           = 32U;
    hp.recurrent_layers[0]  = 0U;
    hp.compress_ratios[0]   = 4;

    const uint32_t D = hp.hidden_size, HC = hp.hc_count, HCD = HC * D, LR = hp.hc_low_rank;
    sc_mat_t tok_embd = make_mat_f32(&pl, D, hp.vocab_size, 0.5f);
    float   *out_hc_n = make_ones_f32(&pl, HCD);
    sc_mat_t out_hc_d = make_mat_f32(&pl, HCD, LR, 0.1f);
    sc_mat_t out_hc_u = make_mat_f32(&pl, LR, HCD, 0.1f);
    sc_mat_t out_w    = make_mat_f32(&pl, D, hp.vocab_size, 0.1f);

    sc_cpu_layer_t L;
    memset(&L, 0, sizeof(L));
    L.hc_attn_norm       = make_ones_f32(&pl, HCD);
    L.hc_attn_down_inj   = make_mat_f32(&pl, HCD, LR + HC, 0.1f);
    L.hc_attn_up         = make_mat_f32(&pl, LR, HCD, 0.1f);
    L.hc_ffn_norm        = make_ones_f32(&pl, HCD);
    L.hc_ffn_down_inj    = make_mat_f32(&pl, HCD, LR + HC, 0.1f);
    L.hc_ffn_up          = make_mat_f32(&pl, LR, HCD, 0.1f);
    L.attn_q             = make_mat_f32(&pl, D, hp.n_heads_q * hp.key_length * 2U, 0.1f);
    L.attn_k             = make_mat_f32(&pl, D, hp.n_heads_kv * hp.key_length, 0.1f);
    L.attn_v             = make_mat_f32(&pl, D, hp.n_heads_kv * hp.key_length, 0.1f);
    L.attn_output        = make_mat_f32(&pl, hp.n_heads_q * hp.key_length, D, 0.1f);
    L.attn_q_norm        = make_ones_f32(&pl, hp.key_length);
    L.attn_k_norm        = make_ones_f32(&pl, hp.key_length);
    L.idx_q_proj         = make_mat_f32(&pl, D, hp.idx_head_count * hp.idx_key_length, 0.2f);
    L.idx_k_proj         = make_mat_f32(&pl, D, hp.idx_key_length, 0.2f);
    L.idx_q_norm         = make_ones_f32(&pl, hp.idx_key_length);
    L.idx_k_norm         = make_ones_f32(&pl, hp.idx_key_length);
    L.ffn_gate_inp       = make_mat_f32(&pl, D, hp.n_experts, 0.2f);
    L.ffn_gate_inp_shexp = make_rand_f32(&pl, D, 0.2f);
    L.ffn_gate_shexp     = make_mat_f32(&pl, D, hp.shared_ff_dim, 0.1f);
    L.ffn_up_shexp       = make_mat_f32(&pl, D, hp.shared_ff_dim, 0.1f);
    L.ffn_down_shexp     = make_mat_f32(&pl, hp.shared_ff_dim, D, 0.1f);
    L.mem_exp_gate       = (sc_mat_t *)track_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
    L.mem_exp_up         = (sc_mat_t *)track_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
    L.mem_exp_down       = (sc_mat_t *)track_alloc(&pl, hp.n_experts * sizeof(sc_mat_t));
    for (uint32_t e = 0; e < hp.n_experts; ++e) {
        L.mem_exp_gate[e] = make_mat_f32(&pl, D, hp.moe_ff_dim, 0.1f);
        L.mem_exp_up[e]   = make_mat_f32(&pl, D, hp.moe_ff_dim, 0.1f);
        L.mem_exp_down[e] = make_mat_f32(&pl, hp.moe_ff_dim, D, 0.1f);
    }

    sc_cpu_ctx_t *ctx_f16 = NULL, *ctx_q8 = NULL;
    CHECK(sc_cpu_create_synthetic(&ctx_f16, &hp, 2100U, true,  1U, &tok_embd, NULL, out_hc_n, &out_hc_d, &out_hc_u, &out_w, &L, NULL) == 0, "create >2048 f16");
    CHECK(sc_cpu_create_synthetic(&ctx_q8,  &hp, 2100U, false, 1U, &tok_embd, NULL, out_hc_n, &out_hc_d, &out_hc_u, &out_w, &L, NULL) == 0, "create >2048 q8");

    float idx_scores[600];
    cap_t cap = { "indexer_score", 0, idx_scores, 600U, 0U };

    float lf16[32], lq8[32];
    for (uint32_t pos = 0; pos < 2061U; ++pos) {
        int32_t tok = (int32_t)((pos * 7U + 3U) % hp.vocab_size);
        bool last = (pos == 2060U); /* 2061 tokens -> 515 pools (>512!) + 1 tail token! */
        if (last) sc_cpu_set_dump_cb(ctx_f16, cap_cb, &cap);
        CHECK(sc_cpu_forward_token(ctx_f16, tok, pos, last, lf16, NULL) == 0, ">2048 f16 pos=%u", pos);
        CHECK(sc_cpu_forward_token(ctx_q8,  tok, pos, last, lq8,  NULL) == 0, ">2048 q8 pos=%u",  pos);
    }
    CHECK(cap.got == 515U, "expected 515 visible pools at pos=2060, got %zu", cap.got);
    for (uint32_t p = 0; p < 515U; ++p) CHECK(idx_scores[p] >= 0.0f && isfinite(idx_scores[p]), "invalid indexer score[%u]=%g", p, idx_scores[p]);
    for (int i = 0; i < 32; ++i) CHECK(isfinite(lf16[i]) && isfinite(lq8[i]), "non-finite >2048");
    float cos_sim = cosine_sim(lf16, lq8, 32U);
    CHECK(cos_sim > 0.999f, ">2048 QSA KV F16 vs Q8 cosine too low: %.6f", cos_sim);

    sc_cpu_free(ctx_f16);
    sc_cpu_free(ctx_q8);
    track_free_all(&pl);
    printf("PASS: QSA sparse top-512 pools + tail at 2061 tokens (515 visible pools, F16 vs Q8 cos=%.6f)\n", cos_sim);
}

/* ---- Unit Test 6: Win32 FILE_FLAG_NO_BUFFERING partial EOF-sector read (Shard 2 % 4096 == 192) ---- */
static void test_no_buffering_eof_sector(void) {
#ifdef _WIN32
    char tmp_dir[MAX_PATH], tmp_path[MAX_PATH];
    DWORD dlen = GetTempPathA(MAX_PATH, tmp_dir);
    CHECK(dlen > 0 && dlen < MAX_PATH, "GetTempPathA failed");
    UINT uid = GetTempFileNameA(tmp_dir, "sce", 0, tmp_path);
    CHECK(uid != 0, "GetTempFileNameA failed");

    const size_t file_len = 4096U + 192U; /* Exact Shard 2 tail modulus: % 4096 == 192 */
    uint8_t *ref = (uint8_t *)malloc(file_len);
    for (size_t i = 0; i < file_len; ++i) ref[i] = (uint8_t)((i * 131U + 17U) & 0xFFU);

    FILE *fp = fopen(tmp_path, "wb");
    CHECK(fp != NULL, "fopen temp write failed");
    if (fp) {
        CHECK(fwrite(ref, 1U, file_len, fp) == file_len, "fwrite temp failed");
        fclose(fp);
    }

    HANDLE h = CreateFileA(tmp_path, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, NULL);
    CHECK(h != INVALID_HANDLE_VALUE, "CreateFileA(NO_BUFFERING) failed");

    uint8_t *buf = (uint8_t *)_aligned_malloc(8192U, 4096U);
    CHECK(buf != NULL, "_aligned_malloc failed");
    if (h != INVALID_HANDLE_VALUE && buf != NULL) {
        /* Case A: final 80-byte PLE row inside partial EOF sector [4208..4288) */
        sc_slice_loc_t loc_a = sc_make_slice_loc(4208ULL, 80U, 1U, SC_TYPE_Q4_1);
        const void *pa = sc_cpu_pread_slice_nb((void *)h, loc_a, buf, 8192U);
        CHECK(pa != NULL && memcmp(pa, ref + 4208U, 80U) == 0, "EOF partial-sector read mismatch");

        /* Case B: 80-byte row straddling sector boundary into partial EOF sector [4032..4112) */
        sc_slice_loc_t loc_b = sc_make_slice_loc(4032ULL, 80U, 1U, SC_TYPE_Q4_1);
        const void *pb = sc_cpu_pread_slice_nb((void *)h, loc_b, buf, 8192U);
        CHECK(pb != NULL && memcmp(pb, ref + 4032U, 80U) == 0, "EOF straddle-sector read mismatch");

        /* Case C: out-of-bounds read past EOF [4240..4320) must return NULL cleanly */
        sc_slice_loc_t loc_c = sc_make_slice_loc(4240ULL, 80U, 1U, SC_TYPE_Q4_1);
        const void *pc = sc_cpu_pread_slice_nb((void *)h, loc_c, buf, 8192U);
        CHECK(pc == NULL, "past-EOF read should return NULL");
    }

    if (buf) _aligned_free(buf);
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    DeleteFileA(tmp_path);
    free(ref);
    printf("PASS: Win32 NO_BUFFERING partial EOF-sector (4288B, %%4096==192) + straddle + OOB guard\n");
#endif
}

static int run_self_tests(void) {
    test_ple_hash();
    test_imrope();
    test_exact_block_math();
    test_synthetic_end_to_end();
    test_qsa_over_2048();
    test_no_buffering_eof_sector();
    if (g_fails != 0) {
        fprintf(stderr, "SELF-TEST FAILED: %d errors\n", g_fails);
        return 1;
    }
    printf("ALL CPU REF SELF-TESTS PASSED\n");
    return 0;
}

/* ---- Real GGUF runner & tensor dumper ---- */

typedef struct {
    const char *dir;
    bool        enabled;
    FILE       *manifest;
} dump_ctx_t;

static void dump_cb(const char *name, int il, const float *data, size_t n_elems, void *user) {
    dump_ctx_t *dc = (dump_ctx_t *)user;
    if (!dc || !dc->enabled || !dc->dir) return;

    char fname[256];
    char path[512];
    if (il >= 0) {
        snprintf(fname, sizeof(fname), "%s-%d.bin", name, il);
    } else {
        snprintf(fname, sizeof(fname), "%s.bin", name);
    }
    snprintf(path, sizeof(path), "%s/%s", dc->dir, fname);

    FILE *fp = fopen(path, "wb");
    if (fp) {
        fwrite(data, sizeof(float), n_elems, fp);
        fclose(fp);
        if (dc->manifest) {
            fprintf(dc->manifest, "%s %zu\n", fname, n_elems);
        }
    }
}

static int parse_csv_tokens(const char *csv, int32_t **out_toks, size_t *out_n) {
    size_t cap = 64U, n = 0U;
    int32_t *arr = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!arr) return -1;
    const char *p = csv;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') ++p;
        if (!*p) break;
        char *end = NULL;
        long val = strtol(p, &end, 10);
        if (end == p) { free(arr); return -1; }
        if (n == cap) {
            cap *= 2U;
            arr = (int32_t *)realloc(arr, cap * sizeof(int32_t));
        }
        arr[n++] = (int32_t)val;
        p = end;
    }
    *out_toks = arr;
    *out_n    = n;
    return 0;
}

static int read_bin_tokens(const char *path, int32_t **out_toks, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || (sz % 4L) != 0L) { fclose(fp); return -1; }
    size_t n = (size_t)(sz / 4L);
    int32_t *arr = (int32_t *)malloc(n * sizeof(int32_t));
    if (!arr || fread(arr, 4U, n, fp) != n) {
        free(arr);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *out_toks = arr;
    *out_n    = n;
    return 0;
}

static int32_t argmax_f32(const float *x, uint32_t n) {
    uint32_t best = 0U;
    float best_v = x[0];
    for (uint32_t i = 1U; i < n; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best = i;
        }
    }
    return (int32_t)best;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s --self-test\n"
            "  %s --run <shard1> <shard2> (--tokens <csv> | --tokens-bin <file>)\n"
            "     [--dump-dir <dir>] [--gen <n>] [--kv-f16 | --kv-q8] [--ctx <n>] [--threads <n>] [--mtp]\n",
            prog, prog);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "--self-test") == 0) {
        return run_self_tests();
    }

    const char *shard1 = NULL, *shard2 = NULL;
    const char *tokens_csv = NULL, *tokens_bin = NULL, *dump_dir = NULL;
    uint32_t n_gen = 0U, max_ctx = 4096U, n_threads = 8U;
    bool kv_f16 = false, run_mtp = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--run") == 0 && i + 2 < argc) {
            shard1 = argv[++i];
            shard2 = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens_csv = argv[++i];
        } else if (strcmp(argv[i], "--tokens-bin") == 0 && i + 1 < argc) {
            tokens_bin = argv[++i];
        } else if (strcmp(argv[i], "--dump-dir") == 0 && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) {
            n_gen = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            max_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--kv-f16") == 0) {
            kv_f16 = true;
        } else if (strcmp(argv[i], "--kv-q8") == 0) {
            kv_f16 = false;
        } else if (strcmp(argv[i], "--mtp") == 0) {
            run_mtp = true;
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    if (!shard1 || !shard2 || (!tokens_csv && !tokens_bin)) {
        usage(argv[0]);
        return 1;
    }

    int32_t *toks = NULL;
    size_t n_toks = 0U;
    int rc = tokens_bin ? read_bin_tokens(tokens_bin, &toks, &n_toks)
                        : parse_csv_tokens(tokens_csv, &toks, &n_toks);
    if (rc != 0 || n_toks == 0U) {
        fprintf(stderr, "Error: failed to parse tokens\n");
        return 1;
    }
    if (max_ctx < (uint32_t)(n_toks + n_gen + 8U)) {
        max_ctx = (uint32_t)(n_toks + n_gen + 8U);
    }

    char err[512];
    sc_cpu_ctx_t *ctx = NULL;
    printf("Loading GGUF shards (kv=%s, max_ctx=%u, threads=%u)...\n",
           kv_f16 ? "f16" : "q8_0", max_ctx, n_threads);
    if (sc_cpu_load_gguf(&ctx, shard1, shard2, max_ctx, kv_f16, n_threads, err, sizeof(err)) != 0) {
        fprintf(stderr, "Load failed: %s\n", err);
        free(toks);
        return 1;
    }

    const sc_hparams_t *hp = sc_cpu_hparams(ctx);
    float *logits  = (float *)malloc((size_t)hp->vocab_size * sizeof(float));
    float *h_nextn = (float *)malloc((size_t)hp->hc_count * hp->hidden_size * sizeof(float));
    if (!logits || !h_nextn) {
        fprintf(stderr, "OOM allocating logits/h_nextn\n");
        free(logits); free(h_nextn); free(toks); sc_cpu_free(ctx);
        return 1;
    }

    dump_ctx_t dc = { dump_dir, false, NULL };
    if (dump_dir) {
        sc_mkdir(dump_dir);
        char mpath[512];
        snprintf(mpath, sizeof(mpath), "%s/manifest.txt", dump_dir);
        dc.manifest = fopen(mpath, "w");
        sc_cpu_set_dump_cb(ctx, dump_cb, &dc);
    }

    for (size_t i = 0; i < n_toks; ++i) {
        bool is_last = (i + 1U == n_toks);
        dc.enabled = (dump_dir != NULL && is_last);
        if (sc_cpu_forward_token(ctx, toks[i], (uint32_t)i, is_last, logits, h_nextn) != 0) {
            fprintf(stderr, "Forward failed at prompt pos %zu\n", i);
            if (dc.manifest) fclose(dc.manifest);
            free(logits); free(h_nextn); free(toks); sc_cpu_free(ctx);
            return 1;
        }
        if (run_mtp && !is_last) {
            if (sc_cpu_forward_mtp(ctx, toks[i + 1U], h_nextn, (uint32_t)i, false, NULL, NULL) != 0) {
                fprintf(stderr, "MTP prefill failed at pos %zu\n", i);
                return 1;
            }
        }
    }

    int32_t next_tok = argmax_f32(logits, hp->vocab_size);
    printf("PREFILL_TOP1: %d (logit=%.6f)\n", next_tok, logits[next_tok]);

    if (run_mtp) {
        dc.enabled = (dump_dir != NULL);
        float *mtp_logits = (float *)malloc((size_t)hp->vocab_size * sizeof(float));
        if (sc_cpu_forward_mtp(ctx, next_tok, h_nextn, (uint32_t)(n_toks - 1U), true, mtp_logits, NULL) == 0) {
            int32_t draft_tok = argmax_f32(mtp_logits, hp->vocab_size);
            printf("MTP_TOP1: %d (logit=%.6f)\n", draft_tok, mtp_logits[draft_tok]);
        }
        free(mtp_logits);
    }

    dc.enabled = false;
    if (n_gen > 0U) {
        printf("GEN_TOKENS: %d", next_tok);
        fflush(stdout);
        int32_t cur_tok = next_tok;
        for (uint32_t g = 1U; g < n_gen; ++g) {
            uint32_t pos = (uint32_t)(n_toks - 1U + g);
            if (sc_cpu_forward_token(ctx, cur_tok, pos, true, logits, NULL) != 0) {
                fprintf(stderr, "\nGenerate failed at step %u\n", g);
                break;
            }
            cur_tok = argmax_f32(logits, hp->vocab_size);
            printf(",%d", cur_tok);
            fflush(stdout);
        }
        printf("\n");
    }

    if (dc.manifest) fclose(dc.manifest);
    free(logits);
    free(h_nextn);
    free(toks);
    sc_cpu_free(ctx);
    return 0;
}
