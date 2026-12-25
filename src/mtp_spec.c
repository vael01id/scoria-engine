#include "scoria_mtp.h"
#include "scoria_sam.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float    p;
    uint32_t id;
} sc_prob_item_t;

#define SC_PLD_HT_BITS     11U
#define SC_PLD_HT_SIZE     (1U << SC_PLD_HT_BITS) /* 2048 entries x 4B x 2 tables = 16 KB (L1-resident) */
#define SC_PLD_HT_MASK     (SC_PLD_HT_SIZE - 1U)
#define SC_PLD_CORPUS_HALF 32768U /* 32768 4-grams + 32768 3-grams = 65536 entries (2.0 MiB) */
#define SC_PLD_CORPUS_CAP  (2U * SC_PLD_CORPUS_HALF)
#define SC_PLD_CORPUS_MASK (SC_PLD_CORPUS_HALF - 1U)
#define SC_PLD_FILE_MAGIC  0x444C5053U /* "SPLD" */
#define SC_PLD_FILE_VER    1U

#define SC_ST_MAX_DEPTH    12U
#define SC_ST_MAX_CTX      8U
#define SC_ST_MAX_NODES    131072U /* 131072 * 24 B = 3.0 MiB (lazy when enable_suffix_tree) */
#define SC_ST_ROOT_HT_BITS 13U
#define SC_ST_ROOT_HT_SIZE (1U << SC_ST_ROOT_HT_BITS) /* 8192 * 4 B = 32 KB */
#define SC_ST_ROOT_HT_MASK (SC_ST_ROOT_HT_SIZE - 1U)
#define SC_ST_MAX_FANOUT   16U
#define SC_ST_TOP_B        3U
#define SC_ST_DFS_BUDGET   128U

#define SC_SAM_MAX_STATES   24576U /* 24576 * 20 B = 480 KiB */
#define SC_SAM_MAX_EDGES    40960U /* 40960 * 16 B = 640 KiB */
#define SC_SAM_HT_BITS      16U
#define SC_SAM_HT_SIZE      (1U << SC_SAM_HT_BITS) /* 65536 * 4 B = 256 KiB -> total 1.34 MiB (<= 2 MiB) */
#define SC_SAM_HT_MASK      (SC_SAM_HT_SIZE - 1U)
#define SC_SAM_HT_LIMIT     40000U
#define SC_SAM_REBUILD_TAIL 2048U
#define SC_SAM_MIN_MATCH    3U

typedef struct {
    int32_t  link;
    uint32_t len;
    uint32_t end_pos;
    uint32_t first_edge;
    uint32_t hits;
} sc_sam_state_t; /* 20 bytes */

typedef struct {
    uint32_t state;
    int32_t  tok;
    uint32_t to;
    uint32_t next_edge;
} sc_sam_edge_t; /* 16 bytes */

typedef struct {
    sc_sam_state_t states[SC_SAM_MAX_STATES];
    sc_sam_edge_t  edges[SC_SAM_MAX_EDGES];
    uint32_t       ht[SC_SAM_HT_SIZE];
    uint32_t       n_states;
    uint32_t       n_edges;
    uint32_t       ht_used;
    uint32_t       last;
    uint32_t       match_len;
    uint32_t       match_end;
    uint32_t       match_hits;
} sc_sam_t; /* ~1.34 MiB fixed L3-friendly arena */

typedef struct {
    int32_t  tok;
    uint32_t count;
    uint32_t last_end;
    uint32_t prev_end;
    uint32_t first_child;
    uint32_t next_sibling;
} sc_st_node_t;

typedef struct {
    sc_st_node_t *nodes;
    uint32_t      n_nodes;
    uint32_t     *root_ht;
    uint32_t      active[SC_ST_MAX_DEPTH + 1U];
} sc_suffix_tree_t;

typedef struct {
    int32_t tokens[SC_SPEC_MAX_K];
    uint8_t len;
    float   exp_accept;
    uint32_t last_end;
} sc_st_path_t;

typedef struct {
    uint64_t key;                 /* 64-bit hash of exact 3- or 4-gram (0 = empty) */
    int32_t  next[SC_MTP_MAX_K];  /* up to 5 continuation tokens */
    uint8_t  len;                 /* valid continuation count 1..SC_MTP_MAX_K, 0 = empty */
    uint8_t  ngram;               /* 3 or 4 */
    uint16_t hits;                /* frequency/aging counter for LRU eviction */
} sc_pld_corpus_entry_t;          /* 32 bytes */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_slots;
    uint32_t n_valid;
} sc_pld_file_hdr_t;

#define SC_SPARSE_PROB_MAX 256U
#define SC_PENALTY_WIN_TOKS  256U
#define SC_PENALTY_SEEN_CAP  272U

#define SC_TR_UNI_CAP      65536U /* 65536 * 16 B = 1.00 MiB */
#define SC_TR_UNI_MASK     (SC_TR_UNI_CAP - 1U)
#define SC_TR_BI_CAP       32768U /* 32768 * 16 B = 0.50 MiB -> total 1.50 MiB (< 2 MB L3!) */
#define SC_TR_BI_MASK      (SC_TR_BI_CAP - 1U)

typedef struct {
    int32_t key_p1;  /* tok + 1 (0 = empty) */
    int32_t cand[3]; /* Top-3 target candidates (c0, c1, c2) */
} sc_tr_uni_t;       /* 16 bytes */

typedef struct {
    uint64_t key;    /* splitmix64((prev, cur)) | 1 (0 = empty) */
    int32_t  next;
    uint8_t  hits;
    uint8_t  pad[3];
} sc_tr_bi_t;        /* 16 bytes */

typedef struct {
    sc_tr_uni_t uni[SC_TR_UNI_CAP];
    sc_tr_bi_t  bi[SC_TR_BI_CAP];
} sc_tok_recycle_t;  /* 1.50 MiB */

typedef struct {
    uint32_t n;
    int32_t  id[SC_SPARSE_PROB_MAX];
    float    p[SC_SPARSE_PROB_MAX];
} sc_sparse_prob_t;

struct sc_spec_ctx {
    sc_spec_backend_t be;
    sc_spec_config_t  cfg;

    uint32_t  pos;
    uint32_t  cur_k;
    uint32_t  cur_pld_k;
    uint32_t  pld_cooldown;
    float     ema_accept;
    float     mtp_fb_acc_ema;
    uint32_t  mtp_fb_steps;
    float     hybrid_al_ema;
    float     hybrid_bail_ema;
    uint32_t  hybrid_df2_steps;
    uint32_t  hybrid_mtp_left;
    bool      hybrid_in_mtp;
    float     pld_ema;
    uint64_t  rng;

    /* Token history + O(1) 3-gram/4-gram hash tables for Prompt-Lookup drafting (G7 + LL8) */
    int32_t  *hist;
    size_t    hist_len;
    size_t    hist_cap;
    uint32_t  pld_h3[SC_PLD_HT_SIZE];
    uint32_t  pld_h4[SC_PLD_HT_SIZE];
    sc_pld_corpus_entry_t *pld_corpus; /* optional 65536-entry persistent cross-session table */
    sc_suffix_tree_t      *suffix_tree; /* optional SuffixDecoding CPU suffix tree */
    sc_sam_t              *sam;         /* P9-1: O(1) amortized SAM-Decoding automaton (1.34 MiB) */
    sc_burst_sam_t        *sam_burst;   /* Track 6: lazy <=64K Burst Speculative Editing SAM (<4 MiB) */
    bool                   sam_burst_skip_next;
    sc_tok_recycle_t      *tok_recycle; /* P6-5: L3 <2 MB Top-3 adjacency table */

    /* Trunk hidden state buffers (size h_dim each, NULL if h_dim == 0) */
    float    *last_h;
    float    *h_all;       /* [(1 + SC_SPEC_MAX_K) * h_dim] */
    float    *h_mtp[2];    /* ping-pong buffers [h_dim] for iterative MTP */
    bool      has_last_h;
    uint32_t  last_h_slot; /* GPU-resident h_nextn slot index for zero-copy greedy MTP */

    /* Logit & probability scratch buffers */
    float          *logits_all;    /* [(1 + SC_SPEC_MAX_K) * vocab_size] */
    float          *draft_logits;  /* [vocab_size] */
    float          *draft_probs;   /* lazily allocated: [SC_MTP_MAX_K * vocab_size] */
    float          *target_probs;  /* lazily allocated: [vocab_size] */
    float          *resid_probs;   /* lazily allocated: [vocab_size] */
    sc_prob_item_t *cand_buf;      /* lazily allocated: [vocab_size] */
    sc_sparse_prob_t draft_sp[SC_SPEC_MAX_K];
    sc_sparse_prob_t target_sp;

    /* P8-1 persistent GPU penalty bitset synchronized to last SC_PENALTY_WIN_TOKS history tokens */
    uint32_t       *pen_bits;
    uint32_t        pen_words;
    int32_t         pen_prev_tok[SC_PENALTY_WIN_TOKS];
    uint32_t        n_pen_prev;

    /* Telemetry counters */
    uint64_t total_steps;
    uint64_t total_emitted;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t mtp_drafted;
    uint64_t mtp_accepted;
    uint64_t pld_drafted;
    uint64_t pld_accepted;
    uint64_t tr_drafted;
    uint64_t tr_accepted;
    uint64_t asd_accepted;
    uint64_t evict_truncated;
    uint64_t self_drafted;
    uint64_t self_accepted;
    uint64_t df2_drafted;
    uint64_t df2_accepted;
    uint64_t burst_steps;
    uint64_t burst_drafted;
    uint64_t burst_accepted;
    uint64_t replay_count;
};

/* ---- Deterministic xorshift64* PRNG ---- */

static inline uint64_t rng_next_u64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static inline double rng_uniform01(uint64_t *state) {
    return (double)(rng_next_u64(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* ---- History buffer helper ---- */

static int hist_reserve(sc_spec_ctx_t *ctx, size_t need) {
    if (need <= ctx->hist_cap) return 0;
    size_t cap = ctx->hist_cap ? ctx->hist_cap : 4096U;
    while (cap < need) cap *= 2U;
    int32_t *p = (int32_t *)realloc(ctx->hist, cap * sizeof(int32_t));
    if (!p) return -1;
    ctx->hist     = p;
    ctx->hist_cap = cap;
    return 0;
}

static inline uint32_t pld_hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = (uint32_t)a * 2654435761U ^ (uint32_t)b * 2246822519U ^ (uint32_t)c * 3266489917U;
    h ^= h >> 16;
    return h & SC_PLD_HT_MASK;
}

static inline uint32_t pld_hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint32_t h = (uint32_t)a * 2654435761U ^ (uint32_t)b * 2246822519U
               ^ (uint32_t)c * 3266489917U ^ (uint32_t)d * 668265263U;
    h ^= h >> 16;
    return h & SC_PLD_HT_MASK;
}

static inline uint64_t splitmix64_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t pld_key3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = splitmix64_mix((uint64_t)(uint32_t)a ^ 0x3333333333333333ULL);
    h = splitmix64_mix(h ^ (uint64_t)(uint32_t)b);
    h = splitmix64_mix(h ^ (uint64_t)(uint32_t)c);
    return h ? h : 1ULL;
}

static inline uint64_t pld_key4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = splitmix64_mix((uint64_t)(uint32_t)a ^ 0x4444444444444444ULL);
    h = splitmix64_mix(h ^ (uint64_t)(uint32_t)b);
    h = splitmix64_mix(h ^ (uint64_t)(uint32_t)c);
    h = splitmix64_mix(h ^ (uint64_t)(uint32_t)d);
    return h ? h : 1ULL;
}

static inline void pld_corpus_insert_head(sc_pld_corpus_entry_t *e, uint64_t key, uint8_t ngram, int32_t tok) {
    if (e->len == 0U) {
        e->key     = key;
        e->next[0] = tok;
        e->len     = 1U;
        e->ngram   = ngram;
        e->hits    = 1U;
    } else if (e->key == key) {
        if (e->next[0] == tok) {
            if (e->hits < 65535U) e->hits++;
        } else if (e->hits <= 1U) {
            e->next[0] = tok;
            e->len     = 1U;
            e->hits    = 1U;
        } else {
            e->hits--;
        }
    } else {
        if (e->hits <= 1U) {
            e->key     = key;
            e->next[0] = tok;
            e->len     = 1U;
            e->ngram   = ngram;
            e->hits    = 1U;
        } else {
            e->hits--;
        }
    }
}

static inline void pld_corpus_index_at(sc_spec_ctx_t *ctx, size_t idx) {
    sc_pld_corpus_entry_t *corp = ctx->pld_corpus;
    if (!corp) return;
    const int32_t *h = ctx->hist;
    const int32_t tok = h[idx];
    for (uint32_t j = 0U; j < SC_MTP_MAX_K; ++j) {
        if (idx >= (size_t)(4U + j)) {
            size_t s4 = idx - (size_t)(4U + j);
            uint64_t k4 = pld_key4(h[s4], h[s4 + 1U], h[s4 + 2U], h[s4 + 3U]);
            sc_pld_corpus_entry_t *e4 = &corp[(uint32_t)(k4 & SC_PLD_CORPUS_MASK)];
            if (j == 0U) {
                pld_corpus_insert_head(e4, k4, 4U, tok);
            } else if (e4->key == k4 && e4->len == (uint8_t)j) {
                e4->next[j] = tok;
                e4->len     = (uint8_t)(j + 1U);
            }
        }
        if (idx >= (size_t)(3U + j)) {
            size_t s3 = idx - (size_t)(3U + j);
            uint64_t k3 = pld_key3(h[s3], h[s3 + 1U], h[s3 + 2U]);
            sc_pld_corpus_entry_t *e3 = &corp[SC_PLD_CORPUS_HALF + (uint32_t)(k3 & SC_PLD_CORPUS_MASK)];
            if (j == 0U) {
                pld_corpus_insert_head(e3, k3, 3U, tok);
            } else if (e3->key == k3 && e3->len == (uint8_t)j) {
                e3->next[j] = tok;
                e3->len     = (uint8_t)(j + 1U);
            }
        }
    }
}

static uint32_t pld_corpus_lookup(const sc_spec_ctx_t *ctx, uint32_t max_k, int32_t *out_draft, bool high_conf_only);

static inline uint32_t sam_edge_hash(uint32_t state, int32_t tok) {
    uint32_t h = state * 2654435761U ^ (uint32_t)tok * 2246822519U;
    h ^= h >> 16;
    return h & SC_SAM_HT_MASK;
}

static void sam_reset(sc_sam_t *sam) {
    if (!sam) return;
    memset(sam->ht, 0, sizeof(sam->ht));
    sam->states[0].link       = -1;
    sam->states[0].len        = 0U;
    sam->states[0].end_pos    = UINT32_MAX;
    sam->states[0].first_edge = 0U;
    sam->states[0].hits       = 0U;
    sam->n_states   = 1U;
    sam->n_edges    = 1U; /* 0 = empty sentinel */
    sam->ht_used    = 0U;
    sam->last       = 0U;
    sam->match_len  = 0U;
    sam->match_end  = UINT32_MAX;
    sam->match_hits = 0U;
}

static uint32_t sam_edge_find_idx(const sc_sam_t *sam, uint32_t state, int32_t tok) {
    uint32_t h = sam_edge_hash(state, tok);
    for (uint32_t i = 0U; i < SC_SAM_HT_SIZE; ++i) {
        uint32_t eidx = sam->ht[(h + i) & SC_SAM_HT_MASK];
        if (eidx == 0U) return 0U;
        if (sam->edges[eidx].state == state && sam->edges[eidx].tok == tok) return eidx;
    }
    return 0U;
}

static bool sam_edge_add(sc_sam_t *sam, uint32_t state, int32_t tok, uint32_t to) {
    if (sam->n_edges >= SC_SAM_MAX_EDGES || sam->ht_used >= SC_SAM_HT_LIMIT) return false;
    uint32_t h = sam_edge_hash(state, tok);
    for (uint32_t i = 0U; i < SC_SAM_HT_SIZE; ++i) {
        uint32_t slot = (h + i) & SC_SAM_HT_MASK;
        uint32_t eidx = sam->ht[slot];
        if (eidx == 0U) {
            eidx = sam->n_edges++;
            sam->edges[eidx].state     = state;
            sam->edges[eidx].tok       = tok;
            sam->edges[eidx].to        = to;
            sam->edges[eidx].next_edge = sam->states[state].first_edge;
            sam->states[state].first_edge = eidx;
            sam->ht[slot] = eidx;
            sam->ht_used++;
            return true;
        }
        if (sam->edges[eidx].state == state && sam->edges[eidx].tok == tok) {
            sam->edges[eidx].to = to;
            return true;
        }
    }
    return false;
}

static bool sam_push_raw(sc_sam_t *sam, int32_t tok, uint32_t idx) {
    if (sam->n_states >= SC_SAM_MAX_STATES) return false;
    uint32_t cur = sam->n_states++;
    sam->states[cur].link       = 0;
    sam->states[cur].len        = sam->states[sam->last].len + 1U;
    sam->states[cur].end_pos    = idx;
    sam->states[cur].first_edge = 0U;
    sam->states[cur].hits       = 1U;

    int32_t p = (int32_t)sam->last;
    while (p != -1 && sam_edge_find_idx(sam, (uint32_t)p, tok) == 0U) {
        if (!sam_edge_add(sam, (uint32_t)p, tok, cur)) return false;
        p = sam->states[p].link;
    }

    if (p == -1) {
        sam->states[cur].link = 0;
        sam->match_len  = 0U;
        sam->match_end  = UINT32_MAX;
        sam->match_hits = 0U;
    } else {
        uint32_t q_eidx = sam_edge_find_idx(sam, (uint32_t)p, tok);
        uint32_t q      = sam->edges[q_eidx].to;
        uint32_t mlen   = sam->states[p].len + 1U;
        uint32_t mend   = sam->states[q].end_pos;
        uint32_t mhits  = sam->states[q].hits;
        if (mlen == sam->states[q].len) {
            sam->states[cur].link  = (int32_t)q;
            sam->states[q].end_pos = idx;
            if (sam->states[q].hits < 65535U) sam->states[q].hits++;
        } else {
            if (sam->n_states >= SC_SAM_MAX_STATES) return false;
            uint32_t clone = sam->n_states++;
            sam->states[clone].link       = sam->states[q].link;
            sam->states[clone].len        = mlen;
            sam->states[clone].end_pos    = idx;
            sam->states[clone].first_edge = 0U;
            sam->states[clone].hits       = (mhits < 65535U) ? (mhits + 1U) : 65535U;
            for (uint32_t e = sam->states[q].first_edge; e != 0U; e = sam->edges[e].next_edge) {
                if (!sam_edge_add(sam, clone, sam->edges[e].tok, sam->edges[e].to)) return false;
            }
            for (; p != -1; p = sam->states[p].link) {
                uint32_t eidx = sam_edge_find_idx(sam, (uint32_t)p, tok);
                if (eidx == 0U || sam->edges[eidx].to != q) break;
                sam->edges[eidx].to = clone;
            }
            sam->states[q].link   = (int32_t)clone;
            sam->states[cur].link = (int32_t)clone;
        }
        sam->match_len  = mlen;
        sam->match_end  = mend;
        sam->match_hits = mhits;
    }
    sam->last = cur;
    return true;
}

static void pld_sam_push(sc_sam_t *sam, const int32_t *hist, size_t idx) {
    if (!sam || !hist) return;
    if (sam->n_states + 2U >= SC_SAM_MAX_STATES ||
        sam->n_edges + 32U >= SC_SAM_MAX_EDGES ||
        sam->ht_used + 32U >= SC_SAM_HT_LIMIT ||
        !sam_push_raw(sam, hist[idx], (uint32_t)idx)) {
        sam_reset(sam);
        size_t start = (idx > SC_SAM_REBUILD_TAIL) ? (idx - SC_SAM_REBUILD_TAIL) : 0U;
        for (size_t j = start; j <= idx; ++j) {
            if (!sam_push_raw(sam, hist[j], (uint32_t)j)) {
                sam_reset(sam);
                break;
            }
        }
    }
}

static uint32_t sam_lookup(const sc_spec_ctx_t *ctx, uint32_t max_k, int32_t *out_draft, bool high_conf_only) {
    const sc_sam_t *sam = ctx->sam;
    const size_t hl = ctx->hist_len;
    if (!sam || !ctx->hist || !out_draft || max_k == 0U || hl < SC_SAM_MIN_MATCH + 1U) return 0U;
    if (sam->match_len < SC_SAM_MIN_MATCH || sam->match_end == UINT32_MAX) return 0U;
    if (high_conf_only && sam->match_len < 4U && sam->match_hits < 2U) return 0U;
    const size_t min_start = (ctx->cfg.pld_window > 0U && hl > (size_t)ctx->cfg.pld_window)
                           ? (hl - (size_t)ctx->cfg.pld_window) : 0U;
    const size_t m_end = (size_t)sam->match_end;
    if (m_end < min_start || m_end + 1U >= hl) return 0U;
    if (max_k > SC_SPEC_MAX_K) max_k = SC_SPEC_MAX_K;
    const size_t cont = m_end + 1U;
    const size_t avail = hl - cont;
    const uint32_t take = (avail < (size_t)max_k) ? (uint32_t)avail : max_k;
    for (uint32_t j = 0U; j < take; ++j) out_draft[j] = ctx->hist[cont + (size_t)j];
    return take;
}

static inline uint32_t st_tok_hash(int32_t tok) {
    uint32_t x = (uint32_t)tok * 2654435761U;
    return (x ^ (x >> 16)) & SC_ST_ROOT_HT_MASK;
}

static int st_ensure(sc_spec_ctx_t *ctx) {
    if (ctx->suffix_tree) return 0;
    sc_suffix_tree_t *st = (sc_suffix_tree_t *)calloc(1U, sizeof(sc_suffix_tree_t));
    if (!st) return -1;
    st->nodes   = (sc_st_node_t *)calloc(SC_ST_MAX_NODES, sizeof(sc_st_node_t));
    st->root_ht = (uint32_t *)calloc(SC_ST_ROOT_HT_SIZE, sizeof(uint32_t));
    if (!st->nodes || !st->root_ht) {
        free(st->nodes);
        free(st->root_ht);
        free(st);
        return -1;
    }
    st->n_nodes = 1U; /* node 0 = root */
    ctx->suffix_tree = st;
    return 0;
}

static void st_reset(sc_suffix_tree_t *st) {
    if (!st) return;
    memset(st->nodes, 0, sizeof(sc_st_node_t));
    memset(st->root_ht, 0, SC_ST_ROOT_HT_SIZE * sizeof(uint32_t));
    memset(st->active, 0, sizeof(st->active));
    st->n_nodes = 1U;
}

static void st_free(sc_suffix_tree_t *st) {
    if (!st) return;
    free(st->nodes);
    free(st->root_ht);
    free(st);
}

static uint32_t st_find_child_readonly(const sc_suffix_tree_t *st, uint32_t parent, int32_t tok) {
    if (parent == 0U) {
        uint32_t h = st_tok_hash(tok);
        for (uint32_t p = 0U; p < 32U; ++p) {
            uint32_t c = st->root_ht[(h + p) & SC_ST_ROOT_HT_MASK];
            if (c == 0U) return 0U;
            if (st->nodes[c].tok == tok) return c;
        }
        return 0U;
    }
    for (uint32_t c = st->nodes[parent].first_child; c != 0U; c = st->nodes[c].next_sibling) {
        if (st->nodes[c].tok == tok) return c;
    }
    return 0U;
}

static uint32_t st_find_or_add_child(sc_suffix_tree_t *st, uint32_t parent, int32_t tok) {
    if (parent == 0U) {
        uint32_t h = st_tok_hash(tok);
        for (uint32_t p = 0U; p < 32U; ++p) {
            uint32_t slot = (h + p) & SC_ST_ROOT_HT_MASK;
            uint32_t c = st->root_ht[slot];
            if (c == 0U) {
                if (st->n_nodes >= SC_ST_MAX_NODES) return 0U;
                c = st->n_nodes++;
                st->nodes[c] = (sc_st_node_t){
                    .tok = tok, .count = 0U, .last_end = UINT32_MAX,
                    .prev_end = UINT32_MAX, .first_child = 0U, .next_sibling = 0U
                };
                st->root_ht[slot] = c;
                return c;
            }
            if (st->nodes[c].tok == tok) return c;
        }
        return 0U;
    }
    uint32_t n_sib = 0U;
    for (uint32_t c = st->nodes[parent].first_child; c != 0U; c = st->nodes[c].next_sibling) {
        if (st->nodes[c].tok == tok) return c;
        n_sib++;
    }
    if (n_sib >= SC_ST_MAX_FANOUT || st->n_nodes >= SC_ST_MAX_NODES) return 0U;
    uint32_t c = st->n_nodes++;
    st->nodes[c] = (sc_st_node_t){
        .tok = tok, .count = 0U, .last_end = UINT32_MAX,
        .prev_end = UINT32_MAX, .first_child = 0U,
        .next_sibling = st->nodes[parent].first_child
    };
    st->nodes[parent].first_child = c;
    return c;
}

static inline void st_push(sc_suffix_tree_t *st, const int32_t *hist, size_t idx) {
    if (!st) return;
    const int32_t tok = hist[idx];
    st->active[0] = 0U;
    for (uint32_t d = SC_ST_MAX_DEPTH; d-- > 0U; ) {
        uint32_t parent = st->active[d];
        if (d > 0U && parent == 0U) {
            st->active[d + 1U] = 0U;
            continue;
        }
        uint32_t c = st_find_or_add_child(st, parent, tok);
        if (c != 0U) {
            st->nodes[c].count++;
            if (st->nodes[c].last_end != (uint32_t)idx) {
                st->nodes[c].prev_end = st->nodes[c].last_end;
                st->nodes[c].last_end = (uint32_t)idx;
            }
        }
        st->active[d + 1U] = c;
    }
}

static void st_dfs_best(
    const sc_suffix_tree_t *st,
    const int32_t          *hist,
    size_t                  hl,
    size_t                  min_start,
    uint32_t                node,
    uint32_t                depth,
    uint32_t                max_k,
    float                   path_prob,
    float                   cur_score,
    bool                    high_conf_only,
    uint32_t               *budget,
    int32_t                 cur_path[SC_SPEC_MAX_K],
    sc_st_path_t           *best
) {
    if (depth > 0U && (cur_score > best->exp_accept ||
        (cur_score == best->exp_accept && depth > best->len))) {
        best->len        = (uint8_t)depth;
        best->exp_accept = cur_score;
        best->last_end   = st->nodes[node].last_end;
        memcpy(best->tokens, cur_path, (size_t)depth * sizeof(int32_t));
    }
    if (depth >= max_k || *budget == 0U) return;
    (*budget)--;

    uint32_t cands[SC_ST_TOP_B];
    uint32_t cand_cnt[SC_ST_TOP_B];
    uint32_t n_cand = 0U;
    uint32_t tot_cnt = 0U;

    for (uint32_t c = st->nodes[node].first_child; c != 0U; c = st->nodes[c].next_sibling) {
        if ((size_t)st->nodes[c].last_end < min_start) continue;
        uint32_t cnt = st->nodes[c].count;
        tot_cnt += cnt;
        uint32_t ins = n_cand;
        while (ins > 0U && (cnt > cand_cnt[ins - 1U] ||
               (cnt == cand_cnt[ins - 1U] && st->nodes[c].last_end > st->nodes[cands[ins - 1U]].last_end))) {
            if (ins < SC_ST_TOP_B) {
                cands[ins]    = cands[ins - 1U];
                cand_cnt[ins] = cand_cnt[ins - 1U];
            }
            ins--;
        }
        if (ins < SC_ST_TOP_B) {
            cands[ins]    = c;
            cand_cnt[ins] = cnt;
            if (n_cand < SC_ST_TOP_B) n_cand++;
        }
    }

    if (tot_cnt == 0U) {
        /* Leaf past SC_ST_MAX_DEPTH: continue along matching history slice if prior occurrence exists */
        uint32_t ref_end = (st->nodes[node].last_end < (uint32_t)(hl - 1U))
                         ? st->nodes[node].last_end : st->nodes[node].prev_end;
        if (ref_end != UINT32_MAX && (size_t)ref_end >= min_start && (size_t)ref_end + 1U < hl) {
            uint32_t d = depth;
            float    s = cur_score;
            size_t   p = (size_t)ref_end + 1U;
            while (d < max_k && p < hl) {
                cur_path[d++] = hist[p++];
                s += path_prob;
            }
            if (d > depth && s > best->exp_accept) {
                best->len        = (uint8_t)d;
                best->exp_accept = s;
                best->last_end   = (uint32_t)(p - 1U);
                memcpy(best->tokens, cur_path, (size_t)d * sizeof(int32_t));
            }
        }
        return;
    }

    const float min_prob = high_conf_only ? 0.25f : 0.08f;
    for (uint32_t i = 0U; i < n_cand; ++i) {
        uint32_t c = cands[i];
        float p_edge   = (float)cand_cnt[i] / (float)tot_cnt;
        float new_prob = path_prob * p_edge;
        if (depth > 0U && new_prob < min_prob) continue;
        cur_path[depth] = st->nodes[c].tok;
        st_dfs_best(st, hist, hl, min_start, c, depth + 1U, max_k, new_prob,
                    cur_score + new_prob, high_conf_only, budget, cur_path, best);
    }
}

static uint32_t st_lookup(const sc_spec_ctx_t *ctx, uint32_t max_k, int32_t *out_draft, bool high_conf_only) {
    const sc_suffix_tree_t *st = ctx->suffix_tree;
    const size_t hl = ctx->hist_len;
    if (!st || !ctx->hist || !out_draft || max_k == 0U || hl < 3U) return 0U;
    if (max_k > SC_SPEC_MAX_K) max_k = SC_SPEC_MAX_K;
    if (ctx->sam && ctx->sam->match_len > SC_ST_MAX_CTX) {
        uint32_t k_sam = sam_lookup(ctx, max_k, out_draft, high_conf_only);
        if (k_sam > 0U) return k_sam;
    }
    const int32_t *h = ctx->hist;
    const size_t min_start = (ctx->cfg.pld_window > 0U && hl > (size_t)ctx->cfg.pld_window)
                           ? (hl - (size_t)ctx->cfg.pld_window) : 0U;

    uint32_t n_max = ((hl - 1U) < (size_t)SC_ST_MAX_CTX) ? (uint32_t)(hl - 1U) : SC_ST_MAX_CTX;
    uint32_t n_min = (high_conf_only && hl > 16U) ? 3U : 2U;
    if (n_min > n_max) return 0U;

    for (uint32_t n = n_max; n >= n_min; --n) {
        uint32_t u = (n <= SC_ST_MAX_DEPTH) ? st->active[n] : 0U;
        if (u == 0U) {
            u = 0U;
            for (uint32_t j = 0U; j < n; ++j) {
                u = st_find_child_readonly(st, u, h[hl - (size_t)n + (size_t)j]);
                if (u == 0U) break;
            }
        }
        if (u == 0U || st->nodes[u].count < 2U || st->nodes[u].prev_end == UINT32_MAX) continue;
        if ((size_t)st->nodes[u].prev_end < min_start) continue;

        /* Bypass noisy low-frequency / branching 2..5-grams when MTP blk.40 is active */
        if (high_conf_only && n <= 5U) {
            uint32_t tot_c = 0U, best_c = 0U;
            for (uint32_t c = st->nodes[u].first_child; c != 0U; c = st->nodes[c].next_sibling) {
                if ((size_t)st->nodes[c].last_end < min_start) continue;
                tot_c += st->nodes[c].count;
                if (st->nodes[c].count > best_c) best_c = st->nodes[c].count;
            }
            if ((n <= 3U && tot_c == 0U) ||
                (tot_c > 0U && (best_c < 2U || ((float)best_c / (float)tot_c) < 0.70f))) {
                continue;
            }
        }

        int32_t cur_path[SC_SPEC_MAX_K];
        sc_st_path_t best;
        memset(&best, 0, sizeof(best));
        uint32_t budget = SC_ST_DFS_BUDGET;
        st_dfs_best(st, h, hl, min_start, u, 0U, max_k, 1.0f, 0.0f, high_conf_only, &budget, cur_path, &best);
        if (best.len > 0U) {
            for (uint32_t j = 0U; j < (uint32_t)best.len; ++j) out_draft[j] = best.tokens[j];
            return (uint32_t)best.len;
        }
    }
    if (ctx->sam) {
        uint32_t k_sam = sam_lookup(ctx, max_k, out_draft, high_conf_only);
        if (k_sam > 0U) return k_sam;
    }
    if (ctx->pld_corpus) {
        return pld_corpus_lookup(ctx, max_k, out_draft, high_conf_only);
    }
    return 0U;
}

static inline void pld_index_at(sc_spec_ctx_t *ctx, size_t idx) {
    const int32_t *h = ctx->hist;
    if (idx >= 3U) {
        size_t s3 = idx - 3U;
        ctx->pld_h3[pld_hash3(h[s3], h[s3 + 1U], h[s3 + 2U])] = (uint32_t)(s3 + 1U);
    }
    if (idx >= 4U) {
        size_t s4 = idx - 4U;
        ctx->pld_h4[pld_hash4(h[s4], h[s4 + 1U], h[s4 + 2U], h[s4 + 3U])] = (uint32_t)(s4 + 1U);
    }
    if (ctx->suffix_tree) st_push(ctx->suffix_tree, h, idx);
    if (ctx->pld_corpus) pld_corpus_index_at(ctx, idx);
}

static int hist_push(sc_spec_ctx_t *ctx, int32_t tok) {
    if (hist_reserve(ctx, ctx->hist_len + 1U) != 0) return -1;
    size_t idx = ctx->hist_len++;
    ctx->hist[idx] = tok;
    if (ctx->sam) pld_sam_push(ctx->sam, ctx->hist, idx);
    if (ctx->sam_burst) {
        if (ctx->sam_burst_skip_next) ctx->sam_burst_skip_next = false;
        else sc_sam_push(ctx->sam_burst, tok);
    }
    if (ctx->cfg.enable_prompt_lookup) {
        pld_index_at(ctx, idx);
    } else if (ctx->suffix_tree) {
        st_push(ctx->suffix_tree, ctx->hist, idx);
    } else if (ctx->pld_corpus) {
        pld_corpus_index_at(ctx, idx);
    }
    return 0;
}

static uint32_t pld_corpus_lookup(const sc_spec_ctx_t *ctx, uint32_t max_k, int32_t *out_draft, bool high_conf_only) {
    const sc_pld_corpus_entry_t *corp = ctx->pld_corpus;
    const size_t hl = ctx->hist_len;
    if (!corp || !ctx->hist || !out_draft || max_k == 0U || hl < 3U) return 0U;
    if (max_k > SC_MTP_MAX_K) max_k = SC_MTP_MAX_K;
    const int32_t *h = ctx->hist;
    if (hl >= 4U) {
        const int32_t *suf = h + (hl - 4U);
        uint64_t k4 = pld_key4(suf[0], suf[1], suf[2], suf[3]);
        const sc_pld_corpus_entry_t *e = &corp[(uint32_t)(k4 & SC_PLD_CORPUS_MASK)];
        if (e->len > 0U && e->key == k4 && (!high_conf_only || e->hits >= 2U)) {
            uint32_t take = (e->len < max_k) ? (uint32_t)e->len : max_k;
            for (uint32_t j = 0U; j < take; ++j) out_draft[j] = e->next[j];
            return take;
        }
    }
    if (!high_conf_only) {
        const int32_t *suf = h + (hl - 3U);
        uint64_t k3 = pld_key3(suf[0], suf[1], suf[2]);
        const sc_pld_corpus_entry_t *e = &corp[SC_PLD_CORPUS_HALF + (uint32_t)(k3 & SC_PLD_CORPUS_MASK)];
        if (e->len > 0U && e->key == k3) {
            uint32_t take = (e->len < max_k) ? (uint32_t)e->len : max_k;
            for (uint32_t j = 0U; j < take; ++j) out_draft[j] = e->next[j];
            return take;
        }
    }
    return 0U;
}

static uint32_t pld_lookup_fast(const sc_spec_ctx_t *ctx, uint32_t max_k, int32_t *out_draft, bool high_conf_only) {
    const size_t hl = ctx->hist_len;
    if (!ctx->hist || !out_draft || max_k == 0U || hl < 3U) return 0U;
    if (max_k > SC_SPEC_MAX_K) max_k = SC_SPEC_MAX_K;
    if (ctx->sam) {
        uint32_t k_sam = sam_lookup(ctx, max_k, out_draft, high_conf_only);
        if (k_sam > 0U) return k_sam;
    }
    const int32_t *h = ctx->hist;
    const size_t min_start = (ctx->cfg.pld_window > 0U && hl > (size_t)ctx->cfg.pld_window)
                           ? (hl - (size_t)ctx->cfg.pld_window) : 0U;

    /* 1. O(1) 4-gram hash lookup */
    if (hl >= 5U) {
        const int32_t *suf = h + (hl - 4U);
        uint32_t e = ctx->pld_h4[pld_hash4(suf[0], suf[1], suf[2], suf[3])];
        if (e > 0U) {
            size_t s = (size_t)(e - 1U);
            if (s >= min_start && s + 4U < hl &&
                h[s] == suf[0] && h[s + 1U] == suf[1] && h[s + 2U] == suf[2] && h[s + 3U] == suf[3]) {
                size_t cont = s + 4U, avail = hl - cont;
                uint32_t take = (avail < (size_t)max_k) ? (uint32_t)avail : max_k;
                for (uint32_t j = 0U; j < take; ++j) out_draft[j] = h[cont + j];
                return take;
            }
        }
    }
    /* 2. O(1) 3-gram hash lookup (skip when blk.40 MTP is active; 3-grams hurt accept rate) */
    if (!high_conf_only && hl >= 4U) {
        const int32_t *suf = h + (hl - 3U);
        uint32_t e = ctx->pld_h3[pld_hash3(suf[0], suf[1], suf[2])];
        if (e > 0U) {
            size_t s = (size_t)(e - 1U);
            if (s >= min_start && s + 3U < hl &&
                h[s] == suf[0] && h[s + 1U] == suf[1] && h[s + 2U] == suf[2]) {
                size_t cont = s + 3U, avail = hl - cont;
                uint32_t take = (avail < (size_t)max_k) ? (uint32_t)avail : max_k;
                for (uint32_t j = 0U; j < take; ++j) out_draft[j] = h[cont + j];
                return take;
            }
        }
    }
    /* 3. Short-history bigram fallback (unit tests / tiny prompts <= 16 toks) */
    if (hl <= 16U) {
        uint32_t k = sc_spec_prompt_lookup(h, hl, ctx->cfg.pld_window, max_k, out_draft);
        if (k > 0U) return k;
    }
    /* 4. LL8 persistent cross-session 4-gram/3-gram corpus fallback (before blk.40 MTP) */
    if (ctx->pld_corpus) {
        return pld_corpus_lookup(ctx, max_k, out_draft, high_conf_only);
    }
    return 0U;
}

static inline uint32_t tr_hash1(int32_t tok) {
    uint32_t x = (uint32_t)tok * 2654435761U;
    x ^= x >> 16;
    return x & SC_TR_UNI_MASK;
}

static inline uint64_t tr_key2(int32_t prev, int32_t cur) {
    uint64_t k = ((uint64_t)(uint32_t)prev << 32) | (uint32_t)cur;
    return splitmix64_mix(k) | 1ULL;
}

static void tr_update_uni(sc_tok_recycle_t *tr, int32_t tok, int32_t c0, int32_t c1, int32_t c2) {
    if (!tr || tok < 0) return;
    sc_tr_uni_t *e = &tr->uni[tr_hash1(tok)];
    e->key_p1  = tok + 1;
    e->cand[0] = c0;
    e->cand[1] = c1;
    e->cand[2] = c2;
}

static void tr_update_bi(sc_tok_recycle_t *tr, int32_t prev, int32_t cur, int32_t next) {
    if (!tr || prev < 0 || cur < 0 || next < 0) return;
    uint64_t hk = tr_key2(prev, cur);
    sc_tr_bi_t *e = &tr->bi[(uint32_t)hk & SC_TR_BI_MASK];
    if (e->key == hk) {
        if (e->next == next) {
            if (e->hits < 255U) e->hits++;
        } else if (e->hits <= 1U) {
            e->next = next;
            e->hits = 1U;
        } else {
            e->hits--;
        }
    } else {
        e->key  = hk;
        e->next = next;
        e->hits = 1U;
    }
}

static uint32_t tr_lookup_chain(
    const sc_tok_recycle_t *tr,
    int32_t                 prev,
    int32_t                 cur,
    uint8_t                 min_hits,
    uint32_t                max_k,
    int32_t                *out_draft
) {
    if (!tr || prev < 0 || cur < 0 || max_k == 0U || !out_draft) return 0U;
    uint32_t k = 0U;
    while (k < max_k) {
        uint64_t hk = tr_key2(prev, cur);
        const sc_tr_bi_t *e = &tr->bi[(uint32_t)hk & SC_TR_BI_MASK];
        if (e->key != hk || e->hits < min_hits || e->next < 0) break;
        if (k == 0U && min_hits <= 2U) {
            const sc_tr_uni_t *u = &tr->uni[tr_hash1(cur)];
            if (u->key_p1 != cur + 1 ||
                (u->cand[0] != e->next && u->cand[1] != e->next && u->cand[2] != e->next)) {
                break;
            }
        }
        out_draft[k++] = e->next;
        prev = cur;
        cur  = e->next;
    }
    return k;
}

/* ---- Exact greedy & stochastic sampling helpers ---- */

static inline bool is_asd_protected(const sc_spec_ctx_t *ctx, int32_t tok) {
    for (uint32_t p = 0U; p < ctx->cfg.n_asd_protected && p < 2U; ++p) {
        if (ctx->cfg.asd_protected[p] == tok) return true;
    }
    return false;
}

static inline bool sample_has_penalty(const sc_spec_sample_params_t *sp) {
    return sp && (sp->repeat_penalty > 1.0f || sp->presence_penalty > 0.0f);
}

static inline float apply_one_penalty(float v, float rp, float pp) {
    if (rp > 1.0f) v = (v > 0.0f) ? (v / rp) : (v * rp);
    if (pp > 0.0f) v -= pp;
    return v;
}

static uint32_t gather_penalty_tokens(
    const sc_spec_ctx_t *ctx,
    const int32_t       *extra,
    uint32_t             n_extra,
    int32_t              seen[SC_PENALTY_SEEN_CAP],
    uint64_t             bloom[64]
) {
    const uint32_t V = ctx->be.vocab_size;
    uint32_t n_seen = 0U;
    if (bloom) memset(bloom, 0, 64U * sizeof(uint64_t));
    for (uint32_t k = n_extra; k > 0U && n_seen < SC_PENALTY_SEEN_CAP; --k) {
        int32_t t = extra[k - 1U];
        if (t < 0 || (uint32_t)t >= V || is_asd_protected(ctx, t)) continue;
        bool dup = false;
        for (uint32_t s = 0U; s < n_seen; ++s) if (seen[s] == t) { dup = true; break; }
        if (!dup) {
            seen[n_seen++] = t;
            if (bloom) {
                uint32_t u = (uint32_t)t;
                bloom[(u >> 6U) & 63U] |= (1ULL << (u & 63U));
            }
        }
    }
    size_t h_end = ctx->hist_len;
    size_t h_beg = (h_end > SC_PENALTY_WIN_TOKS) ? (h_end - SC_PENALTY_WIN_TOKS) : 0U;
    for (size_t k = h_end; k > h_beg && n_seen < SC_PENALTY_SEEN_CAP; --k) {
        int32_t t = ctx->hist[k - 1U];
        if (t < 0 || (uint32_t)t >= V || is_asd_protected(ctx, t)) continue;
        bool dup = false;
        for (uint32_t s = 0U; s < n_seen; ++s) if (seen[s] == t) { dup = true; break; }
        if (!dup) {
            seen[n_seen++] = t;
            if (bloom) {
                uint32_t u = (uint32_t)t;
                bloom[(u >> 6U) & 63U] |= (1ULL << (u & 63U));
            }
        }
    }
    return n_seen;
}

static inline bool is_penalized_token(
    uint32_t        id,
    const int32_t  *seen,
    uint32_t        n_seen,
    const uint64_t  bloom[64]
) {
    if (n_seen == 0U) return false;
    if (((bloom[(id >> 6U) & 63U] >> (id & 63U)) & 1ULL) == 0ULL) return false;
    int32_t tid = (int32_t)id;
    for (uint32_t s = 0U; s < n_seen; ++s) {
        if (seen[s] == tid) return true;
    }
    return false;
}

static void apply_penalties_buf(
    const sc_spec_ctx_t           *ctx,
    const sc_spec_sample_params_t *sp,
    const float                   *src,
    float                         *dst,
    const int32_t                 *extra,
    uint32_t                       n_extra
) {
    const uint32_t V = ctx->be.vocab_size;
    memcpy(dst, src, (size_t)V * sizeof(float));
    if (!sample_has_penalty(sp)) return;

    const float rp = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
    const float pp = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
    int32_t  seen[SC_PENALTY_SEEN_CAP];
    uint32_t n_seen = gather_penalty_tokens(ctx, extra, n_extra, seen, NULL);
    for (uint32_t s = 0U; s < n_seen; ++s) {
        int32_t t = seen[s];
        dst[t] = apply_one_penalty(dst[t], rp, pp);
    }
}

static int32_t argmax_logits(const float *logits, uint32_t vocab_size) {
    int32_t best = 0;
    float   bval = logits[0];
    for (uint32_t i = 1U; i < vocab_size; ++i) {
        if (logits[i] > bval) {
            bval = logits[i];
            best = (int32_t)i;
        }
    }
    return best;
}

static int32_t argmax_penalized(
    const sc_spec_ctx_t           *ctx,
    const sc_spec_sample_params_t *sp,
    const float                   *logits,
    const int32_t                 *extra,
    uint32_t                       n_extra
) {
    const uint32_t V = ctx->be.vocab_size;
    if (!sample_has_penalty(sp)) return argmax_logits(logits, V);

    const float rp = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
    const float pp = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
    int32_t  seen[SC_PENALTY_SEEN_CAP];
    uint64_t bloom[64];
    uint32_t n_seen = gather_penalty_tokens(ctx, extra, n_extra, seen, bloom);
    if (n_seen == 0U) return argmax_logits(logits, V);

    int32_t best = 0;
    float   bval = -FLT_MAX;
    for (uint32_t i = 0U; i < V; ++i) {
        float v = logits[i];
        if (v > bval) {
            if (is_penalized_token(i, seen, n_seen, bloom)) {
                v = apply_one_penalty(v, rp, pp);
            }
            if (v > bval) {
                bval = v;
                best = (int32_t)i;
            }
        }
    }
    return best;
}

static int cmp_prob_desc(const void *a, const void *b) {
    const sc_prob_item_t *pa = (const sc_prob_item_t *)a;
    const sc_prob_item_t *pb = (const sc_prob_item_t *)b;
    if (pa->p > pb->p) return -1;
    if (pa->p < pb->p) return  1;
    return (pa->id < pb->id) ? -1 : ((pa->id > pb->id) ? 1 : 0);
}

static int ensure_stochastic_bufs(sc_spec_ctx_t *ctx, bool need_cand) {
    const size_t v = (size_t)ctx->be.vocab_size;
    if (!ctx->draft_probs) {
        ctx->draft_probs = (float *)malloc((size_t)SC_MTP_MAX_K * v * sizeof(float));
        if (!ctx->draft_probs) return -1;
    }
    if (!ctx->target_probs) {
        ctx->target_probs = (float *)malloc(v * sizeof(float));
        if (!ctx->target_probs) return -1;
    }
    if (!ctx->resid_probs) {
        ctx->resid_probs = (float *)malloc(v * sizeof(float));
        if (!ctx->resid_probs) return -1;
    }
    if (need_cand && !ctx->cand_buf) {
        ctx->cand_buf = (sc_prob_item_t *)malloc(v * sizeof(sc_prob_item_t));
        if (!ctx->cand_buf) return -1;
    }
    return 0;
}

static int logits_to_probs_ex(
    sc_spec_ctx_t                 *ctx,
    const float                   *logits,
    const sc_spec_sample_params_t *sp,
    float                         *probs,
    sc_sparse_prob_t              *sp_out,
    const int32_t                 *extra,
    uint32_t                       n_extra
) {
    const uint32_t V         = ctx->be.vocab_size;
    const float    inv_t     = 1.0f / sp->temperature;
    const bool     use_pen   = sample_has_penalty(sp);
    const bool     need_topk = (sp->top_k > 0) && ((uint32_t)sp->top_k < V);
    const bool     need_topp = (sp->top_p > 0.0f) && (sp->top_p < 1.0f);

    if (sp_out) sp_out->n = 0U;

    /* Fast single-cutoff sparse softmax for large vocabularies (Qwen4 V=248K):
     * Avoids 1 MB memcpy, 248K expf() calls, and dense buffer writes/scans. */
    if (sp_out && V > 2048U && need_topk && (uint32_t)sp->top_k <= SC_SPARSE_PROB_MAX) {
        const float rp = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
        const float pp = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
        int32_t  seen[SC_PENALTY_SEEN_CAP];
        uint64_t bloom[64];
        uint32_t n_seen = use_pen ? gather_penalty_tokens(ctx, extra, n_extra, seen, bloom) : 0U;

        float   max_v   = -FLT_MAX;
        int32_t max_id  = 0;
        for (uint32_t i = 0U; i < V; ++i) {
            float v = logits[i];
            if (isfinite(v) && v > max_v) {
                if (n_seen > 0U && is_penalized_token(i, seen, n_seen, bloom)) {
                    v = apply_one_penalty(v, rp, pp);
                }
                if (v > max_v) {
                    max_v  = v;
                    max_id = (int32_t)i;
                }
            }
        }
        if (max_v == -FLT_MAX) {
            sp_out->n = 1U;
            sp_out->id[0] = 0;
            sp_out->p[0]  = 1.0f;
            return 0;
        }

        const float max_z    = max_v * inv_t;
        const float raw_cut  = (max_z - 21.0f) * sp->temperature;
        if (!ctx->cand_buf) {
            ctx->cand_buf = (sc_prob_item_t *)malloc((size_t)V * sizeof(sc_prob_item_t));
            if (!ctx->cand_buf) return -1;
        }
        sc_prob_item_t *cand = ctx->cand_buf;
        uint32_t nc  = 0U;
        double   sum = 0.0;
        for (uint32_t i = 0U; i < V; ++i) {
            float v = logits[i];
            if (!isfinite(v) || v < raw_cut) continue;
            if (n_seen > 0U && is_penalized_token(i, seen, n_seen, bloom)) {
                v = apply_one_penalty(v, rp, pp);
                if (v < raw_cut) continue;
            }
            float e = expf(v * inv_t - max_z);
            if (e > 0.0f) {
                cand[nc].p  = e;
                cand[nc].id = i;
                sum += (double)e;
                nc++;
            }
        }
        if (sum <= 0.0 || nc == 0U) {
            sp_out->n = 1U;
            sp_out->id[0] = max_id;
            sp_out->p[0]  = 1.0f;
            return 0;
        }
        const double inv_sum = 1.0 / sum;
        uint32_t n_filt = 0U;
        for (uint32_t i = 0U; i < nc; ++i) {
            float p = (float)((double)cand[i].p * inv_sum);
            if (p > 1e-8f) {
                cand[n_filt].p  = p;
                cand[n_filt].id = cand[i].id;
                n_filt++;
            }
        }
        if (n_filt == 0U) {
            sp_out->n = 1U;
            sp_out->id[0] = max_id;
            sp_out->p[0]  = 1.0f;
            return 0;
        }
        qsort(cand, n_filt, sizeof(sc_prob_item_t), cmp_prob_desc);
        if ((uint32_t)sp->top_k < n_filt) n_filt = (uint32_t)sp->top_k;
        if (need_topp) {
            double   cum  = 0.0;
            uint32_t keep = 0U;
            for (uint32_t i = 0U; i < n_filt; ++i) {
                cum += (double)cand[i].p;
                keep = i + 1U;
                if (cum >= (double)sp->top_p) break;
            }
            if (keep < 1U) keep = 1U;
            n_filt = keep;
        }
        double kept_sum = 0.0;
        for (uint32_t i = 0U; i < n_filt; ++i) kept_sum += (double)cand[i].p;
        if (kept_sum <= 0.0) {
            sp_out->n = 1U;
            sp_out->id[0] = (int32_t)cand[0].id;
            sp_out->p[0]  = 1.0f;
        } else {
            const double inv_kept = 1.0 / kept_sum;
            sp_out->n = n_filt;
            for (uint32_t i = 0U; i < n_filt; ++i) {
                sp_out->id[i] = (int32_t)cand[i].id;
                sp_out->p[i]  = (float)((double)cand[i].p * inv_kept);
            }
        }
        return 0;
    }

    if (ensure_stochastic_bufs(ctx, true) != 0) return -1;
    const float *src_lg = logits;
    if (use_pen) {
        apply_penalties_buf(ctx, sp, logits, probs, extra, n_extra);
        src_lg = probs;
    }

    float max_z = -FLT_MAX;
    for (uint32_t i = 0U; i < V; ++i) {
        float z = src_lg[i] * inv_t;
        if (isfinite(z) && z > max_z) max_z = z;
    }
    if (max_z == -FLT_MAX) {
        const float u = 1.0f / (float)V;
        for (uint32_t i = 0U; i < V; ++i) probs[i] = u;
        return 0;
    }

    double sum = 0.0;
    for (uint32_t i = 0U; i < V; ++i) {
        float z = src_lg[i] * inv_t;
        float e = isfinite(z) ? expf(z - max_z) : 0.0f;
        probs[i] = e;
        sum += (double)e;
    }
    if (sum <= 0.0) {
        memset(probs, 0, (size_t)V * sizeof(float));
        probs[argmax_logits(logits, V)] = 1.0f;
        return 0;
    }
    const double inv_sum = 1.0 / sum;
    for (uint32_t i = 0U; i < V; ++i) {
        probs[i] = (float)((double)probs[i] * inv_sum);
    }

    if (!need_topk && !need_topp) return 0;

    if (ensure_stochastic_bufs(ctx, true) != 0) return -1;
    sc_prob_item_t *cand = ctx->cand_buf;
    uint32_t nc = 0U;

    /* Fast sparse collection for large vocabularies; falls back to full scan if needed */
    if (V > 2048U) {
        double csum = 0.0;
        for (uint32_t i = 0U; i < V; ++i) {
            if (probs[i] > 1e-8f) {
                cand[nc].p  = probs[i];
                cand[nc].id = i;
                csum += (double)probs[i];
                nc++;
            }
        }
        bool ok = (nc > 0U)
               && (!need_topk || nc >= (uint32_t)sp->top_k)
               && (!need_topp || csum >= (double)sp->top_p);
        if (!ok) nc = 0U;
    }
    if (nc == 0U) {
        for (uint32_t i = 0U; i < V; ++i) {
            cand[i].p  = probs[i];
            cand[i].id = i;
        }
        nc = V;
    }

    qsort(cand, nc, sizeof(sc_prob_item_t), cmp_prob_desc);

    if (need_topk && (uint32_t)sp->top_k < nc) {
        nc = (uint32_t)sp->top_k;
    }
    if (need_topp) {
        double cum = 0.0;
        uint32_t keep = 0U;
        for (uint32_t i = 0U; i < nc; ++i) {
            cum += (double)cand[i].p;
            keep = i + 1U;
            if (cum >= (double)sp->top_p) break;
        }
        if (keep < 1U) keep = 1U;
        nc = keep;
    }

    memset(probs, 0, (size_t)V * sizeof(float));
    double kept_sum = 0.0;
    for (uint32_t i = 0U; i < nc; ++i) kept_sum += (double)cand[i].p;
    if (kept_sum <= 0.0) {
        probs[cand[0].id] = 1.0f;
    } else {
        const double inv_kept = 1.0 / kept_sum;
        for (uint32_t i = 0U; i < nc; ++i) {
            probs[cand[i].id] = (float)((double)cand[i].p * inv_kept);
        }
    }
    return 0;
}

static const uint32_t *ensure_and_sync_pen_bits(sc_spec_ctx_t *ctx) {
    const uint32_t V = ctx->be.vocab_size;
    if (!ctx->pen_bits) {
        ctx->pen_words = (V + 31U) >> 5U;
        ctx->pen_bits  = (uint32_t *)calloc((size_t)ctx->pen_words, sizeof(uint32_t));
        if (!ctx->pen_bits) return NULL;
    }
    for (uint32_t i = 0U; i < ctx->n_pen_prev; ++i) {
        int32_t t = ctx->pen_prev_tok[i];
        ctx->pen_bits[(uint32_t)t >> 5U] = 0U;
    }
    uint32_t n_set = 0U;
    size_t h_end = ctx->hist_len;
    size_t h_beg = (h_end > SC_PENALTY_WIN_TOKS) ? (h_end - SC_PENALTY_WIN_TOKS) : 0U;
    for (size_t k = h_end; k > h_beg && n_set < SC_PENALTY_WIN_TOKS; --k) {
        int32_t t = ctx->hist[k - 1U];
        if (t < 0 || (uint32_t)t >= V || is_asd_protected(ctx, t)) continue;
        ctx->pen_bits[(uint32_t)t >> 5U] |= (1U << ((uint32_t)t & 31U));
        ctx->pen_prev_tok[n_set++] = t;
    }
    ctx->n_pen_prev = n_set;
    return ctx->pen_bits;
}

static void topk_row_to_sparse(
    const sc_gpu_topk_row_t       *row,
    const sc_spec_sample_params_t *sp,
    sc_sparse_prob_t              *sp_out
) {
    sp_out->n = 0U;
    if (!row || row->k == 0U || row->ids[0] < 0) {
        sp_out->n     = 1U;
        sp_out->id[0] = 0;
        sp_out->p[0]  = 1.0f;
        return;
    }
    if (!isfinite(row->sum_exp) || row->sum_exp <= 0.0f) {
        sp_out->n     = 1U;
        sp_out->id[0] = row->ids[0];
        sp_out->p[0]  = 1.0f;
        return;
    }
    const float  inv_t   = 1.0f / sp->temperature;
    const double inv_sum = 1.0 / (double)row->sum_exp;
    uint32_t     k_lim   = row->k;
    if (sp->top_k > 0 && (uint32_t)sp->top_k < k_lim) k_lim = (uint32_t)sp->top_k;
    if (k_lim > SC_GPU_TOPK_MAX) k_lim = SC_GPU_TOPK_MAX;

    int32_t  ids[SC_GPU_TOPK_MAX];
    float    ps[SC_GPU_TOPK_MAX];
    uint32_t n_filt = 0U;
    for (uint32_t i = 0U; i < k_lim; ++i) {
        if (row->ids[i] < 0) continue;
        float e = expf(row->vals[i] * inv_t - row->max_z);
        float p = (float)((double)e * inv_sum);
        if (p > 1e-8f) {
            ids[n_filt] = row->ids[i];
            ps[n_filt]  = p;
            n_filt++;
        }
    }
    if (n_filt == 0U) {
        sp_out->n     = 1U;
        sp_out->id[0] = row->ids[0];
        sp_out->p[0]  = 1.0f;
        return;
    }
    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        double   cum  = 0.0;
        uint32_t keep = 0U;
        for (uint32_t i = 0U; i < n_filt; ++i) {
            cum += (double)ps[i];
            keep = i + 1U;
            if (cum >= (double)sp->top_p) break;
        }
        if (keep < 1U) keep = 1U;
        n_filt = keep;
    }
    double kept_sum = 0.0;
    for (uint32_t i = 0U; i < n_filt; ++i) kept_sum += (double)ps[i];
    if (kept_sum <= 0.0) {
        sp_out->n     = 1U;
        sp_out->id[0] = ids[0];
        sp_out->p[0]  = 1.0f;
        return;
    }
    const double inv_kept = 1.0 / kept_sum;
    sp_out->n = n_filt;
    for (uint32_t i = 0U; i < n_filt; ++i) {
        sp_out->id[i] = ids[i];
        sp_out->p[i]  = (float)((double)ps[i] * inv_kept);
    }
}

static int32_t sample_from_probs(sc_spec_ctx_t *ctx, const float *probs) {
    const uint32_t V = ctx->be.vocab_size;
    const double   u = rng_uniform01(&ctx->rng);
    double cdf = 0.0;
    int32_t last_nz = 0;
    for (uint32_t i = 0U; i < V; ++i) {
        if (probs[i] > 0.0f) {
            last_nz = (int32_t)i;
            cdf += (double)probs[i];
            if (u < cdf) return (int32_t)i;
        }
    }
    return last_nz;
}

static inline float sparse_prob_of(const sc_sparse_prob_t *sp, int32_t id) {
    for (uint32_t i = 0U; i < sp->n; ++i) {
        if (sp->id[i] == id) return sp->p[i];
    }
    return 0.0f;
}

static int32_t sample_from_sparse(sc_spec_ctx_t *ctx, const sc_sparse_prob_t *sp) {
    const double u = rng_uniform01(&ctx->rng);
    double cdf = 0.0;
    for (uint32_t i = 0U; i < sp->n; ++i) {
        cdf += (double)sp->p[i];
        if (u < cdf) return sp->id[i];
    }
    return (sp->n > 0U) ? sp->id[sp->n - 1U] : 0;
}

/* ---- Public API ---- */

sc_spec_config_t sc_spec_default_config(void) {
    sc_spec_config_t c;
    memset(&c, 0, sizeof(c));
    c.max_draft_k          = 3U;
    c.adaptive_k           = true;
    c.enable_prompt_lookup = true;
    c.pld_window           = 4096U;
    c.ema_alpha            = 0.2f;
    c.rng_seed             = 0x5C081A2026ULL;
    return c;
}

int sc_spec_create(
    sc_spec_ctx_t           **out_ctx,
    const sc_spec_backend_t  *backend,
    const sc_spec_config_t   *cfg
) {
    if (!out_ctx || !backend || !backend->forward_batch || backend->vocab_size == 0U) {
        return -1;
    }
    *out_ctx = NULL;

    sc_spec_ctx_t *ctx = (sc_spec_ctx_t *)calloc(1U, sizeof(sc_spec_ctx_t));
    if (!ctx) return -2;

    ctx->be  = *backend;
    ctx->cfg = cfg ? *cfg : sc_spec_default_config();
    if (ctx->cfg.max_draft_k > SC_MTP_MAX_K) ctx->cfg.max_draft_k = SC_MTP_MAX_K;
    if (ctx->cfg.dflash2_fb_max_k > SC_MTP_MAX_K) ctx->cfg.dflash2_fb_max_k = SC_MTP_MAX_K;
    if (ctx->cfg.pld_max_k > SC_SPEC_MAX_K)  ctx->cfg.pld_max_k   = SC_SPEC_MAX_K;
    if (ctx->cfg.pld_window == 0U)           ctx->cfg.pld_window  = 4096U;
    if (ctx->cfg.ema_alpha <= 0.0f || ctx->cfg.ema_alpha > 1.0f) ctx->cfg.ema_alpha = 0.2f;
    ctx->rng = ctx->cfg.rng_seed ? ctx->cfg.rng_seed : 0x5C081A2026ULL;

    if (ctx->cfg.max_draft_k == 0U) {
        ctx->cur_k = 0U;
    } else if (ctx->cfg.adaptive_k && ctx->cfg.max_draft_k > 2U) {
        ctx->cur_k = 2U;
    } else {
        ctx->cur_k = ctx->cfg.max_draft_k;
    }
    ctx->ema_accept = 0.6f;
    ctx->mtp_fb_acc_ema = 0.60f;
    ctx->mtp_fb_steps = 0U;
    ctx->hybrid_al_ema = 2.5f;
    ctx->hybrid_bail_ema = 0.0f;
    ctx->hybrid_df2_steps = 0U;
    ctx->hybrid_mtp_left = 0U;
    ctx->hybrid_in_mtp = false;

    const size_t max_batch = (size_t)(1U + SC_SPEC_MAX_K);
    ctx->logits_all   = (float *)malloc(max_batch * (size_t)ctx->be.vocab_size * sizeof(float));
    ctx->draft_logits = (float *)malloc((size_t)ctx->be.vocab_size * sizeof(float));
    if (!ctx->logits_all || !ctx->draft_logits) {
        sc_spec_free(ctx);
        return -3;
    }

    if (ctx->be.h_dim > 0U) {
        ctx->last_h   = (float *)calloc((size_t)ctx->be.h_dim, sizeof(float));
        ctx->h_all    = (float *)malloc(max_batch * (size_t)ctx->be.h_dim * sizeof(float));
        ctx->h_mtp[0] = (float *)malloc((size_t)ctx->be.h_dim * sizeof(float));
        ctx->h_mtp[1] = (float *)malloc((size_t)ctx->be.h_dim * sizeof(float));
        if (!ctx->last_h || !ctx->h_all || !ctx->h_mtp[0] || !ctx->h_mtp[1]) {
            sc_spec_free(ctx);
            return -4;
        }
    }

    if (ctx->cfg.enable_suffix_tree) {
        ctx->cfg.enable_prompt_lookup = true;
        if (st_ensure(ctx) != 0) {
            sc_spec_free(ctx);
            return -2;
        }
    }
    if (ctx->cfg.enable_prompt_lookup || ctx->cfg.enable_suffix_tree) {
        ctx->sam = (sc_sam_t *)calloc(1U, sizeof(sc_sam_t));
        if (!ctx->sam) {
            sc_spec_free(ctx);
            return -2;
        }
        sam_reset(ctx->sam);
    }
    if (ctx->cfg.burst_edit) {
        if (ctx->cfg.burst_max_k == 0U) ctx->cfg.burst_max_k = SC_BURST_DEFAULT_K;
        if (ctx->cfg.burst_max_k < SC_BURST_MIN_K) ctx->cfg.burst_max_k = SC_BURST_MIN_K;
        if (ctx->cfg.burst_max_k > SC_BURST_MAX_K) ctx->cfg.burst_max_k = SC_BURST_MAX_K;
        ctx->sam_burst = sc_sam_create();
        if (!ctx->sam_burst) {
            sc_spec_free(ctx);
            return -2;
        }
    }
    if (ctx->cfg.max_draft_k > 0U || ctx->cfg.enable_prompt_lookup || ctx->cfg.self_draft_k > 0U) {
        ctx->tok_recycle = (sc_tok_recycle_t *)calloc(1U, sizeof(sc_tok_recycle_t));
        if (!ctx->tok_recycle) {
            sc_spec_free(ctx);
            return -2;
        }
    }

    *out_ctx = ctx;
    return 0;
}

void sc_spec_free(sc_spec_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->hist);
    free(ctx->pld_corpus);
    st_free(ctx->suffix_tree);
    free(ctx->sam);
    sc_sam_free(ctx->sam_burst);
    free(ctx->tok_recycle);
    free(ctx->last_h);
    free(ctx->h_all);
    free(ctx->h_mtp[0]);
    free(ctx->h_mtp[1]);
    free(ctx->logits_all);
    free(ctx->draft_logits);
    free(ctx->draft_probs);
    free(ctx->target_probs);
    free(ctx->resid_probs);
    free(ctx->cand_buf);
    free(ctx->pen_bits);
    free(ctx);
}

void sc_spec_reset_stats(sc_spec_ctx_t *ctx) {
    if (!ctx) return;
    ctx->total_steps    = 0ULL;
    ctx->total_emitted  = 0ULL;
    ctx->total_drafted  = 0ULL;
    ctx->total_accepted = 0ULL;
    ctx->mtp_drafted    = 0ULL;
    ctx->mtp_accepted   = 0ULL;
    ctx->pld_drafted    = 0ULL;
    ctx->pld_accepted   = 0ULL;
    ctx->tr_drafted      = 0ULL;
    ctx->tr_accepted     = 0ULL;
    ctx->asd_accepted    = 0ULL;
    ctx->evict_truncated = 0ULL;
    ctx->self_drafted    = 0ULL;
    ctx->self_accepted   = 0ULL;
    ctx->df2_drafted     = 0ULL;
    ctx->df2_accepted    = 0ULL;
    ctx->burst_steps     = 0ULL;
    ctx->burst_drafted   = 0ULL;
    ctx->burst_accepted  = 0ULL;
    ctx->replay_count    = 0ULL;
    ctx->ema_accept      = 0.6f;
    ctx->mtp_fb_acc_ema  = 0.60f;
    ctx->mtp_fb_steps    = 0U;
    ctx->hybrid_al_ema   = 2.5f;
    ctx->hybrid_bail_ema = 0.0f;
    ctx->hybrid_df2_steps = 0U;
    ctx->hybrid_mtp_left = 0U;
    ctx->hybrid_in_mtp   = false;
    ctx->pld_ema        = 0.7f;
    ctx->pld_cooldown   = 0U;
    ctx->cur_pld_k      = ctx->cfg.pld_max_k ? ctx->cfg.pld_max_k : ctx->cfg.max_draft_k;
    if (ctx->cfg.max_draft_k == 0U) {
        ctx->cur_k = 0U;
    } else if (ctx->cfg.adaptive_k && ctx->cfg.max_draft_k > 2U) {
        ctx->cur_k = 2U;
    } else {
        ctx->cur_k = ctx->cfg.max_draft_k;
    }
}

int sc_spec_reset(
    sc_spec_ctx_t *ctx,
    const int32_t *prompt_tokens,
    size_t         n_prompt,
    uint32_t       start_pos,
    const float   *last_h_nextn
) {
    if (!ctx) return -1;
    ctx->hist_len = 0U;
    if (ctx->cfg.enable_prompt_lookup) {
        memset(ctx->pld_h3, 0, sizeof(ctx->pld_h3));
        memset(ctx->pld_h4, 0, sizeof(ctx->pld_h4));
    }
    if (ctx->suffix_tree) st_reset(ctx->suffix_tree);
    if (ctx->sam) sam_reset(ctx->sam);
    if (ctx->sam_burst) sc_sam_reset(ctx->sam_burst);
    ctx->sam_burst_skip_next = false;
    if (ctx->tok_recycle) memset(ctx->tok_recycle, 0, sizeof(*ctx->tok_recycle));
    if (prompt_tokens && n_prompt > 0U) {
        if (hist_reserve(ctx, n_prompt) != 0) return -2;
        memcpy(ctx->hist, prompt_tokens, n_prompt * sizeof(int32_t));
        ctx->hist_len = n_prompt;
        if (ctx->sam) {
            for (size_t i = 0U; i < n_prompt; ++i) pld_sam_push(ctx->sam, ctx->hist, i);
        }
        if (ctx->sam_burst) {
            sc_sam_push_batch(ctx->sam_burst, prompt_tokens, n_prompt);
        }
        if (ctx->cfg.enable_prompt_lookup) {
            for (size_t i = 0U; i < n_prompt; ++i) {
                if (i >= 3U) pld_index_at(ctx, i);
                else if (ctx->suffix_tree) st_push(ctx->suffix_tree, ctx->hist, i);
            }
        } else if (ctx->pld_corpus) {
            for (size_t i = 3U; i < n_prompt; ++i) pld_corpus_index_at(ctx, i);
        }
        if (ctx->tok_recycle && n_prompt >= 3U) {
            for (size_t i = 2U; i < n_prompt; ++i) {
                tr_update_bi(ctx->tok_recycle, prompt_tokens[i - 2U], prompt_tokens[i - 1U], prompt_tokens[i]);
            }
        }
    }
    ctx->pos         = start_pos;
    ctx->last_h_slot = 0U;
    if (last_h_nextn && ctx->last_h && ctx->be.h_dim > 0U) {
        memcpy(ctx->last_h, last_h_nextn, (size_t)ctx->be.h_dim * sizeof(float));
        ctx->has_last_h = true;
    } else {
        ctx->has_last_h = false;
    }
    sc_spec_reset_stats(ctx);
    return 0;
}

void sc_spec_get_stats(const sc_spec_ctx_t *ctx, sc_spec_stats_t *out_stats) {
    if (!ctx || !out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->total_steps    = ctx->total_steps;
    out_stats->total_emitted  = ctx->total_emitted;
    out_stats->total_drafted  = ctx->total_drafted;
    out_stats->total_accepted = ctx->total_accepted;
    out_stats->mtp_drafted    = ctx->mtp_drafted;
    out_stats->mtp_accepted   = ctx->mtp_accepted;
    out_stats->pld_drafted    = ctx->pld_drafted;
    out_stats->pld_accepted   = ctx->pld_accepted;
    out_stats->tr_drafted     = ctx->tr_drafted;
    out_stats->tr_accepted     = ctx->tr_accepted;
    out_stats->asd_accepted    = ctx->asd_accepted;
    out_stats->evict_truncated = ctx->evict_truncated;
    out_stats->self_drafted    = ctx->self_drafted;
    out_stats->self_accepted   = ctx->self_accepted;
    out_stats->df2_drafted     = ctx->df2_drafted;
    out_stats->df2_accepted    = ctx->df2_accepted;
    out_stats->burst_steps     = ctx->burst_steps;
    out_stats->burst_drafted   = ctx->burst_drafted;
    out_stats->burst_accepted  = ctx->burst_accepted;
    out_stats->replay_count    = ctx->replay_count;
    out_stats->current_k       = ctx->cur_k;
    out_stats->ema_accept_rate = ctx->ema_accept;
    out_stats->mtp_accept_rate = ctx->mtp_drafted
        ? (double)ctx->mtp_accepted / (double)ctx->mtp_drafted : 0.0;
    out_stats->pld_accept_rate = ctx->pld_drafted
        ? (double)ctx->pld_accepted / (double)ctx->pld_drafted : 0.0;
    out_stats->tr_accept_rate = ctx->tr_drafted
        ? (double)ctx->tr_accepted / (double)ctx->tr_drafted : 0.0;
    out_stats->self_accept_rate = ctx->self_drafted
        ? (double)ctx->self_accepted / (double)ctx->self_drafted : 0.0;
    out_stats->df2_accept_rate = ctx->df2_drafted
        ? (double)ctx->df2_accepted / (double)ctx->df2_drafted : 0.0;
    out_stats->overall_accept_rate = ctx->total_drafted
        ? (double)ctx->total_accepted / (double)ctx->total_drafted : 0.0;
    out_stats->avg_tokens_per_step = ctx->total_steps
        ? (double)ctx->total_emitted / (double)ctx->total_steps : 0.0;
}

uint32_t sc_spec_pos(const sc_spec_ctx_t *ctx) {
    return ctx ? ctx->pos : 0U;
}

int32_t sc_spec_sample_logits(
    sc_spec_ctx_t                 *ctx,
    const float                   *logits,
    const sc_spec_sample_params_t *sp
) {
    if (!ctx || !logits) return 0;
    if (!sp || sp->temperature <= 0.0f) {
        return sample_has_penalty(sp)
             ? argmax_penalized(ctx, sp, logits, NULL, 0U)
             : argmax_logits(logits, ctx->be.vocab_size);
    }
    const uint32_t V = ctx->be.vocab_size;
    if (!(V > 2048U && sp->top_k > 0 && (uint32_t)sp->top_k <= SC_SPARSE_PROB_MAX)) {
        if (ensure_stochastic_bufs(ctx, false) != 0) return argmax_logits(logits, V);
    }
    if (logits_to_probs_ex(ctx, logits, sp, ctx->target_probs, &ctx->target_sp, NULL, 0U) != 0) {
        return argmax_logits(logits, V);
    }
    return (ctx->target_sp.n > 0U)
         ? sample_from_sparse(ctx, &ctx->target_sp)
         : sample_from_probs(ctx, ctx->target_probs);
}

uint32_t sc_spec_prompt_lookup(
    const int32_t *history,
    size_t         hist_len,
    uint32_t       window,
    uint32_t       max_k,
    int32_t       *out_draft
) {
    if (!history || !out_draft || max_k == 0U || hist_len < 3U) return 0U;
    if (max_k > SC_SPEC_MAX_K) max_k = SC_SPEC_MAX_K;

    for (uint32_t n = 4U; n >= 2U; --n) {
        if (hist_len < (size_t)n + 1U) continue;
        const size_t max_start = hist_len - (size_t)n - 1U;
        const size_t min_start = (window > 0U && hist_len > (size_t)window)
                               ? (hist_len - (size_t)window) : 0U;
        if (min_start > max_start) continue;

        const int32_t *suf  = history + (hist_len - (size_t)n);
        const int32_t  last = suf[n - 1U];

        for (size_t s = max_start + 1U; s-- > min_start; ) {
            if (history[s + (size_t)(n - 1U)] != last) continue;
            bool match = true;
            for (uint32_t j = 0U; j + 1U < n; ++j) {
                if (history[s + (size_t)j] != suf[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const size_t   cont  = s + (size_t)n;
                const size_t   avail = hist_len - cont;
                const uint32_t take  = (avail < (size_t)max_k) ? (uint32_t)avail : max_k;
                for (uint32_t j = 0U; j < take; ++j) {
                    out_draft[j] = history[cont + (size_t)j];
                }
                return take;
            }
        }
    }
    return 0U;
}

static bool try_asd_stochastic_sparse(
    const sc_spec_ctx_t   *ctx,
    int32_t                d,
    double                 p_d,
    float                  asd_thresh,
    float                 *cum_regret,
    const sc_sparse_prob_t *sp
) {
    if (asd_thresh <= 0.0f || d < 0 || (uint32_t)d >= ctx->be.vocab_size ||
        p_d <= 0.0 || is_asd_protected(ctx, d) || !sp || sp->n == 0U) {
        return false;
    }
    if (is_asd_protected(ctx, sp->id[0])) return false;
    double max_p = (double)sp->p[0];
    float regret = (max_p > p_d) ? (float)(log(max_p) - log(p_d)) : 0.0f;
    if (regret <= asd_thresh && (*cum_regret + regret) <= asd_thresh) {
        *cum_regret += regret;
        return true;
    }
    return false;
}

static bool try_asd_stochastic(
    const sc_spec_ctx_t *ctx,
    int32_t              d,
    double               p_d,
    float                asd_thresh,
    float               *cum_regret
) {
    if (asd_thresh <= 0.0f || d < 0 || (uint32_t)d >= ctx->be.vocab_size ||
        p_d <= 0.0 || is_asd_protected(ctx, d)) {
        return false;
    }
    double max_p = 0.0;
    int32_t top_id = 0;
    const uint32_t V = ctx->be.vocab_size;
    for (uint32_t v = 0U; v < V; ++v) {
        double pv = (double)ctx->target_probs[v];
        if (pv > max_p) {
            max_p  = pv;
            top_id = (int32_t)v;
        }
    }
    if (is_asd_protected(ctx, top_id)) return false;
    float regret = (max_p > p_d) ? (float)(log(max_p) - log(p_d)) : 0.0f;
    if (regret <= asd_thresh && (*cum_regret + regret) <= asd_thresh) {
        *cum_regret += regret;
        return true;
    }
    return false;
}

static float greedy_margin_conf(const float *logits, uint32_t V) {
    float m1 = -FLT_MAX, m2 = -FLT_MAX;
    for (uint32_t i = 0U; i < V; ++i) {
        float v = logits[i];
        if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    float margin = (m2 > -FLT_MAX * 0.5f) ? (m1 - m2) : 10.0f;
    if (margin < 0.0f) margin = 0.0f;
    return 1.0f / (1.0f + expf(-margin));
}

static inline float evict_tier_penalty(const sc_spec_ctx_t *ctx, int32_t tok, uint32_t step_idx) {
    float base = ctx->cfg.evict_miss_penalty;
    if (base <= 0.0f || !ctx->be.draft_miss_risk) return base;
    float risk = ctx->be.draft_miss_risk(ctx->be.ctx, tok, step_idx);
    if (risk < 0.0f) return base;
    if (risk > 1.0f) risk = 1.0f;
    float scale = 0.6f + 4.5f * risk;
    if (scale < 0.5f) scale = 0.5f;
    if (scale > 2.5f) scale = 2.5f;
    return base * scale;
}

static inline bool evict_marginal_ok(float exp_tok, float cum_p, uint32_t k_so_far, float miss_penalty) {
    if (miss_penalty <= 0.0f) return true;
    return (cum_p * (1.0f + miss_penalty * (float)k_so_far)) > (miss_penalty * exp_tok);
}

typedef struct {
    sc_spec_ctx_t                 *ctx;
    const sc_spec_sample_params_t *sp;
    uint32_t                       base_k;
} sc_sd_pick_ctx_t;

static int32_t sd_topk_pick(void *pctx, uint32_t step_j, const sc_gpu_topk_row_t *row, float *out_conf) {
    sc_sd_pick_ctx_t *pc = (sc_sd_pick_ctx_t *)pctx;
    uint32_t slot = pc->base_k + step_j;
    if (slot >= SC_SPEC_MAX_K) return -1;
    topk_row_to_sparse(row, pc->sp, &pc->ctx->draft_sp[slot]);
    int32_t d_tok = sample_from_sparse(pc->ctx, &pc->ctx->draft_sp[slot]);
    if (out_conf) {
        *out_conf = (d_tok >= 0 && (uint32_t)d_tok < pc->ctx->be.vocab_size)
                  ? sparse_prob_of(&pc->ctx->draft_sp[slot], d_tok) : 0.0f;
    }
    return d_tok;
}

static uint32_t evict_select_k(
    const float *conf,
    uint32_t     k_drafted,
    uint32_t     min_k,
    float        miss_penalty
) {
    uint32_t best_k = k_drafted;
    float best_score = -1.0f;
    for (uint32_t k = min_k; k <= k_drafted; ++k) {
        float exp_tok = 1.0f;
        float cum_p = 1.0f;
        for (uint32_t j = 0U; j < k; ++j) {
            cum_p *= conf[j];
            exp_tok += cum_p;
        }
        float score = exp_tok / (1.0f + miss_penalty * (float)k);
        if (score > best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

int sc_spec_step(
    sc_spec_ctx_t                 *ctx,
    int32_t                        cur_tok,
    const sc_spec_sample_params_t *sp,
    int32_t                       *out_tokens,
    sc_spec_step_info_t           *out_info
) {
    if (!ctx || !out_tokens) return -1;

    const bool  greedy       = (!sp || sp->temperature <= 0.0f);
    const bool  has_penalty  = sample_has_penalty(sp);
    const float asd_thresh   = ctx->cfg.asd_regret_thresh;
    const bool  use_asd      = (asd_thresh > 0.0f);
    const uint32_t V         = ctx->be.vocab_size;
    const bool  use_gpu_topk = !greedy && sp->top_k > 0 && (uint32_t)sp->top_k <= SC_GPU_TOPK_MAX &&
                               ctx->be.forward_batch_topk != NULL;

    if ((!greedy && !use_gpu_topk && !(V > 2048U && sp->top_k > 0 && (uint32_t)sp->top_k <= SC_SPARSE_PROB_MAX)) &&
        ensure_stochastic_bufs(ctx, false) != 0) return -2;
    if (hist_push(ctx, cur_tok) != 0) return -2;
    const uint32_t *pen_bits_ptr = (use_gpu_topk && has_penalty) ? ensure_and_sync_pen_bits(ctx) : NULL;
    if (use_gpu_topk && has_penalty && !pen_bits_ptr) return -2;

    const uint32_t pre_pos = ctx->pos;
    int32_t batch[1U + SC_SPEC_MAX_K];
    batch[0] = cur_tok;

    uint32_t          k_drafted    = 0U;
    sc_draft_source_t draft_source = SC_DRAFT_NONE;

    /* Snapshot clean pre-step state before drafting/verifying whenever drafting is enabled */
    const uint32_t pld_k = ctx->cfg.pld_max_k ? ctx->cfg.pld_max_k : ctx->cfg.max_draft_k;
    const bool use_gpu_greedy = greedy && !has_penalty &&
                                ((ctx->be.forward_batch_greedy_top3 != NULL) ||
                                 (use_asd ? (ctx->be.forward_batch_greedy_regret != NULL)
                                          : (ctx->be.forward_batch_greedy != NULL)));
    const bool has_mtp = (ctx->cur_k > 0U) &&
                         (use_gpu_greedy
                              ? (ctx->be.mtp_step_greedy != NULL || ctx->be.mtp_step_greedy_top3 != NULL || ctx->be.mtp_step_greedy_top3_margin != NULL)
                              : (use_gpu_topk ? (ctx->be.mtp_step_topk != NULL) : (ctx->be.mtp_step != NULL))) &&
                         (ctx->be.h_dim == 0U || ctx->has_last_h);
    const bool has_df2 = (ctx->cfg.dflash2_max_k > 0U) &&
                         (ctx->be.dflash2_draft_block != NULL);
    const bool has_self_draft = (ctx->cfg.self_draft_k > 0U) &&
                                (greedy ? (!has_penalty && ctx->be.self_draft_cache_only != NULL)
                                        : (use_gpu_topk && ctx->be.self_draft_cache_only_topk != NULL));
    const bool may_draft = (pld_k > 0U && ctx->cfg.enable_prompt_lookup) || has_df2 || has_mtp || has_self_draft;
    if (may_draft && ctx->be.state_capture) {
        int crc = ctx->be.state_capture(ctx->be.ctx, ctx->be.snap);
        if (crc != 0) return crc;
    }

    uint8_t draft_kind[SC_SPEC_MAX_K]; /* 0 = MTP, 1 = PLD, 2 = TR, 3 = SELF_CACHE, 4 = DFLASH2 */
    float   draft_conf[SC_SPEC_MAX_K];
    memset(draft_kind, 0, sizeof(draft_kind));
    memset(draft_conf, 0, sizeof(draft_conf));

    /* 1. Phase 6 / P4-4 SuffixDecoding Tree or O(1) Prompt-Lookup N-gram draft */
    uint32_t k_pld = 0U;
    const bool pld_guarded = has_mtp || has_df2;
    if (pld_k > 0U && ctx->cfg.enable_prompt_lookup) {
        if (pld_guarded && ctx->pld_cooldown > 0U) {
            ctx->pld_cooldown--;
        } else {
            uint32_t eff_pld_k = (pld_guarded && ctx->cur_pld_k > 0U && ctx->cur_pld_k <= pld_k)
                               ? ctx->cur_pld_k : pld_k;
            if (has_df2 && ctx->pld_ema < 0.80f && eff_pld_k > 7U) eff_pld_k = 7U;
            if (pld_guarded && ctx->sam && ctx->sam->match_len >= 6U && eff_pld_k < pld_k) {
                eff_pld_k = pld_k;
            }
            k_drafted = ctx->suffix_tree
                      ? st_lookup(ctx, eff_pld_k, batch + 1U, pld_guarded)
                      : pld_lookup_fast(ctx, eff_pld_k, batch + 1U, pld_guarded);
            k_pld     = k_drafted;
            if (k_drafted > 0U) {
                draft_source = SC_DRAFT_PLD;
                for (uint32_t j = 0U; j < k_drafted; ++j) {
                    draft_kind[j] = 1U;
                    draft_conf[j] = (j == 0U) ? 0.85f : ((j == 1U) ? 0.78f : 0.72f);
                    ctx->draft_sp[j].n = 0U;
                }
            }
        }
    }

    /* 1a. DF-3/DF-4 DFlash2 block-diffusion drafter (preempts short PLD < 6 tok; SAM >= 6 tok stays 0 ms!) */
    bool used_df2 = false;
    bool df2_fallback_blk40 = false;
    if (has_df2 && k_pld < 6U && ctx->cfg.dflash2_tree && greedy && !has_penalty &&
        ctx->be.dflash2_draft_tree && ctx->be.forward_tree_greedy_top3 && ctx->be.commit_tree_path &&
        pre_pos + 8U <= 2048U) {
        uint32_t df2_k_cap = ctx->cfg.dflash2_max_k;
        if (df2_k_cap > 7U) df2_k_cap = 7U;
        if (ctx->be.dflash2_govern) {
            uint32_t gov_k = df2_k_cap;
            bool fb = false;
            if (ctx->be.dflash2_govern(ctx->be.ctx, df2_k_cap, &gov_k, &fb) == 0) {
                if (fb) { df2_fallback_blk40 = true; df2_k_cap = 0U; }
                else df2_k_cap = gov_k;
            }
        }
        int32_t  t_toks[8], t_pars[8], t_top3[24];
        uint32_t t_deps[8], t_n = 0U;
        uint8_t  t_mask[8];
        float    t_prob[8];
        if (df2_k_cap > 0U &&
            ctx->be.dflash2_draft_tree(ctx->be.ctx, cur_tok, df2_k_cap + 1U,
                                       t_toks, t_pars, t_deps, t_mask, t_prob, &t_n) == 0 && t_n >= 2U) {
            int frc = ctx->be.forward_tree_greedy_top3(ctx->be.ctx, t_toks, t_pars, t_deps, t_mask, t_n, t_top3);
            if (frc == 0) {
                uint32_t path[8];
                uint32_t cur = 0U, acc = 0U;
                int32_t  ntok = t_top3[0];
                path[0] = 0U;
                for (;;) {
                    int32_t pred = t_top3[cur * 3U];
                    if (acc >= 7U) { ntok = pred; break; }
                    uint32_t hit = UINT32_MAX;
                    for (uint32_t c = 1U; c < t_n; ++c) {
                        if (t_pars[c] == (int32_t)cur && t_toks[c] == pred) { hit = c; break; }
                    }
                    if (hit == UINT32_MAX) { ntok = pred; break; }
                    out_tokens[acc++] = pred;
                    cur = hit;
                    path[acc] = cur;
                }
                int crc = ctx->be.commit_tree_path(ctx->be.ctx, t_toks, t_pars, t_deps, t_n, pre_pos, path, acc + 1U);
                if (crc != 0) return crc;
                uint32_t n_em = acc + 1U;
                ctx->pos = pre_pos + n_em;
                for (uint32_t i = 0U; i < acc; ++i) {
                    if (hist_push(ctx, out_tokens[i]) != 0) return -2;
                }
                out_tokens[acc] = ntok;
                ctx->total_steps++;
                ctx->total_emitted  += (uint64_t)n_em;
                ctx->total_drafted  += (uint64_t)(t_n - 1U);
                ctx->total_accepted += (uint64_t)acc;
                ctx->df2_drafted    += (uint64_t)(t_n - 1U);
                ctx->df2_accepted   += (uint64_t)acc;
                if (ctx->be.dflash2_outcome) ctx->be.dflash2_outcome(ctx->be.ctx, t_n - 1U, acc);
                if (out_info) {
                    out_info->draft_source = SC_DRAFT_DFLASH2;
                    out_info->k_drafted    = t_n - 1U;
                    out_info->k_accepted   = acc;
                    out_info->n_emitted    = n_em;
                    out_info->new_pos      = pre_pos + n_em;
                }
                return (int)n_em;
            }
            return frc;
        }
    }
    if (has_df2 && !df2_fallback_blk40 && k_pld < 6U && ctx->cfg.dflash2_tree && !greedy &&
        use_gpu_topk && sp->top_k > 0 && sp->top_k <= 24 &&
        ctx->be.dflash2_draft_tree_sp && ctx->be.forward_tree_topk && ctx->be.commit_tree_path &&
        pre_pos + 8U <= 2048U) {
        uint32_t df2_k_cap = ctx->cfg.dflash2_max_k;
        if (df2_k_cap > 7U) df2_k_cap = 7U;
        if (ctx->be.dflash2_govern) {
            uint32_t gov_k = df2_k_cap;
            bool fb = false;
            if (ctx->be.dflash2_govern(ctx->be.ctx, df2_k_cap, &gov_k, &fb) == 0) {
                if (fb) { df2_fallback_blk40 = true; df2_k_cap = 0U; }
                else df2_k_cap = gov_k;
            }
        }
        int32_t  t_toks[8], t_pars[8];
        uint32_t t_deps[8], t_n = 0U;
        uint8_t  t_mask[8];
        float    t_prob[8];
        sc_gpu_topk_row_t t_rows[8];
        if (df2_k_cap > 0U &&
            ctx->be.dflash2_draft_tree_sp(ctx->be.ctx, cur_tok, df2_k_cap + 1U, sp, pen_bits_ptr,
                                          t_toks, t_pars, t_deps, t_mask, t_prob, &t_n) == 0 && t_n >= 2U) {
            int frc = ctx->be.forward_tree_topk(ctx->be.ctx, t_toks, t_pars, t_deps, t_mask, t_n,
                                                sp, pen_bits_ptr, t_rows);
            if (frc == 0) {
                const float rp = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
                const float pp = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
                const float inv_t = 1.0f / sp->temperature;
                uint32_t path[8];
                uint32_t cur = 0U, acc = 0U;
                int32_t  ntok = 0;
                path[0] = 0U;
                for (;;) {
                    sc_gpu_topk_row_t row = t_rows[cur];
                    if (has_penalty && acc > 0U && row.k > 0U) {
                        bool changed = false;
                        for (uint32_t i = 0U; i < row.k; ++i) {
                            int32_t tid = row.ids[i];
                            if (tid < 0 || (uint32_t)tid >= V) continue;
                            if (pen_bits_ptr && ((pen_bits_ptr[(uint32_t)tid >> 5U] >> ((uint32_t)tid & 31U)) & 1U) != 0U) continue;
                            bool in_path = false;
                            for (uint32_t pi = 1U; pi <= acc; ++pi) {
                                if (t_toks[path[pi]] == tid) { in_path = true; break; }
                            }
                            if (in_path) {
                                row.vals[i] = apply_one_penalty(row.vals[i], rp, pp);
                                changed = true;
                            }
                        }
                        if (changed) {
                            for (uint32_t i = 1U; i < row.k; ++i) {
                                float kv = row.vals[i];
                                int32_t ki = row.ids[i];
                                uint32_t j = i;
                                while (j > 0U && row.vals[j - 1U] < kv) {
                                    row.vals[j] = row.vals[j - 1U];
                                    row.ids[j]  = row.ids[j - 1U];
                                    j--;
                                }
                                row.vals[j] = kv;
                                row.ids[j]  = ki;
                            }
                            float mx = row.vals[0] * inv_t;
                            double se = 0.0;
                            for (uint32_t i = 0U; i < row.k; ++i) se += exp((double)(row.vals[i] * inv_t - mx));
                            row.max_z = mx;
                            row.sum_exp = (float)se;
                        }
                    }
                    sc_sparse_prob_t sp_cur;
                    topk_row_to_sparse(&row, sp, &sp_cur);

                    uint32_t ch_node[8], ch_n = 0U;
                    double   ch_p[8], p_set = 0.0;
                    for (uint32_t c = 1U; c < t_n && ch_n < 8U; ++c) {
                        if (t_pars[c] != (int32_t)cur) continue;
                        double pc = 0.0;
                        for (uint32_t i = 0U; i < sp_cur.n; ++i) {
                            if (sp_cur.id[i] == t_toks[c]) { pc = (double)sp_cur.p[i]; break; }
                        }
                        ch_node[ch_n] = c;
                        ch_p[ch_n]    = pc;
                        p_set        += pc;
                        ch_n++;
                    }
                    if (p_set > 1.0) p_set = 1.0;

                    const double u = rng_uniform01(&ctx->rng);
                    if (acc < 7U && p_set > 0.0 && u < p_set) {
                        double cum = 0.0;
                        uint32_t pick_c = ch_node[0];
                        for (uint32_t b = 0U; b < ch_n; ++b) {
                            if (ch_p[b] <= 0.0) continue;
                            pick_c = ch_node[b];
                            cum += ch_p[b];
                            if (u < cum) break;
                        }
                        out_tokens[acc++] = t_toks[pick_c];
                        cur = pick_c;
                        path[acc] = cur;
                        continue;
                    }
                    /* Exact complement sample from P restricted to V \ S_cur (zero TVD!) */
                    double rem = 1.0 - p_set;
                    int32_t chosen = sp_cur.id[0];
                    if (rem > 1e-12) {
                        double target = u - p_set;
                        double cum = 0.0;
                        bool found_any = false;
                        for (uint32_t i = 0U; i < sp_cur.n; ++i) {
                            bool in_s = false;
                            for (uint32_t b = 0U; b < ch_n; ++b) {
                                if (t_toks[ch_node[b]] == sp_cur.id[i]) { in_s = true; break; }
                            }
                            if (in_s) continue;
                            chosen = sp_cur.id[i];
                            found_any = true;
                            cum += (double)sp_cur.p[i];
                            if (target < cum) break;
                        }
                        if (!found_any) {
                            double u2 = rng_uniform01(&ctx->rng), c2 = 0.0;
                            for (uint32_t i = 0U; i < sp_cur.n; ++i) {
                                chosen = sp_cur.id[i];
                                c2 += (double)sp_cur.p[i];
                                if (u2 < c2) break;
                            }
                        }
                    } else {
                        double u2 = rng_uniform01(&ctx->rng), c2 = 0.0;
                        for (uint32_t i = 0U; i < sp_cur.n; ++i) {
                            chosen = sp_cur.id[i];
                            c2 += (double)sp_cur.p[i];
                            if (u2 < c2) break;
                        }
                    }
                    ntok = chosen;
                    break;
                }
                int crc = ctx->be.commit_tree_path(ctx->be.ctx, t_toks, t_pars, t_deps, t_n, pre_pos, path, acc + 1U);
                if (crc != 0) return crc;
                uint32_t n_em = acc + 1U;
                ctx->pos = pre_pos + n_em;
                for (uint32_t i = 0U; i < acc; ++i) {
                    if (hist_push(ctx, out_tokens[i]) != 0) return -2;
                }
                out_tokens[acc] = ntok;
                ctx->total_steps++;
                ctx->total_emitted  += (uint64_t)n_em;
                ctx->total_drafted  += (uint64_t)(t_n - 1U);
                ctx->total_accepted += (uint64_t)acc;
                ctx->df2_drafted    += (uint64_t)(t_n - 1U);
                ctx->df2_accepted   += (uint64_t)acc;
                if (ctx->be.dflash2_outcome) ctx->be.dflash2_outcome(ctx->be.ctx, t_n - 1U, acc);
                if (out_info) {
                    out_info->draft_source = SC_DRAFT_DFLASH2;
                    out_info->k_drafted    = t_n - 1U;
                    out_info->k_accepted   = acc;
                    out_info->n_emitted    = n_em;
                    out_info->new_pos      = pre_pos + n_em;
                }
                return (int)n_em;
            }
            return frc;
        }
    }
    const bool has_mtp_avail =
        (use_gpu_greedy
             ? (ctx->be.mtp_step_greedy != NULL || ctx->be.mtp_step_greedy_top3 != NULL || ctx->be.mtp_step_greedy_top3_margin != NULL)
             : (use_gpu_topk ? (ctx->be.mtp_step_topk != NULL) : (ctx->be.mtp_step != NULL))) &&
        (ctx->be.h_dim == 0U || ctx->has_last_h);
    const uint32_t handoff_ctx = ctx->cfg.df2_mtp_handoff_ctx ? ctx->cfg.df2_mtp_handoff_ctx : 8192U;
    bool hybrid_rescued_bail = false;
    if (ctx->cfg.hybrid_drafter && has_df2 && has_mtp_avail && k_pld < 6U) {
        if (ctx->pos >= handoff_ctx) {
            df2_fallback_blk40 = true;
        } else if (ctx->hybrid_in_mtp) {
            if (ctx->hybrid_mtp_left > 0U) {
                df2_fallback_blk40 = true;
                ctx->hybrid_mtp_left--;
            } else {
                ctx->hybrid_in_mtp    = false;
                ctx->hybrid_df2_steps = 0U;
            }
        }
    }
    if (has_df2 && !df2_fallback_blk40 && k_pld < 6U) {
        uint32_t df2_k_cap = ctx->cfg.dflash2_max_k;
        if (df2_k_cap > 7U) df2_k_cap = 7U;
        if (df2_k_cap > SC_SPEC_MAX_K) df2_k_cap = SC_SPEC_MAX_K;
        if (ctx->be.dflash2_govern) {
            uint32_t gov_k = df2_k_cap;
            bool fb = false;
            if (ctx->be.dflash2_govern(ctx->be.ctx, df2_k_cap, &gov_k, &fb) == 0) {
                if (fb) {
                    df2_fallback_blk40 = true;
                    df2_k_cap = 0U;
                } else {
                    df2_k_cap = gov_k;
                }
            }
        }
        int32_t  df2_ids[SC_SPEC_MAX_K];
        float    df2_confs[SC_SPEC_MAX_K];
        int32_t  df2_q_ids[7U * 32U];
        float    df2_q_probs[7U * 32U];
        uint32_t df2_q_n[7U];
        memset(df2_q_n, 0, sizeof(df2_q_n));
        uint32_t df2_got = 0U;
        const bool df2_stoch = (!greedy && ctx->be.dflash2_draft_block_sp != NULL);
        int drc = -1;
        if (df2_k_cap > 0U) {
            drc = df2_stoch
                ? ctx->be.dflash2_draft_block_sp(ctx->be.ctx, cur_tok, df2_k_cap,
                                                 ctx->last_h_slot, sp, pen_bits_ptr, &ctx->rng,
                                                 df2_ids, df2_confs, df2_q_ids, df2_q_probs,
                                                 df2_q_n, &df2_got)
                : ctx->be.dflash2_draft_block(ctx->be.ctx, cur_tok, df2_k_cap,
                                              ctx->last_h_slot, df2_ids, df2_confs, &df2_got);
        }
        if (drc == 0 && df2_got > 0U) {
            if (df2_got > df2_k_cap) df2_got = df2_k_cap;
            const float cthresh = ctx->cfg.dflash2_conf_thresh;
            uint32_t keep = 0U;
            if (ctx->be.dflash2_select_k) {
                keep = ctx->be.dflash2_select_k(ctx->be.ctx, df2_confs, df2_got, cthresh);
                if (keep > df2_got) keep = df2_got;
            } else {
                float cum_p = 1.0f;
                for (uint32_t j = 0U; j < df2_got; ++j) {
                    cum_p *= (df2_confs[j] > 0.0f) ? df2_confs[j] : 0.05f;
                    if (cthresh > 0.0f && keep >= 1U && cum_p < cthresh) break;
                    keep++;
                }
            }
            if (keep == 0U && ctx->cfg.hybrid_drafter && has_mtp_avail) {
                df2_fallback_blk40  = true;
                used_df2            = false;
                hybrid_rescued_bail = true;
            } else {
                for (uint32_t j = 0U; j < keep; ++j) {
                    batch[1U + j] = df2_ids[j];
                    draft_kind[j] = 4U;
                    draft_conf[j] = df2_confs[j];
                    if (df2_stoch && df2_q_n[j] > 0U && df2_q_n[j] <= 32U) {
                        ctx->draft_sp[j].n = df2_q_n[j];
                        for (uint32_t q = 0U; q < df2_q_n[j]; ++q) {
                            ctx->draft_sp[j].id[q] = df2_q_ids[(size_t)j * 32U + q];
                            ctx->draft_sp[j].p[q]  = df2_q_probs[(size_t)j * 32U + q];
                        }
                    } else {
                        ctx->draft_sp[j].n = 0U;
                    }
                }
                k_pld        = 0U;
                k_drafted    = keep;
                draft_source = SC_DRAFT_DFLASH2;
                used_df2     = true;
            }
        }
    }

    /* 1b. P6-5 Token Recycling (0.0 ms L3 <2 MB Top-3 adjacency pre-MTP chain) */
    const int32_t prev_ctx_tok = (ctx->hist_len >= 2U) ? ctx->hist[ctx->hist_len - 2U] : -1;
    if (!used_df2 && k_drafted == 0U && ctx->tok_recycle && prev_ctx_tok >= 0 && (pld_k > 0U || ctx->cur_k > 0U)) {
        uint32_t tr_cap = pld_k > 0U ? pld_k : ctx->cur_k;
        if (tr_cap > 3U) tr_cap = 3U;
        uint32_t k_tr = tr_lookup_chain(ctx->tok_recycle, prev_ctx_tok, cur_tok, 2U, tr_cap, batch + 1U);
        if (k_tr > 0U) {
            for (uint32_t j = 0U; j < k_tr; ++j) {
                draft_kind[j] = 2U;
                draft_conf[j] = (j == 0U) ? 0.70f : 0.55f;
                ctx->draft_sp[j].n = 0U;
            }
            k_drafted    = k_tr;
            draft_source = SC_DRAFT_TR;
        }
    }

    /* 2. Phase 5 Iterative 1-layer MTP draft fallback / unified fill for remaining slots */
    const bool can_mtp_fallback = df2_fallback_blk40 &&
                                  (use_gpu_greedy
                                       ? (ctx->be.mtp_step_greedy != NULL || ctx->be.mtp_step_greedy_top3 != NULL || ctx->be.mtp_step_greedy_top3_margin != NULL)
                                       : (use_gpu_topk ? (ctx->be.mtp_step_topk != NULL) : (ctx->be.mtp_step != NULL))) &&
                                  (ctx->be.h_dim == 0U || ctx->has_last_h);
    uint32_t fb_k = 1U;
    if (can_mtp_fallback && ctx->cfg.dflash2_fb_max_k > 1U) {
        if (ctx->mtp_fb_acc_ema >= 0.78f && ctx->cfg.dflash2_fb_max_k >= 3U) fb_k = 3U;
        else if (ctx->mtp_fb_acc_ema >= 0.62f) fb_k = 2U;
    }
    const bool     eff_has_mtp = has_mtp || can_mtp_fallback;
    const uint32_t eff_cur_k   = can_mtp_fallback
                               ? ((has_mtp && ctx->cur_k > fb_k) ? ctx->cur_k : fb_k)
                               : (has_mtp ? ctx->cur_k : 0U);
    uint32_t k_mtp_ran = 0U;
    float eff_evict_penalty = ctx->cfg.evict_miss_penalty;
    bool  eff_evict_set = false;
    if (!used_df2 && eff_has_mtp && k_drafted < eff_cur_k) {
        const uint32_t k_pre = k_drafted;
        const float *h_in = (ctx->be.h_dim > 0U) ? ctx->last_h : NULL;
        float mtp_cum_p = 1.0f;
        float mtp_exp_tok = 1.0f;
        for (uint32_t j = 0U; j < eff_cur_k; ++j) {
            const int32_t d_in = batch[j];
            if (use_gpu_greedy) {
                int32_t d_tok = 0;
                int mrc = 0;
                float d_conf = ctx->ema_accept;
                if (ctx->be.mtp_step_greedy_top3_margin) {
                    int32_t mt3[3] = { -1, -1, -1 };
                    float margin = 0.0f;
                    mrc = ctx->be.mtp_step_greedy_top3_margin(ctx->be.ctx, d_in, j, ctx->last_h_slot, mt3, &margin);
                    d_tok = mt3[0];
                    d_conf = 1.0f / (1.0f + expf(-margin));
                } else if (ctx->be.mtp_step_greedy_top3) {
                    int32_t mt3[3] = { -1, -1, -1 };
                    mrc = ctx->be.mtp_step_greedy_top3(ctx->be.ctx, d_in, j, ctx->last_h_slot, mt3);
                    d_tok = mt3[0];
                } else {
                    mrc = ctx->be.mtp_step_greedy(ctx->be.ctx, d_in, j, ctx->last_h_slot, &d_tok);
                }
                if (mrc != 0) break;
                k_mtp_ran++;
                if (j >= k_pre) {
                    batch[1U + j] = d_tok;
                    draft_kind[j] = 0U;
                    draft_conf[j] = d_conf;
                    k_drafted++;
                    mtp_cum_p *= d_conf;
                    mtp_exp_tok += mtp_cum_p;
                    if (ctx->cfg.evict_miss_penalty > 0.0f && j + 1U < eff_cur_k) {
                        float step_p = evict_tier_penalty(ctx, d_tok, j + 1U);
                        if (!eff_evict_set || step_p > eff_evict_penalty) {
                            eff_evict_penalty = step_p;
                            eff_evict_set = true;
                        }
                        if (!evict_marginal_ok(mtp_exp_tok, mtp_cum_p, j + 1U, step_p)) {
                            ctx->evict_truncated += (uint64_t)(eff_cur_k - (j + 1U));
                            break;
                        }
                    }
                }
            } else if (use_gpu_topk) {
                int32_t mtp_extra[SC_MTP_MAX_K];
                for (uint32_t e = 0U; e < j; ++e) {
                    int32_t et = batch[1U + e];
                    mtp_extra[e] = (et >= 0 && (uint32_t)et < V && !is_asd_protected(ctx, et)) ? et : -1;
                }
                sc_gpu_topk_row_t trow;
                int mrc = ctx->be.mtp_step_topk(ctx->be.ctx, d_in, j, ctx->last_h_slot, sp,
                                                pen_bits_ptr, (j > 0U) ? mtp_extra : NULL, j, &trow);
                if (mrc != 0) break;
                k_mtp_ran++;
                if (j >= k_pre) {
                    topk_row_to_sparse(&trow, sp, &ctx->draft_sp[j]);
                    int32_t d_tok = sample_from_sparse(ctx, &ctx->draft_sp[j]);
                    float d_conf  = (d_tok >= 0 && (uint32_t)d_tok < V)
                                  ? sparse_prob_of(&ctx->draft_sp[j], d_tok) : 0.0f;
                    batch[1U + j] = d_tok;
                    draft_kind[j] = 0U;
                    draft_conf[j] = d_conf;
                    k_drafted++;
                    mtp_cum_p *= d_conf;
                    mtp_exp_tok += mtp_cum_p;
                    if (ctx->cfg.evict_miss_penalty > 0.0f && j + 1U < eff_cur_k) {
                        float step_p = evict_tier_penalty(ctx, d_tok, j + 1U);
                        if (!eff_evict_set || step_p > eff_evict_penalty) {
                            eff_evict_penalty = step_p;
                            eff_evict_set = true;
                        }
                        if (!evict_marginal_ok(mtp_exp_tok, mtp_cum_p, j + 1U, step_p)) {
                            ctx->evict_truncated += (uint64_t)(eff_cur_k - (j + 1U));
                            break;
                        }
                    }
                }
            } else {
                float *h_out = (ctx->be.h_dim > 0U) ? ctx->h_mtp[j & 1U] : NULL;
                int mrc = ctx->be.mtp_step(ctx->be.ctx, d_in, h_in, ctx->draft_logits, h_out);
                if (mrc != 0) break;
                k_mtp_ran++;

                if (j >= k_pre) {
                    int32_t d_tok = 0;
                    float d_conf = ctx->ema_accept;
                    if (greedy) {
                        d_tok = has_penalty
                              ? argmax_penalized(ctx, sp, ctx->draft_logits, batch + 1U, j)
                              : argmax_logits(ctx->draft_logits, V);
                        d_conf = greedy_margin_conf(ctx->draft_logits, V);
                    } else {
                        float *q_buf = ctx->draft_probs ? (ctx->draft_probs + (size_t)j * (size_t)V) : NULL;
                        if (logits_to_probs_ex(ctx, ctx->draft_logits, sp, q_buf, &ctx->draft_sp[j],
                                               batch + 1U, j) != 0) return -3;
                        d_tok = (ctx->draft_sp[j].n > 0U)
                              ? sample_from_sparse(ctx, &ctx->draft_sp[j])
                              : sample_from_probs(ctx, q_buf);
                        if (d_tok >= 0 && (uint32_t)d_tok < V) {
                            d_conf = (ctx->draft_sp[j].n > 0U)
                                   ? sparse_prob_of(&ctx->draft_sp[j], d_tok)
                                   : q_buf[d_tok];
                        }
                    }
                    batch[1U + j] = d_tok;
                    draft_kind[j] = 0U;
                    draft_conf[j] = d_conf;
                    k_drafted++;
                    mtp_cum_p *= d_conf;
                    mtp_exp_tok += mtp_cum_p;
                    if (ctx->cfg.evict_miss_penalty > 0.0f && j + 1U < eff_cur_k) {
                        float step_p = evict_tier_penalty(ctx, d_tok, j + 1U);
                        if (!eff_evict_set || step_p > eff_evict_penalty) {
                            eff_evict_penalty = step_p;
                            eff_evict_set = true;
                        }
                        if (!evict_marginal_ok(mtp_exp_tok, mtp_cum_p, j + 1U, step_p)) {
                            ctx->evict_truncated += (uint64_t)(eff_cur_k - (j + 1U));
                            break;
                        }
                    }
                }
                h_in = h_out;
            }
        }
        if (k_pre == 0U && k_drafted > 0U) {
            draft_source = SC_DRAFT_MTP;
        }
    }

    /* 2b. P6-5 Associative Token Recycling extension within M <= 4 (0.0 ms GPU cost!) */
    if (!used_df2 && ctx->tok_recycle && k_drafted > 0U && k_drafted < 3U && draft_source != SC_DRAFT_TR) {
        uint32_t k_ext = tr_lookup_chain(ctx->tok_recycle, batch[k_drafted - 1U], batch[k_drafted],
                                         2U, 3U - k_drafted, batch + 1U + k_drafted);
        for (uint32_t j = 0U; j < k_ext; ++j) {
            draft_kind[k_drafted + j] = 2U;
            draft_conf[k_drafted + j] = (j == 0U) ? 0.70f : 0.55f;
            ctx->draft_sp[k_drafted + j].n = 0U;
        }
        k_drafted += k_ext;
    }

    /* 2b2. P7-2 / P8-3B Cache-Only Self-Assisted Drafting (SpecMoE, greedy & stochastic top-K) */
    if (!used_df2 && has_self_draft && k_drafted < ctx->cfg.self_draft_k && k_drafted < SC_SPEC_MAX_K) {
        uint32_t want_k = ctx->cfg.self_draft_k - k_drafted;
        if (k_drafted + want_k > SC_SPEC_MAX_K) want_k = SC_SPEC_MAX_K - k_drafted;
        int32_t sd_ids[SC_SPEC_MAX_K];
        float   sd_confs[SC_SPEC_MAX_K];
        int     sd_n = 0;
        if (greedy) {
            sd_n = ctx->be.self_draft_cache_only(ctx->be.ctx, batch[k_drafted], want_k,
                                                 eff_evict_penalty, sd_ids, sd_confs);
        } else {
            int32_t sd_extra[SC_SPEC_MAX_K];
            for (uint32_t e = 0U; e < k_drafted; ++e) {
                int32_t et = batch[1U + e];
                sd_extra[e] = (et >= 0 && (uint32_t)et < V && !is_asd_protected(ctx, et)) ? et : -1;
            }
            sc_sd_pick_ctx_t pctx = { ctx, sp, k_drafted };
            sd_n = ctx->be.self_draft_cache_only_topk(ctx->be.ctx, batch[k_drafted], want_k,
                                                      eff_evict_penalty, sp, pen_bits_ptr,
                                                      (k_drafted > 0U) ? sd_extra : NULL, k_drafted,
                                                      sd_topk_pick, &pctx, sd_ids, sd_confs);
        }
        if (sd_n > 0) {
            if (k_drafted == 0U) draft_source = SC_DRAFT_SELF_CACHE;
            for (int j = 0; j < sd_n && k_drafted < SC_SPEC_MAX_K; ++j) {
                batch[1U + k_drafted] = sd_ids[j];
                draft_kind[k_drafted] = 3U;
                draft_conf[k_drafted] = sd_confs[j];
                if (greedy) ctx->draft_sp[k_drafted].n = 0U;
                k_drafted++;
            }
        }
    }

    /* 2c. P7-1 / P8-3D EVICT cost-aware multi-step draft truncation before forward_batch */
    bool evict_trimmed_mtp = false;
    if (!used_df2 && eff_evict_penalty > 0.0f && k_drafted > 1U && k_drafted > k_pld) {
        uint32_t min_k = (k_pld > 0U) ? k_pld : ((draft_source == SC_DRAFT_MTP) ? 1U : 0U);
        uint32_t k_opt = evict_select_k(draft_conf, k_drafted, min_k, eff_evict_penalty);
        if (k_opt < k_drafted) {
            if (k_mtp_ran > 0U) evict_trimmed_mtp = true;
            ctx->evict_truncated += (uint64_t)(k_drafted - k_opt);
            k_drafted = k_opt;
        }
    }

    /* 3. Batched target verification: [cur_tok, draft_0, ..., draft_{k-1}] in ONE call */
    const uint32_t n_batch = 1U + k_drafted;
    int32_t greedy_ids[1U + SC_SPEC_MAX_K];
    int32_t top3_ids[(1U + SC_SPEC_MAX_K) * 3U];
    bool    has_top3 = false;
    float   step_regrets[1U + SC_SPEC_MAX_K];
    sc_gpu_topk_row_t topk_rows[1U + SC_SPEC_MAX_K];
    memset(step_regrets, 0, sizeof(step_regrets));
    if (use_gpu_greedy) {
        int frc = 0;
        if (ctx->be.forward_batch_greedy_top3) {
            frc = ctx->be.forward_batch_greedy_top3(ctx->be.ctx, batch, n_batch, top3_ids,
                                                    use_asd ? step_regrets : NULL);
            if (frc == 0) {
                has_top3 = true;
                for (uint32_t m = 0U; m < n_batch; ++m) greedy_ids[m] = top3_ids[m * 3U];
            }
        } else {
            frc = use_asd
                ? ctx->be.forward_batch_greedy_regret(ctx->be.ctx, batch, n_batch, greedy_ids, step_regrets)
                : ctx->be.forward_batch_greedy(ctx->be.ctx, batch, n_batch, greedy_ids);
        }
        if (frc != 0) return frc;
    } else if (use_gpu_topk) {
        int32_t pen_extra[SC_SPEC_MAX_K];
        for (uint32_t j = 0U; j < k_drafted; ++j) {
            int32_t dt = batch[1U + j];
            pen_extra[j] = (dt >= 0 && (uint32_t)dt < V && !is_asd_protected(ctx, dt)) ? dt : -1;
        }
        int frc = ctx->be.forward_batch_topk(ctx->be.ctx, batch, n_batch, sp,
                                             pen_bits_ptr, (k_drafted > 0U) ? pen_extra : NULL, topk_rows);
        if (frc != 0) return frc;
    } else {
        int frc = ctx->be.forward_batch(
            ctx->be.ctx, batch, n_batch,
            ctx->logits_all,
            (ctx->be.h_dim > 0U) ? ctx->h_all : NULL
        );
        if (frc != 0) return frc;
    }

    /* 4. Exact lossless verification (or opt-in ASD regret gate if asd_regret_thresh > 0) */
    uint32_t accepted   = 0U;
    uint64_t step_asd   = 0ULL;
    float    cum_regret = 0.0f;
    int32_t  next_tok   = 0;

    if (greedy) {
        for (uint32_t i = 0U; i < k_drafted; ++i) {
            const int32_t d = batch[1U + i];
            const float *tl_raw = ctx->logits_all + (size_t)i * (size_t)V;
            int32_t t_tok = use_gpu_greedy
                          ? greedy_ids[i]
                          : (has_penalty ? argmax_penalized(ctx, sp, tl_raw, batch + 1U, i)
                                         : argmax_logits(tl_raw, V));
            if (t_tok == d) {
                out_tokens[accepted++] = t_tok;
            } else if (use_asd && d >= 0 && (uint32_t)d < V &&
                       !is_asd_protected(ctx, d) && !is_asd_protected(ctx, t_tok)) {
                float regret = 1e30f;
                if (use_gpu_greedy) {
                    regret = step_regrets[i];
                } else if (!has_penalty) {
                    if (isfinite(tl_raw[t_tok]) && isfinite(tl_raw[d])) {
                        regret = (tl_raw[t_tok] > tl_raw[d]) ? (tl_raw[t_tok] - tl_raw[d]) : 0.0f;
                    }
                } else {
                    const float rp = (sp->repeat_penalty > 1.0f) ? sp->repeat_penalty : 1.0f;
                    const float pp = (sp->presence_penalty > 0.0f) ? sp->presence_penalty : 0.0f;
                    int32_t seen[SC_PENALTY_SEEN_CAP];
                    uint64_t bloom[64];
                    uint32_t ns = gather_penalty_tokens(ctx, batch + 1U, i, seen, bloom);
                    float vt = tl_raw[t_tok];
                    float vd = tl_raw[d];
                    if (is_penalized_token((uint32_t)t_tok, seen, ns, bloom)) vt = apply_one_penalty(vt, rp, pp);
                    if (is_penalized_token((uint32_t)d, seen, ns, bloom))     vd = apply_one_penalty(vd, rp, pp);
                    if (isfinite(vt) && isfinite(vd)) regret = (vt > vd) ? (vt - vd) : 0.0f;
                }
                if (regret <= asd_thresh && (cum_regret + regret) <= asd_thresh) {
                    cum_regret += regret;
                    out_tokens[accepted++] = d;
                    step_asd++;
                } else {
                    next_tok = t_tok;
                    goto verify_done;
                }
            } else {
                next_tok = t_tok;
                goto verify_done;
            }
        }
        /* All k drafts accepted -> emit bonus token from logits_all[k] */
        if (use_gpu_greedy) {
            next_tok = greedy_ids[k_drafted];
        } else {
            const float *tl_raw = ctx->logits_all + (size_t)k_drafted * (size_t)V;
            next_tok = has_penalty
                     ? argmax_penalized(ctx, sp, tl_raw, batch + 1U, k_drafted)
                     : argmax_logits(tl_raw, V);
        }
    } else {
        for (uint32_t i = 0U; i < k_drafted; ++i) {
            if (use_gpu_topk) {
                topk_row_to_sparse(&topk_rows[i], sp, &ctx->target_sp);
            } else {
                const float *t_logits = ctx->logits_all + (size_t)i * (size_t)V;
                if (logits_to_probs_ex(ctx, t_logits, sp, ctx->target_probs, &ctx->target_sp,
                                       batch + 1U, i) != 0) return -4;
            }

            const int32_t d    = batch[1U + i];
            const bool    d_ok = (d >= 0) && ((uint32_t)d < V);
            const bool    sp_t = (ctx->target_sp.n > 0U);
            const double  p_d  = d_ok ? (double)(sp_t ? sparse_prob_of(&ctx->target_sp, d) : ctx->target_probs[d]) : 0.0;
            const double  u    = rng_uniform01(&ctx->rng);

            if (draft_kind[i] != 0U && !((draft_kind[i] == 3U || draft_kind[i] == 4U) && ctx->draft_sp[i].n > 0U)) {
                /* Point-mass draft Q(d)=1: accept w.p. P(d); else ASD gate or residual P(x)/(1-P(d)) */
                if (d_ok && u < p_d) {
                    out_tokens[accepted++] = d;
                } else if (use_asd && (sp_t ? try_asd_stochastic_sparse(ctx, d, p_d, asd_thresh, &cum_regret, &ctx->target_sp)
                                            : try_asd_stochastic(ctx, d, p_d, asd_thresh, &cum_regret))) {
                    out_tokens[accepted++] = d;
                    step_asd++;
                } else if (sp_t) {
                    sc_sparse_prob_t resid_sp;
                    resid_sp.n = 0U;
                    double sum_r = 0.0;
                    for (uint32_t r = 0U; r < ctx->target_sp.n; ++r) {
                        int32_t rid = ctx->target_sp.id[r];
                        float rv = (d_ok && rid == d) ? 0.0f : ctx->target_sp.p[r];
                        if (rv > 0.0f) {
                            resid_sp.id[resid_sp.n] = rid;
                            resid_sp.p[resid_sp.n]  = rv;
                            resid_sp.n++;
                            sum_r += (double)rv;
                        }
                    }
                    if (sum_r > 1e-12) {
                        const double inv_r = 1.0 / sum_r;
                        for (uint32_t r = 0U; r < resid_sp.n; ++r) {
                            resid_sp.p[r] = (float)((double)resid_sp.p[r] * inv_r);
                        }
                        next_tok = sample_from_sparse(ctx, &resid_sp);
                    } else {
                        next_tok = sample_from_sparse(ctx, &ctx->target_sp);
                    }
                    goto verify_done;
                } else {
                    double sum_r = 0.0;
                    for (uint32_t v = 0U; v < V; ++v) {
                        float rv = (d_ok && v == (uint32_t)d) ? 0.0f : ctx->target_probs[v];
                        ctx->resid_probs[v] = rv;
                        sum_r += (double)rv;
                    }
                    if (sum_r > 1e-12) {
                        const double inv_r = 1.0 / sum_r;
                        for (uint32_t v = 0U; v < V; ++v) {
                            ctx->resid_probs[v] = (float)((double)ctx->resid_probs[v] * inv_r);
                        }
                        next_tok = sample_from_probs(ctx, ctx->resid_probs);
                    } else {
                        next_tok = sample_from_probs(ctx, ctx->target_probs);
                    }
                    goto verify_done;
                }
            } else {
                /* General MTP draft Q: accept w.p. min(1, P(d)/Q(d)); else ASD gate or norm(max(0, P - Q)) */
                const sc_sparse_prob_t *q_sp = &ctx->draft_sp[i];
                const bool use_sp_q = (q_sp->n > 0U);
                const bool use_sp_both = sp_t && use_sp_q;
                const float *q_buf = ctx->draft_probs ? (ctx->draft_probs + (size_t)i * (size_t)V) : NULL;
                const double q_d   = d_ok ? (double)(use_sp_q ? sparse_prob_of(q_sp, d) : q_buf[d]) : 0.0;
                if (q_d > 0.0 && (u * q_d < p_d)) {
                    out_tokens[accepted++] = d;
                } else if (use_asd && (sp_t ? try_asd_stochastic_sparse(ctx, d, p_d, asd_thresh, &cum_regret, &ctx->target_sp)
                                            : try_asd_stochastic(ctx, d, p_d, asd_thresh, &cum_regret))) {
                    out_tokens[accepted++] = d;
                    step_asd++;
                } else if (use_sp_both) {
                    sc_sparse_prob_t resid_sp;
                    resid_sp.n = 0U;
                    double sum_r = 0.0;
                    for (uint32_t r = 0U; r < ctx->target_sp.n; ++r) {
                        int32_t rid = ctx->target_sp.id[r];
                        float diff = ctx->target_sp.p[r] - sparse_prob_of(q_sp, rid);
                        if (diff > 0.0f) {
                            resid_sp.id[resid_sp.n] = rid;
                            resid_sp.p[resid_sp.n]  = diff;
                            resid_sp.n++;
                            sum_r += (double)diff;
                        }
                    }
                    if (sum_r > 1e-12) {
                        const double inv_r = 1.0 / sum_r;
                        for (uint32_t r = 0U; r < resid_sp.n; ++r) {
                            resid_sp.p[r] = (float)((double)resid_sp.p[r] * inv_r);
                        }
                        next_tok = sample_from_sparse(ctx, &resid_sp);
                    } else {
                        next_tok = sample_from_sparse(ctx, &ctx->target_sp);
                    }
                    goto verify_done;
                } else {
                    double sum_r = 0.0;
                    for (uint32_t v = 0U; v < V; ++v) {
                        float diff = ctx->target_probs[v] - (use_sp_q ? sparse_prob_of(q_sp, (int32_t)v) : q_buf[v]);
                        float rv   = (diff > 0.0f) ? diff : 0.0f;
                        ctx->resid_probs[v] = rv;
                        sum_r += (double)rv;
                    }
                    if (sum_r > 1e-12) {
                        const double inv_r = 1.0 / sum_r;
                        for (uint32_t v = 0U; v < V; ++v) {
                            ctx->resid_probs[v] = (float)((double)ctx->resid_probs[v] * inv_r);
                        }
                        next_tok = sample_from_probs(ctx, ctx->resid_probs);
                    } else {
                        next_tok = sample_from_probs(ctx, ctx->target_probs);
                    }
                    goto verify_done;
                }
            }
        }
        /* All k drafts accepted -> sample bonus token from logits_all[k] */
        if (use_gpu_topk) {
            topk_row_to_sparse(&topk_rows[k_drafted], sp, &ctx->target_sp);
        } else if (logits_to_probs_ex(ctx, ctx->logits_all + (size_t)k_drafted * (size_t)V, sp,
                                      ctx->target_probs, &ctx->target_sp, batch + 1U, k_drafted) != 0) {
            return -4;
        }
        next_tok = (ctx->target_sp.n > 0U)
                 ? sample_from_sparse(ctx, &ctx->target_sp)
                 : sample_from_probs(ctx, ctx->target_probs);
    }

verify_done:
    ctx->asd_accepted += step_asd;
    out_tokens[accepted] = next_tok;
    const uint32_t n_emitted = accepted + 1U;
    const uint32_t new_pos   = pre_pos + n_emitted;

    /* Save verified trunk hidden state from last accepted position BEFORE any rollback */
    if (ctx->be.h_dim > 0U) {
        ctx->last_h_slot = accepted;
        if (!use_gpu_greedy && !use_gpu_topk) {
            memcpy(ctx->last_h, ctx->h_all + (size_t)accepted * (size_t)ctx->be.h_dim,
                   (size_t)ctx->be.h_dim * sizeof(float));
        }
        ctx->has_last_h = true;
    }

    /* 5. Exact state rollback whenever any draft was rejected (accepted < k_drafted) */
    if (accepted < k_drafted) {
        int trc = ctx->be.state_truncate
                ? ctx->be.state_truncate(ctx->be.ctx, new_pos)
                : SC_SPEC_NEED_REPLAY;
        if (trc < 0) return trc;
        if (trc == SC_SPEC_NEED_REPLAY) {
            ctx->replay_count++;
            if (!ctx->be.state_restore) return -6;
            int rrc = ctx->be.state_restore(ctx->be.ctx, ctx->be.snap);
            if (rrc != 0) return rrc;
            int rep_rc = ctx->be.forward_batch(ctx->be.ctx, batch, n_emitted, NULL, NULL);
            if (rep_rc != 0) return rep_rc;
        }
    } else if (evict_trimmed_mtp && ctx->be.state_truncate) {
        int trc = ctx->be.state_truncate(ctx->be.ctx, new_pos);
        if (trc < 0) return trc;
    }

    if (ctx->be.dflash2_commit) {
        int crc = ctx->be.dflash2_commit(ctx->be.ctx, pre_pos, n_emitted);
        if (crc < 0) return crc;
    }

    ctx->pos = new_pos;

    /* Populate L3 Token Recycling adjacency table from verified target Top-3 + accepted bigrams */
    if (ctx->tok_recycle) {
        for (uint32_t i = 0U; i <= accepted; ++i) {
            if (has_top3) {
                const int32_t *t3 = &top3_ids[i * 3U];
                tr_update_uni(ctx->tok_recycle, batch[i], t3[0], t3[1], t3[2]);
            }
            int32_t prev = (i > 0U) ? batch[i - 1U] : prev_ctx_tok;
            int32_t nxt  = (i < accepted) ? out_tokens[i] : next_tok;
            if (prev >= 0) tr_update_bi(ctx->tok_recycle, prev, batch[i], nxt);
        }
    }

    /* Append accepted drafts to history (next_tok will be appended on the next step as cur_tok) */
    for (uint32_t i = 0U; i < accepted; ++i) {
        if (hist_push(ctx, out_tokens[i]) != 0) return -2;
    }

    /* 6. Update telemetry & adaptive K controller */
    ctx->total_steps++;
    ctx->total_emitted  += (uint64_t)n_emitted;
    ctx->total_drafted  += (uint64_t)k_drafted;
    ctx->total_accepted += (uint64_t)accepted;
    uint32_t k_mtp = 0U, acc_pld = 0U, acc_mtp = 0U, k_tr = 0U, acc_tr = 0U, k_self = 0U, acc_self = 0U, k_df2 = 0U, acc_df2 = 0U;
    for (uint32_t j = 0U; j < k_drafted; ++j) {
        bool acc = (j < accepted);
        if (draft_kind[j] == 1U) {
            if (acc) acc_pld++;
        } else if (draft_kind[j] == 2U) {
            k_tr++;
            if (acc) acc_tr++;
        } else if (draft_kind[j] == 3U) {
            k_self++;
            if (acc) acc_self++;
        } else if (draft_kind[j] == 4U) {
            k_df2++;
            if (acc) acc_df2++;
        } else {
            k_mtp++;
            if (acc) acc_mtp++;
        }
    }
    ctx->pld_drafted   += (uint64_t)k_pld;
    ctx->pld_accepted  += (uint64_t)acc_pld;
    ctx->mtp_drafted   += (uint64_t)k_mtp;
    ctx->mtp_accepted  += (uint64_t)acc_mtp;
    ctx->tr_drafted    += (uint64_t)k_tr;
    ctx->tr_accepted   += (uint64_t)acc_tr;
    ctx->self_drafted  += (uint64_t)k_self;
    ctx->self_accepted += (uint64_t)acc_self;
    ctx->df2_drafted   += (uint64_t)k_df2;
    ctx->df2_accepted  += (uint64_t)acc_df2;
    if (used_df2 && ctx->be.dflash2_outcome) {
        ctx->be.dflash2_outcome(ctx->be.ctx, k_df2, acc_df2);
    }
    if (ctx->cfg.hybrid_drafter && has_df2 && has_mtp_avail && (used_df2 || hybrid_rescued_bail)) {
        if (hybrid_rescued_bail) {
            ctx->hybrid_bail_ema  = 0.75f * ctx->hybrid_bail_ema + 0.25f;
            ctx->hybrid_al_ema    = 0.75f * ctx->hybrid_al_ema + 0.25f * (float)(1U + acc_mtp);
            ctx->hybrid_df2_steps++;
        } else {
            ctx->hybrid_bail_ema *= 0.75f;
            ctx->hybrid_al_ema    = 0.75f * ctx->hybrid_al_ema + 0.25f * (float)(1U + acc_df2);
            ctx->hybrid_df2_steps++;
        }
        if (ctx->pos < handoff_ctx && !ctx->hybrid_in_mtp && ctx->hybrid_df2_steps >= 8U &&
            (ctx->hybrid_al_ema < 1.50f || ctx->hybrid_bail_ema > 0.45f)) {
            ctx->hybrid_in_mtp   = true;
            ctx->hybrid_mtp_left = 24U;
        }
    }

    if ((has_mtp || has_df2) && k_pld > 0U) {
        const float prate = (float)acc_pld / (float)k_pld;
        ctx->pld_ema = 0.7f * ctx->pld_ema + 0.3f * prate;
        if (ctx->pld_ema < 0.55f && ctx->cur_pld_k > 1U) {
            ctx->cur_pld_k--;
        } else if (ctx->pld_ema > 0.80f && ctx->cur_pld_k < pld_k) {
            ctx->cur_pld_k++;
        }
        if (ctx->pld_ema < 0.35f && ctx->pld_drafted >= 6ULL) {
            ctx->pld_cooldown = (ctx->pld_ema < 0.25f) ? 8U : 4U;
        }
    }

    if (can_mtp_fallback && k_mtp > 0U) {
        const float fb_rate = (float)acc_mtp / (float)k_mtp;
        ctx->mtp_fb_acc_ema = 0.85f * ctx->mtp_fb_acc_ema + 0.15f * fb_rate;
        ctx->mtp_fb_steps++;
    }
    if (!used_df2 && ctx->cfg.adaptive_k && ctx->cfg.max_draft_k > 1U && k_drafted > 0U) {
        const float rate = (float)accepted / (float)k_drafted;
        ctx->ema_accept  = (1.0f - ctx->cfg.ema_alpha) * ctx->ema_accept + ctx->cfg.ema_alpha * rate;
        if (ctx->ema_accept > 0.78f && ctx->cur_k < ctx->cfg.max_draft_k) {
            ctx->cur_k++;
        } else if (ctx->ema_accept < 0.35f && ctx->cur_k > 1U) {
            ctx->cur_k--;
        }
    }

    if (out_info) {
        out_info->draft_source = draft_source;
        out_info->k_drafted    = k_drafted;
        out_info->k_accepted   = accepted;
        out_info->n_emitted    = n_emitted;
        out_info->new_pos      = new_pos;
    }
    return (int)n_emitted;
}

typedef struct {
    sc_spec_ctx_t                 *ctx;
    const sc_spec_sample_params_t *sp;
    bool                           greedy;
} sc_burst_pick_ctx_t;

static int burst_pick_cb(
    void                    *vctx,
    uint32_t                 idx,
    const sc_gpu_topk_row_t *row,
    int32_t                  draft_tok,
    int32_t                 *out_tok
) {
    (void)idx;
    sc_burst_pick_ctx_t *p = (sc_burst_pick_ctx_t *)vctx;
    sc_spec_ctx_t *ctx = p->ctx;
    if (p->greedy) {
        int32_t t_tok = row->ids[0];
        if (draft_tok >= 0 && t_tok == draft_tok) {
            *out_tok = t_tok;
            return 1;
        }
        *out_tok = t_tok;
        return 0;
    }
    topk_row_to_sparse(row, p->sp, &ctx->target_sp);
    const bool   d_ok = (draft_tok >= 0 && (uint32_t)draft_tok < ctx->be.vocab_size);
    const double p_d  = d_ok ? (double)sparse_prob_of(&ctx->target_sp, draft_tok) : 0.0;
    const double u    = rng_uniform01(&ctx->rng);
    if (d_ok && u < p_d) {
        *out_tok = draft_tok;
        return 1;
    }
    sc_sparse_prob_t resid_sp;
    resid_sp.n = 0U;
    double sum_r = 0.0;
    for (uint32_t r = 0U; r < ctx->target_sp.n; ++r) {
        int32_t rid = ctx->target_sp.id[r];
        float rv = (d_ok && rid == draft_tok) ? 0.0f : ctx->target_sp.p[r];
        if (rv > 0.0f) {
            resid_sp.id[resid_sp.n] = rid;
            resid_sp.p[resid_sp.n]  = rv;
            resid_sp.n++;
            sum_r += (double)rv;
        }
    }
    if (sum_r > 1e-12) {
        const double inv_r = 1.0 / sum_r;
        for (uint32_t r = 0U; r < resid_sp.n; ++r) {
            resid_sp.p[r] = (float)((double)resid_sp.p[r] * inv_r);
        }
        *out_tok = sample_from_sparse(ctx, &resid_sp);
    } else {
        *out_tok = sample_from_sparse(ctx, &ctx->target_sp);
    }
    return 0;
}

int sc_spec_burst_step(
    sc_spec_ctx_t                 *ctx,
    int32_t                        cur_tok,
    const sc_spec_sample_params_t *sp,
    int32_t                       *out_tokens,
    uint32_t                       out_cap,
    sc_spec_step_info_t           *out_info
) {
    if (!ctx || !ctx->cfg.burst_edit || !ctx->sam_burst || !ctx->be.burst_verify ||
        !out_tokens || out_cap < 2U) {
        return 0;
    }
    const bool greedy      = (!sp || sp->temperature <= 0.0f);
    const bool has_penalty = sample_has_penalty(sp);
    if (!greedy && (sp->top_k <= 0 || sp->top_k > (int32_t)SC_GPU_TOPK_MAX)) return 0;

    uint32_t max_k = ctx->cfg.burst_max_k ? ctx->cfg.burst_max_k : SC_BURST_DEFAULT_K;
    if (max_k > SC_BURST_MAX_K) max_k = SC_BURST_MAX_K;
    if (max_k > out_cap - 1U) max_k = out_cap - 1U;
    if (max_k < SC_BURST_MIN_K) return 0;

    sc_sam_push(ctx->sam_burst, cur_tok);
    ctx->sam_burst_skip_next = true;

    int32_t batch[SC_BURST_MAX_K + 1U];
    uint32_t mlen = 0U, mend = UINT32_MAX;
    uint32_t k_draft = sc_sam_propose(ctx->sam_burst, max_k, SC_BURST_MIN_MATCH, SC_BURST_MIN_K,
                                      batch + 1U, &mlen, &mend);
    if (k_draft < SC_BURST_MIN_K) return 0;
    batch[0] = cur_tok;

    if (hist_push(ctx, cur_tok) != 0) return -2;

    const uint32_t *pen_bits_ptr = NULL;
    sc_spec_sample_params_t sp_eff;
    memset(&sp_eff, 0, sizeof(sp_eff));
    if (sp) sp_eff = *sp;
    if (greedy && has_penalty) {
        sp_eff.temperature = 0.0f;
        sp_eff.top_k       = 1;
        sp_eff.top_p       = 0.0f;
    }
    if (has_penalty) {
        pen_bits_ptr = ensure_and_sync_pen_bits(ctx);
        if (!pen_bits_ptr) return -2;
    }

    sc_burst_pick_ctx_t pctx = { .ctx = ctx, .sp = &sp_eff, .greedy = greedy };
    uint32_t accepted = 0U;
    int32_t  next_tok = 0;
    int rc = ctx->be.burst_verify(
        ctx->be.ctx,
        batch, 1U + k_draft,
        (greedy && !has_penalty) ? NULL : &sp_eff,
        pen_bits_ptr,
        (greedy && !has_penalty) ? NULL : burst_pick_cb,
        (greedy && !has_penalty) ? NULL : &pctx,
        (ctx->be.h_dim > 0U) ? ctx->last_h : NULL,
        &accepted,
        &next_tok
    );
    if (rc != 0) return rc;

    if (ctx->be.h_dim > 0U) {
        ctx->last_h_slot = 0U;
        ctx->has_last_h  = true;
    }
    sc_sam_on_accept(ctx->sam_burst, mend, accepted);

    for (uint32_t i = 0U; i < accepted; ++i) {
        out_tokens[i] = batch[1U + i];
        if (hist_push(ctx, out_tokens[i]) != 0) return -2;
    }
    out_tokens[accepted] = next_tok;

    const uint32_t n_emitted = accepted + 1U;
    ctx->pos            += n_emitted;
    ctx->total_steps++;
    ctx->total_emitted  += (uint64_t)n_emitted;
    ctx->total_drafted  += (uint64_t)k_draft;
    ctx->total_accepted += (uint64_t)accepted;
    ctx->burst_steps++;
    ctx->burst_drafted  += (uint64_t)k_draft;
    ctx->burst_accepted += (uint64_t)accepted;

    if (out_info) {
        out_info->draft_source = SC_DRAFT_BURST;
        out_info->k_drafted    = k_draft;
        out_info->k_accepted   = accepted;
        out_info->n_emitted    = n_emitted;
        out_info->new_pos      = ctx->pos;
    }
    return (int)n_emitted;
}

int sc_spec_pld_cache_load(sc_spec_ctx_t *ctx, const char *path) {
    if (!ctx || !path || !path[0]) return -1;
    if (!ctx->pld_corpus) {
        ctx->pld_corpus = (sc_pld_corpus_entry_t *)calloc(SC_PLD_CORPUS_CAP, sizeof(sc_pld_corpus_entry_t));
        if (!ctx->pld_corpus) return -2;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0; /* new file: start empty recording table */
    sc_pld_file_hdr_t hdr;
    if (fread(&hdr, sizeof(hdr), 1U, fp) != 1U ||
        hdr.magic != SC_PLD_FILE_MAGIC || hdr.version != SC_PLD_FILE_VER ||
        hdr.n_slots != SC_PLD_CORPUS_CAP) {
        fclose(fp);
        memset(ctx->pld_corpus, 0, SC_PLD_CORPUS_CAP * sizeof(sc_pld_corpus_entry_t));
        return 0;
    }
    size_t got = fread(ctx->pld_corpus, sizeof(sc_pld_corpus_entry_t), SC_PLD_CORPUS_CAP, fp);
    fclose(fp);
    if (got != SC_PLD_CORPUS_CAP) {
        memset(ctx->pld_corpus, 0, SC_PLD_CORPUS_CAP * sizeof(sc_pld_corpus_entry_t));
        return 0;
    }
    int valid = 0;
    for (uint32_t i = 0U; i < SC_PLD_CORPUS_CAP; ++i) {
        if (ctx->pld_corpus[i].len > SC_MTP_MAX_K) {
            ctx->pld_corpus[i].len = 0U;
            ctx->pld_corpus[i].key = 0ULL;
        } else if (ctx->pld_corpus[i].len > 0U) {
            valid++;
        }
    }
    return valid;
}

int sc_spec_pld_cache_save(const sc_spec_ctx_t *ctx, const char *path) {
    if (!ctx || !ctx->pld_corpus || !path || !path[0]) return -1;
    uint32_t valid = 0U;
    for (uint32_t i = 0U; i < SC_PLD_CORPUS_CAP; ++i) {
        if (ctx->pld_corpus[i].len > 0U) valid++;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;
    sc_pld_file_hdr_t hdr = {
        .magic   = SC_PLD_FILE_MAGIC,
        .version = SC_PLD_FILE_VER,
        .n_slots = SC_PLD_CORPUS_CAP,
        .n_valid = valid
    };
    bool ok = (fwrite(&hdr, sizeof(hdr), 1U, fp) == 1U) &&
              (fwrite(ctx->pld_corpus, sizeof(sc_pld_corpus_entry_t), SC_PLD_CORPUS_CAP, fp) == SC_PLD_CORPUS_CAP);
    fclose(fp);
    return ok ? (int)valid : -3;
}
