#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "scoria_cache.h"

typedef BOOL (WINAPI *pfn_OpenProcessToken_t)(HANDLE, DWORD, PHANDLE);
typedef BOOL (WINAPI *pfn_LookupPrivilegeValueA_t)(LPCSTR, LPCSTR, PLUID);
typedef BOOL (WINAPI *pfn_AdjustTokenPrivileges_t)(HANDLE, BOOL, PTOKEN_PRIVILEGES, DWORD, PTOKEN_PRIVILEGES, PDWORD);

void *sc_alloc_large_or_4k(size_t bytes, bool *out_large) {
    if (out_large) *out_large = false;
    if (bytes == 0U) return NULL;

    static int    lp_state = 0; /* 0=untested, 1=enabled, -1=unavailable */
    static SIZE_T lp_min   = 0;
    if (lp_state == 0) {
        lp_min = GetLargePageMinimum();
        lp_state = -1;
        if (lp_min > 0U) {
            HMODULE adv = GetModuleHandleA("advapi32.dll");
            if (!adv) adv = LoadLibraryA("advapi32.dll");
            if (adv) {
                pfn_OpenProcessToken_t      fn_open = (pfn_OpenProcessToken_t)(void *)GetProcAddress(adv, "OpenProcessToken");
                pfn_LookupPrivilegeValueA_t fn_look = (pfn_LookupPrivilegeValueA_t)(void *)GetProcAddress(adv, "LookupPrivilegeValueA");
                pfn_AdjustTokenPrivileges_t fn_adj  = (pfn_AdjustTokenPrivileges_t)(void *)GetProcAddress(adv, "AdjustTokenPrivileges");
                HANDLE tok = NULL;
                LUID   luid;
                if (fn_open && fn_look && fn_adj &&
                    fn_open(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
                    if (fn_look(NULL, "SeLockMemoryPrivilege", &luid)) {
                        TOKEN_PRIVILEGES tp;
                        tp.PrivilegeCount           = 1U;
                        tp.Privileges[0].Luid       = luid;
                        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
                        if (fn_adj(tok, FALSE, &tp, 0, NULL, NULL) && GetLastError() == ERROR_SUCCESS) {
                            lp_state = 1;
                        }
                    }
                    CloseHandle(tok);
                }
            }
        }
    }
    if (lp_state == 1 && lp_min > 0U && bytes >= lp_min) {
        SIZE_T aligned = (SIZE_T)((bytes + lp_min - 1U) & ~(lp_min - 1U));
        void *p = VirtualAlloc(NULL, aligned, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p) {
            if (out_large) *out_large = true;
            return p;
        }
    }
    return VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}

#define N_KEYS (SC_N_LAYERS * SC_N_EXPERTS)

/* --------------- generic S3-FIFO core (Small 10% / Main 90% / Ghost == Main) --------------- */

typedef struct {
    uint32_t key, slot, last_step;
    float    rw_ema;
    uint8_t  freq, in_main, pinned, ref, tier;
} ent_t;

typedef struct { uint32_t *buf, cap, head, len; } q_t;

static void     q_push(q_t *q, uint32_t v) { q->buf[(q->head + q->len++) % q->cap] = v; }
static void     q_push_front(q_t *q, uint32_t v) { q->head = (q->head == 0U) ? (q->cap - 1U) : (q->head - 1U); q->buf[q->head] = v; q->len++; }
static uint32_t q_pop(q_t *q) { uint32_t v = q->buf[q->head]; q->head = (q->head + 1) % q->cap; q->len--; return v; }

typedef struct {
    q_t       small, main, ghost;
    uint32_t *ghost_gen; /* parallel to ghost.buf */
    uint32_t  small_cap;
    uint32_t *gseq;      /* per-key ghost membership generation (0 = absent) */
    uint32_t  gen;
} s3_t;

static void ghost_put(s3_t *s, uint32_t key) {
    if (!s->ghost.cap) return;
    if (s->ghost.len == s->ghost.cap) {
        uint32_t i = s->ghost.head, k = q_pop(&s->ghost);
        if (s->gseq[k] == s->ghost_gen[i]) s->gseq[k] = 0;
    }
    if (++s->gen == 0) s->gen = 1;
    s->ghost_gen[(s->ghost.head + s->ghost.len) % s->ghost.cap] = s->gen;
    q_push(&s->ghost, key);
    s->gseq[key] = s->gen;
}

static bool ghost_take(s3_t *s, uint32_t key) {
    if (!s->gseq[key]) return false;
    s->gseq[key] = 0;
    return true;
}

static void s3_admit(s3_t *s, ent_t *ents, uint32_t e, bool ghost_hit) {
    ents[e].freq = 0;
    ents[e].in_main = ghost_hit;
    q_push(ghost_hit ? &s->main : &s->small, e);
}

/* Returns evicted entry id (already removed from queues) or -1 if everything is pinned. */
static int32_t s3_evict(s3_t *s, ent_t *ents, uint64_t *promotions) {
    for (uint32_t guard = 4U * (s->small.len + s->main.len) + 8U; guard; --guard) {
        if (s->small.len && (s->small.len >= s->small_cap || !s->main.len)) {
            uint32_t e = q_pop(&s->small);
            if (ents[e].freq || ents[e].pinned) {
                ents[e].freq = 0;
                ents[e].in_main = 1;
                q_push(&s->main, e);
                ++*promotions;
                continue;
            }
            ghost_put(s, ents[e].key);
            return (int32_t)e;
        }
        if (!s->main.len) return -1;
        uint32_t e = q_pop(&s->main);
        if (ents[e].pinned || ents[e].freq) {
            if (!ents[e].pinned) ents[e].freq--;
            q_push(&s->main, e);
            continue;
        }
        return (int32_t)e;
    }
    return -1;
}

static uint32_t small_cap_of(uint32_t n) { uint32_t s = (n + 5U) / 10U; return s ? s : (n ? 1U : 0U); }

/* --------------- 3-pool x 3-tier expert cache --------------- */

typedef struct {
    uint32_t  n, sps, slot_bytes, slabs, free_n, hand;
    uint32_t  base_n, base_slabs, borrow_sps, borrow_init, borrow_live, borrow_held_n;
    int32_t  *owner;
    uint32_t *free;
    uint32_t *borrow_ents;
    uint64_t  bda[SC_CACHE_MAX_SLABS_PER_TP];
    uint8_t  *host[SC_CACHE_MAX_SLABS_PER_TP];
    bool      host_owned;
} tp_t;

#define SC_ADMIT_REUSE_HORIZON 8U
#define SC_ADMIT_MARGIN        0.0f
#define SC_VICTIM_Q_CAP        64U
#define SC_VICTIM_Q_SCAN       64U

typedef struct {
    uint32_t last_step;
    float    ewma_reuse;
    uint16_t ghost_hits;
    uint8_t  hit_streak;
    uint8_t  predicted_keep_prob;
    uint32_t markov_step;
} admit_meta_t;

typedef struct {
    uint32_t ents[SC_VICTIM_Q_CAP];
    float    scores[SC_VICTIM_Q_CAP];
    uint32_t len;
    uint32_t hand;
} victim_q_t;

struct sc_cache {
    sc_cache_sizing_t sz;
    ent_t            *ents;
    uint32_t         *u32;
    uint32_t         *ent_free[SC_POOL_COUNT];
    uint32_t          ent_free_n[SC_POOL_COUNT];
    s3_t              s3[SC_POOL_COUNT];
    tp_t              tp[SC_TIER_COUNT][SC_POOL_COUNT];
    int32_t           lookup[SC_N_LAYERS][SC_N_EXPERTS];
    uint32_t          gseq[N_KEYS];
    sc_cache_stats_t  st;
    sc_embd_cache_t  *embd;
    bool              prefer_free_slot_on_evict;
    sc_cache_policy_t policy;
    bool              session_affinity;
    bool              in_prefill;
    uint32_t          access_step;
    uint32_t          token_step;
    uint32_t          sess_tick;
    uint32_t          layer_res[SC_N_LAYERS];
    uint32_t          layer_floor[SC_N_LAYERS];
    uint64_t          layer_hits[SC_N_LAYERS];
    uint64_t          layer_misses[SC_N_LAYERS];
    uint64_t          floor_rebalance_ops;
    uint16_t          sess_ewma[SC_N_LAYERS][SC_N_EXPERTS];
    uint32_t          prot_step;
    uint32_t          prot_until[SC_N_LAYERS][SC_N_EXPERTS];
    admit_meta_t     *admit_meta;
    uint32_t         *admit_u32;
    uint32_t         *res_buf[SC_POOL_COUNT];
    uint32_t          res_len[SC_POOL_COUNT];
    uint32_t         *res_pos;
    victim_q_t        vq[SC_POOL_COUNT];
    bool              has_expert_pool;
    uint8_t           expert_pool[SC_N_LAYERS][SC_N_EXPERTS];
};

static inline uint32_t cache_pool_for(const sc_cache_t *c, uint32_t layer, uint32_t expert) {
    if (c && c->has_expert_pool && layer < SC_N_LAYERS && expert < SC_N_EXPERTS) {
        return (uint32_t)c->expert_pool[layer][expert];
    }
    return (uint32_t)sc_cache_pool_for_layer(layer);
}

/* Exact preset slot splits [tier][pool]: MiB totals match the plan to the KiB. */
static const uint32_t PRESET_SLOTS[2][SC_TIER_COUNT][SC_POOL_COUNT] = {
    { { 1040, 294, 0, 0 }, { 1040, 256, 36, 0 }, { 676, 110, 18, 0 } }, /* exact:     1,334 + 1,332 + 804 = 3,470 */
    { { 1420, 414, 0, 0 }, { 1040, 256, 36, 0 }, { 676, 110, 18, 0 } }, /* hybrid-q4: 1,834 + 1,332 + 804 = 3,970 */
};
static const double PRESET_NON_CACHE_MIB[2] = { 3155.47, 2289.86 };

static uint32_t eff_slot_bytes(const sc_cache_config_t *cfg, uint32_t p) {
    if (cfg && cfg->pool_slot_bytes_override[p] > 0U) return cfg->pool_slot_bytes_override[p];
    return sc_cache_pool_slot_bytes((sc_pool_id_t)p);
}

static double slot_mib_sz(const uint32_t sb[SC_POOL_COUNT], uint32_t p) { return sb[p] / 1048576.0; }

static double slots_mib_sz(const uint32_t s[SC_TIER_COUNT][SC_POOL_COUNT], const uint32_t sb[SC_POOL_COUNT], int tier) {
    double m = 0;
    for (int t = 0; t < SC_TIER_COUNT; ++t)
        for (uint32_t p = 0; p < SC_POOL_COUNT; ++p)
            if (tier < 0 || tier == t) m += s[t][p] * slot_mib_sz(sb, p);
    return m;
}

static double slot_mib(uint32_t p) { return sc_cache_pool_slot_bytes((sc_pool_id_t)p) / 1048576.0; }

static double slots_mib(const uint32_t s[SC_TIER_COUNT][SC_POOL_COUNT], int tier) {
    double m = 0;
    for (int t = 0; t < SC_TIER_COUNT; ++t)
        for (uint32_t p = 0; p < SC_POOL_COUNT; ++p)
            if (tier < 0 || tier == t) m += s[t][p] * slot_mib(p);
    return m;
}

sc_cache_config_t sc_cache_config_preset(sc_cache_preset_t preset) {
    sc_cache_config_t c;
    memset(&c, 0, sizeof(c));
    uint32_t k = preset == SC_CACHE_PRESET_HYBRID_Q4 ? 1U : 0U;
    memcpy(c.explicit_slots, PRESET_SLOTS[k], sizeof(c.explicit_slots));
    for (int t = 0; t < SC_TIER_COUNT; ++t) c.tier_mib[t] = slots_mib(PRESET_SLOTS[k], t);
    c.non_cache_mib     = PRESET_NON_CACHE_MIB[k];
    c.hard_ceiling_mb   = SC_CACHE_HARD_CEILING_MB;
    c.enable_embd_cache = true;
    c.embd_cache_cap    = SC_EMBD_CACHE_DEFAULT_CAP;
    return c;
}

sc_cache_config_t sc_cache_config_budgets(double t1a, double t1b, double t2, double non_cache, double ceiling) {
    sc_cache_config_t c;
    memset(&c, 0, sizeof(c));
    c.tier_mib[0] = t1a; c.tier_mib[1] = t1b; c.tier_mib[2] = t2;
    c.non_cache_mib     = non_cache;
    c.hard_ceiling_mb   = ceiling > 0 ? ceiling : SC_CACHE_HARD_CEILING_MB;
    c.enable_embd_cache = true;
    c.embd_cache_cap    = SC_EMBD_CACHE_DEFAULT_CAP;
    return c;
}

static void compute_sizing(const sc_cache_config_t *cfg, sc_cache_sizing_t *z) {
    memset(z, 0, sizeof(*z));
    for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) z->pool_slot_bytes[p] = eff_slot_bytes(cfg, p);
    bool expl = false;
    for (int t = 0; t < SC_TIER_COUNT; ++t)
        for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) expl |= cfg->explicit_slots[t][p] != 0;
    for (int t = 0; t < SC_TIER_COUNT; ++t) {
        double ref = slots_mib(PRESET_SLOTS[0], t); /* pool byte-share per tier from exact preset */
        for (uint32_t p = 0; p < SC_POOL_COUNT; ++p)
            z->slots[t][p] = expl ? cfg->explicit_slots[t][p]
                : (uint32_t)floor(cfg->tier_mib[t] * (PRESET_SLOTS[0][t][p] * slot_mib(p) / ref) / slot_mib_sz(z->pool_slot_bytes, p) + 1e-6);
    }
    double ceil_mb = cfg->hard_ceiling_mb > 0 ? cfg->hard_ceiling_mb : SC_CACHE_HARD_CEILING_MB;
    double avail   = ceil_mb * 1e6 / 1048576.0 - cfg->non_cache_mib;
    while (slots_mib_sz(z->slots, z->pool_slot_bytes, -1) > avail + 1e-9) { /* shed Tier-2 first, then 1B, then 1A */
        int t = SC_TIER_COUNT - 1;
        while (t >= 0 && !(z->slots[t][0] | z->slots[t][1] | z->slots[t][2] | z->slots[t][3])) --t;
        if (t < 0) break;
        uint32_t bp = 0;
        for (uint32_t p = 1; p < SC_POOL_COUNT; ++p) if (z->slots[t][p] > z->slots[t][bp]) bp = p;
        z->slots[t][bp]--;
        z->clamped = true;
    }
    for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) {
        for (int t = 0; t < SC_TIER_COUNT; ++t) z->pool_slots[p] += z->slots[t][p];
        z->pool_small_cap[p] = small_cap_of(z->pool_slots[p]);
        z->pool_main_cap[p]  = z->pool_slots[p] - z->pool_small_cap[p];
        z->pool_ghost_cap[p] = z->pool_main_cap[p] ? z->pool_main_cap[p] : z->pool_slots[p];
        z->total_slots += z->pool_slots[p];
    }
    for (int t = 0; t < SC_TIER_COUNT; ++t) z->tier_mib[t] = slots_mib_sz(z->slots, z->pool_slot_bytes, t);
    z->total_cache_mib = slots_mib_sz(z->slots, z->pool_slot_bytes, -1);
    z->total_engine_gb = (z->total_cache_mib + cfg->non_cache_mib) * 1048576.0 / 1e9;
}

static uint32_t eff_borrow_cnt(const sc_cache_config_t *cfg, int t, uint32_t p, uint32_t n, uint32_t sps) {
    if (!cfg || (t == SC_TIER_2 && cfg->alloc_tier2_host_ram)) return 0U;
    uint32_t bs_cnt = cfg->borrow_slabs[t][p];
    uint32_t bs_slt = cfg->borrow_slab_slots[t][p];
    if (bs_cnt == 0U || bs_slt == 0U) return 0U;
    if (bs_cnt > n / bs_slt) bs_cnt = n / bs_slt;
    while (bs_cnt > 0U) {
        uint32_t base_n = n - bs_cnt * bs_slt;
        uint32_t base_sl = base_n ? ((base_n + sps - 1U) / sps) : 0U;
        if (base_sl + bs_cnt <= SC_CACHE_MAX_SLABS_PER_TP) break;
        bs_cnt--;
    }
    return bs_cnt;
}

static void    rebalance_layer_floors(sc_cache_t *c, uint32_t p);
static int32_t s3_evict_policy(sc_cache_t *c, uint32_t p);

int sc_cache_create(sc_cache_t **out, const sc_cache_config_t *cfg) {
    if (!out || !cfg) return -1;
    *out = NULL;
    sc_cache_t *c = (sc_cache_t *)calloc(1, sizeof(sc_cache_t));
    if (!c) return -1;
    c->prefer_free_slot_on_evict = cfg->prefer_free_slot_on_evict;
    c->policy = cfg->eviction_policy;
    c->session_affinity = cfg->session_affinity;
    c->has_expert_pool = cfg->has_expert_pool;
    if (cfg->has_expert_pool) {
        memcpy(c->expert_pool, cfg->expert_pool, sizeof(c->expert_pool));
    }
    c->prot_step = 1U;
    c->token_step = 1U;
    compute_sizing(cfg, &c->sz);
    memset(c->lookup, 0xFF, sizeof(c->lookup));

    size_t nu = 0;
    for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) {
        nu += 3ULL * c->sz.pool_slots[p] + 2ULL * c->sz.pool_ghost_cap[p];
        uint32_t sps = (uint32_t)(SC_CACHE_MAX_SLAB_BYTES / c->sz.pool_slot_bytes[p]);
        for (int t = 0; t < SC_TIER_COUNT; ++t) {
            uint32_t bc = eff_borrow_cnt(cfg, t, p, c->sz.slots[t][p], sps);
            nu += 2ULL * c->sz.slots[t][p] + (size_t)bc * cfg->borrow_slab_slots[t][p];
        }
    }
    c->ents = (ent_t *)calloc(c->sz.total_slots + 1U, sizeof(ent_t));
    c->u32  = (uint32_t *)calloc(nu + 1U, sizeof(uint32_t));
    if (!c->ents || !c->u32) { sc_cache_destroy(c); return -1; }

    uint32_t *cur = c->u32, base = 0;
    for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) {
        uint32_t n = c->sz.pool_slots[p], g = c->sz.pool_ghost_cap[p];
        c->ent_free[p] = cur; cur += n;
        for (uint32_t i = 0; i < n; ++i) c->ent_free[p][i] = base + n - 1U - i;
        c->ent_free_n[p] = n;
        base += n;
        s3_t *s = &c->s3[p];
        s->small = (q_t){ cur, n, 0, 0 }; cur += n;
        s->main  = (q_t){ cur, n, 0, 0 }; cur += n;
        s->ghost = (q_t){ cur, g, 0, 0 }; cur += g;
        s->ghost_gen = cur; cur += g;
        s->small_cap = c->sz.pool_small_cap[p];
        s->gseq = c->gseq;
        for (int t = 0; t < SC_TIER_COUNT; ++t) {
            tp_t *x = &c->tp[t][p];
            x->n = c->sz.slots[t][p];
            x->slot_bytes = c->sz.pool_slot_bytes[p];
            x->sps   = (uint32_t)(SC_CACHE_MAX_SLAB_BYTES / x->slot_bytes);
            uint32_t bc = eff_borrow_cnt(cfg, t, p, x->n, x->sps);
            if (bc > 0U) {
                uint32_t bs_slt = cfg->borrow_slab_slots[t][p];
                x->borrow_sps  = bs_slt;
                x->borrow_init = bc;
                x->borrow_live = bc;
                x->base_n      = x->n - bc * bs_slt;
                x->base_slabs  = x->base_n ? ((x->base_n + x->sps - 1U) / x->sps) : 0U;
                x->slabs       = x->base_slabs + bc;
                x->borrow_ents = cur; cur += (size_t)bc * bs_slt;
            } else {
                x->base_n      = x->n;
                x->slabs       = (x->n + x->sps - 1U) / x->sps;
                x->base_slabs  = x->slabs;
            }
            x->owner = (int32_t *)cur; cur += x->n;
            x->free  = cur; cur += x->n;
            for (uint32_t i = 0; i < x->n; ++i) { x->owner[i] = -1; x->free[i] = x->n - 1U - i; }
            x->free_n = x->n;
            if (x->slabs > SC_CACHE_MAX_SLABS_PER_TP) { sc_cache_destroy(c); return -2; }
            if (t == SC_TIER_2 && cfg->alloc_tier2_host_ram) {
                x->host_owned = true;
                for (uint32_t sl = 0; sl < x->slabs; ++sl) {
                    uint32_t ns = x->n - sl * x->sps < x->sps ? x->n - sl * x->sps : x->sps;
                    SIZE_T sz_b = (SIZE_T)ns * x->slot_bytes;
                    bool t2_lp = false;
                    x->host[sl] = (uint8_t *)sc_alloc_large_or_4k(sz_b, &t2_lp);
                    if (!x->host[sl]) { sc_cache_destroy(c); return -3; }
                    /* Pre-fault 4 KB pages once at startup to eliminate ~0.75 ms/expert runtime zero-page faults */
                    if (c->prefer_free_slot_on_evict) {
                        for (SIZE_T off = 0; off < sz_b; off += 4096U) x->host[sl][off] = 0U;
                    }
                }
            }
        }
    }
    if (cfg->enable_embd_cache &&
        sc_embd_cache_create(&c->embd, cfg->embd_cache_cap ? cfg->embd_cache_cap : SC_EMBD_CACHE_DEFAULT_CAP) != 0) {
        sc_cache_destroy(c);
        return -4;
    }
    if (c->policy == SC_CACHE_POLICY_ADMIT_VICTIM) {
        c->admit_meta = (admit_meta_t *)calloc(N_KEYS, sizeof(admit_meta_t));
        c->admit_u32  = (uint32_t *)calloc(2ULL * (size_t)(c->sz.total_slots + 1U), sizeof(uint32_t));
        if (!c->admit_meta || !c->admit_u32) { sc_cache_destroy(c); return -1; }
        uint32_t *rcur = c->admit_u32;
        for (uint32_t p = 0U; p < SC_POOL_COUNT; ++p) {
            c->res_buf[p] = rcur;
            rcur += c->sz.pool_slots[p];
        }
        c->res_pos = rcur;
    }
    if (c->policy != SC_CACHE_POLICY_S3FIFO) {
        for (uint32_t p = 0; p < SC_POOL_COUNT; ++p) rebalance_layer_floors(c, p);
    }
    *out = c;
    return 0;
}

void sc_cache_destroy(sc_cache_t *c) {
    if (!c) return;
    for (int t = 0; t < SC_TIER_COUNT; ++t)
        for (uint32_t p = 0; p < SC_POOL_COUNT; ++p)
            if (c->tp[t][p].host_owned)
                for (uint32_t sl = 0; sl < SC_CACHE_MAX_SLABS_PER_TP; ++sl)
                    if (c->tp[t][p].host[sl]) VirtualFree(c->tp[t][p].host[sl], 0, MEM_RELEASE);
    sc_embd_cache_destroy(c->embd);
    free(c->admit_meta);
    free(c->admit_u32);
    free(c->ents);
    free(c->u32);
    free(c);
}

void sc_cache_get_sizing(const sc_cache_t *c, sc_cache_sizing_t *o) { if (c && o) *o = c->sz; }

void sc_cache_get_slab_layout(const sc_cache_t *c, sc_tier_t t, sc_pool_id_t p, sc_slab_layout_t *o) {
    if (!c || !o || t >= SC_TIER_COUNT || p >= SC_POOL_COUNT) return;
    memset(o, 0, sizeof(*o));
    const tp_t *x = &c->tp[t][p];
    o->slab_count = x->slabs;
    for (uint32_t sl = 0; sl < x->base_slabs; ++sl) {
        uint32_t rem = x->base_n - sl * x->sps;
        o->slab_slots[sl] = rem < x->sps ? rem : x->sps;
        o->slab_bytes[sl] = (uint64_t)o->slab_slots[sl] * x->slot_bytes;
    }
    for (uint32_t b = 0; b < x->borrow_init; ++b) {
        uint32_t sl = x->base_slabs + b;
        o->slab_slots[sl] = x->borrow_sps;
        o->slab_bytes[sl] = (uint64_t)x->borrow_sps * x->slot_bytes;
    }
}

uint32_t sc_cache_borrow_slabs_avail(const sc_cache_t *c, sc_tier_t t, sc_pool_id_t p) {
    if (!c || t >= SC_TIER_COUNT || p >= SC_POOL_COUNT) return 0U;
    return c->tp[t][p].borrow_live;
}

static sc_cache_slot_t slot_desc(const sc_cache_t *c, uint32_t t, uint32_t p, uint32_t s, const ent_t *e);

int sc_cache_reclaim_last_slab(
    sc_cache_t      *c,
    sc_tier_t        t,
    sc_pool_id_t     p,
    sc_cache_xfer_t *out_xfers,
    uint32_t         max_xfers,
    uint32_t        *out_n_xfers,
    uint16_t        *out_evicted_keys,
    uint32_t         max_evicted,
    uint32_t        *out_n_evicted,
    uint16_t        *out_slab_id,
    uint32_t        *out_slots_reclaimed
) {
    if (out_n_xfers) *out_n_xfers = 0U;
    if (out_n_evicted) *out_n_evicted = 0U;
    if (!c || t >= SC_TIER_COUNT || p >= SC_POOL_COUNT || !out_slab_id || !out_slots_reclaimed) return -1;
    tp_t *x = &c->tp[t][p];
    if (x->host_owned || x->borrow_live == 0U || x->borrow_sps == 0U) return -1;

    uint32_t k     = x->borrow_sps;
    uint32_t old_n = x->n;
    uint32_t new_n = old_n - k;
    uint16_t sid   = (uint16_t)(x->base_slabs + x->borrow_live - 1U);

    uint32_t n_occ = 0U;
    for (uint32_t s = new_n; s < old_n; ++s) {
        int32_t ei = x->owner[s];
        if (ei >= 0) {
            if (c->ents[ei].pinned) return -2;
            n_occ++;
        }
    }
    if (n_occ > 0U && (!out_xfers || n_occ > max_xfers)) return -3;

    uint32_t n_evict_need = (c->ent_free_n[p] < k) ? (k - c->ent_free_n[p]) : 0U;
    if (out_evicted_keys && n_evict_need > max_evicted) return -3;
    if (n_evict_need > 0U) {
        uint32_t unpinned = 0U;
        for (int kt = 0; kt < SC_TIER_COUNT; ++kt) {
            const tp_t *tk = &c->tp[kt][p];
            for (uint32_t s = 0U; s < tk->n; ++s) {
                int32_t ei = tk->owner[s];
                if (ei >= 0 && !c->ents[ei].pinned) unpinned++;
            }
        }
        if (unpinned < n_evict_need) return -2;
    }

    /* Step A: remove any free slots inside [new_n, old_n) */
    uint32_t keep = 0U;
    for (uint32_t i = 0U; i < x->free_n; ++i) {
        if (x->free[i] < new_n) x->free[keep++] = x->free[i];
    }
    x->free_n = keep;

    /* Step B: evict cold victims via pool policy until ent_free_n[p] >= k */
    uint32_t n_ev = 0U;
    while (c->ent_free_n[p] < k) {
        int32_t vi = s3_evict_policy(c, p);
        if (vi < 0) return -2;
        ent_t   *ve   = &c->ents[vi];
        uint32_t vt   = ve->tier;
        uint32_t vs   = ve->slot;
        uint32_t ev_l = ve->key >> 8;
        uint32_t ev_e = ve->key & 0xFFU;
        c->tp[vt][p].owner[vs] = -1;
        c->lookup[ev_l][ev_e]  = -1;
        if (c->layer_res[ev_l] > 0U) c->layer_res[ev_l]--;
        c->ent_free[p][c->ent_free_n[p]++] = (uint32_t)vi;
        c->st.evictions++;
        if (out_evicted_keys && n_ev < max_evicted) out_evicted_keys[n_ev] = (uint16_t)ve->key;
        n_ev++;
        if (!(vt == (uint32_t)t && vs >= new_n)) {
            c->tp[vt][p].free[c->tp[vt][p].free_n++] = vs;
        }
    }

    /* Step C: relocate remaining residents of [new_n, old_n) preferring same tier, then T1A->T1B->T2 */
    uint32_t n_xf = 0U;
    for (uint32_t s = new_n; s < old_n; ++s) {
        int32_t ei = x->owner[s];
        if (ei < 0) continue;
        int dt = -1;
        if (x->free_n > 0U) {
            dt = (int)t;
        } else {
            for (int cand = 0; cand < SC_TIER_COUNT; ++cand) {
                if (c->tp[cand][p].free_n > 0U) { dt = cand; break; }
            }
        }
        if (dt < 0) return -2;
        uint32_t d = c->tp[dt][p].free[--c->tp[dt][p].free_n];
        ent_t   *e = &c->ents[ei];
        sc_cache_xfer_t *xf = &out_xfers[n_xf++];
        memset(xf, 0, sizeof(*xf));
        xf->kind      = SC_XFER_DEMOTE;
        xf->layer     = (uint8_t)(e->key >> 8);
        xf->expert_id = (uint8_t)(e->key & 0xFFU);
        xf->nbytes    = x->slot_bytes;
        xf->src       = slot_desc(c, (uint32_t)t, p, s, e);
        xf->dst       = slot_desc(c, (uint32_t)dt, p, d, e);
        x->owner[s]   = -1;
        c->tp[dt][p].owner[d] = ei;
        e->tier = (uint8_t)dt;
        e->slot = d;
        if (dt > (int)t) c->st.tier_demotions++;
    }

    /* Step D: hold k entry IDs in private LIFO stack & shrink tier/pool accounting */
    for (uint32_t i = 0U; i < k; ++i) {
        x->borrow_ents[x->borrow_held_n++] = c->ent_free[p][--c->ent_free_n[p]];
    }
    x->n = new_n;
    if (x->hand >= x->n) x->hand = 0U;
    x->borrow_live--;
    x->bda[sid]  = 0ULL;
    x->host[sid] = NULL;
    c->sz.slots[t][p]   -= k;
    c->sz.pool_slots[p] -= k;
    c->sz.total_slots   -= k;
    c->sz.tier_mib[t]    = slots_mib_sz(c->sz.slots, c->sz.pool_slot_bytes, (int)t);
    c->sz.total_cache_mib = slots_mib_sz(c->sz.slots, c->sz.pool_slot_bytes, -1);

    if (out_n_xfers) *out_n_xfers = n_xf;
    if (out_n_evicted) *out_n_evicted = n_ev;
    *out_slab_id = sid;
    *out_slots_reclaimed = k;
    return 0;
}

int sc_cache_return_last_slab(
    sc_cache_t  *c,
    sc_tier_t    t,
    sc_pool_id_t p,
    uint16_t     slab_id,
    uint64_t     gpu_bda_base,
    void        *host_ptr_base
) {
    if (!c || t >= SC_TIER_COUNT || p >= SC_POOL_COUNT) return -1;
    tp_t *x = &c->tp[t][p];
    if (x->host_owned || x->borrow_live >= x->borrow_init || x->borrow_sps == 0U) return -1;
    if (slab_id != (uint16_t)(x->base_slabs + x->borrow_live) || x->bda[slab_id] != 0ULL) return -1;
    if (x->borrow_held_n < x->borrow_sps) return -1;

    uint32_t k     = x->borrow_sps;
    uint32_t old_n = x->n;
    uint32_t new_n = old_n + k;
    x->bda[slab_id]  = gpu_bda_base;
    x->host[slab_id] = (uint8_t *)host_ptr_base;
    for (uint32_t s = old_n; s < new_n; ++s) {
        x->owner[s] = -1;
        x->free[x->free_n++] = s;
    }
    x->n = new_n;
    x->borrow_live++;
    for (uint32_t i = 0U; i < k; ++i) {
        c->ent_free[p][c->ent_free_n[p]++] = x->borrow_ents[--x->borrow_held_n];
    }
    c->sz.slots[t][p]   += k;
    c->sz.pool_slots[p] += k;
    c->sz.total_slots   += k;
    c->sz.tier_mib[t]    = slots_mib_sz(c->sz.slots, c->sz.pool_slot_bytes, (int)t);
    c->sz.total_cache_mib = slots_mib_sz(c->sz.slots, c->sz.pool_slot_bytes, -1);
    return 0;
}

int sc_cache_attach_slab(sc_cache_t *c, sc_tier_t t, sc_pool_id_t p, uint16_t slab, uint64_t bda, void *host) {
    if (!c || t >= SC_TIER_COUNT || p >= SC_POOL_COUNT || slab >= c->tp[t][p].slabs || c->tp[t][p].host_owned) return -1;
    c->tp[t][p].bda[slab]  = bda;
    c->tp[t][p].host[slab] = (uint8_t *)host;
    return 0;
}

static sc_cache_slot_t slot_desc(const sc_cache_t *c, uint32_t t, uint32_t p, uint32_t s, const ent_t *e) {
    const tp_t *x = &c->tp[t][p];
    uint32_t sl;
    uint64_t off;
    if (x->borrow_sps == 0U || s < x->base_n) {
        sl  = s / x->sps;
        off = (uint64_t)(s % x->sps) * x->slot_bytes;
    } else {
        uint32_t rs = s - x->base_n;
        sl  = x->base_slabs + rs / x->borrow_sps;
        off = (uint64_t)(rs % x->borrow_sps) * x->slot_bytes;
    }
    sc_cache_slot_t o;
    memset(&o, 0, sizeof(o));
    o.tier = (sc_tier_t)t;
    o.pool = (sc_pool_id_t)p;
    o.slab_id = (uint16_t)sl;
    o.slot_idx = s;
    o.slot_offset = off;
    o.gpu_bda = x->bda[sl] ? x->bda[sl] + off : 0;
    o.host_ptr = x->host[sl] ? x->host[sl] + off : NULL;
    if (e) { o.freq = e->freq; o.in_main = e->in_main; }
    return o;
}

static void add_xfer(sc_cache_plan_t *pl, uint32_t idx, sc_xfer_kind_t k, const ent_t *e, uint32_t nbytes,
                     sc_cache_slot_t src, sc_cache_slot_t dst) {
    if (idx >= SC_CACHE_MAX_PLAN_XFERS) return;
    sc_cache_xfer_t *x = &pl->xfers[idx];
    x->kind = k;
    x->layer = (uint8_t)(e->key >> 8);
    x->expert_id = (uint8_t)(e->key & 0xFFU);
    x->nbytes = nbytes;
    x->src = src;
    x->dst = dst;
    if (idx >= pl->n_xfers) pl->n_xfers = idx + 1U;
}

static int next_tier(const sc_cache_t *c, uint32_t p, int t) {
    for (int k = t + 1; k < SC_TIER_COUNT; ++k) if (c->tp[k][p].n) return k;
    return -1;
}

/* Get a free slot in tier t, cascading clock-chosen victims down (1A -> 1B -> 2). */
static int32_t take_slot(sc_cache_t *c, uint32_t p, int t, sc_cache_plan_t *pl) {
    tp_t *x = &c->tp[t][p];
    if (x->free_n) return (int32_t)x->free[--x->free_n];
    int nt = next_tier(c, p, t);
    if (nt < 0 || !x->n) return -1;
    int32_t v = -1;
    for (uint32_t i = 0; i < 2U * x->n + 1U && v < 0; ++i) {
        uint32_t s = x->hand;
        x->hand = (x->hand + 1U) % x->n;
        int32_t e = x->owner[s];
        if (e < 0 || c->ents[e].pinned) continue;
        if (c->ents[e].ref) { c->ents[e].ref = 0; continue; }
        v = (int32_t)s;
    }
    if (v < 0) return -1;
    int32_t d = take_slot(c, p, nt, pl);
    if (d < 0) return -1;
    int32_t ei = x->owner[v];
    ent_t  *e  = &c->ents[ei];
    add_xfer(pl, pl->n_xfers, SC_XFER_DEMOTE, e, x->slot_bytes,
             slot_desc(c, (uint32_t)t, p, (uint32_t)v, e), slot_desc(c, (uint32_t)nt, p, (uint32_t)d, e));
    c->tp[nt][p].owner[d] = ei;
    x->owner[v] = -1;
    e->tier = (uint8_t)nt;
    e->slot = (uint32_t)d;
    c->st.tier_demotions++;
    return v;
}

static void rebalance_layer_floors(sc_cache_t *c, uint32_t p) {
    if (!c || p >= SC_POOL_COUNT || c->sz.pool_slots[p] == 0U || c->has_expert_pool) return;
    double scores[SC_N_LAYERS];
    double sum = 0.0;
    uint32_t n_in_pool = 0U;
    for (uint32_t L = 0U; L < SC_N_LAYERS; ++L) {
        if ((uint32_t)sc_cache_pool_for_layer(L) != p) {
            scores[L] = 0.0;
            continue;
        }
        n_in_pool++;
        double s = (double)(c->layer_hits[L] + 1ULL) / (double)(c->layer_hits[L] + c->layer_misses[L] + 16ULL);
        if (L <= 8U) s *= 1.35;
        scores[L] = s;
        sum += s;
    }
    if (n_in_pool == 0U || sum <= 0.0) return;
    double budget = 0.45 * (double)c->sz.pool_slots[p];
    uint32_t max_fl = (uint32_t)floor(0.75 * (double)c->sz.pool_slots[p] / (double)n_in_pool * 2.0 + 0.5);
    if (max_fl == 0U && c->sz.pool_slots[p] >= n_in_pool) max_fl = 1U;
    for (uint32_t L = 0U; L < SC_N_LAYERS; ++L) {
        if ((uint32_t)sc_cache_pool_for_layer(L) != p) continue;
        uint32_t fl = (uint32_t)floor(budget * scores[L] / sum + 0.5);
        if (fl > max_fl) fl = max_fl;
        c->layer_floor[L] = fl;
    }
}

static inline bool is_prot_key(const sc_cache_t *c, uint32_t key) {
    uint32_t l = key >> 8, e = key & 0xFFU;
    if (l >= SC_N_LAYERS || e >= SC_N_EXPERTS) return false;
    uint32_t u = c->prot_until[l][e];
    return (u != 0U) && ((int32_t)(u - c->prot_step) > 0);
}

static int32_t s3_evict_prot(sc_cache_t *c, s3_t *s, ent_t *ents, uint64_t *promotions, bool use_prot) {
    for (uint32_t guard = 4U * (s->small.len + s->main.len) + 8U; guard; --guard) {
        if (s->small.len && (s->small.len >= s->small_cap || !s->main.len)) {
            uint32_t e = q_pop(&s->small);
            if (ents[e].freq || ents[e].pinned || (use_prot && is_prot_key(c, ents[e].key))) {
                if (ents[e].freq) ents[e].freq = 0;
                ents[e].in_main = 1;
                q_push(&s->main, e);
                ++*promotions;
                continue;
            }
            ghost_put(s, ents[e].key);
            return (int32_t)e;
        }
        if (!s->main.len) return -1;
        uint32_t e = q_pop(&s->main);
        if (ents[e].pinned || ents[e].freq || (use_prot && is_prot_key(c, ents[e].key))) {
            if (!ents[e].pinned && ents[e].freq) ents[e].freq--;
            q_push(&s->main, e);
            continue;
        }
        return (int32_t)e;
    }
    return -1;
}

static void res_add(sc_cache_t *c, uint32_t p, uint32_t ei) {
    uint32_t pos = c->res_len[p]++;
    c->res_buf[p][pos] = ei;
    c->res_pos[ei] = pos;
}

static void res_del(sc_cache_t *c, uint32_t p, uint32_t ei) {
    uint32_t pos  = c->res_pos[ei];
    uint32_t last = --c->res_len[p];
    if (pos < last) {
        uint32_t moved = c->res_buf[p][last];
        c->res_buf[p][pos] = moved;
        c->res_pos[moved] = pos;
    }
}

static void vq_remove_ent(victim_q_t *vq, uint32_t ei) {
    for (uint32_t i = 0U; i < vq->len; ++i) {
        if (vq->ents[i] == ei) {
            uint32_t last = --vq->len;
            vq->ents[i]   = vq->ents[last];
            vq->scores[i] = vq->scores[last];
            return;
        }
    }
}

static void vq_offer(victim_q_t *vq, uint32_t ei, float score) {
    uint32_t max_i = 0U;
    float    max_s = -1.0e30f;
    for (uint32_t i = 0U; i < vq->len; ++i) {
        if (vq->ents[i] == ei) { vq->scores[i] = score; return; }
        if (vq->scores[i] > max_s) { max_s = vq->scores[i]; max_i = i; }
    }
    if (vq->len < SC_VICTIM_Q_CAP) {
        vq->ents[vq->len]   = ei;
        vq->scores[vq->len] = score;
        vq->len++;
    } else if (score < max_s) {
        vq->ents[max_i]   = ei;
        vq->scores[max_i] = score;
    }
}

static void admit_meta_touch(sc_cache_t *c, uint32_t l, uint32_t ex, bool is_hit) {
    admit_meta_t *m = &c->admit_meta[l * SC_N_EXPERTS + ex];
    uint32_t now = c->token_step;
    if (m->last_step != 0U && now >= m->last_step) {
        uint32_t dt = now - m->last_step;
        if (dt <= SC_ADMIT_REUSE_HORIZON) {
            m->ewma_reuse = 0.65f * m->ewma_reuse + 0.35f;
            if ((is_hit || dt > 0U) && m->hit_streak < 255U) m->hit_streak++;
        } else {
            m->ewma_reuse *= 0.65f;
            m->hit_streak = 0U;
        }
    } else {
        m->ewma_reuse = 0.0f;
        m->hit_streak = 0U;
    }
    m->last_step = now;
}

static float admit_future_bonus(const sc_cache_t *c, uint32_t key, const admit_meta_t *m) {
    float b = 0.0f;
    if (is_prot_key(c, key)) b += 2.0f;
    if (m->markov_step > 0U && c->token_step >= m->markov_step &&
        (c->token_step - m->markov_step) <= 4U && m->predicted_keep_prob > 0U) {
        b += 1.8f * ((float)m->predicted_keep_prob * (1.0f / 255.0f));
    }
    return b;
}

static bool admit_resident_score(const sc_cache_t *c, uint32_t ei, bool use_prot, float *out_score) {
    const ent_t *e = &c->ents[ei];
    uint32_t l = e->key >> 8, ex = e->key & 0xFFU;
    if (e->pinned || c->lookup[l][ex] != (int32_t)ei) return false;
    if (use_prot && is_prot_key(c, e->key)) return false;
    const admit_meta_t *m = &c->admit_meta[l * SC_N_EXPERTS + ex];
    uint32_t dt  = (m->last_step > 0U && c->token_step >= m->last_step) ? (c->token_step - m->last_step) : 0U;
    float decay  = 1.0f / (1.0f + (float)dt * (1.0f / 32.0f));
    float reuse  = 0.50f * m->ewma_reuse * decay;
    float streak = 0.30f * ((float)(m->hit_streak > 8U ? 8U : m->hit_streak) * 0.125f) * decay;
    float gh_b   = 0.20f * ((float)(m->ghost_hits > 4U ? 4U : m->ghost_hits) * 0.25f) * decay;
    float f_b    = 0.35f * ((float)e->freq * (1.0f / 3.0f)) * decay;
    float w_b    = 0.25f * e->rw_ema * decay;
    float sess   = (c->session_affinity && c->sess_ewma[l][ex] > 0U)
                 ? (0.35f * (float)c->sess_ewma[l][ex] * (1.0f / 1024.0f)) : 0.0f;
    float fl_b   = (c->layer_res[l] <= c->layer_floor[l]) ? 0.25f : 0.0f;
    float tie    = (dt == 0U && m->last_step != 0U) ? 0.25f : 0.0f;
    *out_score   = reuse + streak + gh_b + f_b + w_b + sess + fl_b + tie + admit_future_bonus(c, e->key, m);
    return true;
}

static float admit_candidate_score(const sc_cache_t *c, uint32_t l, uint32_t ex, bool gh) {
    uint32_t key = (l << 8) | ex;
    const admit_meta_t *m = &c->admit_meta[l * SC_N_EXPERTS + ex];
    uint32_t dt  = (m->last_step > 0U && c->token_step >= m->last_step) ? (c->token_step - m->last_step) : 0U;
    float decay  = 1.0f / (1.0f + (float)dt * (1.0f / 32.0f));
    float reuse  = 0.50f * m->ewma_reuse * decay;
    float streak = 0.30f * ((float)(m->hit_streak > 8U ? 8U : m->hit_streak) * 0.125f) * decay;
    float gh_b   = 0.20f * ((float)(m->ghost_hits > 4U ? 4U : m->ghost_hits) * 0.25f) * decay;
    float gh_now = gh ? 1.0f : 0.0f;
    float sess   = (c->session_affinity && c->sess_ewma[l][ex] > 0U)
                 ? (0.35f * (float)c->sess_ewma[l][ex] * (1.0f / 1024.0f)) : 0.0f;
    return reuse + streak + gh_b + gh_now + sess + admit_future_bonus(c, key, m);
}

static int32_t vq_pick_victim(sc_cache_t *c, uint32_t p, float *out_score) {
    victim_q_t *vq = &c->vq[p];
    uint32_t rlen = c->res_len[p];
    if (rlen == 0U) return -1;
    for (int pass = 0; pass < 2; ++pass) {
        const bool use_prot = (pass == 0);
        uint32_t keep = 0U;
        for (uint32_t i = 0U; i < vq->len; ++i) {
            uint32_t ei = vq->ents[i];
            float sc = 0.0f;
            if (admit_resident_score(c, ei, use_prot, &sc)) {
                vq->ents[keep]   = ei;
                vq->scores[keep] = sc;
                keep++;
            }
        }
        vq->len = keep;
        uint32_t budget = (rlen < SC_VICTIM_Q_SCAN) ? rlen : SC_VICTIM_Q_SCAN;
        for (uint32_t s = 0U; s < budget; ++s) {
            uint32_t ei = c->res_buf[p][vq->hand % rlen];
            vq->hand = (vq->hand + 1U) % rlen;
            float sc = 0.0f;
            if (admit_resident_score(c, ei, use_prot, &sc)) vq_offer(vq, ei, sc);
        }
        if (vq->len == 0U && rlen > budget) {
            for (uint32_t s = budget; s < rlen; ++s) {
                uint32_t ei = c->res_buf[p][vq->hand % rlen];
                vq->hand = (vq->hand + 1U) % rlen;
                float sc = 0.0f;
                if (admit_resident_score(c, ei, use_prot, &sc)) {
                    vq_offer(vq, ei, sc);
                    if (vq->len >= 8U) break;
                }
            }
        }
        if (vq->len > 0U) {
            uint32_t min_i = 0U;
            float    min_r = 1.0e30f;
            for (uint32_t i = 0U; i < vq->len; ++i) {
                uint8_t tr = c->ents[vq->ents[i]].tier;
                float tpen = (tr == SC_TIER_1A) ? 0.12f : (tr == SC_TIER_1B ? 0.06f : 0.0f);
                float r    = vq->scores[i] + tpen;
                if (r < min_r) { min_r = r; min_i = i; }
            }
            if (out_score) *out_score = vq->scores[min_i];
            return (int32_t)vq->ents[min_i];
        }
    }
    return -1;
}

static void admit_remove_victim(sc_cache_t *c, uint32_t p, uint32_t vi) {
    vq_remove_ent(&c->vq[p], vi);
    res_del(c, p, vi);
    ghost_put(&c->s3[p], c->ents[vi].key);
}

static int32_t s3_evict_policy(sc_cache_t *c, uint32_t p) {
    if (c->policy == SC_CACHE_POLICY_ADMIT_VICTIM) {
        int32_t v = vq_pick_victim(c, p, NULL);
        if (v >= 0) admit_remove_victim(c, p, (uint32_t)v);
        return v;
    }
    if (c->policy == SC_CACHE_POLICY_S3FIFO || c->in_prefill) {
        int32_t v = s3_evict_prot(c, &c->s3[p], c->ents, &c->st.promotions, true);
        if (v < 0) v = s3_evict_prot(c, &c->s3[p], c->ents, &c->st.promotions, false);
        return v;
    }
    s3_t *s = &c->s3[p];
    ent_t *ents = c->ents;
    for (int pass = 0; pass < 2; ++pass) {
        const bool use_prot = (pass == 0);
        for (uint32_t guard = 4U * (s->small.len + s->main.len) + 8U; guard; --guard) {
            if (s->small.len && (s->small.len >= s->small_cap || !s->main.len)) {
                uint32_t e = q_pop(&s->small);
                if (ents[e].freq || ents[e].pinned || ents[e].rw_ema >= 0.20f ||
                    (use_prot && is_prot_key(c, ents[e].key))) {
                    if (ents[e].freq == 0U && !ents[e].pinned && !(use_prot && is_prot_key(c, ents[e].key)))
                        ents[e].rw_ema *= 0.5f;
                    else if (ents[e].freq)
                        ents[e].freq = 0;
                    ents[e].in_main = 1;
                    q_push(&s->main, e);
                    c->st.promotions++;
                    continue;
                }
                ghost_put(s, ents[e].key);
                return (int32_t)e;
            }
            if (!s->main.len) return -1;
            uint32_t cands[16], nc = 0U;
            uint32_t scan = s->main.len;
            while (scan-- && nc < 16U) {
                uint32_t e = q_pop(&s->main);
                if (ents[e].pinned || ents[e].freq >= 2U || (use_prot && is_prot_key(c, ents[e].key))) {
                    if (!ents[e].pinned && ents[e].freq >= 2U) ents[e].freq--;
                    q_push(&s->main, e);
                    continue;
                }
                cands[nc++] = e;
            }
            if (nc == 0U) continue;
            uint32_t best_idx = 0U;
            float best_score = -1.0f;
            for (uint32_t i = 0U; i < nc; ++i) {
                uint32_t ci = cands[i];
                uint32_t L = ents[ci].key >> 8;
                float age = (float)(c->access_step - ents[ci].last_step + 1U);
                float f_prot = (ents[ci].freq > 0U) ? (1.0f + 2.0f * (float)ents[ci].freq) : 1.0f;
                float w_prot = 1.0f + 4.0f * ents[ci].rw_ema;
                float fl_prot = (c->layer_res[L] <= c->layer_floor[L]) ? 3.0f : 1.0f;
                float s_prot = c->session_affinity
                             ? (1.0f + (float)c->sess_ewma[L][ents[ci].key & 0xFFU] * (1.0f / 64.0f))
                             : 1.0f;
                float score = age / (f_prot * w_prot * fl_prot * s_prot);
                if (score > best_score) {
                    best_score = score;
                    best_idx = i;
                }
            }
            for (uint32_t i = nc; i > 0U; --i) {
                uint32_t idx = i - 1U;
                if (idx != best_idx) {
                    uint32_t ci = cands[idx];
                    if (ents[ci].freq == 1U &&
                        (float)(c->access_step - ents[ci].last_step + 1U) > (float)c->sz.pool_slots[p]) {
                        ents[ci].freq = 0U;
                    }
                    q_push_front(&s->main, ci);
                }
            }
            return (int32_t)cands[best_idx];
        }
    }
    return -1;
}

static bool key_ok(uint32_t layer, uint32_t expert) { return layer < SC_N_LAYERS && expert < SC_N_EXPERTS; }

static inline void sess_bump(sc_cache_t *c, uint32_t layer, uint32_t expert) {
    if (!c->session_affinity || c->in_prefill) return;
    uint32_t v = (uint32_t)c->sess_ewma[layer][expert] + 64U;
    c->sess_ewma[layer][expert] = (uint16_t)(v > 1024U ? 1024U : v);
}

bool sc_cache_lookup(sc_cache_t *c, uint32_t layer, uint32_t expert, sc_cache_slot_t *out) {
    if (!c || !key_ok(layer, expert)) return false;
    int32_t ei = c->lookup[layer][expert];
    if (ei < 0) return false;
    ent_t *e = &c->ents[ei];
    if (e->freq < 3) e->freq++;
    e->ref = 1;
    e->last_step = ++c->access_step;
    if (c->admit_meta) admit_meta_touch(c, layer, expert, true);
    sess_bump(c, layer, expert);
    if (!c->in_prefill) {
        c->layer_hits[layer]++;
        if (c->policy != SC_CACHE_POLICY_S3FIFO && ((++c->floor_rebalance_ops & 2047ULL) == 0ULL)) {
            rebalance_layer_floors(c, cache_pool_for(c, layer, expert));
        }
    }
    if (e->tier == SC_TIER_1A)      c->st.tier1a_hits++;
    else if (e->tier == SC_TIER_1B) c->st.tier1b_hits++;
    else                            c->st.tier2_hits++;
    if (out) *out = slot_desc(c, e->tier, cache_pool_for(c, layer, expert), e->slot, e);
    return true;
}

bool sc_cache_is_gpu_hit(const sc_cache_t *c, uint32_t layer, uint32_t expert, sc_cache_slot_t *out) {
    if (!c || !key_ok(layer, expert)) return false;
    int32_t ei = c->lookup[layer][expert];
    if (ei < 0) return false;
    const ent_t *e = &c->ents[ei];
    if (e->tier != SC_TIER_1A && e->tier != SC_TIER_1B) return false;
    if (out) *out = slot_desc(c, e->tier, cache_pool_for(c, layer, expert), e->slot, e);
    return true;
}

int sc_cache_insert(sc_cache_t *c, uint32_t layer, uint32_t expert, sc_cache_plan_t *pl) {
    sc_cache_plan_t local;
    if (!pl) pl = &local;
    memset(pl, 0, sizeof(*pl));
    if (!c || !key_ok(layer, expert)) return -1;
    uint32_t p = cache_pool_for(c, layer, expert), key = (layer << 8) | expert;
    int32_t ex = c->lookup[layer][expert];
    if (ex >= 0) { pl->target_slot = slot_desc(c, c->ents[ex].tier, p, c->ents[ex].slot, &c->ents[ex]); return 0; }
    if (!c->sz.pool_slots[p]) return -1;
    if (!c->in_prefill) {
        c->layer_misses[layer]++;
        if (c->policy != SC_CACHE_POLICY_S3FIFO && ((++c->floor_rebalance_ops & 2047ULL) == 1ULL)) {
            rebalance_layer_floors(c, p);
        }
    }
    bool gh = ghost_take(&c->s3[p], key);
    const bool is_admit = (c->policy == SC_CACHE_POLICY_ADMIT_VICTIM);
    int evicted_tier = -1;
    if (!c->ent_free_n[p]) {
        int32_t v = -1;
        if (is_admit) {
            float victim_score = 0.0f;
            v = vq_pick_victim(c, p, &victim_score);
            if (v < 0) {
                if (gh) ghost_put(&c->s3[p], key);
                return -2;
            }
            if (!c->in_prefill) {
                float new_score = admit_candidate_score(c, layer, expert, gh);
                const ent_t *ve = &c->ents[v];
                const admit_meta_t *vm = &c->admit_meta[(ve->key >> 8) * SC_N_EXPERTS + (ve->key & 0xFFU)];
                uint32_t vdt = (vm->last_step > 0U && c->token_step >= vm->last_step) ? (c->token_step - vm->last_step) : 0U;
                bool victim_hot_h8 = (vdt <= SC_ADMIT_REUSE_HORIZON) &&
                                     (vm->hit_streak >= 2U || is_prot_key(c, ve->key));
                if (victim_hot_h8 && new_score < victim_score + SC_ADMIT_MARGIN) {
                    admit_meta_touch(c, layer, expert, false);
                    if (gh) {
                        admit_meta_t *am = &c->admit_meta[layer * SC_N_EXPERTS + expert];
                        if (am->ghost_hits < 65535U) am->ghost_hits++;
                    }
                    ghost_put(&c->s3[p], key);
                    c->st.nvme_misses++;
                    c->st.bytes_read_nvme += c->sz.pool_slot_bytes[p];
                    c->st.admit_bypasses++;
                    pl->was_ghost_hit = gh;
                    return 1;
                }
            }
            admit_remove_victim(c, p, (uint32_t)v);
        } else {
            v = s3_evict_policy(c, p);
            if (v < 0) return -2;
        }
        ent_t *e = &c->ents[v];
        evicted_tier = (int)e->tier;
        tp_t  *x = &c->tp[e->tier][p];
        x->owner[e->slot] = -1;
        x->free[x->free_n++] = e->slot;
        uint32_t ev_layer = e->key >> 8;
        c->lookup[ev_layer][e->key & 0xFFU] = -1;
        if (c->layer_res[ev_layer] > 0U) c->layer_res[ev_layer]--;
        c->ent_free[p][c->ent_free_n[p]++] = (uint32_t)v;
        c->st.evictions++;
        pl->evicted_any = true;
        pl->evicted_layer = (uint8_t)ev_layer;
        pl->evicted_expert = (uint8_t)(e->key & 0xFFU);
    }
    int t0 = next_tier(c, p, -1);
    if (c->prefer_free_slot_on_evict) {
        if (evicted_tier >= 0) {
            if (gh && evicted_tier == SC_TIER_2 && c->tp[SC_TIER_1B][p].n > 0U) {
                t0 = SC_TIER_1B;
            } else {
                t0 = evicted_tier;
            }
        } else {
            for (int cand = 0; cand < SC_TIER_COUNT; ++cand) {
                if (c->tp[cand][p].free_n > 0U) { t0 = cand; break; }
            }
        }
    }
    int32_t s = take_slot(c, p, t0, pl);
    if (s < 0 && c->prefer_free_slot_on_evict && evicted_tier >= 0 && t0 != evicted_tier) {
        t0 = evicted_tier;
        s = take_slot(c, p, t0, pl);
    }
    if (s < 0) return -2;
    uint32_t ei = c->ent_free[p][--c->ent_free_n[p]];
    ent_t   *e  = &c->ents[ei];
    memset(e, 0, sizeof(*e));
    e->key = key;
    e->tier = (uint8_t)t0;
    e->slot = (uint32_t)s;
    e->last_step = ++c->access_step;
    sess_bump(c, layer, expert);
    c->tp[t0][p].owner[s] = (int32_t)ei;
    c->lookup[layer][expert] = (int32_t)ei;
    c->layer_res[layer]++;
    if (is_admit) {
        e->freq = gh ? 1U : 0U;
        e->in_main = gh ? 1U : 0U;
        admit_meta_touch(c, layer, expert, false);
        if (gh) {
            admit_meta_t *am = &c->admit_meta[layer * SC_N_EXPERTS + expert];
            if (am->ghost_hits < 65535U) am->ghost_hits++;
        }
        res_add(c, p, ei);
        if (!gh) {
            float sc = 0.0f;
            if (admit_resident_score(c, ei, false, &sc)) vq_offer(&c->vq[p], ei, sc);
        }
    } else {
        s3_admit(&c->s3[p], c->ents, ei, gh);
    }
    c->st.nvme_misses++;
    c->st.bytes_read_nvme += c->sz.pool_slot_bytes[p];
    c->st.ghost_hits += gh;
    pl->was_ghost_hit = gh;
    pl->target_slot = slot_desc(c, (uint32_t)t0, p, (uint32_t)s, e);
    sc_cache_slot_t none;
    memset(&none, 0, sizeof(none));
    add_xfer(pl, pl->n_xfers, SC_XFER_LOAD_NVME, e, c->sz.pool_slot_bytes[p], none, pl->target_slot);
    return 0;
}

int sc_cache_prewarm_slot(
    sc_cache_t      *c,
    uint32_t         layer,
    uint32_t         expert,
    sc_tier_t        preferred_tier,
    sc_cache_slot_t *out_slot
) {
    if (!c || !key_ok(layer, expert) || preferred_tier >= SC_TIER_COUNT) return -1;
    uint32_t p = cache_pool_for(c, layer, expert), key = (layer << 8) | expert;
    if (c->lookup[layer][expert] >= 0) return 1; /* already present */
    if (!c->ent_free_n[p]) return -2;            /* pool full */
    int t = (int)preferred_tier;
    if (c->tp[t][p].free_n == 0U) {
        t = -1;
        for (int cand = (int)preferred_tier; cand < SC_TIER_COUNT; ++cand) {
            if (c->tp[cand][p].free_n > 0U) { t = cand; break; }
        }
        if (t < 0) return -2;
    }
    tp_t *x = &c->tp[t][p];
    uint32_t s  = x->free[--x->free_n];
    uint32_t ei = c->ent_free[p][--c->ent_free_n[p]];
    ent_t   *e  = &c->ents[ei];
    memset(e, 0, sizeof(*e));
    e->key     = key;
    e->tier    = (uint8_t)t;
    e->slot    = s;
    e->freq    = 1U; /* scan-resistant: survives 1 clock hand pass */
    e->in_main = 1U;
    e->ref     = 1U;
    e->last_step = ++c->access_step;
    x->owner[s] = (int32_t)ei;
    c->lookup[layer][expert] = (int32_t)ei;
    c->layer_res[layer]++;
    if (c->policy == SC_CACHE_POLICY_ADMIT_VICTIM) {
        admit_meta_touch(c, layer, expert, false);
        res_add(c, p, ei);
        float sc = 0.0f;
        if (admit_resident_score(c, ei, false, &sc)) vq_offer(&c->vq[p], ei, sc);
    } else {
        q_push(&c->s3[p].main, ei);
    }
    if (out_slot) *out_slot = slot_desc(c, (uint32_t)t, p, s, e);
    return 0;
}

int sc_cache_repromote(sc_cache_t *c, uint32_t layer, uint32_t expert, sc_tier_t target, sc_cache_plan_t *pl) {
    sc_cache_plan_t local;
    if (!pl) pl = &local;
    memset(pl, 0, sizeof(*pl));
    if (!c || !key_ok(layer, expert) || target >= SC_TIER_COUNT) return -1;
    int32_t ei = c->lookup[layer][expert];
    if (ei < 0) return -1;
    ent_t   *e = &c->ents[ei];
    uint32_t p = cache_pool_for(c, layer, expert), ot = e->tier, os = e->slot;
    if ((uint32_t)target >= ot || !c->tp[target][p].n) { pl->target_slot = slot_desc(c, ot, p, os, e); return 0; }
    sc_cache_slot_t src = slot_desc(c, ot, p, os, e);
    tp_t *x = &c->tp[ot][p];
    x->owner[os] = -1;
    x->free[x->free_n++] = os;
    pl->n_xfers = 1; /* xfers[0] reserved for the PROMOTE */
    int32_t d = take_slot(c, p, (int)target, pl);
    if (d < 0) {
        x->free_n--;
        x->owner[os] = ei;
        memset(pl, 0, sizeof(*pl));
        return -2;
    }
    e->tier = (uint8_t)target;
    e->slot = (uint32_t)d;
    e->ref = 1;
    c->tp[target][p].owner[d] = ei;
    pl->target_slot = slot_desc(c, (uint32_t)target, p, (uint32_t)d, e);
    add_xfer(pl, 0, SC_XFER_PROMOTE, e, x->slot_bytes, src, pl->target_slot);
    pl->stage_src_first = pl->n_xfers > 1;
    c->st.tier_repromotions++;
    return 0;
}

int sc_cache_repromote_if_hotter(
    sc_cache_t      *c,
    uint32_t         layer,
    uint32_t         expert,
    sc_tier_t        target,
    uint8_t          max_victim_freq,
    sc_cache_plan_t *pl
) {
    if (!c || !key_ok(layer, expert) || target >= SC_TIER_COUNT) return -1;
    int32_t ei = c->lookup[layer][expert];
    if (ei < 0) return -1;
    ent_t *e = &c->ents[ei];
    uint32_t p = cache_pool_for(c, layer, expert), ot = e->tier;
    if ((uint32_t)target >= ot || !c->tp[target][p].n) return 1;
    tp_t *tx = &c->tp[target][p];
    if (tx->free_n == 0U) {
        bool sess_hot = (c->session_affinity && c->sess_ewma[layer][expert] >= 128U);
        if (target == SC_TIER_1B && e->freq < 2U && !sess_hot) {
            c->st.t1b_demote_suppressed++;
            return 1;
        }
        if (target == SC_TIER_1A && e->freq < 2U) return 1;
        if (e->freq == 0U && !(target == SC_TIER_1B && sess_hot)) return 1;
        uint8_t lim = (e->freq >= 2U) ? (uint8_t)(e->freq - 2U) : 0U;
        if (max_victim_freq < lim) lim = max_victim_freq;
        int32_t best = -1, fallback = -1;
        for (uint32_t i = 0; i < tx->n; ++i) {
            uint32_t s = (tx->hand + i) % tx->n;
            int32_t oe = tx->owner[s];
            if (oe < 0 || c->ents[oe].pinned) continue;
            if (c->ents[oe].freq <= lim) {
                if (!c->ents[oe].ref) { best = (int32_t)s; break; }
                if (fallback < 0) fallback = (int32_t)s;
            }
        }
        int32_t v = (best >= 0) ? best : fallback;
        if (v < 0) return 1;
        tx->hand = (uint32_t)v;
        c->ents[tx->owner[v]].ref = 0U;
    }
    int rc = sc_cache_repromote(c, layer, expert, target, pl);
    if (rc == 0 && ot == SC_TIER_2 && target == SC_TIER_1B && e->freq > 2U) e->freq = 2U;
    return rc;
}

int sc_cache_pin(sc_cache_t *c, uint32_t layer, uint32_t expert) {
    if (!c || !key_ok(layer, expert) || c->lookup[layer][expert] < 0) return -1;
    ent_t *e = &c->ents[c->lookup[layer][expert]];
    if (e->pinned == 255) return -2;
    e->pinned++;
    return 0;
}

int sc_cache_unpin(sc_cache_t *c, uint32_t layer, uint32_t expert) {
    if (!c || !key_ok(layer, expert) || c->lookup[layer][expert] < 0) return -1;
    ent_t *e = &c->ents[c->lookup[layer][expert]];
    if (!e->pinned) return -2;
    e->pinned--;
    return 0;
}

void sc_cache_get_stats(const sc_cache_t *c, sc_cache_stats_t *o) { if (c && o) *o = c->st; }
void sc_cache_reset_stats(sc_cache_t *c) { if (c) memset(&c->st, 0, sizeof(c->st)); }
void sc_cache_tick(sc_cache_t *c) {
    if (!c) return;
    c->access_step++;
    c->token_step++;
    if (c->token_step == 0U) {
        c->token_step = 1U;
        if (c->admit_meta) {
            for (uint32_t i = 0U; i < N_KEYS; ++i) {
                c->admit_meta[i].last_step = 0U;
                c->admit_meta[i].markov_step = 0U;
            }
        }
    }
    if (c->session_affinity && ((++c->sess_tick & 63U) == 0U)) {
        for (uint32_t l = 0U; l < SC_N_LAYERS; ++l) {
            for (uint32_t e = 0U; e < SC_N_EXPERTS; ++e) {
                if (c->sess_ewma[l][e] > 0U) c->sess_ewma[l][e] >>= 1;
            }
        }
    }
}
void sc_cache_set_prefill_mode(sc_cache_t *c, bool in_prefill) { if (c) c->in_prefill = in_prefill; }
void sc_cache_demote_cold(sc_cache_t *c, uint32_t layer, uint32_t expert) {
    if (!c || !key_ok(layer, expert)) return;
    int32_t ei = c->lookup[layer][expert];
    if (ei < 0) return;
    ent_t *e = &c->ents[ei];
    if (e->freq > 0) e->freq--;
    if (e->freq == 0) e->ref = 0;
}
void sc_cache_protect(sc_cache_t *c, uint32_t layer, uint32_t expert, uint32_t ttl_steps) {
    if (!c || !key_ok(layer, expert) || ttl_steps == 0U) return;
    if (ttl_steps > 16U) ttl_steps = 16U;
    uint32_t exp_step = c->prot_step + ttl_steps;
    if (exp_step == 0U) exp_step = 1U;
    uint32_t cur = c->prot_until[layer][expert];
    if (cur == 0U || (int32_t)(exp_step - cur) > 0) c->prot_until[layer][expert] = exp_step;
}
void sc_cache_prot_tick(sc_cache_t *c) {
    if (!c) return;
    c->prot_step++;
    if (c->prot_step == 0U) {
        c->prot_step = 1U;
        memset(c->prot_until, 0, sizeof(c->prot_until));
    }
}
void sc_cache_prot_clear(sc_cache_t *c) {
    if (!c) return;
    c->prot_step = 1U;
    memset(c->prot_until, 0, sizeof(c->prot_until));
}
bool sc_cache_is_protected(const sc_cache_t *c, uint32_t layer, uint32_t expert) {
    if (!c || !key_ok(layer, expert)) return false;
    return is_prot_key(c, (layer << 8) | expert);
}
void sc_cache_record_weight(sc_cache_t *c, uint32_t layer, uint32_t expert, float router_weight) {
    if (!c || c->in_prefill || !key_ok(layer, expert) || router_weight <= 0.0f) return;
    int32_t ei = c->lookup[layer][expert];
    if (ei < 0) return;
    ent_t *e = &c->ents[ei];
    e->rw_ema = (e->rw_ema > 0.0f) ? (0.7f * e->rw_ema + 0.3f * router_weight) : router_weight;
}
void sc_cache_set_keep_prob(sc_cache_t *c, uint32_t layer, uint32_t expert, uint8_t prob_u8) {
    if (!c || !c->admit_meta || !key_ok(layer, expert)) return;
    admit_meta_t *m = &c->admit_meta[layer * SC_N_EXPERTS + expert];
    if (m->markov_step != c->token_step || prob_u8 > m->predicted_keep_prob) {
        m->predicted_keep_prob = prob_u8;
        m->markov_step = c->token_step;
    }
}
sc_embd_cache_t *sc_cache_embd(sc_cache_t *c) { return c ? c->embd : NULL; }

/* --------------- hot token_embd row cache (4,096 x 2,176 B Q8_0 = 8.5 MiB) --------------- */

struct sc_embd_cache {
    uint32_t  cap, used;
    uint8_t  *data;
    ent_t    *ents;
    int32_t  *map;  /* token_id -> entry, SC_VOCAB_SIZE */
    uint32_t *u32;  /* gseq[vocab] + small[cap] + main[cap] + ghost[g] + ghost_gen[g] */
    s3_t      s3;
    sc_embd_cache_stats_t st;
};

int sc_embd_cache_create(sc_embd_cache_t **out, uint32_t cap) {
    if (!out || !cap) return -1;
    *out = NULL;
    sc_embd_cache_t *ec = (sc_embd_cache_t *)calloc(1, sizeof(*ec));
    if (!ec) return -1;
    uint32_t sc = small_cap_of(cap), g = cap - sc ? cap - sc : cap;
    ec->cap  = cap;
    ec->data = (uint8_t *)VirtualAlloc(NULL, (SIZE_T)cap * SC_EMBD_ROW_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    ec->ents = (ent_t *)calloc(cap, sizeof(ent_t));
    ec->map  = (int32_t *)malloc(SC_VOCAB_SIZE * sizeof(int32_t));
    ec->u32  = (uint32_t *)calloc((size_t)SC_VOCAB_SIZE + 2ULL * cap + 2ULL * g, sizeof(uint32_t));
    if (!ec->data || !ec->ents || !ec->map || !ec->u32) { sc_embd_cache_destroy(ec); return -1; }
    memset(ec->map, 0xFF, SC_VOCAB_SIZE * sizeof(int32_t));
    uint32_t *cur = ec->u32;
    ec->s3.gseq  = cur; cur += SC_VOCAB_SIZE;
    ec->s3.small = (q_t){ cur, cap, 0, 0 }; cur += cap;
    ec->s3.main  = (q_t){ cur, cap, 0, 0 }; cur += cap;
    ec->s3.ghost = (q_t){ cur, g, 0, 0 };   cur += g;
    ec->s3.ghost_gen = cur;
    ec->s3.small_cap = sc;
    ec->st.capacity = cap;
    ec->st.data_bytes = (size_t)cap * SC_EMBD_ROW_BYTES;
    *out = ec;
    return 0;
}

void sc_embd_cache_destroy(sc_embd_cache_t *ec) {
    if (!ec) return;
    if (ec->data) VirtualFree(ec->data, 0, MEM_RELEASE);
    free(ec->ents);
    free(ec->map);
    free(ec->u32);
    free(ec);
}

const void *sc_embd_cache_lookup(sc_embd_cache_t *ec, uint32_t tok) {
    if (!ec || tok >= SC_VOCAB_SIZE) return NULL;
    int32_t e = ec->map[tok];
    if (e < 0) { ec->st.misses++; return NULL; }
    if (ec->ents[e].freq < 3) ec->ents[e].freq++;
    ec->st.hits++;
    return ec->data + (size_t)e * SC_EMBD_ROW_BYTES;
}

void *sc_embd_cache_insert(sc_embd_cache_t *ec, uint32_t tok, const void *row) {
    if (!ec || !row || tok >= SC_VOCAB_SIZE) return NULL;
    int32_t e = ec->map[tok];
    if (e < 0) {
        if (ec->used < ec->cap) e = (int32_t)ec->used++;
        else {
            e = s3_evict(&ec->s3, ec->ents, &ec->st.promotions);
            if (e < 0) return NULL;
            ec->map[ec->ents[e].key] = -1;
            ec->st.evictions++;
        }
        memset(&ec->ents[e], 0, sizeof(ent_t));
        ec->ents[e].key = tok;
        bool gh = ghost_take(&ec->s3, tok);
        ec->st.ghost_hits += gh;
        s3_admit(&ec->s3, ec->ents, (uint32_t)e, gh);
        ec->map[tok] = e;
    }
    uint8_t *dst = ec->data + (size_t)e * SC_EMBD_ROW_BYTES;
    memcpy(dst, row, SC_EMBD_ROW_BYTES);
    return dst;
}

void sc_embd_cache_get_stats(const sc_embd_cache_t *ec, sc_embd_cache_stats_t *o) {
    if (!ec || !o) return;
    *o = ec->st;
    o->count = ec->used;
}
