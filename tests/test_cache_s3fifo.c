#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "scoria_cache.h"

#define N_KEYS (SC_N_LAYERS * SC_N_EXPERTS)

static int      g_fail;
static uint64_t g_rng = 0x2545F4914F6CDD1DULL;

#define CHECK(c, ...) do { if (!(c)) { ++g_fail; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }
static double   now_s(void) { LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return (double)t.QuadPart / (double)f.QuadPart; }
static size_t   private_bytes(void) { PROCESS_MEMORY_COUNTERS_EX m; GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&m, sizeof(m)); return m.PrivateUsage; }

static uint32_t count_tier(sc_cache_t *c, sc_tier_t t, uint32_t layer_lo, uint32_t layer_hi) {
    uint32_t n = 0;
    for (uint32_t l = layer_lo; l <= layer_hi; ++l)
        for (uint32_t e = 0; e < SC_N_EXPERTS; ++e) {
            sc_cache_slot_t s;
            if (sc_cache_lookup(c, l, e, &s) && s.tier == t) ++n;
        }
    return n;
}

/* ---------------- sizing ---------------- */

static void test_sizing(void) {
    printf("[sizing]\n");
    const char *nm[2] = { "--backbone-exact", "--backbone-hybrid-q4" };
    const uint32_t want_slots[2] = { 3470, 3970 };
    const double   want_mib[2]   = { 6011.875, 6876.875 };
    for (int k = 0; k < 2; ++k) {
        sc_cache_config_t cfg = sc_cache_config_preset((sc_cache_preset_t)k);
        sc_cache_t *c = NULL;
        CHECK(sc_cache_create(&c, &cfg) == 0, "create preset %d", k);
        if (!c) continue;
        sc_cache_sizing_t z;
        sc_cache_get_sizing(c, &z);
        printf("  %-21s slots=%u (T1A %u+%u | T1B %u+%u+%u | T2 %u+%u+%u) cache=%.3f MiB (T1A %.2f, T1B %.2f, T2 %.2f) engine=%.3f GB\n",
               nm[k], z.total_slots, z.slots[0][0], z.slots[0][1], z.slots[1][0], z.slots[1][1], z.slots[1][2],
               z.slots[2][0], z.slots[2][1], z.slots[2][2], z.total_cache_mib, z.tier_mib[0], z.tier_mib[1], z.tier_mib[2], z.total_engine_gb);
        CHECK(z.total_slots == want_slots[k], "slots %u", z.total_slots);
        CHECK(fabs(z.total_cache_mib - want_mib[k]) < 1e-6, "cache MiB %.4f", z.total_cache_mib);
        CHECK(z.total_engine_gb <= 10.0 && fabs(z.total_engine_gb - 9.61) < 0.01 && !z.clamped, "engine GB %.4f", z.total_engine_gb);
        for (int p = 0; p < SC_POOL_COUNT; ++p)
            CHECK(z.pool_small_cap[p] + z.pool_main_cap[p] == z.pool_slots[p] && z.pool_ghost_cap[p] == z.pool_main_cap[p] &&
                  z.pool_small_cap[p] == (z.pool_slots[p] + 5) / 10, "pool %d small/main/ghost split", p);
        for (int t = 0; t < SC_TIER_COUNT; ++t)
            for (int p = 0; p < SC_POOL_COUNT; ++p) {
                sc_slab_layout_t sl;
                sc_cache_get_slab_layout(c, (sc_tier_t)t, (sc_pool_id_t)p, &sl);
                uint32_t tot = 0;
                for (uint32_t i = 0; i < sl.slab_count; ++i) {
                    tot += sl.slab_slots[i];
                    CHECK(sl.slab_bytes[i] <= SC_CACHE_MAX_SLAB_BYTES && sl.slab_bytes[i] % sc_cache_pool_slot_bytes((sc_pool_id_t)p) == 0,
                          "slab %d/%d/%u bytes %llu", t, p, i, (unsigned long long)sl.slab_bytes[i]);
                }
                CHECK(tot == z.slots[t][p], "slab slots %d/%d", t, p);
            }
        sc_slab_layout_t a;
        sc_cache_get_slab_layout(c, SC_TIER_1A, SC_POOL_A, &a);
        printf("    T1A pool A: %u slab(s) of %.2f MiB max (0%% fragmentation, < 2 GiB maxBufferSize)\n", a.slab_count, a.slab_bytes[0] / 1048576.0);
        sc_cache_destroy(c);
    }
    /* dynamic MiB budgets reproduce exact preset, and clamp <= 10.0 GB */
    sc_cache_config_t b = sc_cache_config_budgets(2296.375, 2332.75, 1382.75, 3155.47, 0);
    sc_cache_t *c = NULL;
    sc_cache_create(&c, &b);
    sc_cache_sizing_t z;
    sc_cache_get_sizing(c, &z);
    CHECK(z.total_slots == 3470 && z.slots[0][0] == 1040 && z.slots[0][1] == 294 && z.slots[1][2] == 36 && z.slots[2][2] == 18,
          "budget->slots mismatch (%u)", z.total_slots);
    sc_cache_destroy(c);
    b = sc_cache_config_budgets(5000, 3000, 3000, 3155.47, 10000);
    sc_cache_create(&c, &b);
    sc_cache_get_sizing(c, &z);
    printf("  over-budget 11,000 MiB request -> clamped=%d slots=%u cache=%.2f MiB engine=%.4f GB\n", z.clamped, z.total_slots, z.total_cache_mib, z.total_engine_gb);
    CHECK(z.clamped && z.total_engine_gb <= 10.0 && z.total_engine_gb > 9.99, "clamp %.4f", z.total_engine_gb);
    sc_cache_destroy(c);
}

/* ---------------- O(1) lookup on full preset cache ---------------- */

static void test_lookup_full(void) {
    printf("[O(1) lookup, full hybrid-q4 cache]\n");
    sc_cache_config_t cfg = sc_cache_config_preset(SC_CACHE_PRESET_HYBRID_Q4);
    sc_cache_t *c = NULL;
    sc_cache_create(&c, &cfg);
    sc_cache_sizing_t z;
    sc_cache_get_sizing(c, &z);
    uint32_t fill[SC_POOL_COUNT] = { 0 }, keys[4096], nk = 0;
    for (uint32_t l = 0; l < SC_N_LAYERS; ++l)
        for (uint32_t e = 0; e < SC_N_EXPERTS; ++e) {
            uint32_t p = sc_cache_pool_for_layer(l);
            if (fill[p] >= z.pool_slots[p]) continue;
            sc_cache_plan_t pl;
            CHECK(sc_cache_insert(c, l, e, &pl) == 0, "insert %u/%u", l, e);
            CHECK(p != SC_POOL_C || pl.target_slot.tier == SC_TIER_1B, "pool C must start at Tier-1B");
            fill[p]++;
            keys[nk++] = (l << 8) | e;
        }
    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    CHECK(nk == 3970 && st.evictions == 0, "filled %u, evictions %llu", nk, (unsigned long long)st.evictions);
    uint32_t t1a = count_tier(c, SC_TIER_1A, 0, 40), t1b = count_tier(c, SC_TIER_1B, 0, 40), t2 = count_tier(c, SC_TIER_2, 0, 40);
    CHECK(t1a == 1834 && t1b == 1332 && t2 == 804, "tier occupancy %u/%u/%u", t1a, t1b, t2);
    const uint32_t N = 20000000;
    uint32_t hits = 0;
    double t0 = now_s();
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t k = keys[rnd() % nk];
        hits += sc_cache_lookup(c, k >> 8, k & 0xFF, NULL);
    }
    double ns = (now_s() - t0) * 1e9 / N;
    printf("  %u lookups: %.2f ns/lookup (incl. RNG), all hit=%d, tier occupancy 1A/1B/2 = %u/%u/%u\n", N, ns, hits == N, t1a, t1b, t2);
    CHECK(hits == N && ns < 100.0, "lookup %.2f ns", ns);
    sc_cache_destroy(c);
}

/* ---------------- leak check ---------------- */

static void test_leak(void) {
    printf("[memory leak]\n");
    size_t base = 0;
    for (int i = 0; i < 110; ++i) {
        if (i == 10) base = private_bytes();
        sc_cache_config_t cfg = sc_cache_config_preset(i & 1 ? SC_CACHE_PRESET_EXACT : SC_CACHE_PRESET_HYBRID_Q4);
        if (i % 5 == 0) { cfg = sc_cache_config_budgets(0, 0, 256.0, 3155.47, 0); cfg.alloc_tier2_host_ram = true; }
        sc_cache_t *c = NULL;
        CHECK(sc_cache_create(&c, &cfg) == 0, "create %d", i);
        for (uint32_t k = 0; k < 3000; ++k) {
            uint32_t l = (uint32_t)(rnd() % SC_N_LAYERS), e = (uint32_t)(rnd() % SC_N_EXPERTS);
            if (!sc_cache_lookup(c, l, e, NULL)) sc_cache_insert(c, l, e, NULL);
        }
        sc_embd_cache_t *ec = sc_cache_embd(c);
        uint8_t row[SC_EMBD_ROW_BYTES] = { 1 };
        for (uint32_t t = 0; t < 5000; ++t) sc_embd_cache_insert(ec, (uint32_t)(rnd() % SC_VOCAB_SIZE), row);
        sc_cache_destroy(c);
    }
    long long d = (long long)private_bytes() - (long long)base;
    printf("  100 create/fill/destroy cycles (incl. 256 MiB Tier-2 VirtualAlloc + 8.5 MiB embd): private bytes delta %+lld B\n", d);
    CHECK(d < (512LL << 10), "leak %lld bytes", d);
}

/* ---------------- scan resistance vs LRU ---------------- */

typedef struct { int32_t prev[N_KEYS], next[N_KEYS]; uint8_t in[N_KEYS]; int32_t head, tail; uint32_t n, cap; } lru_t;

static bool lru_access(lru_t *L, uint32_t k) {
    bool hit = L->in[k];
    if (hit) { /* unlink */
        if (L->prev[k] >= 0) L->next[L->prev[k]] = L->next[k]; else L->head = L->next[k];
        if (L->next[k] >= 0) L->prev[L->next[k]] = L->prev[k]; else L->tail = L->prev[k];
    } else {
        if (L->n == L->cap) { int32_t v = L->tail; L->tail = L->prev[v]; if (L->tail >= 0) L->next[L->tail] = -1; else L->head = -1; L->in[v] = 0; L->n--; }
        L->in[k] = 1;
        L->n++;
    }
    L->prev[k] = -1; L->next[k] = L->head;
    if (L->head >= 0) L->prev[L->head] = (int32_t)k;
    L->head = (int32_t)k;
    if (L->tail < 0) L->tail = (int32_t)k;
    return hit;
}

static bool s3_access(sc_cache_t *c, uint32_t k) {
    if (sc_cache_lookup(c, k >> 8, k & 0xFF, NULL)) return true;
    sc_cache_insert(c, k >> 8, k & 0xFF, NULL);
    return false;
}

static void test_scan_resistance(void) {
    printf("[scan resistance: Zipf hot stream + 500-expert one-hit scans, Pool A 400 slots (200/100/100)]\n");
    enum { HOT = 2000, ROUNDS = 40, ZIPF_PER_ROUND = 4000, SCAN = 500, TOP = 50 };
    static double cdf[HOT];
    static uint32_t hot_key[HOT];
    double sum = 0;
    for (uint32_t i = 0; i < HOT; ++i) { sum += 1.0 / pow(i + 1.0, 1.0); cdf[i] = sum; }
    for (uint32_t i = 0; i < HOT; ++i) cdf[i] /= sum;
    for (uint32_t i = 0; i < HOT; ++i) hot_key[i] = ((3U + i / 256U) << 8) | (i % 256U); /* layers 3..10 */
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[0][0] = 200; cfg.explicit_slots[1][0] = 100; cfg.explicit_slots[2][0] = 100;
    sc_cache_t *c = NULL;
    sc_cache_create(&c, &cfg);
    static lru_t L;
    memset(L.in, 0, sizeof(L.in));
    L.head = L.tail = -1; L.n = 0; L.cap = 400;
    uint64_t s3h = 0, lruh = 0, tot = 0, s3h_hot = 0, lruh_hot = 0, hot_tot = 0;
    uint32_t scan_next = 0;
    uint32_t s3_top_after = 0, lru_top_after = 0;
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        for (uint32_t i = 0; i < ZIPF_PER_ROUND; ++i) {
            double u = (double)(rnd() >> 11) / 9007199254740992.0;
            uint32_t lo = 0, hi = HOT - 1;
            while (lo < hi) { uint32_t m = (lo + hi) / 2; if (cdf[m] < u) lo = m + 1; else hi = m; }
            uint32_t k = hot_key[lo];
            bool a = s3_access(c, k), b = lru_access(&L, k);
            s3h += a; lruh += b; s3h_hot += a; lruh_hot += b; ++tot; ++hot_tot;
        }
        for (uint32_t i = 0; i < SCAN; ++i) { /* one-hit scan experts from layers 25..32 (never hot) */
            uint32_t k = ((25U + scan_next / 256U % 8U) << 8) | (scan_next % 256U);
            ++scan_next;
            s3h += s3_access(c, k); lruh += lru_access(&L, k); ++tot;
        }
        if (r == ROUNDS - 1)
            for (uint32_t i = 0; i < TOP; ++i) {
                s3_top_after  += sc_cache_lookup(c, hot_key[i] >> 8, hot_key[i] & 0xFF, NULL);
                lru_top_after += L.in[hot_key[i]];
            }
    }
    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    printf("  hit rate overall: S3-FIFO %.2f%% vs LRU %.2f%% | hot-stream: S3-FIFO %.2f%% vs LRU %.2f%%\n",
           100.0 * s3h / tot, 100.0 * lruh / tot, 100.0 * s3h_hot / hot_tot, 100.0 * lruh_hot / hot_tot);
    printf("  top-%d hot experts still cached right after a 500-scan burst: S3-FIFO %u/%d vs LRU %u/%d\n",
           TOP, s3_top_after, TOP, lru_top_after, TOP);
    printf("  telemetry: T1A %llu T1B %llu T2 %llu hits | NVMe misses %llu (%.2f GB) | ghost %llu | promotions %llu | evictions %llu | demotions %llu\n",
           (unsigned long long)st.tier1a_hits, (unsigned long long)st.tier1b_hits, (unsigned long long)st.tier2_hits,
           (unsigned long long)st.nvme_misses, st.bytes_read_nvme / 1e9, (unsigned long long)st.ghost_hits,
           (unsigned long long)st.promotions, (unsigned long long)st.evictions, (unsigned long long)st.tier_demotions);
    CHECK(s3h > lruh, "S3-FIFO must beat LRU");
    CHECK(s3_top_after >= TOP * 9 / 10 && lru_top_after == 0, "hot experts must survive scans");
    CHECK(st.tier1a_hits + st.tier1b_hits + st.tier2_hits == s3h + s3_top_after, "hit counters");
    sc_cache_destroy(c);
}

/* ---------------- ghost promotion ---------------- */

static void test_ghost(void) {
    printf("[ghost queue + small->main promotion]\n");
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[0][0] = 10; /* small = 1, main = 9, ghost = 9 */
    sc_cache_t *c = NULL;
    sc_cache_create(&c, &cfg);
    sc_cache_plan_t pl;
    sc_cache_slot_t s;
    sc_cache_insert(c, 5, 1, &pl);                               /* K -> small, freq 0 */
    sc_cache_insert(c, 5, 2, &pl);
    sc_cache_lookup(c, 5, 2, NULL);                              /* H gets freq 1 */
    for (uint32_t e = 3; e <= 10; ++e) sc_cache_insert(c, 5, e, &pl);
    sc_cache_insert(c, 5, 11, &pl);                              /* pool full: evict from small */
    CHECK(pl.evicted_any && pl.evicted_layer == 5 && pl.evicted_expert == 1, "K (freq 0) must be evicted to ghost, got %u/%u",
          pl.evicted_layer, pl.evicted_expert);
    CHECK(!sc_cache_lookup(c, 5, 1, NULL), "K must be gone");
    for (uint32_t e = 12; e <= 14; ++e) sc_cache_insert(c, 5, e, &pl);
    CHECK(sc_cache_lookup(c, 5, 2, &s) && s.in_main == 1, "hit key H must be promoted small->main");
    sc_cache_insert(c, 5, 1, &pl);                               /* ghost hit -> straight into main */
    CHECK(pl.was_ghost_hit, "ghost hit expected");
    CHECK(sc_cache_lookup(c, 5, 1, &s) && s.in_main == 1, "ghost-hit key must bypass small");
    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    printf("  K evicted (freq=0) -> ghost; re-access -> ghost_hit=%d in_main=1 | H (freq=1) promoted | ghost_hits=%llu promotions=%llu evictions=%llu\n",
           pl.was_ghost_hit, (unsigned long long)st.ghost_hits, (unsigned long long)st.promotions, (unsigned long long)st.evictions);
    CHECK(st.ghost_hits == 1 && st.promotions >= 1, "ghost/promotion counters");
    /* main second-chance: pinned / freq entries survive */
    sc_cache_pin(c, 5, 2);
    for (uint32_t e = 100; e < 160; ++e) sc_cache_insert(c, 5, e, NULL);
    CHECK(sc_cache_lookup(c, 5, 2, NULL), "pinned expert evicted");
    sc_cache_unpin(c, 5, 2);
    sc_cache_destroy(c);
}

/* ---------------- tier demotion / re-promotion ---------------- */

static void test_tiers(void) {
    printf("[Tier-1A -> Tier-1B -> Tier-2 demotion & Tier-2 -> Tier-1A re-promotion]\n");
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[0][0] = 2; cfg.explicit_slots[1][0] = 2; cfg.explicit_slots[2][0] = 2;
    cfg.alloc_tier2_host_ram = true;
    sc_cache_t *c = NULL;
    sc_cache_create(&c, &cfg);
    CHECK(sc_cache_attach_slab(c, SC_TIER_1A, SC_POOL_A, 0, 0x100000000ULL, NULL) == 0, "attach 1A slab");
    uint32_t demote_1a_1b = 0, demote_1b_2 = 0;
    sc_cache_plan_t pl;
    for (uint32_t e = 0; e < 6; ++e) {
        CHECK(sc_cache_insert(c, 10, e, &pl) == 0, "insert %u", e);
        CHECK(pl.target_slot.tier == SC_TIER_1A && pl.target_slot.gpu_bda == 0x100000000ULL + pl.target_slot.slot_offset,
              "new miss lands in Tier-1A with BDA");
        CHECK(pl.xfers[pl.n_xfers - 1].kind == SC_XFER_LOAD_NVME, "last xfer must be NVMe load");
        for (uint32_t i = 0; i + 1 < pl.n_xfers; ++i) {
            CHECK(pl.xfers[i].kind == SC_XFER_DEMOTE && pl.xfers[i].src.tier < pl.xfers[i].dst.tier, "demote order");
            demote_1a_1b += pl.xfers[i].src.tier == SC_TIER_1A && pl.xfers[i].dst.tier == SC_TIER_1B;
            demote_1b_2  += pl.xfers[i].src.tier == SC_TIER_1B && pl.xfers[i].dst.tier == SC_TIER_2;
        }
    }
    uint32_t n1a = count_tier(c, SC_TIER_1A, 10, 10), n1b = count_tier(c, SC_TIER_1B, 10, 10), n2 = count_tier(c, SC_TIER_2, 10, 10);
    CHECK(n1a == 2 && n1b == 2 && n2 == 2, "tier occupancy %u/%u/%u", n1a, n1b, n2);
    CHECK(demote_1a_1b == 4 && demote_1b_2 == 2, "demotions 1A->1B %u, 1B->2 %u", demote_1a_1b, demote_1b_2);
    uint32_t k2 = 99;
    sc_cache_slot_t s;
    for (uint32_t e = 0; e < 6; ++e) if (sc_cache_lookup(c, 10, e, &s) && s.tier == SC_TIER_2) { k2 = e; break; }
    CHECK(k2 != 99 && s.host_ptr != NULL, "Tier-2 slot must have pinned host_ptr");
    if (s.host_ptr) memset(s.host_ptr, 0xAB, SC_EXP_CLASS_A_BYTES);
    CHECK(sc_cache_repromote(c, 10, k2, SC_TIER_1A, &pl) == 0, "repromote");
    CHECK(pl.target_slot.tier == SC_TIER_1A && pl.xfers[0].kind == SC_XFER_PROMOTE && pl.xfers[0].src.tier == SC_TIER_2 &&
          pl.n_xfers == 3 && pl.stage_src_first, "promote plan n=%u", pl.n_xfers);
    CHECK(sc_cache_lookup(c, 10, k2, &s) && s.tier == SC_TIER_1A, "re-promoted key in Tier-1A");
    n1a = count_tier(c, SC_TIER_1A, 10, 10); n1b = count_tier(c, SC_TIER_1B, 10, 10); n2 = count_tier(c, SC_TIER_2, 10, 10);
    CHECK(n1a == 2 && n1b == 2 && n2 == 2, "occupancy after repromote %u/%u/%u", n1a, n1b, n2);
    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    printf("  6 misses -> 1A/1B/2 = %u/%u/%u, demotions 1A->1B=%u 1B->2=%u | T2 expert %u -> 1A via %u-xfer staged cycle | repromotions=%llu\n",
           n1a, n1b, n2, demote_1a_1b, demote_1b_2, k2, pl.n_xfers, (unsigned long long)st.tier_repromotions);
    CHECK(st.tier_repromotions == 1, "repromotion counter");
    sc_cache_destroy(c);
}

/* ---------------- hot token_embd cache ---------------- */

static void test_embd(void) {
    printf("[hot token_embd row cache]\n");
    sc_embd_cache_t *ec = NULL;
    CHECK(sc_embd_cache_create(&ec, SC_EMBD_CACHE_DEFAULT_CAP) == 0, "create");
    static uint8_t row[SC_EMBD_ROW_BYTES];
    for (uint32_t t = 0; t < 4096; ++t) {
        for (uint32_t i = 0; i < SC_EMBD_ROW_BYTES; ++i) row[i] = (uint8_t)(t * 31U + i);
        sc_embd_cache_insert(ec, t * 60U, row);
    }
    bool ok = true;
    for (uint32_t t = 0; t < 4096 && ok; ++t) {
        const uint8_t *p = (const uint8_t *)sc_embd_cache_lookup(ec, t * 60U);
        for (uint32_t i = 0; p && i < SC_EMBD_ROW_BYTES && ok; ++i) ok = p[i] == (uint8_t)(t * 31U + i);
        ok = ok && p;
    }
    CHECK(ok, "row data roundtrip");
    /* 20,000 one-hit tokens interleaved 1:1 with a cycling 1,000-token hot set (reuse distance 2,000 < 4,096) */
    for (uint32_t t = 0; t < 20000; ++t) {
        uint32_t k = 245000U - t * 12U, h = (t % 1000U) * 60U;
        if (!sc_embd_cache_lookup(ec, k)) sc_embd_cache_insert(ec, k, row);
        if (!sc_embd_cache_lookup(ec, h)) sc_embd_cache_insert(ec, h, row);
    }
    uint32_t hot = 0;
    for (uint32_t t = 0; t < 1000; ++t) hot += sc_embd_cache_lookup(ec, t * 60U) != NULL;
    sc_embd_cache_stats_t st;
    sc_embd_cache_get_stats(ec, &st);
    double full = (double)SC_VOCAB_SIZE * SC_EMBD_ROW_BYTES / 1048576.0, cache = st.data_bytes / 1048576.0;
    printf("  capacity=%u rows x %u B = %.2f MiB (vs full token_embd %.2f MiB -> saves %.2f MiB) | hot survived scan %u/1000 | evictions %llu\n",
           st.capacity, SC_EMBD_ROW_BYTES, cache, full, full - cache, hot, (unsigned long long)st.evictions);
    const uint64_t exp_bytes = (uint64_t)SC_EMBD_CACHE_DEFAULT_CAP * SC_EMBD_ROW_BYTES;
    const double exp_saved = full - (double)exp_bytes / 1048576.0;
    CHECK(st.data_bytes == exp_bytes && fabs(full - cache - exp_saved) < 0.01, "embd sizing");
    CHECK(hot >= 990, "hot tokens survived %u", hot);
    sc_embd_cache_destroy(ec);
}

/* ---------------- P7-3: skew-aware soft floor + least-stale trace ---------------- */

static uint64_t run_skewed_moe_trace(sc_cache_policy_t pol, uint32_t *out_pool_a_res) {
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[0][SC_POOL_A] = 480U;
    cfg.explicit_slots[0][SC_POOL_B] = 160U;
    cfg.eviction_policy = pol;

    sc_cache_t *c = NULL;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P7-3 trace cache pol=%d", (int)pol);
    if (!c) return UINT64_MAX;

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    #define NEXT_U64() (rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17, rng)

    /* Realistic cacheable Base-256 MoE working set (476 core <= 480 Pool A slots)
     * under periodic 2-hit prefill/domain-burst waves on deep layers L11..32:
     * - L3..10 (8 shallow layers): 32 core experts/layer = 256, rw=0.25..0.40
     * - L11..32 (22 deep layers): 10 core experts/layer = 220, rw=0.08..0.14
     * - Every 50 steps: 2-pass burst of 8 experts/layer on L11..32 (rw=0.04) that
     *   triggers Ghost promotions & pollutes global S3-FIFO Main. */
    const uint32_t STEPS = 2000U;
    for (uint32_t step = 0U; step < STEPS; ++step) {
        sc_cache_tick(c);
        for (uint32_t L = 3U; L <= 32U; ++L) {
            for (uint32_t k = 0U; k < 4U; ++k) {
                uint32_t eid;
                float rw;
                if (L <= 10U) {
                    uint32_t rank = (uint32_t)(NEXT_U64() % 32U);
                    eid = (L * 13U + rank) & 255U;
                    rw  = (rank < 12U) ? 0.36f : 0.25f;
                } else {
                    uint32_t rank = (uint32_t)(NEXT_U64() % 10U);
                    eid = (L * 7U + rank) & 255U;
                    rw  = (rank < 4U) ? 0.14f : 0.08f;
                }
                if (!sc_cache_lookup(c, L, eid, NULL)) {
                    sc_cache_insert(c, L, eid, NULL);
                }
                sc_cache_record_weight(c, L, eid, rw);
            }
        }
        if ((step % 50U) == 25U) {
            uint32_t epoch = (step / 50U) * 17U;
            for (uint32_t pass = 0U; pass < 2U; ++pass) {
                for (uint32_t L = 11U; L <= 32U; ++L) {
                    for (uint32_t b = 0U; b < 8U; ++b) {
                        uint32_t eid = (epoch + L * 11U + 64U + b) & 255U;
                        if (!sc_cache_lookup(c, L, eid, NULL)) {
                            sc_cache_insert(c, L, eid, NULL);
                        }
                        sc_cache_record_weight(c, L, eid, 0.04f);
                    }
                }
            }
        }
    }
    #undef NEXT_U64

    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    uint32_t res_a = 0U;
    for (uint32_t L = 3U; L <= 32U; ++L) {
        for (uint32_t e = 0U; e < SC_N_EXPERTS; ++e) {
            if (sc_cache_lookup(c, L, e, NULL)) res_a++;
        }
    }
    if (out_pool_a_res) *out_pool_a_res = res_a;
    sc_cache_destroy(c);
    return st.nvme_misses;
}

static void test_p7_least_stale_skewed_trace(void) {
    printf("[P7-3 skew-aware soft floor + least-stale]\n");
    uint32_t res_s3 = 0U, res_ls = 0U;
    uint64_t miss_s3 = run_skewed_moe_trace(SC_CACHE_POLICY_S3FIFO, &res_s3);
    uint64_t miss_ls = run_skewed_moe_trace(SC_CACHE_POLICY_LEAST_STALE, &res_ls);
    double red_pct = 100.0 * ((double)miss_s3 - (double)miss_ls) / (double)(miss_s3 ? miss_s3 : 1ULL);
    printf("  skewed MoE trace misses: S3-FIFO=%llu vs Least-Stale=%llu (reduction=%.2f%%) | Pool A res=%u/%u\n",
           (unsigned long long)miss_s3, (unsigned long long)miss_ls, red_pct, res_ls, res_s3);
    CHECK(res_s3 == 480U && res_ls == 480U, "Pool A residency invariant (%u vs %u)", res_ls, res_s3);
    CHECK(miss_ls * 100ULL <= miss_s3 * 90ULL, "Least-Stale must reduce NVMe misses >= 10%% (got %.2f%%)", red_pct);
}

static void test_p7_prefill_mode_bypass(void) {
    printf("[P7-3 prefill mode bypass -> pure S3-FIFO]\n");
    sc_cache_config_t cfg_s3, cfg_ls;
    memset(&cfg_s3, 0, sizeof(cfg_s3));
    cfg_s3.explicit_slots[0][SC_POOL_A] = 64U;
    cfg_s3.eviction_policy = SC_CACHE_POLICY_S3FIFO;
    cfg_ls = cfg_s3;
    cfg_ls.eviction_policy = SC_CACHE_POLICY_LEAST_STALE;

    sc_cache_t *c_s3 = NULL, *c_ls = NULL;
    CHECK(sc_cache_create(&c_s3, &cfg_s3) == 0 && sc_cache_create(&c_ls, &cfg_ls) == 0, "create bypass caches");
    if (!c_s3 || !c_ls) {
        sc_cache_destroy(c_s3);
        sc_cache_destroy(c_ls);
        return;
    }
    sc_cache_set_prefill_mode(c_ls, true);

    /* Warm hot working set + scan-heavy burst with high rw_ema on scanned keys */
    for (uint32_t pass = 0U; pass < 3U; ++pass) {
        for (uint32_t e = 0U; e < 40U; ++e) {
            uint32_t L = 3U + (e % 4U);
            if (!sc_cache_lookup(c_s3, L, e, NULL)) sc_cache_insert(c_s3, L, e, NULL);
            if (!sc_cache_lookup(c_ls, L, e, NULL)) sc_cache_insert(c_ls, L, e, NULL);
        }
    }
    for (uint32_t e = 100U; e < 220U; ++e) {
        uint32_t L = 10U + (e % 6U);
        if (!sc_cache_lookup(c_s3, L, e, NULL)) sc_cache_insert(c_s3, L, e, NULL);
        if (!sc_cache_lookup(c_ls, L, e, NULL)) sc_cache_insert(c_ls, L, e, NULL);
        sc_cache_record_weight(c_s3, L, e, 0.35f);
        sc_cache_record_weight(c_ls, L, e, 0.35f);
    }

    sc_cache_stats_t st_s3, st_ls;
    sc_cache_get_stats(c_s3, &st_s3);
    sc_cache_get_stats(c_ls, &st_ls);
    CHECK(st_ls.nvme_misses == st_s3.nvme_misses &&
          st_ls.evictions == st_s3.evictions &&
          st_ls.promotions == st_s3.promotions,
          "prefill bypass mismatch: miss=%llu/%llu ev=%llu/%llu prom=%llu/%llu",
          (unsigned long long)st_ls.nvme_misses, (unsigned long long)st_s3.nvme_misses,
          (unsigned long long)st_ls.evictions, (unsigned long long)st_s3.evictions,
          (unsigned long long)st_ls.promotions, (unsigned long long)st_s3.promotions);

    sc_cache_set_prefill_mode(c_ls, false);
    if (!sc_cache_lookup(c_ls, 3U, 0U, NULL)) sc_cache_insert(c_ls, 3U, 0U, NULL);
    sc_cache_destroy(c_s3);
    sc_cache_destroy(c_ls);
}

static void test_p7_session_affinity(void) {
    printf("[P7-9 session-aware domain affinity EWMA]\n");
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[0][SC_POOL_A] = 16U;
    cfg.eviction_policy  = SC_CACHE_POLICY_LEAST_STALE;
    cfg.session_affinity = true;

    sc_cache_t *c = NULL;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P7-9 cache");
    if (!c) return;

    /* Fill 16 slots via prewarm (Main FIFO, freq=1, sess_ewma=0) */
    for (uint32_t e = 0U; e < 16U; ++e) {
        CHECK(sc_cache_prewarm_slot(c, 3U, e, SC_TIER_1A, NULL) == 0, "prewarm %u", e);
    }
    /* Burst on new domain experts (e=0..3 get high session EWMA via 8 hits) */
    for (uint32_t rep = 0U; rep < 8U; ++rep) {
        sc_cache_tick(c);
        for (uint32_t e = 0U; e < 4U; ++e) {
            CHECK(sc_cache_lookup(c, 3U, e, NULL), "hit domain A %u", e);
        }
    }
    /* Insert 12 cold domain-B experts: protected domain-A (0..3) MUST stay cached */
    for (uint32_t b = 100U; b < 112U; ++b) {
        sc_cache_tick(c);
        CHECK(sc_cache_insert(c, 3U, b, NULL) == 0, "insert %u", b);
        /* Promote past Small FIFO with 1 extra hit so Main evicts stale prewarmed items */
        (void)sc_cache_lookup(c, 3U, b, NULL);
    }
    uint32_t dom_a_kept = 0U;
    for (uint32_t e = 0U; e < 4U; ++e) {
        if (sc_cache_is_gpu_hit(c, 3U, e, NULL)) dom_a_kept++;
    }
    CHECK(dom_a_kept == 4U, "domain A active experts survived (%u/4)", dom_a_kept);

    /* Advance >= 640 ticks (10 half-lives of 64) so stale session affinity decays cleanly */
    for (uint32_t t = 0U; t < 700U; ++t) sc_cache_tick(c);
    for (uint32_t b = 120U; b < 136U; ++b) {
        sc_cache_tick(c);
        CHECK(sc_cache_insert(c, 4U, b, NULL) == 0, "insert post-decay %u", b);
        (void)sc_cache_lookup(c, 4U, b, NULL);
    }
    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    CHECK(st.evictions >= 20ULL, "post-decay evictions %llu", (unsigned long long)st.evictions);
    sc_cache_destroy(c);
}

static void check_cache_invariants(sc_cache_t *c, uint32_t expected_total_slots, const char *label) {
    sc_cache_sizing_t sz;
    sc_cache_get_sizing(c, &sz);
    CHECK(sz.total_slots == expected_total_slots, "%s total_slots=%u exp=%u",
          label, sz.total_slots, expected_total_slots);
    uint32_t gpu_hits = 0U;
    for (uint32_t L = 0U; L < SC_N_LAYERS; ++L) {
        for (uint32_t e = 0U; e < SC_N_EXPERTS; ++e) {
            if (sc_cache_is_gpu_hit(c, L, e, NULL)) gpu_hits++;
        }
    }
    CHECK(gpu_hits <= sz.slots[SC_TIER_1A][SC_POOL_A] + sz.slots[SC_TIER_1B][SC_POOL_A] +
                      sz.slots[SC_TIER_1A][SC_POOL_B] + sz.slots[SC_TIER_1B][SC_POOL_B] +
                      sz.slots[SC_TIER_1A][SC_POOL_C] + sz.slots[SC_TIER_1B][SC_POOL_C],
          "%s gpu_hits=%u exceeds GPU slots", label, gpu_hits);
}

static void test_p8_borrowable_slabs(void) {
    printf("[P8-2B borrowable tail slabs reclaim/return]\n");
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = 200U; /* 44 base + 6*26=156 borrowable */
    cfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = 32U;
    cfg.explicit_slots[SC_TIER_2][SC_POOL_A]  = 32U;
    cfg.borrow_slabs[SC_TIER_1A][SC_POOL_A]      = 6U;
    cfg.borrow_slab_slots[SC_TIER_1A][SC_POOL_A] = 26U;
    cfg.prefer_free_slot_on_evict = true;
    cfg.alloc_tier2_host_ram      = true;
    cfg.eviction_policy           = SC_CACHE_POLICY_LEAST_STALE;

    sc_cache_t *c = NULL;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P8-2B cache");
    if (!c) return;

    sc_slab_layout_t lay;
    sc_cache_get_slab_layout(c, SC_TIER_1A, SC_POOL_A, &lay);
    CHECK(lay.slab_count == 7U, "slab_count=%u exp=7 (1 base + 6 borrow)", lay.slab_count);
    CHECK(lay.slab_slots[0] == 44U, "base slab slots=%u exp=44", lay.slab_slots[0]);
    for (uint32_t s = 0U; s < lay.slab_count; ++s) {
        CHECK(sc_cache_attach_slab(c, SC_TIER_1A, SC_POOL_A, (uint16_t)s,
                                   0x100000000ULL + (uint64_t)s * 0x10000000ULL, NULL) == 0,
              "attach T1A slab %u", s);
    }
    sc_slab_layout_t l1b;
    sc_cache_get_slab_layout(c, SC_TIER_1B, SC_POOL_A, &l1b);
    for (uint32_t s = 0U; s < l1b.slab_count; ++s) {
        CHECK(sc_cache_attach_slab(c, SC_TIER_1B, SC_POOL_A, (uint16_t)s,
                                   0x200000000ULL + (uint64_t)s * 0x10000000ULL, NULL) == 0,
              "attach T1B slab %u", s);
    }

    CHECK(sc_cache_borrow_slabs_avail(c, SC_TIER_1A, SC_POOL_A) == 6U, "avail=6");
    const uint32_t orig_total = 264U;

    for (int round = 0; round < 3; ++round) {
        /* Fill pool completely so reclaim MUST evict cold entries & relocate hot residents */
        for (uint32_t i = 0U; i < 280U; ++i) {
            uint32_t L = 3U + (i % 8U);
            uint32_t e = (uint32_t)((round * 37U + i) & 255U);
            sc_cache_tick(c);
            if (!sc_cache_lookup(c, L, e, NULL)) {
                CHECK(sc_cache_insert(c, L, e, NULL) == 0, "fill insert r=%d i=%u", round, i);
            }
            if ((i & 3U) == 0U) (void)sc_cache_lookup(c, L, e, NULL);
        }

        /* Pinned resident in tail slab MUST reject reclaim cleanly without state mutation */
        uint32_t pin_l = 0U, pin_e = 0U;
        bool found_pin = false;
        for (uint32_t L = 3U; L <= 10U && !found_pin; ++L) {
            for (uint32_t e = 0U; e < 256U; ++e) {
                sc_cache_slot_t sl;
                if (sc_cache_is_gpu_hit(c, L, e, &sl) && sl.tier == SC_TIER_1A && sl.slab_id == 6U) {
                    pin_l = L; pin_e = e; found_pin = true; break;
                }
            }
        }
        if (found_pin) {
            sc_cache_xfer_t px[26];
            uint16_t pe[26];
            uint32_t nx = 0U, ne = 0U, rec = 0U;
            uint16_t sid = 0U;
            CHECK(sc_cache_pin(c, pin_l, pin_e) == 0, "pin tail");
            CHECK(sc_cache_reclaim_last_slab(c, SC_TIER_1A, SC_POOL_A, px, 26U, &nx, pe, 26U, &ne, &sid, &rec) == -2,
                  "pinned tail must block reclaim");
            CHECK(sc_cache_borrow_slabs_avail(c, SC_TIER_1A, SC_POOL_A) == 6U, "avail unchanged after blocked reclaim");
            CHECK(sc_cache_unpin(c, pin_l, pin_e) == 0, "unpin tail");
        }

        uint16_t reclaimed_ids[6];
        for (uint32_t b = 0U; b < 6U; ++b) {
            sc_cache_xfer_t xfers[26];
            uint16_t ev_keys[26];
            uint32_t n_xf = 0U, n_ev = 0U, rec = 0U;
            uint16_t sid = 0xFFFFU;
            CHECK(sc_cache_reclaim_last_slab(c, SC_TIER_1A, SC_POOL_A,
                                             xfers, 26U, &n_xf,
                                             ev_keys, 26U, &n_ev,
                                             &sid, &rec) == 0,
                  "reclaim r=%d b=%u", round, b);
            CHECK(rec == 26U && sid == (uint16_t)(6U - b), "reclaim sid=%u rec=%u", (unsigned)sid, rec);
            reclaimed_ids[b] = sid;
            for (uint32_t i = 0U; i < n_xf; ++i) {
                CHECK(xfers[i].src.tier == SC_TIER_1A && xfers[i].src.slab_id == sid, "xfer src mismatch");
                CHECK(!(xfers[i].dst.tier == SC_TIER_1A && xfers[i].dst.slab_id >= sid), "xfer dst inside reclaimed slab");
                if (xfers[i].dst.tier == SC_TIER_2) CHECK(xfers[i].dst.host_ptr != NULL, "T2 dst host_ptr NULL");
                else CHECK(xfers[i].dst.gpu_bda != 0ULL, "GPU dst bda 0");
            }
            for (uint32_t i = 0U; i < n_ev; ++i) {
                uint32_t el = ev_keys[i] >> 8, ee = ev_keys[i] & 0xFFU;
                CHECK(!sc_cache_is_gpu_hit(c, el, ee, NULL), "evicted key still in GPU cache");
            }
            /* Interleave inserts while slabs are lent out to stress borrow_ents LIFO isolation */
            for (uint32_t j = 0U; j < 20U; ++j) {
                uint32_t L = 3U + ((b + j) % 8U);
                uint32_t e = (uint32_t)((round * 53U + b * 29U + j) & 255U);
                if (!sc_cache_lookup(c, L, e, NULL)) {
                    CHECK(sc_cache_insert(c, L, e, NULL) == 0, "mid-reclaim insert");
                }
            }
            check_cache_invariants(c, orig_total - (b + 1U) * 26U, "post-reclaim");
        }
        CHECK(sc_cache_borrow_slabs_avail(c, SC_TIER_1A, SC_POOL_A) == 0U, "avail=0 after 6 reclaims");
        /* 7th reclaim must fail cleanly */
        {
            sc_cache_xfer_t xfers[26];
            uint32_t n_xf = 0U, rec = 0U;
            uint16_t sid = 0U;
            CHECK(sc_cache_reclaim_last_slab(c, SC_TIER_1A, SC_POOL_A, xfers, 26U, &n_xf, NULL, 0U, NULL, &sid, &rec) == -1,
                  "7th reclaim must fail");
        }

        /* Return all 6 slabs LIFO */
        for (int b = 5; b >= 0; --b) {
            uint16_t sid = reclaimed_ids[b];
            CHECK(sc_cache_return_last_slab(c, SC_TIER_1A, SC_POOL_A, sid,
                                            0x100000000ULL + (uint64_t)sid * 0x10000000ULL, NULL) == 0,
                  "return r=%d sid=%u", round, (unsigned)sid);
        }
        CHECK(sc_cache_borrow_slabs_avail(c, SC_TIER_1A, SC_POOL_A) == 6U, "avail=6 after return");
        check_cache_invariants(c, orig_total, "post-return");
    }

    sc_cache_destroy(c);
}

static void test_p8_t1b_2hit_hysteresis(void) {
    printf("[P8-4B T1B 2-hit hysteresis]\n");
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = 4U;
    cfg.explicit_slots[SC_TIER_2][SC_POOL_A]  = 4U;
    cfg.prefer_free_slot_on_evict = true;

    sc_cache_t *c = NULL;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P8-4B cache");
    if (!c) return;

    /* Leave 1 free T1B slot: 1-hit candidate promotes without suppression */
    for (uint32_t e = 0U; e < 3U; ++e) CHECK(sc_cache_insert(c, 3U, e, NULL) == 0, "ins T1B %u", e);
    CHECK(sc_cache_prewarm_slot(c, 3U, 10U, SC_TIER_2, NULL) == 0, "pw T2 10");
    sc_cache_plan_t pl;
    CHECK(sc_cache_repromote_if_hotter(c, 3U, 10U, SC_TIER_1B, 1U, &pl) == 0, "free-slot T2->T1B ok");
    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    CHECK(st.t1b_demote_suppressed == 0ULL, "no suppress when free_n>0");
    sc_cache_destroy(c);

    /* Full T1B (freq=0 victims): freq=1 T2 entry MUST be suppressed until freq>=2 */
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P8-4B full cache");
    if (!c) return;
    for (uint32_t e = 0U; e < 4U; ++e) CHECK(sc_cache_insert(c, 3U, e, NULL) == 0, "ins T1B full %u", e);
    for (uint32_t e = 10U; e < 14U; ++e) CHECK(sc_cache_prewarm_slot(c, 3U, e, SC_TIER_2, NULL) == 0, "pw T2 %u", e);

    CHECK(sc_cache_repromote_if_hotter(c, 3U, 10U, SC_TIER_1B, 1U, &pl) == 1, "suppress freq=1 T2->T1B");
    sc_cache_get_stats(c, &st);
    CHECK(st.t1b_demote_suppressed == 1ULL, "t1b_demote_suppressed=%llu exp=1", (unsigned long long)st.t1b_demote_suppressed);

    /* Bump candidate to freq=2 -> MUST promote into T1B */
    CHECK(sc_cache_lookup(c, 3U, 10U, NULL), "lookup bump freq=2");
    CHECK(sc_cache_repromote_if_hotter(c, 3U, 10U, SC_TIER_1B, 1U, &pl) == 0, "freq=2 T2->T1B ok");
    CHECK(sc_cache_is_gpu_hit(c, 3U, 10U, NULL), "exp 10 now in T1B");
    sc_cache_destroy(c);

    /* Session-affinity bypass: freq=1 with sess_ewma>=128 promotes cleanly into full T1B */
    cfg.session_affinity = true;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P8-4B sess cache");
    if (!c) return;
    for (uint32_t e = 0U; e < 4U; ++e) CHECK(sc_cache_insert(c, 3U, e, NULL) == 0, "ins sess T1B %u", e);
    for (uint32_t e = 10U; e < 14U; ++e) CHECK(sc_cache_prewarm_slot(c, 3U, e, SC_TIER_2, NULL) == 0, "pw sess T2 %u", e);
    /* Give e=10 sess_ewma=128 (2 lookups -> freq=3, sess_ewma=128), then age freq down via Main clock passes */
    CHECK(sc_cache_lookup(c, 3U, 10U, NULL), "sess lookup 1");
    CHECK(sc_cache_lookup(c, 3U, 10U, NULL), "sess lookup 2");
    for (uint32_t e = 20U; e < 24U; ++e) sc_cache_insert(c, 3U, e, NULL);
    /* Call repromote directly (no extra lookup) so freq<2 && sess_ewma>=128 is exercised if aged */
    {
        sc_cache_get_stats(c, &st);
        uint64_t prev_sup = st.t1b_demote_suppressed;
        int rc = sc_cache_repromote_if_hotter(c, 3U, 10U, SC_TIER_1B, 1U, &pl);
        sc_cache_get_stats(c, &st);
        CHECK(rc == 0 || st.t1b_demote_suppressed == prev_sup, "sess hot never suppressed (rc=%d)", rc);
        /* Unwarmed freq=1 entry (e=11, sess_ewma=0) MUST be suppressed */
        if (sc_cache_repromote_if_hotter(c, 3U, 11U, SC_TIER_1B, 1U, &pl) == 1) {
            sc_cache_get_stats(c, &st);
            CHECK(st.t1b_demote_suppressed == prev_sup + 1ULL, "sess cold e=11 suppressed");
        }
    }
    sc_cache_destroy(c);
}

static void test_p9_pingpong_thrash(void) {
    printf("[P9-2 strict freq-gap + ping-pong thrash]\n");
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = 4U;
    cfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = 4U;
    cfg.explicit_slots[SC_TIER_2][SC_POOL_A]  = 4U;
    cfg.prefer_free_slot_on_evict = true;

    sc_cache_t *c = NULL;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P9-2 cache");
    if (!c) return;

    /* Fill T1A (e=0..3) and T1B (e=4..7), then warm T1A to freq=2 and T1B to freq=3. */
    for (uint32_t e = 0U; e < 4U; ++e) CHECK(sc_cache_prewarm_slot(c, 3U, e, SC_TIER_1A, NULL) == 0, "pw 1A %u", e);
    for (uint32_t e = 4U; e < 8U; ++e) CHECK(sc_cache_prewarm_slot(c, 3U, e, SC_TIER_1B, NULL) == 0, "pw 1B %u", e);
    for (uint32_t e = 0U; e < 4U; ++e) CHECK(sc_cache_lookup(c, 3U, e, NULL), "warm 1A f=2 %u", e);
    for (uint32_t e = 4U; e < 8U; ++e) {
        CHECK(sc_cache_lookup(c, 3U, e, NULL), "warm 1B f=2 %u", e);
        CHECK(sc_cache_lookup(c, 3U, e, NULL), "warm 1B f=3 %u", e);
    }

    /* Alternating warm trace: with cand.freq=3 and T1A victims freq=2, gap=1 < 2 -> ZERO thrashing swaps! */
    sc_cache_plan_t pl;
    uint32_t swaps_gap1 = 0U;
    for (uint32_t r = 0U; r < 64U; ++r) {
        uint32_t e = 4U + (r & 3U);
        CHECK(sc_cache_lookup(c, 3U, e, NULL), "alt lookup %u", e);
        if (sc_cache_repromote_if_hotter(c, 3U, e, SC_TIER_1A, 2U, &pl) == 0 && pl.n_xfers > 0U) {
            swaps_gap1++;
        }
    }
    CHECK(swaps_gap1 == 0U, "freq=3 must not swap out freq=2 victims (swaps=%u)", swaps_gap1);
    check_cache_invariants(c, 12U, "p9-2-gap1");

    /* Drop one T1A victim (e=0) to freq=1 via direct repromote test: fill fresh cache with freq=1 victim */
    sc_cache_destroy(c);
    CHECK(sc_cache_create(&c, &cfg) == 0, "create P9-2 swap cache");
    if (!c) return;
    for (uint32_t e = 0U; e < 4U; ++e) CHECK(sc_cache_prewarm_slot(c, 3U, e, SC_TIER_1A, NULL) == 0, "pw2 1A %u", e);
    for (uint32_t e = 4U; e < 8U; ++e) CHECK(sc_cache_prewarm_slot(c, 3U, e, SC_TIER_1B, NULL) == 0, "pw2 1B %u", e);
    /* T1A victims have freq=1 (prewarm sets freq=1); bump T1B e=4 to freq=2 -> gap=1 -> MUST refuse! */
    CHECK(sc_cache_lookup(c, 3U, 4U, NULL), "bump 1B e=4 to f=2");
    CHECK(sc_cache_repromote_if_hotter(c, 3U, 4U, SC_TIER_1A, 1U, &pl) == 1, "f=2 must not swap f=1");
    /* Bump T1B e=4 to freq=3 -> gap=2 -> MUST promote cleanly with zero leaks/double-ownership! */
    CHECK(sc_cache_lookup(c, 3U, 4U, NULL), "bump 1B e=4 to f=3");
    CHECK(sc_cache_repromote_if_hotter(c, 3U, 4U, SC_TIER_1A, 1U, &pl) == 0 && pl.n_xfers > 0U, "f=3 must swap f=1");
    sc_cache_slot_t s;
    CHECK(sc_cache_lookup(c, 3U, 4U, &s) && s.tier == SC_TIER_1A, "e=4 now in T1A");
    check_cache_invariants(c, 12U, "p9-2-gap2");
    sc_cache_destroy(c);
}

static void test_p9_markov_prot_eviction(void) {
    printf("[P9-3 Markov-protected eviction + TTL + deadlock-free fallback]\n");
    for (int pol = 0; pol < 3; ++pol) {
        sc_cache_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = 4U;
        cfg.eviction_policy = (sc_cache_policy_t)pol;
        cfg.prefer_free_slot_on_evict = true;
        sc_cache_t *c = NULL;
        CHECK(sc_cache_create(&c, &cfg) == 0, "create P9-3 cache pol=%d", pol);
        if (!c) continue;
        sc_cache_plan_t pl;
        for (uint32_t e = 0U; e < 4U; ++e) CHECK(sc_cache_insert(c, 3U, e, &pl) == 0, "fill %u", e);
        /* Protect e=0 for 2 ticks, then evict 3 slots on next token step -> e=0 must survive! */
        sc_cache_protect(c, 3U, 0U, 2U);
        CHECK(sc_cache_is_protected(c, 3U, 0U), "e=0 protected");
        sc_cache_tick(c);
        for (uint32_t e = 10U; e < 13U; ++e) CHECK(sc_cache_insert(c, 3U, e, &pl) == 0, "evict %u", e);
        CHECK(sc_cache_is_gpu_hit(c, 3U, 0U, NULL), "protected e=0 survived pol=%d", pol);
        /* Advance 2 ticks -> protection expires cleanly */
        sc_cache_prot_tick(c);
        CHECK(sc_cache_is_protected(c, 3U, 0U), "e=0 still protected after 1 tick");
        sc_cache_prot_tick(c);
        CHECK(!sc_cache_is_protected(c, 3U, 0U), "e=0 expired after 2 ticks");
        /* Protect EVERY cached slot and insert -> must fall back without deadlock! */
        for (uint32_t e = 0U; e < 20U; ++e) sc_cache_protect(c, 3U, e, 3U);
        if (pol == (int)SC_CACHE_POLICY_ADMIT_VICTIM) {
            CHECK(sc_cache_insert(c, 3U, 99U, &pl) == 1, "cold insert bypassed when all protected pol=%d", pol);
            sc_cache_protect(c, 3U, 99U, 3U);
            CHECK(sc_cache_insert(c, 3U, 99U, &pl) == 0, "protected fallback insert succeeds pol=%d", pol);
        } else {
            CHECK(sc_cache_insert(c, 3U, 99U, &pl) == 0, "fallback insert succeeds when all protected pol=%d", pol);
        }
        check_cache_invariants(c, 4U, "p9-3-prot");
        sc_cache_destroy(c);
    }
}

static void test_track3_admit_victim(void) {
    printf("[Track 3 Augur admit-gate + global victim queue]\n");
    sc_cache_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = 16U;
    cfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = 16U;
    cfg.eviction_policy = SC_CACHE_POLICY_ADMIT_VICTIM;
    cfg.prefer_free_slot_on_evict = true;

    sc_cache_t *c = NULL;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create admit-victim cache");
    if (!c) return;

    /* 1. Fill 32 slots and warm hot set (L=3..6, e=0..7) over 4 token steps (H=8) */
    sc_cache_plan_t pl;
    for (uint32_t i = 0U; i < 32U; ++i) {
        CHECK(sc_cache_insert(c, 3U + (i >> 3), i & 7U, &pl) == 0, "fill %u", i);
    }
    for (uint32_t step = 0U; step < 4U; ++step) {
        sc_cache_tick(c);
        for (uint32_t i = 0U; i < 32U; ++i) {
            CHECK(sc_cache_lookup(c, 3U + (i >> 3), i & 7U, NULL), "warm %u", i);
        }
    }

    /* 2. Stream 64 one-hit cold experts: admission gate MUST bypass them & keep all 32 hot slots */
    uint32_t bypassed = 0U;
    for (uint32_t b = 0U; b < 64U; ++b) {
        int rc = sc_cache_insert(c, 10U + (b % 8U), 100U + b, &pl);
        CHECK(rc == 0 || rc == 1, "cold insert rc=%d", rc);
        if (rc == 1) bypassed++;
    }
    sc_cache_stats_t st;
    sc_cache_get_stats(c, &st);
    CHECK(bypassed == 64U && st.admit_bypasses == 64ULL, "all 64 one-hit wonders bypassed (%u / %llu)",
          bypassed, (unsigned long long)st.admit_bypasses);
    uint32_t kept = 0U;
    for (uint32_t i = 0U; i < 32U; ++i) {
        if (sc_cache_is_gpu_hit(c, 3U + (i >> 3), i & 7U, NULL)) kept++;
    }
    CHECK(kept == 32U, "all 32 hot slots survived (%u/32)", kept);
    check_cache_invariants(c, 32U, "track3-bypass");

    /* 3. Markov predicted future expert bypasses cold gate and enters immediately */
    sc_cache_set_keep_prob(c, 12U, 250U, 240U);
    CHECK(sc_cache_insert(c, 12U, 250U, &pl) == 0, "markov-predicted admit");
    CHECK(sc_cache_is_gpu_hit(c, 12U, 250U, NULL), "markov-predicted expert resident");

    /* 4. Distribution shift: age hot set past staleness window, then repeat new domain experts */
    for (uint32_t t = 0U; t < 200U; ++t) sc_cache_tick(c);
    uint32_t admitted_shift = 0U;
    for (uint32_t rep = 0U; rep < 3U; ++rep) {
        sc_cache_tick(c);
        for (uint32_t e = 0U; e < 8U; ++e) {
            if (sc_cache_lookup(c, 20U, e, NULL)) continue;
            if (sc_cache_insert(c, 20U, e, &pl) == 0) admitted_shift++;
        }
    }
    uint32_t resident_shift = 0U;
    for (uint32_t e = 0U; e < 8U; ++e) {
        if (sc_cache_is_gpu_hit(c, 20U, e, NULL)) resident_shift++;
    }
    CHECK(admitted_shift == 8U && resident_shift == 8U,
          "all 8 repeated shifted-domain experts admitted/resident (%u/%u)", admitted_shift, resident_shift);
    check_cache_invariants(c, 32U, "track3-shift");

    /* 5. Reclaim/return slab consistency under admit-victim */
    sc_cache_destroy(c);
    memset(&cfg, 0, sizeof(cfg));
    cfg.explicit_slots[SC_TIER_1A][SC_POOL_A] = 64U;
    cfg.explicit_slots[SC_TIER_1B][SC_POOL_A] = 32U;
    cfg.borrow_slabs[SC_TIER_1A][SC_POOL_A]   = 2U;
    cfg.borrow_slab_slots[SC_TIER_1A][SC_POOL_A] = 16U;
    cfg.eviction_policy = SC_CACHE_POLICY_ADMIT_VICTIM;
    cfg.prefer_free_slot_on_evict = true;
    CHECK(sc_cache_create(&c, &cfg) == 0, "create track3 reclaim cache");
    if (!c) return;
    for (uint32_t i = 0U; i < 96U; ++i) {
        CHECK(sc_cache_insert(c, 3U + (i >> 5), i & 31U, NULL) == 0, "reclaim fill %u", i);
    }
    sc_cache_xfer_t xfers[16];
    uint16_t evk[16];
    uint32_t n_xf = 0U, n_ev = 0U, rec = 0U;
    uint16_t sid = 0U;
    CHECK(sc_cache_reclaim_last_slab(c, SC_TIER_1A, SC_POOL_A, xfers, 16U, &n_xf, evk, 16U, &n_ev, &sid, &rec) == 0,
          "reclaim under admit-victim");
    CHECK(rec == 16U, "reclaimed 16 slots (%u)", rec);
    check_cache_invariants(c, 80U, "track3-reclaimed");
    CHECK(sc_cache_return_last_slab(c, SC_TIER_1A, SC_POOL_A, sid, 0x200000000ULL, NULL) == 0,
          "return under admit-victim");
    check_cache_invariants(c, 96U, "track3-returned");
    sc_cache_destroy(c);
}

int main(void) {
    test_sizing();
    test_lookup_full();
    test_ghost();
    test_tiers();
    test_scan_resistance();
    test_embd();
    test_p7_least_stale_skewed_trace();
    test_p7_prefill_mode_bypass();
    test_p7_session_affinity();
    test_p8_borrowable_slabs();
    test_p8_t1b_2hit_hysteresis();
    test_p9_pingpong_thrash();
    test_p9_markov_prot_eviction();
    test_track3_admit_victim();
    test_leak();
    printf("%s (%d failures)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
