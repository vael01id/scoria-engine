#ifndef SCORIA_CACHE_H
#define SCORIA_CACHE_H

#include "scoria_types.h"

/* 4 exact expert size-class pools (0% slot fragmentation; SC_POOL_D unused in legacy GGUF) */
typedef enum {
    SC_POOL_A     = 0, /* 1,664 KiB: L3..32 (or EXL3-KFC small 1,040 KiB) */
    SC_POOL_B     = 1, /* 2,112 KiB: L0..2, L33..39 (or EXL3-KFC med 1,296 KiB) */
    SC_POOL_C     = 2, /* 3,264 KiB: L40 MTP (or EXL3-KFC MTP 784 KiB) */
    SC_POOL_D     = 3, /* EXL3-KFC large 1,680 KiB (0 slots in legacy GGUF) */
    SC_POOL_COUNT = 4
} sc_pool_id_t;

/* 3-tier placement hierarchy per pool */
typedef enum {
    SC_TIER_1A    = 0, /* Vulkan heap[0] DEVICE_LOCAL GPU local    */
    SC_TIER_1B    = 1, /* Vulkan heap[1] Unified GPU direct read   */
    SC_TIER_2     = 2, /* Pinned VirtualAlloc Host RAM victim tier */
    SC_TIER_COUNT = 3
} sc_tier_t;

typedef enum {
    SC_CACHE_PRESET_EXACT     = 0, /* --backbone-exact:     3,470 slots (6,011.88 MiB) */
    SC_CACHE_PRESET_HYBRID_Q4 = 1  /* --backbone-hybrid-q4: 3,970 slots (6,876.88 MiB) */
} sc_cache_preset_t;

typedef enum {
    SC_CACHE_POLICY_S3FIFO       = 0,
    SC_CACHE_POLICY_LEAST_STALE  = 1,
    SC_CACHE_POLICY_ADMIT_VICTIM = 2
} sc_cache_policy_t;

#define SC_CACHE_MAX_SLAB_BYTES     (1730ULL * 1024ULL * 1024ULL) /* <= 1.69 GiB (< 2 GiB RDNA2 limit) */
#define SC_CACHE_HARD_CEILING_MB    10000.0                       /* 10.0 GB decimal hard ceiling */
#define SC_CACHE_MAX_SLABS_PER_TP   16U
#define SC_CACHE_MAX_PLAN_XFERS     4U

#define SC_EMBD_ROW_BYTES           ((SC_HIDDEN_SIZE / 32U) * 34U) /* 2,176 B Q8_0 row */
#define SC_EMBD_CACHE_DEFAULT_CAP   16384U                         /* 34.00 MiB */

static inline uint32_t sc_cache_pool_slot_bytes(sc_pool_id_t pool) {
    switch (pool) {
        case SC_POOL_A: return SC_EXP_CLASS_A_BYTES;
        case SC_POOL_B: return SC_EXP_CLASS_B_BYTES;
        case SC_POOL_C: return SC_EXP_CLASS_C_BYTES;
        case SC_POOL_D: return SC_EXP_EXL3_L_BYTES;
        default:        return 0U;
    }
}

static inline sc_pool_id_t sc_cache_pool_for_layer(uint32_t layer) {
    if (layer == 40U) return SC_POOL_C;
    if (layer >= 3U && layer <= 32U) return SC_POOL_A;
    return SC_POOL_B;
}

typedef struct {
    double   tier_mib[SC_TIER_COUNT]; /* dynamic MiB budget per tier (1A, 1B, 2) */
    double   non_cache_mib;           /* resident backbone + KV + scratch + runtime MiB */
    double   hard_ceiling_mb;         /* decimal MB cap (0 -> default 10,000 MB = 10.0 GB) */
    uint32_t explicit_slots[SC_TIER_COUNT][SC_POOL_COUNT]; /* optional exact override */
    uint32_t pool_slot_bytes_override[SC_POOL_COUNT];      /* optional slot byte override (0 = default) */
    uint32_t borrow_slabs[SC_TIER_COUNT][SC_POOL_COUNT];   /* optional borrowable tail slabs */
    uint32_t borrow_slab_slots[SC_TIER_COUNT][SC_POOL_COUNT]; /* slots per borrowable tail slab */
    bool     prefer_free_slot_on_evict;                    /* true -> place new/evicted into freed tier (0 cascade demotes) */
    bool     alloc_tier2_host_ram;    /* true -> VirtualAlloc real pinned RAM for Tier-2 */
    bool              enable_embd_cache;       /* true -> allocate 4,096-entry hot token_embd cache */
    uint32_t          embd_cache_cap;          /* 0 -> SC_EMBD_CACHE_DEFAULT_CAP (16384) */
    sc_cache_policy_t eviction_policy;         /* 0 = S3-FIFO (default), 1 = Least-Stale + soft floor */
    bool              session_affinity;        /* P7-9 opt-in fast-decay session domain affinity EWMA */
    bool              has_expert_pool;         /* CE-5: per-(layer, eid) pool routing */
    uint8_t           expert_pool[SC_N_LAYERS][SC_N_EXPERTS];
} sc_cache_config_t;

typedef struct {
    sc_tier_t    tier;
    sc_pool_id_t pool;
    uint16_t     slab_id;
    uint32_t     slot_idx;     /* pool-local physical slot index */
    uint64_t     slot_offset;  /* byte offset inside slab */
    uint64_t     gpu_bda;      /* 64-bit Vulkan BDA (0 for Tier-2) */
    void        *host_ptr;     /* host pointer (non-NULL for allocated Tier-2 / mapped Tier-1B) */
    uint8_t      freq;
    uint8_t      in_main;      /* 0 = Small FIFO, 1 = Main FIFO */
} sc_cache_slot_t;

typedef enum {
    SC_XFER_NONE      = 0,
    SC_XFER_DEMOTE    = 1, /* src.tier < dst.tier (T1A->T1B, T1B->T2, T1A->T2) */
    SC_XFER_PROMOTE   = 2, /* src.tier > dst.tier (T2->T1A/T1B, T1B->T1A)     */
    SC_XFER_LOAD_NVME = 3  /* staging ring (IoRing) -> dst slot                */
} sc_xfer_kind_t;

typedef struct {
    sc_xfer_kind_t  kind;
    uint8_t         layer;
    uint8_t         expert_id;
    uint32_t        nbytes;
    sc_cache_slot_t src;
    sc_cache_slot_t dst;
} sc_cache_xfer_t;

/*
 * Transfer plan. xfers[] execute in order. When stage_src_first is set (re-promotion
 * cycles), xfers[0].src must be snapshotted to staging BEFORE xfers[1..] run, and
 * staging -> xfers[0].dst written last.
 */
typedef struct {
    uint32_t        n_xfers;
    sc_cache_xfer_t xfers[SC_CACHE_MAX_PLAN_XFERS];
    sc_cache_slot_t target_slot; /* final resting slot of the requested expert */
    bool            stage_src_first;
    bool            was_ghost_hit;
    bool            evicted_any;
    uint8_t         evicted_layer;
    uint8_t         evicted_expert;
} sc_cache_plan_t;

typedef struct {
    uint32_t slab_count;
    uint64_t slab_bytes[SC_CACHE_MAX_SLABS_PER_TP];
    uint32_t slab_slots[SC_CACHE_MAX_SLABS_PER_TP];
} sc_slab_layout_t;

typedef struct {
    uint64_t tier1a_hits;
    uint64_t tier1b_hits;
    uint64_t tier2_hits;
    uint64_t nvme_misses;
    uint64_t ghost_hits;
    uint64_t promotions;
    uint64_t evictions;
    uint64_t bytes_read_nvme;
    uint64_t tier_demotions;
    uint64_t tier_repromotions;
    uint64_t t1b_demote_suppressed;
    uint64_t admit_bypasses;
} sc_cache_stats_t;

typedef struct {
    uint32_t slots[SC_TIER_COUNT][SC_POOL_COUNT];
    uint32_t total_slots;
    uint32_t pool_slots[SC_POOL_COUNT];
    uint32_t pool_slot_bytes[SC_POOL_COUNT];
    uint32_t pool_small_cap[SC_POOL_COUNT];
    uint32_t pool_main_cap[SC_POOL_COUNT];
    uint32_t pool_ghost_cap[SC_POOL_COUNT];
    double   tier_mib[SC_TIER_COUNT];
    double   total_cache_mib;
    double   total_engine_gb; /* decimal GB including non_cache_mib */
    bool     clamped;
} sc_cache_sizing_t;

typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t ghost_hits;
    uint64_t promotions;
    uint64_t evictions;
    uint32_t capacity;
    uint32_t count;
    size_t   data_bytes;
} sc_embd_cache_stats_t;

typedef struct sc_embd_cache sc_embd_cache_t;
typedef struct sc_cache      sc_cache_t;

/* Build exact preset config (--backbone-exact 3,470 slots or --backbone-hybrid-q4 3,970 slots). */
sc_cache_config_t sc_cache_config_preset(sc_cache_preset_t preset);

/* Build dynamic MiB-budget config (clamped <= hard_ceiling_mb). */
sc_cache_config_t sc_cache_config_budgets(
    double t1a_mib,
    double t1b_mib,
    double t2_mib,
    double non_cache_mib,
    double hard_ceiling_mb
);

int  sc_cache_create(sc_cache_t **out_cache, const sc_cache_config_t *cfg);
void sc_cache_destroy(sc_cache_t *cache);

void sc_cache_get_sizing(const sc_cache_t *cache, sc_cache_sizing_t *out);
void sc_cache_get_slab_layout(const sc_cache_t *cache, sc_tier_t tier, sc_pool_id_t pool, sc_slab_layout_t *out);
int  sc_cache_attach_slab(sc_cache_t *cache, sc_tier_t tier, sc_pool_id_t pool, uint16_t slab_id, uint64_t gpu_bda_base, void *host_ptr_base);
uint32_t sc_cache_borrow_slabs_avail(const sc_cache_t *cache, sc_tier_t tier, sc_pool_id_t pool);
int  sc_cache_reclaim_last_slab(
    sc_cache_t      *cache,
    sc_tier_t        tier,
    sc_pool_id_t     pool,
    sc_cache_xfer_t *out_xfers,
    uint32_t         max_xfers,
    uint32_t        *out_n_xfers,
    uint16_t        *out_evicted_keys,
    uint32_t         max_evicted,
    uint32_t        *out_n_evicted,
    uint16_t        *out_slab_id,
    uint32_t        *out_slots_reclaimed
);
int  sc_cache_return_last_slab(
    sc_cache_t  *cache,
    sc_tier_t    tier,
    sc_pool_id_t pool,
    uint16_t     slab_id,
    uint64_t     gpu_bda_base,
    void        *host_ptr_base
);

/* O(1) lookup via lookup[41][256]. Updates freq = min(freq+1, 3) and tier hit counters. */
bool sc_cache_lookup(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, sc_cache_slot_t *out_slot);

/* Read-only GPU residency check (Tier 1A or 1B) without mutating stats or eviction state. */
bool sc_cache_is_gpu_hit(const sc_cache_t *cache, uint32_t layer, uint32_t expert_id, sc_cache_slot_t *out_slot);

/*
 * Insert an NVMe-missed expert via S3-FIFO (Small/Main/Ghost) and 3-tier placement.
 * Populates out_plan with any Tier-1A->1B->2 demotion transfers and final target_slot.
 */
int sc_cache_insert(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, sc_cache_plan_t *out_plan);

/*
 * Directly admit a pre-warmed hot expert into Main FIFO (freq=1) in a free slot
 * at preferred_tier (falling back to lower tiers if full) without counting as a miss.
 * Returns 0 on success, 1 if already present, -2 if pool full.
 */
int sc_cache_prewarm_slot(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, sc_tier_t preferred_tier, sc_cache_slot_t *out_slot);

/*
 * Re-promote a Tier-2 (or Tier-1B) cached expert up to target_tier (Tier-1A or Tier-1B),
 * cascading demotions downward (T1A -> T1B -> T2) as needed.
 */
int sc_cache_repromote(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, sc_tier_t target_tier, sc_cache_plan_t *out_plan);

/* Hysteresis-guarded repromotion: returns 0 on promote, 1 if no victim with freq <= min(cand.freq-1, max_victim_freq). */
int sc_cache_repromote_if_hotter(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, sc_tier_t target_tier, uint8_t max_victim_freq, sc_cache_plan_t *out_plan);

/* Pin/unpin an active expert so it cannot be evicted or demoted while in flight on GPU. */
int sc_cache_pin(sc_cache_t *cache, uint32_t layer, uint32_t expert_id);
int sc_cache_unpin(sc_cache_t *cache, uint32_t layer, uint32_t expert_id);

void sc_cache_get_stats(const sc_cache_t *cache, sc_cache_stats_t *out);
void sc_cache_reset_stats(sc_cache_t *cache);
void sc_cache_tick(sc_cache_t *cache);
void sc_cache_record_weight(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, float router_weight);
void sc_cache_demote_cold(sc_cache_t *cache, uint32_t layer, uint32_t expert_id);
void sc_cache_set_prefill_mode(sc_cache_t *cache, bool in_prefill);
/* P9-3: short-TTL Markov lookahead eviction protection (expires after ttl_steps ticks). */
void sc_cache_protect(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, uint32_t ttl_steps);
void sc_cache_prot_tick(sc_cache_t *cache);
void sc_cache_prot_clear(sc_cache_t *cache);
bool sc_cache_is_protected(const sc_cache_t *cache, uint32_t layer, uint32_t expert_id);

/* Track 3/3b: record predicted reuse probability (0..255) for admit-victim policy. */
void sc_cache_set_keep_prob(sc_cache_t *cache, uint32_t layer, uint32_t expert_id, uint8_t prob_u8);

/* Access embedded hot token_embd row cache (NULL if enable_embd_cache was false). */
sc_embd_cache_t *sc_cache_embd(sc_cache_t *cache);

/* Standalone 16,384-entry Hot token_embd Row Cache (34.0 MiB, 2,176 B Q8_0 rows, S3-FIFO). */
int         sc_embd_cache_create(sc_embd_cache_t **out, uint32_t capacity);

/* Allocate 2 MB large pages (if SeLockMemoryPrivilege is held) with clean 4 KB VirtualAlloc fallback. */
void       *sc_alloc_large_or_4k(size_t bytes, bool *out_large);
void        sc_embd_cache_destroy(sc_embd_cache_t *ec);
const void *sc_embd_cache_lookup(sc_embd_cache_t *ec, uint32_t token_id);
void       *sc_embd_cache_insert(sc_embd_cache_t *ec, uint32_t token_id, const void *row_data_2176);
void        sc_embd_cache_get_stats(const sc_embd_cache_t *ec, sc_embd_cache_stats_t *out);

#endif /* SCORIA_CACHE_H */
