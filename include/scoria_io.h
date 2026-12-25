#ifndef SCORIA_IO_H
#define SCORIA_IO_H

#include "scoria_gguf.h"
#include "scoria_types.h"

#define SC_IO_UNREGISTERED_BUF  0xFFFFFFFFU
#define SC_IO_PLE_SLOT_BYTES    8192U   /* 2 x 4KB sectors: fits any 4KB-straddling 80B PLE row */
#define SC_IO_MAX_REG_BUFS      128U
#define SC_IO_MAX_INFLIGHT_OPS  256U
#define SC_IO_MAX_INFLIGHT_SQES 1024U

/* Return codes (negative = error) */
#define SC_IO_OK       0
#define SC_IO_EINVAL  (-1)
#define SC_IO_EALIGN  (-2) /* aligned_off / aligned_len / dst not 4096-byte aligned */
#define SC_IO_EBUSY   (-3) /* op table full: poll completions first */
#define SC_IO_EIO     (-4) /* read failed or returned short payload */
#define SC_IO_EOPEN   (-5)
#define SC_IO_ESYS    (-6)

typedef enum {
    SC_IO_BACKEND_NONE       = 0,
    SC_IO_BACKEND_IORING     = 1,
    SC_IO_BACKEND_OVERLAPPED = 2
} sc_io_backend_t;

typedef struct {
    uint32_t sq_entries;     /* 0 -> default 256 */
    uint32_t cq_entries;     /* 0 -> default 512 */
    bool     force_fallback; /* true -> bypass CreateIoRing and use OVERLAPPED+IOCP */
} sc_io_opts_t;

typedef struct {
    sc_io_backend_t backend;
    uint32_t        ioring_version;       /* 0 for fallback; 1, 2, 300 (v3), 400 (v4) */
    uint32_t        sq_size;
    uint32_t        cq_size;
    uint64_t        shard_sizes[SC_MAX_SHARDS];
    uint32_t        n_shards;
    uint32_t        n_reg_bufs;
    bool            has_completion_event;
    bool            is_um_emulated;
} sc_io_info_t;

typedef struct {
    uint64_t sqes_submitted;
    uint64_t sqes_completed;
    uint64_t ops_completed;
    uint64_t batches_flushed;
    uint64_t bytes_read;
    uint64_t io_errors;
} sc_io_stats_t;

typedef struct sc_io sc_io_t;

/*
 * Open Shard 1 (required) and optional Shard 2 with FILE_FLAG_NO_BUFFERING |
 * FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS (zero mmap / zero OS page cache).
 * Initializes Win11 IoRing (probing v3 -> v2 -> v1) with automatic fallback to
 * OVERLAPPED ReadFile + IOCP. Returns 0 on success, negative on error.
 */
/* LL9 contiguous lossless striped expert pack (.scpack) binary header */
#define SC_SCPACK_MAGIC        0x4B504353U /* "SCPK" */
#define SC_SCPACK_VERSION      1U
#define SC_SCPACK_VERSION_Q2K  2U          /* P4-5 HOBBIT 2-bit Q2_K shadow pack */
#define SC_SCPACK_VERSION_KBVQ 3U          /* P6-4 KBVQ-MoE 2.50-bpw 9-bit codebook VQ shadow pack */
#define SC_SCPACK_VERSION_Q3S  4U          /* P7-5 Q3_S 3.50-bpw signed 3-bit shadow pack */
#define SC_SCPACK_VERSION_SOA  5U          /* P9-5 lossless pre-repacked IQ4_XS 16B-SoA gate/up */
#define SC_SCPACK_VERSION_EXL3 6U          /* CE-5 EXL3-KFC mixed-bpw contiguous 16KB-header blobs */
#define SC_SCPACK_KBVQ_CB_OFF  126976ULL   /* 124 KiB, 4KB-aligned codebook offset inside header pad */
#define SC_KBVQ_CB_ENTRIES     1024U       /* 2 codebooks x 512 x uint32_t (4096 B) */
#define SC_SCPACK_DATA_OFF     131072ULL   /* 128 KiB, 4KB-aligned start of expert payloads */
#define SC_SCPACK_EXL3_META_OFF 131072ULL  /* 128 KiB: uint8_t bits2[41][256] (10,496 B) */
#define SC_SCPACK_EXL3_DATA_OFF 143360ULL  /* 140 KiB, 4KB-aligned start of EXL3 expert payloads */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t stripe_parity; /* 0 = even eids (C:), 1 = odd eids (D:) */
    uint32_t n_stored;
    uint64_t reserved[2];
    uint64_t offset_table[SC_N_LAYERS][SC_N_EXPERTS]; /* 4096B-aligned file_off; UINT64_MAX = absent */
    uint32_t total_len[SC_N_LAYERS][SC_N_EXPERTS];    /* exact logical gate+up+down bytes */
} sc_scpack_hdr_t;

_Static_assert(sizeof(sc_scpack_hdr_t) <= SC_SCPACK_KBVQ_CB_OFF, "scpack hdr overlaps KBVQ cb");
_Static_assert(SC_SCPACK_KBVQ_CB_OFF + (uint64_t)SC_KBVQ_CB_ENTRIES * 4ULL <= SC_SCPACK_DATA_OFF, "KBVQ cb overlaps data");

int sc_io_open(
    sc_io_t           **out_io,
    const char         *shard1_path,
    const char         *shard2_path,
    const sc_io_opts_t *opts,
    char               *err_buf,
    size_t              err_cap
);

/* Open 1..SC_MAX_SHARDS files in the same Win11 IoRing (e.g. S1, S2, even.scpack, odd.scpack). */
int sc_io_open_shards(
    sc_io_t           **out_io,
    const char *const  *paths,
    uint32_t            n_paths,
    const sc_io_opts_t *opts,
    char               *err_buf,
    size_t              err_cap
);

void sc_io_close(sc_io_t *io);

/* Register 4KB-aligned staging buffers with IoRing (and record for fallback). */
int sc_io_register_buffers(
    sc_io_t       *io,
    void *const   *addrs,
    const uint32_t *lens,
    uint32_t       count
);

void sc_io_get_info(const sc_io_t *io, sc_io_info_t *out_info);
void sc_io_get_stats(const sc_io_t *io, sc_io_stats_t *out_stats);
int32_t sc_io_last_error(const sc_io_t *io);

/* Deterministic packed 4KB-aligned layout of 3 expert projections inside slot_buf. */
static inline uint32_t sc_io_expert_layout(
    const sc_slice_loc_t projs[SC_EXP_N_PROJS],
    uint32_t             seg_off[SC_EXP_N_PROJS],
    uint32_t             data_off[SC_EXP_N_PROJS]
) {
    uint32_t cur = 0;
    for (uint32_t i = 0; i < SC_EXP_N_PROJS; ++i) {
        if (seg_off)  seg_off[i]  = cur;
        if (data_off) data_off[i] = cur + projs[i].head_pad;
        cur += projs[i].aligned_len;
    }
    return cur;
}

/*
 * Queue 3 SQEs (gate, up, down) for one routed expert into the active batch.
 * Preserves head_pad in slot_buf at sc_io_expert_layout() offsets for zero-copy BDA.
 * Pass reg_buf_idx == SC_IO_UNREGISTERED_BUF to use raw pointer slot_buf.
 */
int sc_io_submit_expert(
    sc_io_t             *io,
    uint32_t             shard_idx,
    const sc_slice_loc_t projs[SC_EXP_N_PROJS],
    void                *slot_buf,
    uint32_t             reg_buf_idx,
    uint64_t             user_tag
);

/* LL9: Queue 1 single contiguous 4KB-aligned SQE for a packed [gate|up|down] expert. */
int sc_io_submit_expert_contig(
    sc_io_t  *io,
    uint32_t  shard_idx,
    uint64_t  file_off,
    uint32_t  total_len,
    void     *slot_buf,
    uint32_t  reg_buf_idx,
    uint64_t  user_tag
);

/*
 * Queue n_rows PLE row SQEs (16/token, up to 64 for MTP) targeting Shard 2.
 * Row i is placed at bounce_4k_buf + i * SC_IO_PLE_SLOT_BYTES, with exact
 * 80B Q4_1 payload at offset + sc_gguf_ple_row_loc(idx, row_ids[i]).head_pad.
 */
int sc_io_submit_ple_rows(
    sc_io_t               *io,
    const sc_gguf_index_t *idx,
    const uint32_t        *row_ids,
    uint32_t               n_rows,
    void                  *bounce_4k_buf,
    uint32_t               reg_buf_idx,
    uint64_t               user_tag
);

/* Queue 1 generic 4KB-aligned slice read (e.g. token_embd row miss). */
int sc_io_submit_slice(
    sc_io_t              *io,
    const sc_slice_loc_t *loc,
    void                 *dst_4k_buf,
    uint32_t              reg_buf_idx,
    uint64_t              user_tag
);

/* Submit all queued SQEs in a single SubmitIoRing (or batched ReadFile) call. */
int sc_io_flush(sc_io_t *io);

/*
 * Poll completed user_tags (each multi-SQE expert/PLE batch produces 1 tag once
 * all its sub-SQEs complete). wait_min == 0 is non-blocking; wait_min > 0 waits
 * until at least wait_min completions (or no ops remain in flight).
 * Returns number of tags written (>= 0), or negative on fatal error.
 */
int sc_io_poll_completions(
    sc_io_t  *io,
    uint64_t *out_tags,
    uint32_t  max_tags,
    uint32_t  wait_min
);

/* Extended poll returning per-op status (0 = OK, negative = error) with timeout_ms. */
int sc_io_poll_completions_ex(
    sc_io_t  *io,
    uint64_t *out_tags,
    int32_t  *out_status,
    uint32_t  max_tags,
    uint32_t  wait_min,
    uint32_t  timeout_ms
);

/* 4KB page-aligned staging memory helpers (VirtualAlloc / VirtualFree). */
void *sc_io_alloc_4k(size_t bytes);
void  sc_io_free_4k(void *ptr);

#endif /* SCORIA_IO_H */
