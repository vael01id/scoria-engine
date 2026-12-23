#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winioctl.h>
#include <ioringapi.h>
#include <intrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "scoria_io.h"

#define UD_REGISTER   ((UINT_PTR)0xFFFFFFF0u)
#define MAX_OPS       SC_IO_MAX_INFLIGHT_OPS
#define MAX_SUBS      SC_IO_MAX_INFLIGHT_SQES
#define MAX_RINGS     4U
#define ST_EOF        0xC0000011L /* STATUS_END_OF_FILE */

typedef struct {
    OVERLAPPED ov;   /* must stay first: IOCP returns &ov */
    void      *dst;
    uint64_t   off;
    uint32_t   len;
    uint32_t   need; /* head_pad + logical_len: minimum bytes for a valid payload */
    uint32_t   op;
    uint32_t   shard;
    uint32_t   ring_idx;
} sc_sub_t;

typedef struct {
    uint64_t tag;
    uint32_t remaining;
    int32_t  status;
} sc_op_t;

typedef struct {
    HIORING  ring;
    HANDLE   cq_event;
    DWORD    vol_serial;
    HANDLE   reg_handles[SC_MAX_SHARDS];
    uint32_t n_files;
    uint32_t sq_size;
    uint32_t cq_size;
    uint32_t n_pend;
    uint32_t inflight_subs;
    bool     files_registered;
    bool     reg_done;
    HRESULT  reg_hr;
} sc_ring_ctx_t;

struct sc_io {
    sc_io_backend_t backend;
    HANDLE          files[SC_MAX_SHARDS];
    uint64_t        sizes[SC_MAX_SHARDS];
    uint32_t        shard_ring[SC_MAX_SHARDS];
    uint32_t        shard_reg_idx[SC_MAX_SHARDS];
    uint32_t        n_shards;

    sc_ring_ctx_t   rings[MAX_RINGS];
    uint32_t        n_rings;
    IORING_VERSION  ver;
    bool            um_emu;
    bool            has_cq_events;

    HANDLE          iocp;
    uint32_t        sq_size, cq_size, sub_cap;

    IORING_BUFFER_INFO reg[SC_IO_MAX_REG_BUFS];
    uint32_t           n_reg;

    sc_sub_t  subs[MAX_SUBS];
    uint32_t  sub_free[MAX_SUBS], sub_free_n;
    uint32_t  pend[MAX_SUBS], n_pend; /* SQEs built but not yet submitted */
    uint32_t  inflight_subs;

    sc_op_t   ops[MAX_OPS];
    uint32_t  op_free[MAX_OPS], op_free_n;
    uint32_t  active_ops;
    uint64_t  done_tag[MAX_OPS];
    int32_t   done_st[MAX_OPS];
    uint32_t  done_head, done_n;

    sc_io_stats_t st;
    int32_t       last_err;
};

static void set_err(char *buf, size_t cap, const char *msg, DWORD code) {
    if (buf && cap) snprintf(buf, cap, "%s (win32 err %lu)", msg, (unsigned long)code);
}

/* ---------------- completion bookkeeping ---------------- */

static void op_finish(sc_io_t *io, uint32_t op) {
    uint32_t slot = (io->done_head + io->done_n) % MAX_OPS;
    io->done_tag[slot] = io->ops[op].tag;
    io->done_st[slot]  = io->ops[op].status;
    io->done_n++;
    io->op_free[io->op_free_n++] = op;
    io->active_ops--;
    io->st.ops_completed++;
}

static void complete_sub(sc_io_t *io, uint32_t si, bool ok, uint32_t bytes) {
    sc_sub_t *s = &io->subs[si];
    sc_op_t  *o = &io->ops[s->op];
    if (!ok || bytes < s->need) {
        o->status = SC_IO_EIO;
        io->st.io_errors++;
    }
    io->st.bytes_read += bytes;
    io->st.sqes_completed++;
    io->sub_free[io->sub_free_n++] = si;
    io->inflight_subs--;
    if (io->backend == SC_IO_BACKEND_IORING && s->ring_idx < io->n_rings && io->rings[s->ring_idx].inflight_subs > 0U) {
        io->rings[s->ring_idx].inflight_subs--;
    }
    if (--o->remaining == 0) op_finish(io, s->op);
}

/* Sub-SQEs [k..n) of an op were never queued (build failure): account them as failed. */
static int abort_rest(sc_io_t *io, uint32_t op, uint32_t unqueued, int rc) {
    sc_op_t *o = &io->ops[op];
    o->status = SC_IO_EIO;
    if (unqueued && (o->remaining -= unqueued) == 0) op_finish(io, op);
    return rc;
}

static uint32_t reap_ring(sc_io_t *io, sc_ring_ctx_t *r) {
    uint32_t n = 0;
    IORING_CQE cqe;
    while (r->ring && PopIoRingCompletion(r->ring, &cqe) == S_OK) {
        if (cqe.UserData == UD_REGISTER) {
            r->reg_hr   = cqe.ResultCode;
            r->reg_done = true;
            continue;
        }
        complete_sub(io, (uint32_t)(cqe.UserData - 1U), SUCCEEDED(cqe.ResultCode), (uint32_t)cqe.Information);
        ++n;
    }
    return n;
}

/* Drain completions; timeout_ms only applies to the IOCP backend. Returns #CQEs reaped. */
static uint32_t reap(sc_io_t *io, DWORD timeout_ms) {
    uint32_t n = 0;
    if (io->backend == SC_IO_BACKEND_IORING) {
        for (uint32_t ri = 0U; ri < io->n_rings; ++ri) {
            n += reap_ring(io, &io->rings[ri]);
        }
        return n;
    }
    OVERLAPPED_ENTRY ents[64];
    ULONG got = 0;
    if (!GetQueuedCompletionStatusEx(io->iocp, ents, 64, &got, timeout_ms, FALSE)) return 0;
    for (ULONG k = 0; k < got; ++k) {
        sc_sub_t *s  = (sc_sub_t *)ents[k].lpOverlapped;
        LONG      ns = (LONG)s->ov.Internal;
        complete_sub(io, (uint32_t)(s - io->subs), ns == 0 || ns == ST_EOF, ents[k].dwNumberOfBytesTransferred);
        ++n;
    }
    return n;
}

/* Minimum number of sub-SQE completions required to finish at least `need_ops` active ops. */
static uint32_t min_subs_for_ops(const sc_io_t *io, uint32_t need_ops) {
    if (need_ops == 0 || io->active_ops == 0 || io->inflight_subs == 0) return 0;
    if (need_ops >= io->active_ops) return io->inflight_subs;
    /* Collect remaining counts of active ops (MAX_OPS is small: 128) */
    uint32_t rem[MAX_OPS], n = 0;
    for (uint32_t i = 0; i < MAX_OPS; ++i) {
        if (io->ops[i].remaining > 0) rem[n++] = io->ops[i].remaining;
    }
    if (n == 0) return 0;
    if (need_ops >= n) return io->inflight_subs;
    /* Partial selection sort for the `need_ops` smallest counts */
    uint32_t sum = 0;
    for (uint32_t k = 0; k < need_ops; ++k) {
        uint32_t best = k;
        for (uint32_t j = k + 1; j < n; ++j) {
            if (rem[j] < rem[best]) best = j;
        }
        uint32_t tmp = rem[k]; rem[k] = rem[best]; rem[best] = tmp;
        sum += rem[k];
    }
    return sum > io->inflight_subs ? io->inflight_subs : sum;
}

/* Block (bounded) until at least `wait_subs` more CQEs are available. */
static void wait_some(sc_io_t *io, DWORD ms, uint32_t wait_subs) {
    if (io->backend != SC_IO_BACKEND_IORING || io->n_rings == 0U) return; /* IOCP waits inside reap() */
    if (wait_subs < 1U) wait_subs = 1U;
    if (wait_subs > io->inflight_subs && io->inflight_subs > 0) wait_subs = io->inflight_subs;

    uint32_t active_rings = 0U, only_ri = 0U;
    HANDLE   evs[MAX_RINGS];
    uint32_t n_evs = 0U;
    for (uint32_t ri = 0U; ri < io->n_rings; ++ri) {
        if (io->rings[ri].inflight_subs > 0U) {
            active_rings++;
            only_ri = ri;
            if (io->rings[ri].cq_event) evs[n_evs++] = io->rings[ri].cq_event;
        }
    }
    if (active_rings == 0U) return;
    if (active_rings == 1U) {
        sc_ring_ctx_t *r = &io->rings[only_ri];
        uint32_t ws = (wait_subs > r->inflight_subs) ? r->inflight_subs : wait_subs;
        if (io->ver >= IORING_VERSION_2 && ws > 0U) {
            HRESULT hr = SubmitIoRing(r->ring, ws, ms, NULL);
            if (SUCCEEDED(hr) || hr == HRESULT_FROM_WIN32(ERROR_TIMEOUT)) return;
        }
        if (r->cq_event) {
            WaitForSingleObject(r->cq_event, io->ver < IORING_VERSION_2 && ms > 1 ? 1 : ms);
        } else {
            SubmitIoRing(r->ring, 1, ms, NULL);
        }
        return;
    }
    if (n_evs == active_rings) {
        /* Wake immediately as soon as ANY active volume's NVMe IoRing completes! */
        DWORD wms = (io->ver < IORING_VERSION_2 && ms > 1U) ? 1U : ms;
        WaitForMultipleObjects(n_evs, evs, FALSE, wms);
        return;
    }
    SubmitIoRing(io->rings[only_ri].ring, 1U, ms > 1U ? 1U : ms, NULL);
}

/* ---------------- submission ---------------- */

int sc_io_flush(sc_io_t *io) {
    if (!io || io->n_pend == 0) return SC_IO_OK;
    if (io->backend == SC_IO_BACKEND_IORING) {
        for (uint32_t ri = 0U; ri < io->n_rings; ++ri) {
            sc_ring_ctx_t *r = &io->rings[ri];
            if (r->n_pend == 0U) continue;
            UINT32 submitted = 0;
            HRESULT hr = SubmitIoRing(r->ring, 0, 0, &submitted);
            if (FAILED(hr)) { io->last_err = (int32_t)hr; return SC_IO_ESYS; }
            io->st.sqes_submitted += submitted;
            if (io->n_pend >= r->n_pend) io->n_pend -= r->n_pend;
            else                         io->n_pend = 0U;
            r->n_pend = 0U;
        }
    } else {
        for (uint32_t i = 0; i < io->n_pend; ++i) {
            uint32_t  si = io->pend[i];
            sc_sub_t *s  = &io->subs[si];
            memset(&s->ov, 0, sizeof(s->ov));
            s->ov.Offset     = (DWORD)(s->off & 0xFFFFFFFFULL);
            s->ov.OffsetHigh = (DWORD)(s->off >> 32);
            if (!ReadFile(io->files[s->shard], s->dst, s->len, NULL, &s->ov)) {
                DWORD e = GetLastError();
                if (e != ERROR_IO_PENDING) { io->last_err = (int32_t)e; complete_sub(io, si, false, 0); }
            }
            io->st.sqes_submitted++;
        }
    }
    io->n_pend = 0;
    io->st.batches_flushed++;
    return SC_IO_OK;
}

static int validate(const sc_io_t *io, uint32_t shard, const sc_slice_loc_t *l, const void *dst, uint32_t reg_idx) {
    if (shard >= io->n_shards || !dst || l->logical_len == 0) return SC_IO_EINVAL;
    if ((l->aligned_off & (SC_SECTOR_SIZE - 1)) || (l->aligned_len & (SC_SECTOR_SIZE - 1)) ||
        ((uintptr_t)dst & (SC_SECTOR_SIZE - 1)) || l->aligned_len == 0) return SC_IO_EALIGN;
    if (l->file_off - l->aligned_off != l->head_pad ||
        (uint64_t)l->head_pad + l->logical_len > l->aligned_len) return SC_IO_EALIGN;
    if (l->file_off + l->logical_len > io->sizes[shard]) return SC_IO_EINVAL; /* payload past EOF */
    if (reg_idx != SC_IO_UNREGISTERED_BUF) {
        if (reg_idx >= io->n_reg) return SC_IO_EINVAL;
        const uint8_t *b = (const uint8_t *)io->reg[reg_idx].Address, *d = (const uint8_t *)dst;
        if (d < b || (uint64_t)(d - b) + l->aligned_len > io->reg[reg_idx].Length) return SC_IO_EINVAL;
    }
    return SC_IO_OK;
}

/* Reserve 1 op + n sub-SQEs; flushes/reaps internally when the rings are saturated. */
static int begin_op(sc_io_t *io, uint32_t n, uint64_t tag, uint32_t *out_op) {
    if (n == 0 || n > io->sub_cap || n > io->sq_size) return SC_IO_EINVAL;
    if (io->active_ops + io->done_n >= MAX_OPS || io->op_free_n == 0) return SC_IO_EBUSY;
    if (io->n_pend + n > io->sq_size && sc_io_flush(io) != SC_IO_OK) return SC_IO_ESYS;
    while (io->inflight_subs + n > io->sub_cap) {
        if (sc_io_flush(io) != SC_IO_OK) return SC_IO_ESYS;
        if (!reap(io, 1)) wait_some(io, 1, 1U);
    }
    uint32_t op = io->op_free[--io->op_free_n];
    io->ops[op] = (sc_op_t){ tag, n, SC_IO_OK };
    io->active_ops++;
    *out_op = op;
    return SC_IO_OK;
}

static int push_sub(sc_io_t *io, uint32_t op, uint32_t shard, const sc_slice_loc_t *l, void *dst, uint32_t reg_idx) {
    uint32_t  ri = (io->backend == SC_IO_BACKEND_IORING) ? io->shard_ring[shard] : 0U;
    uint32_t  si = io->sub_free[--io->sub_free_n];
    sc_sub_t *s  = &io->subs[si];
    s->dst = dst; s->off = l->aligned_off; s->len = l->aligned_len;
    s->need = (uint32_t)l->head_pad + l->logical_len; s->op = op; s->shard = shard; s->ring_idx = ri;
    io->inflight_subs++;
    if (io->backend == SC_IO_BACKEND_IORING) {
        sc_ring_ctx_t *r = &io->rings[ri];
        r->inflight_subs++;
        IORING_HANDLE_REF f;
        IORING_BUFFER_REF b;
        if (r->files_registered) { f.Kind = IORING_REF_REGISTERED; f.Handle.Index = io->shard_reg_idx[shard]; }
        else                     { f.Kind = IORING_REF_RAW;        f.Handle.Handle = io->files[shard]; }
        if (reg_idx != SC_IO_UNREGISTERED_BUF) {
            b.Kind = IORING_REF_REGISTERED;
            b.Buffer.IndexAndOffset.BufferIndex = reg_idx;
            b.Buffer.IndexAndOffset.Offset = (UINT32)((uint8_t *)dst - (uint8_t *)io->reg[reg_idx].Address);
        } else {
            b.Kind = IORING_REF_RAW;
            b.Buffer.Address = dst;
        }
        HRESULT hr = BuildIoRingReadFile(r->ring, f, b, s->len, s->off, (UINT_PTR)si + 1U, IOSQE_FLAGS_NONE);
        if (hr == IORING_E_SUBMISSION_QUEUE_FULL && sc_io_flush(io) == SC_IO_OK)
            hr = BuildIoRingReadFile(r->ring, f, b, s->len, s->off, (UINT_PTR)si + 1U, IOSQE_FLAGS_NONE);
        if (FAILED(hr)) { io->last_err = (int32_t)hr; complete_sub(io, si, false, 0); return SC_IO_ESYS; }
        r->n_pend++;
    }
    io->pend[io->n_pend++] = si;
    return SC_IO_OK;
}

int sc_io_submit_expert(sc_io_t *io, uint32_t shard_idx, const sc_slice_loc_t projs[SC_EXP_N_PROJS],
                        void *slot_buf, uint32_t reg_buf_idx, uint64_t user_tag) {
    if (!io || !projs || !slot_buf) return SC_IO_EINVAL;
    uint32_t seg[SC_EXP_N_PROJS], total = sc_io_expert_layout(projs, seg, NULL);
    for (uint32_t i = 0; i < SC_EXP_N_PROJS; ++i) {
        int rc = validate(io, shard_idx, &projs[i], (uint8_t *)slot_buf + seg[i], SC_IO_UNREGISTERED_BUF);
        if (rc) return rc;
    }
    if (reg_buf_idx != SC_IO_UNREGISTERED_BUF) {
        if (reg_buf_idx >= io->n_reg) return SC_IO_EINVAL;
        const uint8_t *b = (const uint8_t *)io->reg[reg_buf_idx].Address, *d = (const uint8_t *)slot_buf;
        if (d < b || (uint64_t)(d - b) + total > io->reg[reg_buf_idx].Length) return SC_IO_EINVAL;
    }
    uint32_t op;
    int rc = begin_op(io, SC_EXP_N_PROJS, user_tag, &op);
    if (rc) return rc;
    for (uint32_t i = 0; i < SC_EXP_N_PROJS; ++i) {
        rc = push_sub(io, op, shard_idx, &projs[i], (uint8_t *)slot_buf + seg[i], reg_buf_idx);
        if (rc) return abort_rest(io, op, SC_EXP_N_PROJS - 1 - i, rc);
    }
    return SC_IO_OK;
}

int sc_io_submit_expert_contig(sc_io_t *io, uint32_t shard_idx, uint64_t file_off, uint32_t total_len,
                               void *slot_buf, uint32_t reg_buf_idx, uint64_t user_tag) {
    if (!io || !slot_buf || total_len == 0U || (file_off & (SC_SECTOR_SIZE - 1ULL))) return SC_IO_EALIGN;
    sc_slice_loc_t loc;
    loc.file_off    = file_off;
    loc.aligned_off = file_off;
    loc.aligned_len = (uint32_t)((total_len + (SC_SECTOR_SIZE - 1ULL)) & ~(SC_SECTOR_SIZE - 1ULL));
    loc.logical_len = total_len;
    loc.head_pad    = 0U;
    loc.shard_id    = (uint8_t)shard_idx;
    loc.ggml_type   = 0U;
    int rc = validate(io, shard_idx, &loc, slot_buf, reg_buf_idx);
    if (rc) return rc;
    uint32_t op;
    rc = begin_op(io, 1U, user_tag, &op);
    if (rc) return rc;
    return push_sub(io, op, shard_idx, &loc, slot_buf, reg_buf_idx);
}

int sc_io_submit_ple_rows(sc_io_t *io, const sc_gguf_index_t *idx, const uint32_t *row_ids, uint32_t n_rows,
                          void *bounce_4k_buf, uint32_t reg_buf_idx, uint64_t user_tag) {
    if (!io || !idx || !row_ids || !bounce_4k_buf || n_rows == 0 || !idx->ple_table.present) return SC_IO_EINVAL;
    const sc_ple_table_t *t = &idx->ple_table;
    sc_slice_loc_t locs[MAX_SUBS];
    if (n_rows > io->sub_cap) return SC_IO_EINVAL;
    for (uint32_t i = 0; i < n_rows; ++i) {
        if ((uint64_t)row_ids[i] >= t->n_rows) return SC_IO_EINVAL;
        locs[i] = sc_make_slice_loc(t->file_off + (uint64_t)row_ids[i] * t->row_bytes, t->row_bytes, t->shard_id, t->ggml_type);
        int rc = validate(io, t->shard_id, &locs[i], (uint8_t *)bounce_4k_buf + (size_t)i * SC_IO_PLE_SLOT_BYTES, reg_buf_idx);
        if (rc) return rc;
    }
    uint32_t op;
    int rc = begin_op(io, n_rows, user_tag, &op);
    if (rc) return rc;
    for (uint32_t i = 0; i < n_rows; ++i) {
        rc = push_sub(io, op, t->shard_id, &locs[i], (uint8_t *)bounce_4k_buf + (size_t)i * SC_IO_PLE_SLOT_BYTES, reg_buf_idx);
        if (rc) return abort_rest(io, op, n_rows - 1 - i, rc);
    }
    return SC_IO_OK;
}

int sc_io_submit_slice(sc_io_t *io, const sc_slice_loc_t *loc, void *dst_4k_buf, uint32_t reg_buf_idx, uint64_t user_tag) {
    if (!io || !loc) return SC_IO_EINVAL;
    int rc = validate(io, loc->shard_id, loc, dst_4k_buf, reg_buf_idx);
    if (rc) return rc;
    uint32_t op;
    rc = begin_op(io, 1, user_tag, &op);
    if (rc) return rc;
    return push_sub(io, op, loc->shard_id, loc, dst_4k_buf, reg_buf_idx);
}

int sc_io_poll_completions_ex(sc_io_t *io, uint64_t *out_tags, int32_t *out_status,
                              uint32_t max_tags, uint32_t wait_min, uint32_t timeout_ms) {
    if (!io || !out_tags || max_tags == 0) return SC_IO_EINVAL;
    if (wait_min > max_tags) wait_min = max_tags;
    if (wait_min && sc_io_flush(io) != SC_IO_OK) return SC_IO_ESYS;
    if (wait_min && timeout_ms != 0U && io->backend == SC_IO_BACKEND_IORING) {
        LARGE_INTEGER qpf, q0, qn;
        QueryPerformanceFrequency(&qpf);
        QueryPerformanceCounter(&q0);
        int64_t spin_ticks = qpf.QuadPart * 150LL / 1000000LL;
        for (;;) {
            reap(io, 0);
            if (io->done_n >= wait_min || io->active_ops == 0) break;
            QueryPerformanceCounter(&qn);
            if (qn.QuadPart - q0.QuadPart >= spin_ticks) break;
            _mm_pause();
        }
    }
    ULONGLONG t0 = GetTickCount64();
    for (;;) {
        reap(io, 0);
        if (io->done_n >= wait_min || io->active_ops == 0) break;
        ULONGLONG el = GetTickCount64() - t0;
        if (timeout_ms != INFINITE && el >= timeout_ms) break;
        DWORD left = timeout_ms == INFINITE ? 100 : (DWORD)(timeout_ms - el);
        if (io->backend == SC_IO_BACKEND_IORING) {
            uint32_t need_ops = (wait_min > io->done_n) ? (wait_min - io->done_n) : 1U;
            wait_some(io, left, min_subs_for_ops(io, need_ops));
        } else {
            reap(io, left);
        }
    }
    uint32_t n = io->done_n < max_tags ? io->done_n : max_tags;
    for (uint32_t i = 0; i < n; ++i) {
        out_tags[i] = io->done_tag[io->done_head];
        if (out_status) out_status[i] = io->done_st[io->done_head];
        io->done_head = (io->done_head + 1) % MAX_OPS;
    }
    io->done_n -= n;
    return (int)n;
}

int sc_io_poll_completions(sc_io_t *io, uint64_t *out_tags, uint32_t max_tags, uint32_t wait_min) {
    return sc_io_poll_completions_ex(io, out_tags, NULL, max_tags, wait_min, INFINITE);
}

/* ---------------- setup ---------------- */

/* Submit queued control SQE (register files/buffers) and wait for its CQE. */
static HRESULT sync_register(sc_io_t *io, sc_ring_ctx_t *r) {
    r->reg_done = false;
    HRESULT hr = SubmitIoRing(r->ring, 0, 0, NULL);
    if (FAILED(hr)) return hr;
    for (int i = 0; i < 5000 && !r->reg_done; ++i) {
        reap_ring(io, r);
        if (!r->reg_done) SubmitIoRing(r->ring, 1, 1, NULL);
    }
    return r->reg_done ? r->reg_hr : HRESULT_FROM_WIN32(WAIT_TIMEOUT);
}

static void close_rings(sc_io_t *io) {
    for (uint32_t ri = 0U; ri < io->n_rings; ++ri) {
        if (io->rings[ri].ring)     { CloseIoRing(io->rings[ri].ring); io->rings[ri].ring = NULL; }
        if (io->rings[ri].cq_event) { CloseHandle(io->rings[ri].cq_event); io->rings[ri].cq_event = NULL; }
    }
    io->n_rings = 0U;
    io->has_cq_events = false;
}

static int init_one_ring(sc_io_t *io, sc_ring_ctx_t *r, const IORING_CAPABILITIES *caps, uint32_t sq, uint32_t cq) {
    static const IORING_VERSION vers[] = { IORING_VERSION_3, IORING_VERSION_2, IORING_VERSION_1 };
    IORING_CREATE_FLAGS fl = { IORING_CREATE_REQUIRED_FLAGS_NONE, IORING_CREATE_ADVISORY_FLAGS_NONE };
    HRESULT hr = E_FAIL;
    IORING_VERSION got_ver = IORING_VERSION_1;
    for (uint32_t i = 0; i < 3 && FAILED(hr); ++i) {
        if (vers[i] > caps->MaxVersion) continue;
        hr = CreateIoRing(vers[i], fl, sq, cq, &r->ring);
        if (SUCCEEDED(hr)) got_ver = vers[i];
    }
    if (FAILED(hr)) { r->ring = NULL; return -1; }
    if (io->ver == 0 || got_ver < io->ver) io->ver = got_ver;
    IORING_INFO info;
    if (SUCCEEDED(GetIoRingInfo(r->ring, &info))) { sq = info.SubmissionQueueSize; cq = info.CompletionQueueSize; }
    r->sq_size = sq;
    r->cq_size = cq;
    if (caps->FeatureFlags & IORING_FEATURE_SET_COMPLETION_EVENT) {
        r->cq_event = CreateEventW(NULL, FALSE, FALSE, NULL);
        if (r->cq_event && FAILED(SetIoRingCompletionEvent(r->ring, r->cq_event))) {
            CloseHandle(r->cq_event);
            r->cq_event = NULL;
        }
    }
    if (r->n_files > 0U && SUCCEEDED(BuildIoRingRegisterFileHandles(r->ring, r->n_files, r->reg_handles, UD_REGISTER)))
        r->files_registered = SUCCEEDED(sync_register(io, r));
    return 0;
}

static int init_ioring(sc_io_t *io, uint32_t sq, uint32_t cq) {
    IORING_CAPABILITIES caps;
    if (FAILED(QueryIoRingCapabilities(&caps))) return -1;
    io->um_emu = (caps.FeatureFlags & IORING_FEATURE_UM_EMULATION) != 0;
    if (sq > caps.MaxSubmissionQueueSize) sq = caps.MaxSubmissionQueueSize;
    if (cq > caps.MaxCompletionQueueSize) cq = caps.MaxCompletionQueueSize;
    io->ver = 0;

    /* P9-4: Group handles by distinct physical volume serial -> 1 independent HIORING per NVMe drive. */
    uint32_t n_vol = 0U;
    for (uint32_t i = 0U; i < io->n_shards; ++i) {
        DWORD serial = 0U;
        BY_HANDLE_FILE_INFORMATION bhfi;
        if (GetFileInformationByHandle(io->files[i], &bhfi)) serial = bhfi.dwVolumeSerialNumber;
        uint32_t vi = UINT32_MAX;
        if (serial != 0U) {
            for (uint32_t k = 0U; k < n_vol; ++k) {
                if (io->rings[k].vol_serial == serial) { vi = k; break; }
            }
        }
        if (vi == UINT32_MAX) {
            if (n_vol < MAX_RINGS) {
                vi = n_vol++;
                memset(&io->rings[vi], 0, sizeof(io->rings[vi]));
                io->rings[vi].vol_serial = serial;
            } else {
                vi = 0U;
            }
        }
        sc_ring_ctx_t *r = &io->rings[vi];
        io->shard_ring[i]    = vi;
        io->shard_reg_idx[i] = r->n_files;
        r->reg_handles[r->n_files++] = io->files[i];
    }
    io->n_rings = n_vol;

    bool multi_ok = true;
    for (uint32_t ri = 0U; ri < io->n_rings; ++ri) {
        if (init_one_ring(io, &io->rings[ri], &caps, sq, cq) != 0) {
            multi_ok = false;
            break;
        }
    }
    if (!multi_ok) {
        close_rings(io);
        if (n_vol <= 1U) return -1;
        /* Fallback cleanly to 1 shared ring across all shards. */
        memset(&io->rings[0], 0, sizeof(io->rings[0]));
        io->ver = 0;
        io->n_rings = 1U;
        for (uint32_t i = 0U; i < io->n_shards; ++i) {
            io->shard_ring[i]    = 0U;
            io->shard_reg_idx[i] = i;
            io->rings[0].reg_handles[io->rings[0].n_files++] = io->files[i];
        }
        if (init_one_ring(io, &io->rings[0], &caps, sq, cq) != 0) {
            close_rings(io);
            return -1;
        }
    }

    uint32_t min_sq = io->rings[0].sq_size, min_cq = io->rings[0].cq_size;
    bool all_ev = true;
    for (uint32_t ri = 0U; ri < io->n_rings; ++ri) {
        if (io->rings[ri].sq_size < min_sq) min_sq = io->rings[ri].sq_size;
        if (io->rings[ri].cq_size < min_cq) min_cq = io->rings[ri].cq_size;
        if (!io->rings[ri].cq_event) all_ev = false;
    }
    io->sq_size = min_sq;
    io->cq_size = min_cq;
    io->sub_cap = min_cq < MAX_SUBS ? min_cq : MAX_SUBS;
    io->has_cq_events = all_ev;
    io->backend = SC_IO_BACKEND_IORING;
    if (io->n_rings > 1U) {
        fprintf(stderr, "[io] dual-volume IoRing: %u independent rings across %u handles\n",
                io->n_rings, io->n_shards);
    }
    return 0;
}

static bool try_set_io_prio_high(HANDLE h) {
    /* Try kernel IoPriorityHigh (3) via NtSetInformationFile(FileIoPriorityHintInformation=43).
     * Requires SeIncreaseBasePriorityPrivilege on Windows; silently falls back to Normal if denied. */
    typedef struct { LONG_PTR Status; ULONG_PTR Information; } sc_iosb_t;
    typedef LONG (NTAPI *sc_nt_set_info_file_fn)(HANDLE, sc_iosb_t *, PVOID, ULONG, ULONG);
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    if (ntdll) {
        FARPROC proc = GetProcAddress(ntdll, "NtSetInformationFile");
        if (proc) {
            sc_nt_set_info_file_fn fn = NULL;
            memcpy(&fn, &proc, sizeof(fn));
            sc_iosb_t iosb = { 0, 0 };
            ULONG hint = 3U; /* IoPriorityHigh */
            if (fn(h, &iosb, &hint, sizeof(hint), 43U) >= 0) {
                return true;
            }
        }
    }
    FILE_IO_PRIORITY_HINT_INFO prio;
    prio.PriorityHint = IoPriorityHintNormal;
    (void)SetFileInformationByHandle(h, FileIoPriorityHintInfo, &prio, sizeof(prio));
    return false;
}

static void try_enable_bypass_io(HANDLE h, uint32_t *n_active, uint32_t *n_vetoed,
                                 wchar_t *veto_drv, size_t veto_cap) {
#ifdef FSCTL_MANAGE_BYPASS_IO
    FS_BPIO_INPUT  in;
    FS_BPIO_OUTPUT out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.Operation = FS_BPIO_OP_ENABLE;
    in.InFlags   = FSBPIO_INFL_None;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    DWORD bytes = 0;
    BOOL ok = DeviceIoControl(h, FSCTL_MANAGE_BYPASS_IO, &in, sizeof(in), &out, sizeof(out),
                              &bytes, ov.hEvent ? &ov : NULL);
    if (!ok && GetLastError() == ERROR_IO_PENDING && ov.hEvent) {
        ok = GetOverlappedResult(h, &ov, &bytes, TRUE);
    }
    if (ov.hEvent) CloseHandle(ov.hEvent);
    if (ok && out.Enable.OpStatus == 0U) {
        (*n_active)++;
    } else {
        (*n_vetoed)++;
        if (veto_drv && veto_drv[0] == L'\0' && out.Enable.FailingDriverNameLen > 0U) {
            size_t n = (size_t)out.Enable.FailingDriverNameLen;
            if (n > 32U) n = 32U;
            if (n >= veto_cap) n = veto_cap - 1U;
            memcpy(veto_drv, out.Enable.FailingDriverName, n * sizeof(wchar_t));
            veto_drv[n] = L'\0';
        }
    }
#else
    (void)h; (void)n_active; (void)n_vetoed; (void)veto_drv; (void)veto_cap;
#endif
}

int sc_io_open_shards(sc_io_t **out_io, const char *const *paths, uint32_t n_paths,
                      const sc_io_opts_t *opts, char *err_buf, size_t err_cap) {
    if (!out_io || !paths || n_paths == 0U || n_paths > SC_MAX_SHARDS || !paths[0]) {
        set_err(err_buf, err_cap, "invalid arguments", 0);
        return SC_IO_EINVAL;
    }
    *out_io = NULL;
    sc_io_t *io = (sc_io_t *)calloc(1, sizeof(sc_io_t));
    if (!io) { set_err(err_buf, err_cap, "out of memory", 0); return SC_IO_ESYS; }
    uint32_t bpio_active = 0U, bpio_vetoed = 0U, prio_ok = 0U;
    wchar_t  bpio_veto_drv[64] = { 0 };
    for (uint32_t i = 0; i < n_paths && paths[i]; ++i) {
        HANDLE h = CreateFileA(paths[i], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
        LARGE_INTEGER sz;
        if (h == INVALID_HANDLE_VALUE || !GetFileSizeEx(h, &sz)) {
            set_err(err_buf, err_cap, "CreateFileA(NO_BUFFERING|OVERLAPPED) failed", GetLastError());
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            sc_io_close(io);
            return SC_IO_EOPEN;
        }
        if (try_set_io_prio_high(h)) prio_ok++;
        try_enable_bypass_io(h, &bpio_active, &bpio_vetoed, bpio_veto_drv, 64U);
        io->files[i] = h;
        io->sizes[i] = (uint64_t)sz.QuadPart;
        io->n_shards = i + 1;
    }
    {
        static bool prio_logged = false;
        if (!prio_logged) {
            prio_logged = true;
            fprintf(stderr, "[io] IoPriorityHintHigh: %u/%u handles active\n", prio_ok, io->n_shards);
        }
    }
    if (bpio_active > 0U || bpio_vetoed > 0U) {
        static bool bpio_logged = false;
        if (!bpio_logged) {
            bpio_logged = true;
            if (bpio_vetoed > 0U && bpio_veto_drv[0] != L'\0') {
                fprintf(stderr, "[io] BypassIO: %u/%u handles active (vetoed by %ls)\n",
                        bpio_active, io->n_shards, bpio_veto_drv);
            } else {
                fprintf(stderr, "[io] BypassIO: %u/%u handles active\n", bpio_active, io->n_shards);
            }
        }
    }
    for (uint32_t i = 0; i < MAX_SUBS; ++i) io->sub_free[i] = MAX_SUBS - 1 - i;
    for (uint32_t i = 0; i < MAX_OPS; ++i)  io->op_free[i]  = MAX_OPS - 1 - i;
    io->sub_free_n = MAX_SUBS;
    io->op_free_n  = MAX_OPS;

    uint32_t sq = opts && opts->sq_entries ? opts->sq_entries : 256;
    uint32_t cq = opts && opts->cq_entries ? opts->cq_entries : 512;
    if (!(opts && opts->force_fallback) && init_ioring(io, sq, cq) == 0) { *out_io = io; return SC_IO_OK; }

    io->iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, NULL, 0, 1);
    for (uint32_t i = 0; io->iocp && i < io->n_shards; ++i)
        if (!CreateIoCompletionPort(io->files[i], io->iocp, (ULONG_PTR)i, 1)) { CloseHandle(io->iocp); io->iocp = NULL; }
    if (!io->iocp) {
        set_err(err_buf, err_cap, "IOCP fallback init failed", GetLastError());
        sc_io_close(io);
        return SC_IO_ESYS;
    }
    io->backend = SC_IO_BACKEND_OVERLAPPED;
    io->sq_size = io->sub_cap = MAX_SUBS;
    *out_io = io;
    return SC_IO_OK;
}

int sc_io_open(sc_io_t **out_io, const char *shard1_path, const char *shard2_path,
               const sc_io_opts_t *opts, char *err_buf, size_t err_cap) {
    const char *paths[2] = { shard1_path, shard2_path };
    return sc_io_open_shards(out_io, paths, shard2_path ? 2U : 1U, opts, err_buf, err_cap);
}

int sc_io_register_buffers(sc_io_t *io, void *const *addrs, const uint32_t *lens, uint32_t count) {
    if (!io || !addrs || !lens || count > SC_IO_MAX_REG_BUFS) return SC_IO_EINVAL;
    if (io->inflight_subs) return SC_IO_EBUSY; /* re-registration only when idle */
    for (uint32_t i = 0; i < count; ++i) {
        if (((uintptr_t)addrs[i] & (SC_SECTOR_SIZE - 1)) || (lens[i] & (SC_SECTOR_SIZE - 1)) || !lens[i]) return SC_IO_EALIGN;
        io->reg[i].Address = addrs[i];
        io->reg[i].Length  = lens[i];
    }
    io->n_reg = count;
    if (io->backend != SC_IO_BACKEND_IORING) return SC_IO_OK;
    for (uint32_t ri = 0U; ri < io->n_rings; ++ri) {
        HRESULT hr = BuildIoRingRegisterBuffers(io->rings[ri].ring, count, io->reg, UD_REGISTER);
        if (SUCCEEDED(hr)) hr = sync_register(io, &io->rings[ri]);
        if (FAILED(hr)) { io->last_err = (int32_t)hr; io->n_reg = 0; return SC_IO_ESYS; }
    }
    return SC_IO_OK;
}

void sc_io_close(sc_io_t *io) {
    if (!io) return;
    sc_io_flush(io);
    for (int i = 0; i < 10000 && io->active_ops; ++i) {
        if (!reap(io, 1)) wait_some(io, 1, 1U);
    }
    close_rings(io);
    if (io->iocp)     CloseHandle(io->iocp);
    for (uint32_t i = 0; i < SC_MAX_SHARDS; ++i)
        if (io->files[i] && io->files[i] != INVALID_HANDLE_VALUE) CloseHandle(io->files[i]);
    free(io);
}

void sc_io_get_info(const sc_io_t *io, sc_io_info_t *o) {
    if (!io || !o) return;
    memset(o, 0, sizeof(*o));
    o->backend = io->backend;
    o->ioring_version = io->backend == SC_IO_BACKEND_IORING ? (uint32_t)io->ver : 0;
    o->sq_size = io->sq_size;
    o->cq_size = io->cq_size;
    o->n_shards = io->n_shards;
    o->n_reg_bufs = io->n_reg;
    o->has_completion_event = io->has_cq_events;
    o->is_um_emulated = io->um_emu;
    for (uint32_t i = 0; i < SC_MAX_SHARDS; ++i) o->shard_sizes[i] = io->sizes[i];
}

void sc_io_get_stats(const sc_io_t *io, sc_io_stats_t *o) { if (io && o) *o = io->st; }
int32_t sc_io_last_error(const sc_io_t *io) { return io ? io->last_err : 0; }

void *sc_io_alloc_4k(size_t bytes) {
    return bytes ? VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : NULL;
}

void sc_io_free_4k(void *ptr) {
    if (ptr) VirtualFree(ptr, 0, MEM_RELEASE);
}
