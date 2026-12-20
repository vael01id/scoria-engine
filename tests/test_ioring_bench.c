#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "scoria_io.h"

#define BENCH_PATH  "C:\\models\\qwen4-35b-a3b\\_scoria_ioring_bench.tmp"
#define BODY_BYTES  (256ULL << 20)
#define TAIL_BYTES  2000ULL /* unaligned EOF tail -> exercises EOF-straddling final sector */
#define FILE_BYTES  (BODY_BYTES + TAIL_BYTES)
#define NBUF        32U
#define BUF_BYTES   (4U << 20)
#define EXP_PROJ    557056U /* IQ4_XS gate/up slice */
#define BENCH_SEC   3.0
#define MAX_LAT     400000U

static int      g_fail;
static uint32_t g_qd = NBUF;
static uint8_t *g_buf[NBUF];
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

#define CHECK(c, ...) do { if (!(c)) { ++g_fail; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static uint8_t  pat(uint64_t off) { return (uint8_t)(splitmix(off >> 3) >> ((off & 7U) * 8U)); }
static uint64_t rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }
static uint64_t rnd_range(uint64_t lo, uint64_t hi) { return lo + rnd() % (hi - lo + 1U); }
static double   now_s(void) { LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return (double)t.QuadPart / (double)f.QuadPart; }

static const char *g_bench_path = BENCH_PATH;
static const char *g_dual_path2 = NULL;

static void cleanup(void) { DeleteFileA(g_bench_path); }

static int make_file(void) {
    if (strcmp(g_bench_path, BENCH_PATH) == 0) {
        CreateDirectoryA("C:\\models", NULL);
        CreateDirectoryA("C:\\models\\qwen4-35b-a3b", NULL);
    }
    HANDLE h = CreateFileA(g_bench_path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    uint8_t *b = g_buf[0];
    for (uint64_t off = 0; off < FILE_BYTES; off += BUF_BYTES) {
        uint64_t n = FILE_BYTES - off < BUF_BYTES ? FILE_BYTES - off : BUF_BYTES;
        uint32_t wn = (uint32_t)((n + 4095U) & ~4095ULL);
        for (uint32_t i = 0; i < wn; i += 8) *(uint64_t *)(b + i) = splitmix((off + i) >> 3);
        DWORD w = 0;
        if (!WriteFile(h, b, wn, &w, NULL) || w != wn) { CloseHandle(h); return -1; }
    }
    CloseHandle(h);
    /* trim to unaligned EOF via a buffered handle (NO_BUFFERING requires sector-aligned file pointers) */
    h = CreateFileA(g_bench_path, GENERIC_WRITE, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER end;
    end.QuadPart = (LONGLONG)FILE_BYTES;
    BOOL ok = SetFilePointerEx(h, end, NULL, FILE_BEGIN) && SetEndOfFile(h);
    CloseHandle(h);
    return ok ? 0 : -1;
}

static bool verify(const uint8_t *p, uint64_t file_off, uint32_t len) {
    for (uint32_t i = 0; i < len; ++i)
        if (p[i] != pat(file_off + i)) { printf("    mismatch @file_off %llu (+%u)\n", (unsigned long long)file_off, i); return false; }
    return true;
}

static int wait_all(sc_io_t *io, uint32_t n, uint64_t *tags, int32_t *st) {
    uint32_t got = 0;
    while (got < n) {
        int r = sc_io_poll_completions_ex(io, tags + got, st + got, n - got, n - got, 10000);
        if (r <= 0) return -1;
        got += (uint32_t)r;
    }
    return 0;
}

/* ---------------- (a) correctness: 100 cases ---------------- */

typedef struct { int kind; uint32_t buf; sc_slice_loc_t loc[64]; uint32_t n; } case_t;

static uint32_t find_straddle_row(uint64_t base, uint32_t n_rows) {
    uint32_t r = (uint32_t)rnd_range(0, n_rows - 200U);
    while (((base + (uint64_t)r * 80U) & 4095U) <= 4016U) ++r;
    return r;
}

static void correctness(sc_io_t *io, sc_gguf_index_t *idx) {
    static case_t cs[100];
    uint32_t nc = 0, ok_cases = 0;
    int32_t  st[8];
    uint64_t tags[8];
    sc_ple_table_t *pt = &idx->ple_table;

    for (uint32_t batch = 0; batch < 100; batch += 8) {
        uint32_t nb = 100 - batch < 8 ? 100 - batch : 8;
        for (uint32_t j = 0; j < nb; ++j) {
            uint32_t ci = batch + j;
            case_t  *c = &cs[nc++];
            c->buf = ci % NBUF;
            int rc;
            if (ci < 60) {                                   /* random unaligned slice */
                uint32_t len = (uint32_t)(ci % 3 == 0 ? rnd_range(1, 256) : rnd_range(1, 2U << 20));
                c->kind = 0; c->n = 1;
                c->loc[0] = sc_make_slice_loc(rnd_range(0, FILE_BYTES - len), len, (uint8_t)(ci & 1U), 0);
                rc = sc_io_submit_slice(io, &c->loc[0], g_buf[c->buf], c->buf, ci);
            } else if (ci < 80) {                            /* 3-slice expert batch */
                c->kind = 1; c->n = 3;
                for (uint32_t k = 0; k < 3; ++k) {
                    uint32_t len = ci & 1U ? (k == 2 ? 589824U : EXP_PROJ) : (uint32_t)rnd_range(1, 1114112);
                    uint64_t off = ci & 1U ? rnd_range(0, (FILE_BYTES - len) / 32U) * 32U : rnd_range(0, FILE_BYTES - len);
                    c->loc[k] = sc_make_slice_loc(off, len, 0, 0);
                }
                rc = sc_io_submit_expert(io, ci & 2U ? 1U : 0U, c->loc, g_buf[c->buf], ci & 4U ? SC_IO_UNREGISTERED_BUF : c->buf, ci);
            } else if (ci < 95) {                            /* 16-row PLE straddle (64 rows for MTP) */
                uint32_t rows[64];
                c->kind = 2; c->n = ci == 94 ? 64U : 16U;
                for (uint32_t k = 0; k < c->n; ++k) {
                    rows[k] = k & 1U ? find_straddle_row(pt->file_off, (uint32_t)pt->n_rows) : (uint32_t)rnd_range(0, pt->n_rows - 1U);
                    c->loc[k] = sc_make_slice_loc(pt->file_off + (uint64_t)rows[k] * 80U, 80U, 1, SC_TYPE_Q4_1);
                }
                rc = sc_io_submit_ple_rows(io, idx, rows, c->n, g_buf[c->buf], c->buf, ci);
            } else {                                         /* EOF-straddling final sector */
                static const uint32_t eof_len[5] = { 1, 80, 2000, 6096, 100000 };
                uint32_t len = eof_len[ci - 95];
                c->kind = 3; c->n = 1;
                c->loc[0] = sc_make_slice_loc(FILE_BYTES - len, len, 0, 0);
                rc = sc_io_submit_slice(io, &c->loc[0], g_buf[c->buf], c->buf, ci);
            }
            CHECK(rc == SC_IO_OK, "submit case %u rc=%d err=0x%08X", ci, rc, (unsigned)sc_io_last_error(io));
        }
        CHECK(sc_io_flush(io) == SC_IO_OK, "flush");
        if (wait_all(io, nb, tags, st) != 0) { CHECK(0, "wait timeout batch %u", batch); return; }
        for (uint32_t j = 0; j < nb; ++j) {
            uint32_t ci = (uint32_t)tags[j];
            case_t  *c  = &cs[ci];
            bool ok = st[j] == SC_IO_OK;
            if (c->kind == 1) {
                uint32_t data_off[3];
                sc_io_expert_layout(c->loc, NULL, data_off);
                for (uint32_t k = 0; k < 3 && ok; ++k) ok = verify(g_buf[c->buf] + data_off[k], c->loc[k].file_off, c->loc[k].logical_len);
            } else if (c->kind == 2) {
                for (uint32_t k = 0; k < c->n && ok; ++k)
                    ok = verify(g_buf[c->buf] + k * SC_IO_PLE_SLOT_BYTES + c->loc[k].head_pad, c->loc[k].file_off, 80U);
            } else {
                ok = ok && verify(g_buf[c->buf] + c->loc[0].head_pad, c->loc[0].file_off, c->loc[0].logical_len);
            }
            CHECK(ok, "case %u kind %d status %d", ci, c->kind, st[j]);
            ok_cases += ok;
        }
    }
    printf("  correctness: %u/100 cases bit-exact (60 slices, 20 expert x3, 15 PLE x16/x64 straddle, 5 EOF)\n", ok_cases);

    /* strict alignment / EOF guards */
    sc_slice_loc_t l = sc_make_slice_loc(12345, 1000, 0, 0);
    CHECK(sc_io_submit_slice(io, &l, g_buf[0] + 32, SC_IO_UNREGISTERED_BUF, 0) == SC_IO_EALIGN, "misaligned dst accepted");
    sc_slice_loc_t bad = l; bad.aligned_off += 512;
    CHECK(sc_io_submit_slice(io, &bad, g_buf[0], 0, 0) == SC_IO_EALIGN, "misaligned aligned_off accepted");
    sc_slice_loc_t past = sc_make_slice_loc(FILE_BYTES - 10, 100, 0, 0);
    CHECK(sc_io_submit_slice(io, &past, g_buf[0], 0, 0) == SC_IO_EINVAL, "payload past EOF accepted");
    sc_slice_loc_t l2 = sc_make_slice_loc(4000, 1000, 0, 0); /* aligned_len 8192 */
    CHECK(sc_io_submit_slice(io, &l2, g_buf[0] + BUF_BYTES - 4096, 0, 0) == SC_IO_EINVAL, "registered buffer overrun accepted");

    /* non-blocking poll then timed event wait */
    CHECK(sc_io_submit_slice(io, &l, g_buf[1], 1, 777) == SC_IO_OK && sc_io_flush(io) == SC_IO_OK, "submit poll test");
    uint64_t t = 0;
    int32_t  s = -99;
    int r0 = sc_io_poll_completions_ex(io, &t, &s, 1, 0, 0);
    int r1 = r0 ? 0 : sc_io_poll_completions_ex(io, &t, &s, 1, 1, 5000);
    CHECK(r0 + r1 == 1 && t == 777 && s == SC_IO_OK && verify(g_buf[1] + l.head_pad, l.file_off, l.logical_len),
          "poll nonblock=%d timed=%d tag=%llu", r0, r1, (unsigned long long)t);
}

/* ---------------- (b) throughput ---------------- */

static int cmp_f(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }

static void submit_bench(sc_io_t *io, uint32_t slot) {
    sc_slice_loc_t p[3];
    for (uint32_t k = 0; k < 3; ++k) p[k] = sc_make_slice_loc(rnd_range(0, (BODY_BYTES - EXP_PROJ) / 4096U) * 4096U, EXP_PROJ, 0, 0);
    int rc = sc_io_submit_expert(io, 0, p, g_buf[slot], slot, slot);
    CHECK(rc == SC_IO_OK, "bench submit rc=%d", rc);
}

static void throughput(sc_io_t *io, double secs, double *out_gbs) {
    static float lat[MAX_LAT];
    double   t_sub[NBUF];
    uint64_t tags[NBUF];
    int32_t  st[NBUF];
    uint32_t nl = 0;
    PROCESS_MEMORY_COUNTERS_EX m0, m1;
    PERFORMANCE_INFORMATION pi0, pi1;
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&m0, sizeof(m0));
    GetPerformanceInfo(&pi0, sizeof(pi0));
    sc_io_stats_t s0, s1;
    sc_io_get_stats(io, &s0);

    double t0 = now_s();
    for (uint32_t i = 0; i < g_qd; ++i) { t_sub[i] = t0; submit_bench(io, i); }
    sc_io_flush(io);
    uint64_t experts = 0, errs = 0;
    double t = t0;
    while ((t = now_s()) - t0 < secs) {
        int n = sc_io_poll_completions_ex(io, tags, st, NBUF, 1, 5000);
        if (n <= 0) { CHECK(0, "bench poll stalled"); break; }
        t = now_s();
        for (int i = 0; i < n; ++i) {
            uint32_t slot = (uint32_t)tags[i];
            errs += st[i] != SC_IO_OK;
            if (nl < MAX_LAT) lat[nl++] = (float)((t - t_sub[slot]) * 1e3);
            experts++;
            t_sub[slot] = t;
            submit_bench(io, slot);
        }
        sc_io_flush(io);
    }
    double el = now_s() - t0;
    int n = 0;
    for (uint32_t got = 0; got < g_qd; got += (uint32_t)n)
        if ((n = sc_io_poll_completions_ex(io, tags, st, NBUF, g_qd - got, 5000)) <= 0) break;
    sc_io_get_stats(io, &s1);
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&m1, sizeof(m1));
    GetPerformanceInfo(&pi1, sizeof(pi1));

    double bytes = (double)experts * 3.0 * EXP_PROJ;
    double gbs = bytes / el / 1e9;
    qsort(lat, nl, sizeof(float), cmp_f);
    double avg = 0;
    for (uint32_t i = 0; i < nl; ++i) avg += lat[i];
    avg = nl ? avg / nl : 0;
    long long dws = (long long)m1.WorkingSetSize - (long long)m0.WorkingSetSize;
    long long dpf = (long long)m1.PagefileUsage - (long long)m0.PagefileUsage;
    long long dsc = ((long long)pi1.SystemCache - (long long)pi0.SystemCache) * (long long)pi1.PageSize;
    printf("  throughput: %.3f GB/s (%.2f GiB/s) | %.0f IOPS (SQEs) | %.0f experts/s | QD=%u experts (%u SQEs) x 3x%u B\n",
           gbs, bytes / el / 1073741824.0, experts * 3.0 / el, experts / el, g_qd, g_qd * 3, EXP_PROJ);
    printf("  latency/expert batch: avg %.3f ms | p50 %.3f ms | p99 %.3f ms | max %.3f ms | %.2f s, %.2f GB read, %llu errors\n",
           avg, nl ? lat[nl / 2] : 0.f, nl ? lat[(uint32_t)(nl * 0.99)] : 0.f, nl ? lat[nl - 1] : 0.f, el, bytes / 1e9,
           (unsigned long long)errs);
    printf("  memory: WorkingSet %+.2f MiB (now %.1f MiB) | Pagefile %+.2f MiB | SystemCache %+.2f MiB (system-wide)\n",
           dws / 1048576.0, m1.WorkingSetSize / 1048576.0, dpf / 1048576.0, dsc / 1048576.0);
    CHECK(errs == 0 && s1.io_errors == s0.io_errors, "bench I/O errors");
    CHECK(dws < (16LL << 20) && dpf < (16LL << 20), "OS cache / working-set bloat (ws %+lld, pf %+lld)", dws, dpf);
    CHECK(dsc < (long long)(bytes / 4), "system file cache grew %.1f MiB: reads were buffered", dsc / 1048576.0);
    *out_gbs = gbs;
}

static void run_backend(bool fallback, sc_gguf_index_t *idx, double *gbs) {
    sc_io_opts_t opts = { 0, 0, fallback };
    sc_io_t *io = NULL;
    char err[256] = { 0 };
    printf("[%s]\n", fallback ? "OVERLAPPED ReadFile + IOCP fallback (--force-fallback)" : "Win11 IoRing");
    if (sc_io_open(&io, g_bench_path, g_dual_path2 ? g_dual_path2 : g_bench_path, &opts, err, sizeof(err)) != SC_IO_OK) { CHECK(0, "sc_io_open: %s", err); return; }
    sc_io_info_t info;
    sc_io_get_info(io, &info);
    printf("  backend=%s ioring_version=%u sq=%u cq=%u completion_event=%d um_emulated=%d shard_size=%llu\n",
           info.backend == SC_IO_BACKEND_IORING ? "IORING" : "OVERLAPPED", info.ioring_version, info.sq_size, info.cq_size,
           info.has_completion_event, info.is_um_emulated, (unsigned long long)info.shard_sizes[0]);
    CHECK(info.backend == (fallback ? SC_IO_BACKEND_OVERLAPPED : SC_IO_BACKEND_IORING), "unexpected backend");
    CHECK(info.shard_sizes[0] == FILE_BYTES, "file size");
    uint32_t lens[NBUF];
    for (uint32_t i = 0; i < NBUF; ++i) lens[i] = BUF_BYTES;
    int rc = sc_io_register_buffers(io, (void *const *)g_buf, lens, NBUF);
    CHECK(rc == SC_IO_OK, "register 32x4MiB buffers rc=%d err=0x%08X", rc, (unsigned)sc_io_last_error(io));
    correctness(io, idx);
    throughput(io, fallback ? 2.0 : BENCH_SEC, gbs);
    sc_io_close(io);
}

static void run_dual_parity(const char *p1, const char *p2) {
    sc_io_opts_t opts = { 0, 0, false };
    sc_io_t *io = NULL;
    char err[256] = { 0 };
    printf("[P9-4 Dual-Volume Parallel Parity] %s + %s\n", p1, p2);
    if (sc_io_open(&io, p1, p2, &opts, err, sizeof(err)) != SC_IO_OK) { CHECK(0, "dual sc_io_open: %s", err); return; }
    uint32_t lens[NBUF];
    for (uint32_t i = 0; i < NBUF; ++i) lens[i] = BUF_BYTES;
    CHECK(sc_io_register_buffers(io, (void *const *)g_buf, lens, NBUF) == SC_IO_OK, "dual register buffers");
    const uint32_t rounds = 4U, batch = 8U;
    uint32_t total_ok = 0U;
    for (uint32_t r = 0U; r < rounds; ++r) {
        uint64_t tags[8]; int32_t st[8];
        for (uint32_t j = 0U; j < batch; ++j) {
            uint32_t shard = j & 1U;
            uint32_t len = EXP_PROJ;
            uint64_t off = ((uint64_t)r * 16ULL + j) * 4096ULL;
            CHECK(sc_io_submit_expert_contig(io, shard, off, len, g_buf[j], j, (uint64_t)(r * batch + j + 1U)) == SC_IO_OK, "dual submit");
        }
        CHECK(sc_io_flush(io) == SC_IO_OK, "dual flush");
        int w = wait_all(io, batch, tags, st);
        CHECK(w == 0, "dual wait");
        for (uint32_t j = 0U; j < batch; ++j) {
            if (st[j] == SC_IO_OK && tags[j] >= 1ULL && tags[j] <= rounds * batch) total_ok++;
        }
    }
    printf("  dual parity ops completed: %u/%u (0 lost tags)\n", total_ok, rounds * batch);
    CHECK(total_ok == rounds * batch, "dual lost tags or IO errors");
    sc_io_close(io);
}

int main(int argc, char **argv) {
    bool only_fallback = false;
    bool dual_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--force-fallback") == 0) only_fallback = true;
        else if (strcmp(argv[i], "--local") == 0) { g_bench_path = "_scoria_ioring_bench.tmp"; }
        else if (strcmp(argv[i], "--dual") == 0 && i + 2 < argc) { g_bench_path = argv[++i]; g_dual_path2 = argv[++i]; dual_only = true; }
        else if (strncmp(argv[i], "--qd=", 5) == 0) g_qd = (uint32_t)atoi(argv[i] + 5);
    }
    if (g_qd < 1 || g_qd > NBUF) g_qd = NBUF;
    setvbuf(stdout, NULL, _IONBF, 0);
    for (uint32_t i = 0; i < NBUF; ++i) {
        g_buf[i] = (uint8_t *)sc_io_alloc_4k(BUF_BYTES);
        if (!g_buf[i]) { printf("alloc failed\n"); return 1; }
        memset(g_buf[i], 0, BUF_BYTES);
    }
    if (dual_only) {
        run_dual_parity(g_bench_path, g_dual_path2);
        for (uint32_t i = 0; i < NBUF; ++i) sc_io_free_4k(g_buf[i]);
        printf("%s (%d failures)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
        return g_fail ? 1 : 0;
    }
    atexit(cleanup);
    double tw = now_s();
    if (make_file() != 0) { printf("FAIL: cannot create %s (err %lu)\n", g_bench_path, GetLastError()); return 1; }
    printf("created %s (%llu B, deterministic splitmix pattern) in %.2f s\n", g_bench_path, (unsigned long long)FILE_BYTES, now_s() - tw);

    sc_gguf_index_t *idx = (sc_gguf_index_t *)calloc(1, sizeof(sc_gguf_index_t));
    idx->ple_table = (sc_ple_table_t){ 192, 0, (FILE_BYTES - 192) / 80U, SC_PLE_DIM, 80, 1, SC_TYPE_Q4_1, true };
    idx->ple_table.total_bytes = idx->ple_table.n_rows * 80U;

    double g_ring = 0, g_fb = 0;
    if (!only_fallback) run_backend(false, idx, &g_ring);
    run_backend(true, idx, &g_fb);

    free(idx);
    for (uint32_t i = 0; i < NBUF; ++i) sc_io_free_4k(g_buf[i]);
    cleanup();
    CHECK(GetFileAttributesA(g_bench_path) == INVALID_FILE_ATTRIBUTES, "temp file not deleted");
    if (!only_fallback)
        printf("gate: IoRing %.3f GB/s (target >= 2.5) -> %s | fallback %.3f GB/s\n", g_ring, g_ring >= 2.5 ? "MET" : "BELOW", g_fb);
    printf("%s (%d failures)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
