#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "scoria_vk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t src_bda;
    uint64_t dst_bda;
    uint32_t n_vec4;
    uint32_t stride;
} bench_push_t;

static double qpc_sec(void) {
    static LARGE_INTEGER freq;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static uint32_t fill_pattern(void *ptr, uint64_t bytes) {
    uint32_t *p = (uint32_t *)ptr;
    uint64_t  n = bytes / 4ULL;
    uint32_t  x = 0x13579BDFu;
    uint32_t  xor_all = 0;
    for (uint64_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        p[i] = x;
        xor_all ^= x;
    }
    return xor_all;
}

static bool run_read_bench(
    sc_vk_ctx_t            *ctx,
    const sc_vk_pipeline_t *pipe,
    const sc_vk_slab_t     *src_slab,
    const sc_vk_slab_t     *out_slab,
    uint64_t                bytes,
    uint32_t                expected_xor,
    int                     iters,
    double                 *out_med_gbps,
    double                 *out_max_gbps,
    bool                   *out_checksum_ok
) {
    const uint32_t n_wg = 512U;
    const uint32_t sg_per_wg = (pipe->subgroup_size == 64U) ? 4U : 8U;
    const uint32_t out_slots = n_wg * sg_per_wg;

    VkQueryPool qp = VK_NULL_HANDLE;
    if (!sc_vk_ts_pool_create(ctx, 2, &qp)) return false;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!sc_vk_cmd_alloc_one(ctx, false, &cmd)) {
        sc_vk_ts_pool_destroy(ctx, qp);
        return false;
    }

    bench_push_t pc = {
        .src_bda = src_slab->bda,
        .dst_bda = out_slab->bda,
        .n_vec4  = (uint32_t)(bytes / 16ULL),
        .stride  = 0
    };

    double gbps[32];
    if (iters > 32) iters = 32;
    bool checksum_ok = true;

    /* 2 warmup + iters measured */
    for (int it = -2; it < iters; ++it) {
        vkResetCommandBuffer(cmd, 0);
        sc_vk_cmd_begin_one_time(cmd);
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, qp, 0);
        sc_vk_cmd_dispatch(cmd, pipe, &pc, n_wg, 1, 1);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, qp, 1);
        vkEndCommandBuffer(cmd);

        double t0 = qpc_sec();
        if (!sc_vk_submit_sync(ctx, false, cmd)) {
            sc_vk_cmd_free_one(ctx, false, cmd);
            sc_vk_ts_pool_destroy(ctx, qp);
            return false;
        }
        double wall_ns = (qpc_sec() - t0) * 1e9;

        double gpu_ns = 0.0;
        if (!sc_vk_ts_elapsed_ns(ctx, qp, 0, 1, &gpu_ns) || gpu_ns <= 0.0) {
            gpu_ns = wall_ns;
        }
        if (it >= 0) {
            gbps[it] = (double)bytes / gpu_ns; /* bytes/ns == GB/s (decimal) */
        }
        if (it == 0) {
            const uint32_t *res = (const uint32_t *)out_slab->mapped;
            uint32_t got = 0;
            for (uint32_t s = 0; s < out_slots; ++s) got ^= res[s];
            checksum_ok = (got == expected_xor);
            if (!checksum_ok) {
                fprintf(stderr, "  checksum mismatch: got 0x%08X expected 0x%08X\n", got, expected_xor);
            }
        }
    }

    qsort(gbps, (size_t)iters, sizeof(double), cmp_double);
    *out_med_gbps    = gbps[iters / 2];
    *out_max_gbps    = gbps[iters - 1];
    *out_checksum_ok = checksum_ok;

    sc_vk_cmd_free_one(ctx, false, cmd);
    sc_vk_ts_pool_destroy(ctx, qp);
    return true;
}

static bool run_dma_bench(
    sc_vk_ctx_t        *ctx,
    const sc_vk_slab_t *src,
    const sc_vk_slab_t *dst,
    uint64_t            bytes,
    int                 iters,
    double             *out_med_gbps,
    double             *out_max_gbps
) {
    VkQueryPool qp = VK_NULL_HANDLE;
    if (!sc_vk_ts_pool_create(ctx, 2, &qp)) return false;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!sc_vk_cmd_alloc_one(ctx, true, &cmd)) {
        sc_vk_ts_pool_destroy(ctx, qp);
        return false;
    }

    double gbps[32];
    if (iters > 32) iters = 32;

    for (int it = -2; it < iters; ++it) {
        vkResetCommandBuffer(cmd, 0);
        sc_vk_cmd_begin_one_time(cmd);
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, qp, 0);
        VkBufferCopy reg = { .srcOffset = 0, .dstOffset = 0, .size = bytes };
        vkCmdCopyBuffer(cmd, src->buffer, dst->buffer, 1, &reg);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, qp, 1);
        vkEndCommandBuffer(cmd);

        double t0 = qpc_sec();
        if (!sc_vk_submit_sync(ctx, true, cmd)) {
            sc_vk_cmd_free_one(ctx, true, cmd);
            sc_vk_ts_pool_destroy(ctx, qp);
            return false;
        }
        double wall_ns = (qpc_sec() - t0) * 1e9;
        double gpu_ns = 0.0;
        if (!sc_vk_ts_elapsed_ns(ctx, qp, 0, 1, &gpu_ns) || gpu_ns <= 0.0) {
            gpu_ns = wall_ns;
        }
        if (it >= 0) {
            gbps[it] = (double)bytes / gpu_ns;
        }
    }

    qsort(gbps, (size_t)iters, sizeof(double), cmp_double);
    *out_med_gbps = gbps[iters / 2];
    *out_max_gbps = gbps[iters - 1];

    sc_vk_cmd_free_one(ctx, true, cmd);
    sc_vk_ts_pool_destroy(ctx, qp);
    return true;
}

static bool file_exists_a(const char *path) {
    DWORD a = GetFileAttributesA(path);
    return (a != INVALID_FILE_ATTRIBUTES) && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

static bool resolve_spv(const char *override_dir, const char *name, char *out, size_t out_sz) {
    const char *dirs[5] = { override_dir, "build\\spv", "spv", "build\\vk_dev", "." };
    for (int i = 0; i < 5; ++i) {
        if (!dirs[i] || !dirs[i][0]) continue;
        snprintf(out, out_sz, "%s\\%s", dirs[i], name);
        if (file_exists_a(out)) return true;
    }
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        char *slash = strrchr(exe, '\\');
        if (slash) {
            *slash = '\0';
            snprintf(out, out_sz, "%s\\spv\\%s", exe, name);
            if (file_exists_a(out)) return true;
            snprintf(out, out_sz, "%s\\%s", exe, name);
            if (file_exists_a(out)) return true;
        }
    }
    return false;
}

int main(int argc, char **argv) {
    bool validate = false;
    const char *spv_dir = NULL;
    const char *spv_override = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--validate") == 0) validate = true;
        else if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) spv_dir = argv[++i];
        else spv_override = argv[i];
    }

    char spv_path[512];
    if (spv_override && file_exists_a(spv_override)) {
        snprintf(spv_path, sizeof(spv_path), "%s", spv_override);
    } else if (!resolve_spv(spv_dir, "bench_bw.spv", spv_path, sizeof(spv_path))) {
        fprintf(stderr, "FAIL: bench_bw.spv not found (pass --spv-dir <dir>)\n");
        return 1;
    }

    sc_vk_ctx_t ctx;
    sc_vk_config_t cfg = { .enable_validation = validate, .prefer_integrated = true };
    if (!sc_vk_init(&ctx, &cfg)) {
        fprintf(stderr, "FAIL: sc_vk_init\n");
        return 1;
    }

    printf("=== Scoria Phase 3 Radeon 680M Heap Bandwidth Benchmark ===\n");
    printf("Device: %s (Vulkan %u.%u.%u, qfam=%u comp=%u xfer=%u, sg=%u..%u, dot4x8=%d, ext_host=%d align=%llu)\n",
           ctx.device_name,
           VK_API_VERSION_MAJOR(ctx.api_version),
           VK_API_VERSION_MINOR(ctx.api_version),
           VK_API_VERSION_PATCH(ctx.api_version),
           ctx.queue_family, ctx.compute_queue_idx, ctx.transfer_queue_idx,
           ctx.min_subgroup_size, ctx.max_subgroup_size,
           (int)ctx.has_dot_4x8_signed, (int)ctx.has_ext_memory_host,
           (unsigned long long)ctx.ext_host_align);

    sc_vk_mem_status_t st;
    sc_vk_query_mem_status(&ctx, &st);
    for (uint32_t h = 0; h < st.heap_count; ++h) {
        printf("  heap[%u]: size=%6.1f MiB  budget=%6.1f MiB  90%%_limit=%6.1f MiB  usage=%6.1f MiB  flags=0x%x\n",
               h,
               (double)st.heap_size[h] / (1024.0 * 1024.0),
               (double)st.heap_budget[h] / (1024.0 * 1024.0),
               (double)st.heap_limit[h] / (1024.0 * 1024.0),
               (double)st.heap_usage[h] / (1024.0 * 1024.0),
               st.heap_flags[h]);
    }
    printf("  System RAM: total=%.2f GiB, avail=%.2f GiB | Global ceiling=%.2f GB\n",
           (double)st.sys_ram_total / (1024.0 * 1024.0 * 1024.0),
           (double)st.sys_ram_avail / (1024.0 * 1024.0 * 1024.0),
           (double)st.global_ceiling_bytes / 1e9);

    sc_vk_pipeline_t pipe32, pipe64;
    if (!sc_vk_pipeline_create_file(&ctx, spv_path, sizeof(bench_push_t), 32, NULL, &pipe32) ||
        !sc_vk_pipeline_create_file(&ctx, spv_path, sizeof(bench_push_t), 64, NULL, &pipe64)) {
        fprintf(stderr, "FAIL: pipeline create (%s)\n", spv_path);
        sc_vk_destroy(&ctx);
        return 1;
    }

    const uint64_t BUF_BYTES = 256ULL * 1024ULL * 1024ULL; /* 256 MiB */
    const int ITERS = 11;

    sc_vk_slab_t out_slab;
    if (!sc_vk_slab_alloc(&ctx, 64ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &out_slab)) {
        fprintf(stderr, "FAIL: out_slab alloc\n");
        return 1;
    }

    /* Prepare 256 MiB host WC & host CACHED & device local slabs */
    sc_vk_slab_t slab_dev, slab_wc, slab_cached;
    bool ok_dev    = sc_vk_slab_alloc(&ctx, BUF_BYTES, SC_VK_MEM_DEVICE_LOCAL, 0, &slab_dev);
    bool ok_wc     = sc_vk_slab_alloc(&ctx, BUF_BYTES, SC_VK_MEM_HOST_WC,      0, &slab_wc);
    bool ok_cached = sc_vk_slab_alloc(&ctx, BUF_BYTES, SC_VK_MEM_HOST_CACHED,  0, &slab_cached);
    if (!ok_dev || !ok_wc || !ok_cached) {
        fprintf(stderr, "FAIL: 256 MiB slab alloc (dev=%d wc=%d cached=%d)\n", ok_dev, ok_wc, ok_cached);
        return 1;
    }

    uint32_t expected_xor = fill_pattern(slab_cached.mapped, BUF_BYTES);
    memcpy(slab_wc.mapped, slab_cached.mapped, (size_t)BUF_BYTES);
    if (!sc_vk_copy_buffer_sync(&ctx, slab_wc.buffer, 0, slab_dev.buffer, 0, BUF_BYTES)) {
        fprintf(stderr, "FAIL: initial copy to device_local\n");
        return 1;
    }

    printf("\n--- 256 MiB GPU Compute Read Bandwidth (BDA uvec4 coalesced) ---\n");
    printf("%-34s | %10s | %10s | %10s | %10s | %s\n",
           "Buffer / Memory Type", "W32 Med", "W32 Max", "W64 Med", "W64 Max", "Check");
    printf("-----------------------------------+------------+------------+------------+------------+------\n");

    const struct { const char *name; const sc_vk_slab_t *slab; } cases[3] = {
        { "heap[0] type[0] DEVICE_LOCAL", &slab_dev    },
        { "heap[1] type[1] HOST_WC",      &slab_wc     },
        { "heap[1] type[3] HOST_CACHED",  &slab_cached }
    };

    bool all_ok = true;
    for (int c = 0; c < 3; ++c) {
        double m32 = 0, x32 = 0, m64 = 0, x64 = 0;
        bool chk32 = false, chk64 = false;
        bool r32 = run_read_bench(&ctx, &pipe32, cases[c].slab, &out_slab, BUF_BYTES, expected_xor, ITERS, &m32, &x32, &chk32);
        bool r64 = run_read_bench(&ctx, &pipe64, cases[c].slab, &out_slab, BUF_BYTES, expected_xor, ITERS, &m64, &x64, &chk64);
        printf("%-34s | %7.2f GB | %7.2f GB | %7.2f GB | %7.2f GB | %s\n",
               cases[c].name, m32, x32, m64, x64, (r32 && r64 && chk32 && chk64) ? "PASS" : "FAIL");
        all_ok = all_ok && r32 && r64 && chk32 && chk64;
    }

    /* Test (d): VK_EXT_external_memory_host imported 4KB-aligned VirtualAlloc buffer */
    sc_vk_slab_t slab_ext;
    bool ok_ext = sc_vk_slab_alloc(&ctx, BUF_BYTES, SC_VK_MEM_EXT_HOST, 0, &slab_ext);
    if (ok_ext) {
        memcpy(slab_ext.mapped, slab_cached.mapped, (size_t)BUF_BYTES);
        double m32 = 0, x32 = 0, m64 = 0, x64 = 0;
        bool chk32 = false, chk64 = false;
        bool r32 = run_read_bench(&ctx, &pipe32, &slab_ext, &out_slab, BUF_BYTES, expected_xor, ITERS, &m32, &x32, &chk32);
        bool r64 = run_read_bench(&ctx, &pipe64, &slab_ext, &out_slab, BUF_BYTES, expected_xor, ITERS, &m64, &x64, &chk64);
        printf("%-34s | %7.2f GB | %7.2f GB | %7.2f GB | %7.2f GB | %s (mt=%u heap=%u bda=0x%llx)\n",
               "EXT_MEMORY_HOST (VirtualAlloc 4K)", m32, x32, m64, x64,
               (r32 && r64 && chk32 && chk64) ? "PASS" : "FAIL",
               slab_ext.mem_type_index, slab_ext.heap_index, (unsigned long long)slab_ext.bda);
        all_ok = all_ok && r32 && r64 && chk32 && chk64;
        sc_vk_slab_free(&ctx, &slab_ext);
    } else {
        printf("%-34s | UNSUPPORTED / FAILED STORAGE+BDA IMPORT\n", "EXT_MEMORY_HOST (VirtualAlloc 4K)");
    }

    /* DMA vkCmdCopyBuffer benchmarks (256 MiB) */
    printf("\n--- 256 MiB vkCmdCopyBuffer DMA Speed (Queue %u) ---\n", ctx.transfer_queue_idx);
    double dma_wc_med = 0, dma_wc_max = 0;
    double dma_ca_med = 0, dma_ca_max = 0;
    double dma_d2h_med = 0, dma_d2h_max = 0;
    bool d1 = run_dma_bench(&ctx, &slab_wc,     &slab_dev,    BUF_BYTES, ITERS, &dma_wc_med,  &dma_wc_max);
    bool d2 = run_dma_bench(&ctx, &slab_cached, &slab_dev,    BUF_BYTES, ITERS, &dma_ca_med,  &dma_ca_max);
    bool d3 = run_dma_bench(&ctx, &slab_dev,    &slab_cached, BUF_BYTES, ITERS, &dma_d2h_med, &dma_d2h_max);
    printf("  heap[1] HOST_WC     -> heap[0] DEVICE_LOCAL : med=%6.2f GB/s  max=%6.2f GB/s  [%s]\n", dma_wc_med, dma_wc_max, d1 ? "PASS" : "FAIL");
    printf("  heap[1] HOST_CACHED -> heap[0] DEVICE_LOCAL : med=%6.2f GB/s  max=%6.2f GB/s  [%s]\n", dma_ca_med, dma_ca_max, d2 ? "PASS" : "FAIL");
    printf("  heap[0] DEVICE_LOCAL-> heap[1] HOST_CACHED  : med=%6.2f GB/s  max=%6.2f GB/s  [%s]\n", dma_d2h_med, dma_d2h_max, d3 ? "PASS" : "FAIL");
    all_ok = all_ok && d1 && d2 && d3;

    /* Verify slab limit clamp (> 1.75 GiB must be rejected cleanly) */
    sc_vk_slab_t over_slab;
    bool rejected_over = !sc_vk_slab_alloc(&ctx, 1800ULL * 1024ULL * 1024ULL, SC_VK_MEM_DEVICE_LOCAL, 0, &over_slab);
    printf("\nSlab clamp test (>1.75 GiB rejected): %s\n", rejected_over ? "PASS" : "FAIL");
    all_ok = all_ok && rejected_over;

    sc_vk_slab_free(&ctx, &slab_dev);
    sc_vk_slab_free(&ctx, &slab_wc);
    sc_vk_slab_free(&ctx, &slab_cached);
    sc_vk_slab_free(&ctx, &out_slab);
    sc_vk_pipeline_destroy(&ctx, &pipe32);
    sc_vk_pipeline_destroy(&ctx, &pipe64);

    printf("Validation errors=%u warnings=%u (enabled=%d)\n",
           ctx.validation_errors, ctx.validation_warnings, (int)ctx.has_validation);
    all_ok = all_ok && (ctx.validation_errors == 0) && (ctx.validation_warnings == 0);

    sc_vk_destroy(&ctx);
    printf("RESULT: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
