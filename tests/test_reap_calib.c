#define WIN32_LEAN_AND_MEAN
#include "scoria_reap.h"
#ifdef SCORIA_HAS_VK
#include "scoria_vk.h"
#endif

#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL %s:%d] ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fails++; \
    } \
} while (0)

static uint64_t g_rng = 0x5245415043414C49ULL;
static float rng_f(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 40);
    return ((float)u / 16777216.0f) * 2.0f - 1.0f;
}

static void test_reap_format_and_merge(void) {
    const size_t stat_sz = sizeof(sc_reap_expert_stat_t);
    const size_t file_sz = sizeof(sc_reap_calib_file_t);
    CHECK(stat_sz == 32U, "stat size=%zu", stat_sz);
    CHECK(file_sz == 64U + (size_t)SC_N_LAYERS * SC_N_EXPERTS * 32U, "file size=%zu", file_sz);

    sc_reap_calib_file_t *a   = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    sc_reap_calib_file_t *b   = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    sc_reap_calib_file_t *out = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    CHECK(a && b && out, "OOM");

    sc_reap_calib_init(a, SC_N_LAYERS, SC_N_EXPERTS, SC_N_LAYERS_MAIN, SC_N_EXPERTS_USED);
    sc_reap_calib_init(b, SC_N_LAYERS, SC_N_EXPERTS, SC_N_LAYERS_MAIN, SC_N_EXPERTS_USED);

    a->total_tokens = 128ULL;
    a->stats[0][7].count        = 10ULL;
    a->stats[0][7].sum_reap     = 12.5;
    a->stats[0][7].sum_act_norm = 50.0;
    a->stats[0][7].sum_rw       = 2.5;
    a->stats[39][255].count        = 4ULL;
    a->stats[39][255].sum_reap     = 2.0;
    a->stats[39][255].sum_act_norm = 16.0;
    a->stats[39][255].sum_rw       = 0.5;

    b->total_tokens = 64ULL;
    b->stats[0][7].count        = 5ULL;
    b->stats[0][7].sum_reap     = 7.5;
    b->stats[0][7].sum_act_norm = 25.0;
    b->stats[0][7].sum_rw       = 1.5;

    char tmp_dir[MAX_PATH], tmp_path[MAX_PATH];
    DWORD tn = GetTempPathA(MAX_PATH, tmp_dir);
    CHECK(tn > 0 && tn < MAX_PATH, "GetTempPathA failed");
    snprintf(tmp_path, sizeof(tmp_path), "%sscoria_test_p4_6a.reap", tmp_dir);
    DeleteFileA(tmp_path);

    /* Guard checks */
    CHECK(sc_reap_calib_load(NULL, out) < 0, "NULL path load must fail");
    CHECK(sc_reap_calib_load(tmp_path, out) < 0, "missing file load must fail");
    CHECK(sc_reap_calib_save_merge(a, NULL) < 0, "NULL path save must fail");

    CHECK(sc_reap_calib_save_merge(a, tmp_path) == 0, "save a failed");
    CHECK(sc_reap_calib_save_merge(b, tmp_path) == 0, "merge b failed");
    CHECK(sc_reap_calib_load(tmp_path, out) == 0, "load merged failed");

    CHECK(out->magic == SC_REAP_MAGIC && out->version == SC_REAP_VERSION, "hdr mismatch");
    CHECK(out->total_tokens == 192ULL, "merged tokens=%llu", (unsigned long long)out->total_tokens);
    CHECK(out->stats[0][7].count == 15ULL, "merged count=%llu", (unsigned long long)out->stats[0][7].count);
    CHECK(fabs(out->stats[0][7].sum_reap - 20.0) < 1e-12, "merged sum_reap");
    CHECK(fabs(out->stats[0][7].sum_act_norm - 75.0) < 1e-12, "merged sum_act_norm");
    CHECK(fabs(out->stats[0][7].sum_rw - 4.0) < 1e-12, "merged sum_rw");
    CHECK(fabs(sc_reap_score(&out->stats[0][7]) - (20.0 / 15.0)) < 1e-12, "score");
    CHECK(fabs(sc_reap_mean_act_norm(&out->stats[0][7]) - 5.0) < 1e-12, "mean_act_norm");
    CHECK(fabs(sc_reap_mean_rw(&out->stats[0][7]) - (4.0 / 15.0)) < 1e-12, "mean_rw");
    CHECK(out->stats[39][255].count == 4ULL, "l39 count=%llu", (unsigned long long)out->stats[39][255].count);
    CHECK(sc_reap_score(&out->stats[1][0]) == 0.0, "dead expert score must be 0");

    /* Corrupt payload rejection (NaN sum_reap) */
    FILE *fp = fopen(tmp_path, "rb+");
    CHECK(fp != NULL, "reopen corrupt test");
    if (fp) {
        sc_reap_calib_file_t *bad = (sc_reap_calib_file_t *)malloc(sizeof(sc_reap_calib_file_t));
        memcpy(bad, out, sizeof(*bad));
        bad->stats[2][3].sum_reap = -1.0;
        fwrite(bad, 1U, sizeof(*bad), fp);
        fclose(fp);
        free(bad);
        CHECK(sc_reap_calib_load(tmp_path, out) < 0, "negative sum_reap must be rejected");
    }

    sc_reap_calib_summarize(a, stdout);
    DeleteFileA(tmp_path);
    free(a); free(b); free(out);
    printf("PASS: REAP binary format, save/merge/load, guards, and score helpers\n");
}

#ifdef SCORIA_HAS_VK
typedef struct {
    uint64_t exp_bda;
    uint64_t shexp_bda;
    uint64_t map_bda;
    uint64_t res_hc_bda;
    uint64_t inj_bda;
    uint32_t D;
    uint32_t hc;
    uint32_t M;
    uint32_t top_k;
    uint32_t mode;
    uint32_t pad0;
} test_pc_moe_reduce_t;

static bool resolve_test_spv(const char *name, char *out, size_t cap) {
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        char *sl = strrchr(exe, '\\');
        if (sl) {
            *sl = '\0';
            snprintf(out, cap, "%s\\spv\\%s", exe, name);
            if (GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES) return true;
        }
    }
    snprintf(out, cap, "build\\spv\\%s", name);
    return GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES;
}

static void test_reap_gpu_norms(void) {
    sc_vk_ctx_t vk;
    sc_vk_config_t vcfg = {
        .enable_validation    = true,
        .prefer_integrated    = true,
        .global_ceiling_bytes = SC_VK_GLOBAL_CEILING_BYTES,
        .heap_budget_pct      = 90U
    };
    CHECK(sc_vk_init(&vk, &vcfg), "sc_vk_init failed");

    sc_vk_slab_t arena;
    CHECK(sc_vk_slab_alloc(&vk, 32ULL * 1024ULL * 1024ULL, SC_VK_MEM_HOST_CACHED, 0, &arena), "slab alloc");
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CHECK(sc_vk_cmd_alloc_one(&vk, false, &cmd), "cmd alloc");

    char p_red[512];
    CHECK(resolve_test_spv("moe_reduce.spv", p_red, sizeof(p_red)), "find moe_reduce.spv");
    sc_vk_pipeline_t p_reduce;
    CHECK(sc_vk_pipeline_create_file(&vk, p_red, sizeof(test_pc_moe_reduce_t), 32U, NULL, &p_reduce),
          "load moe_reduce.spv");

    const uint32_t D     = SC_HIDDEN_SIZE;
    const uint32_t top_k = SC_N_EXPERTS_USED;

    /* 1. Mode 4 (Decode M=4, n_act=10, EXP[(u * M + m) * D + i]) */
    {
        const uint32_t M     = 4U;
        const uint32_t n_act = 10U;
        VkDeviceAddress exp_bda, map_bda, out_bda;
        float    *exp_ptr, *out_ptr;
        uint32_t *map_ptr;
        sc_vk_slab_suballoc(&arena, (size_t)n_act * M * D * sizeof(float), 64, NULL, &exp_bda, (void **)&exp_ptr);
        sc_vk_slab_suballoc(&arena, (size_t)M * top_k * sizeof(uint32_t),  64, NULL, &map_bda, (void **)&map_ptr);
        sc_vk_slab_suballoc(&arena, (size_t)M * top_k * sizeof(float),     64, NULL, &out_bda, (void **)&out_ptr);

        for (size_t i = 0; i < (size_t)n_act * M * D; ++i) exp_ptr[i] = rng_f() * 0.25f;
        for (uint32_t m = 0U; m < M; ++m) {
            for (uint32_t k = 0U; k < top_k; ++k) {
                map_ptr[m * top_k + k] = (m == 2U && k == 6U) ? 0xFFFFFFFFU : ((m + k * 2U) % n_act);
                out_ptr[m * top_k + k] = -1.0f;
            }
        }

        test_pc_moe_reduce_t pc = {
            .exp_bda = exp_bda, .shexp_bda = out_bda, .map_bda = map_bda,
            .D = D, .hc = SC_HC_COUNT, .M = M, .top_k = top_k, .mode = 4U
        };
        vkResetCommandBuffer(cmd, 0);
        CHECK(sc_vk_cmd_begin_one_time(cmd), "begin mode 4");
        sc_vk_cmd_dispatch(cmd, &p_reduce, &pc, top_k, M, 1U);
        vkEndCommandBuffer(cmd);
        CHECK(sc_vk_submit_sync(&vk, false, cmd), "submit mode 4");

        float max_err = 0.0f;
        for (uint32_t m = 0U; m < M; ++m) {
            for (uint32_t k = 0U; k < top_k; ++k) {
                uint32_t u = map_ptr[m * top_k + k];
                double ref = 0.0;
                if (u != 0xFFFFFFFFU) {
                    const float *v = exp_ptr + ((size_t)u * M + m) * D;
                    for (uint32_t i = 0U; i < D; ++i) ref += (double)v[i] * (double)v[i];
                    ref = sqrt(ref);
                }
                float err = fabsf(out_ptr[m * top_k + k] - (float)ref);
                if (err > max_err) max_err = err;
            }
        }
        CHECK(max_err < 1e-4f, "mode 4 max_err=%.3e", max_err);
        CHECK(out_ptr[2U * top_k + 6U] == 0.0f, "mode 4 sentinel must be 0.0");
        printf("PASS: moe_reduce mode=4 (decode) L2 norms max_err=%.3e\n", max_err);
    }

    /* 2. Mode 5 (Prefill P=12, EXP[slot * D + i]) */
    {
        const uint32_t P       = 12U;
        const uint32_t n_slots = P * top_k;
        VkDeviceAddress exp_bda, map_bda, out_bda;
        float    *exp_ptr, *out_ptr;
        uint32_t *map_ptr;
        sc_vk_slab_suballoc(&arena, (size_t)n_slots * D * sizeof(float),   64, NULL, &exp_bda, (void **)&exp_ptr);
        sc_vk_slab_suballoc(&arena, (size_t)P * top_k * sizeof(uint32_t),  64, NULL, &map_bda, (void **)&map_ptr);
        sc_vk_slab_suballoc(&arena, (size_t)P * top_k * sizeof(float),     64, NULL, &out_bda, (void **)&out_ptr);

        for (size_t i = 0; i < (size_t)n_slots * D; ++i) exp_ptr[i] = rng_f() * 0.5f;
        for (uint32_t m = 0U; m < P; ++m) {
            for (uint32_t k = 0U; k < top_k; ++k) {
                uint32_t idx = m * top_k + k;
                map_ptr[idx] = (m == 7U && k == 3U) ? 0xFFFFFFFFU : ((idx * 17U + 5U) % n_slots);
                out_ptr[idx] = -1.0f;
            }
        }

        test_pc_moe_reduce_t pc = {
            .exp_bda = exp_bda, .shexp_bda = out_bda, .map_bda = map_bda,
            .D = D, .hc = SC_HC_COUNT, .M = P, .top_k = top_k, .mode = 5U
        };
        vkResetCommandBuffer(cmd, 0);
        CHECK(sc_vk_cmd_begin_one_time(cmd), "begin mode 5");
        sc_vk_cmd_dispatch(cmd, &p_reduce, &pc, top_k, P, 1U);
        vkEndCommandBuffer(cmd);
        CHECK(sc_vk_submit_sync(&vk, false, cmd), "submit mode 5");

        float max_err = 0.0f;
        for (uint32_t m = 0U; m < P; ++m) {
            for (uint32_t k = 0U; k < top_k; ++k) {
                uint32_t slot = map_ptr[m * top_k + k];
                double ref = 0.0;
                if (slot != 0xFFFFFFFFU) {
                    const float *v = exp_ptr + (size_t)slot * D;
                    for (uint32_t i = 0U; i < D; ++i) ref += (double)v[i] * (double)v[i];
                    ref = sqrt(ref);
                }
                float err = fabsf(out_ptr[m * top_k + k] - (float)ref);
                if (err > max_err) max_err = err;
            }
        }
        CHECK(max_err < 1e-4f, "mode 5 max_err=%.3e", max_err);
        CHECK(out_ptr[7U * top_k + 3U] == 0.0f, "mode 5 sentinel must be 0.0");
        printf("PASS: moe_reduce mode=5 (prefill) L2 norms max_err=%.3e\n", max_err);
    }

    CHECK(vk.validation_errors == 0U && vk.validation_warnings == 0U,
          "vk_val=%u/%u", vk.validation_errors, vk.validation_warnings);
    printf("PASS: vk_val=%u/%u\n", vk.validation_errors, vk.validation_warnings);

    sc_vk_pipeline_destroy(&vk, &p_reduce);
    sc_vk_cmd_free_one(&vk, false, cmd);
    sc_vk_slab_free(&vk, &arena);
    sc_vk_destroy(&vk);
}
#endif

int main(void) {
    test_reap_format_and_merge();
#ifdef SCORIA_HAS_VK
    test_reap_gpu_norms();
#endif
    if (g_fails != 0) {
        fprintf(stderr, "FAILED: %d checks\n", g_fails);
        return 1;
    }
    printf("ALL test_reap_calib TESTS PASSED\n");
    return 0;
}
