#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "scoria_q4la.h"
#include "scoria_vk.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t hc_bda;
    uint64_t z_prev_bda;
    uint64_t feat_bda;
    uint64_t u_i8_bda;
    uint64_t u_scale_bda;
    uint64_t u_out_bda;
    uint64_t v_f16_bda;
    uint64_t bias_bda;
    uint64_t z_anchor_bda;
    uint64_t out_bda;
    uint64_t fence_bda;
    uint64_t fence_cnt_bda;
    uint64_t fence_seq;
    float    x_scale;
    uint32_t M;
    uint32_t mode;
    uint32_t pad;
} pc_q4la_t;

_Static_assert(sizeof(pc_q4la_t) == 120, "pc_q4la_t");

static bool read_exact(HANDLE hf, void *dst, size_t nbytes) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < nbytes) {
        DWORD want = (DWORD)((nbytes - done) > 0x10000000u ? 0x10000000u : (nbytes - done));
        DWORD got = 0;
        if (!ReadFile(hf, p + done, want, &got, NULL) || got == 0) return false;
        done += got;
    }
    return true;
}

static int test_circuit_breaker(void) {
    sc_q4la_cb_t cb;
    sc_q4la_cb_init(&cb, 0.70f);
    if (fabsf(cb.active_tau - 0.70f) > 1e-6f || cb.bypassed) return 1;

    /* Warmup guard: 7 steps with 100% waste should not trip yet */
    for (int s = 0; s < 7; ++s) {
        sc_q4la_cb_record(&cb, 0, 20);
        sc_q4la_cb_on_step(&cb);
    }
    if (cb.bypassed || cb.escalations != 0) return 2;

    /* Step 8 pushes tot=160 >= 128, prec=0.0 < 0.50 -> hard bypass for 64 steps */
    sc_q4la_cb_record(&cb, 0, 20);
    sc_q4la_cb_on_step(&cb);
    if (!cb.bypassed || cb.bypass_trips != 1 || cb.cooldown_left != 64) return 3;

    /* 64 cooldown steps resume at base_tau + 0.08 = 0.78 */
    for (int s = 0; s < 64; ++s) sc_q4la_cb_on_step(&cb);
    if (cb.bypassed || !cb.escalated || fabsf(cb.active_tau - 0.78f) > 1e-5f) return 4;

    /* High precision (>=0.75) recovers back to base_tau */
    for (int s = 0; s < 8; ++s) {
        sc_q4la_cb_record(&cb, 18, 2);
        sc_q4la_cb_on_step(&cb);
    }
    if (cb.escalated || fabsf(cb.active_tau - 0.70f) > 1e-5f || cb.recoveries != 1) return 5;

    /* Level-1 escalation on prec in [0.50, 0.65) */
    sc_q4la_cb_init(&cb, 0.70f);
    for (int s = 0; s < 8; ++s) {
        sc_q4la_cb_record(&cb, 12, 8); /* 0.60 */
        sc_q4la_cb_on_step(&cb);
    }
    if (cb.bypassed || cb.escalations != 1 || fabsf(cb.active_tau - 0.78f) > 1e-5f) return 6;

    /* Level-2 bypass if still < 0.65 after escalation */
    for (int s = 0; s < 8; ++s) {
        sc_q4la_cb_record(&cb, 12, 8);
        sc_q4la_cb_on_step(&cb);
    }
    if (!cb.bypassed || cb.bypass_trips != 1) return 7;

    /* Margin & top-9 sanity */
    float mt = sc_q4la_margin_thresh(0.50f, 2.0f, 0.0f);
    if (fabsf(mt) > 1e-6f) return 8;
    float p = sc_q4la_platt_prob(1.0f, 1.0f, 2.0f, 0.0f);
    if (fabsf(p - 0.50f) > 1e-6f) return 9;
    float lg[SC_Q4LA_EXPERTS];
    for (uint32_t i = 0; i < SC_Q4LA_EXPERTS; ++i) lg[i] = (float)i;
    uint32_t ids9[9];
    float vals9[9];
    float cut = sc_q4la_top9(lg, ids9, vals9);
    if (ids9[0] != 255 || ids9[8] != 247 || fabsf(cut - 247.5f) > 1e-5f) return 10;

    printf("[q4la test] circuit breaker & margin gate PASSED\n");
    return 0;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    double den = sqrt(na) * sqrt(nb);
    return den > 0.0 ? (dot / den) : 0.0;
}

int main(int argc, char **argv) {
    int cb_rc = test_circuit_breaker();
    if (cb_rc != 0) {
        fprintf(stderr, "FAIL: circuit breaker test rc=%d\n", cb_rc);
        return cb_rc;
    }
    if (argc < 3) {
        printf("Usage: %s <model.scq4la> <q4la_golden_ref.bin> [spv_dir] [--validate]\n", argv[0]);
        return 0;
    }
    const char *model_path  = argv[1];
    const char *golden_path = argv[2];
    const char *spv_dir     = (argc >= 4 && argv[3][0] != '-') ? argv[3] : "build/spv";
    bool validate = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--validate") == 0) validate = true;
    }

    HANDLE hm = CreateFileA(model_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hm == INVALID_HANDLE_VALUE) { fprintf(stderr, "Cannot open %s\n", model_path); return 11; }
    sc_q4la_hdr_t hdr;
    sc_q4la_meta_t meta[SC_Q4LA_N_LAYERS];
    if (!read_exact(hm, &hdr, sizeof(hdr)) || hdr.magic != SC_Q4LA_MAGIC ||
        hdr.version != SC_Q4LA_VERSION || hdr.n_layers != SC_Q4LA_N_LAYERS ||
        !read_exact(hm, meta, sizeof(meta))) {
        CloseHandle(hm);
        fprintf(stderr, "Bad .scq4la header\n");
        return 12;
    }
    uint8_t *pay = (uint8_t *)malloc((size_t)hdr.payload_bytes);
    if (!pay || !read_exact(hm, pay, (size_t)hdr.payload_bytes)) {
        free(pay);
        CloseHandle(hm);
        fprintf(stderr, "Bad .scq4la payload\n");
        return 13;
    }
    CloseHandle(hm);

    HANDLE hg = CreateFileA(golden_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hg == INVALID_HANDLE_VALUE) { free(pay); fprintf(stderr, "Cannot open %s\n", golden_path); return 14; }
    uint32_t gh[6];
    if (!read_exact(hg, gh, sizeof(gh)) || gh[0] != 0x474C3451U || gh[1] != 1U ||
        gh[2] != 4U || gh[3] != SC_Q4LA_PACKED) {
        free(pay);
        CloseHandle(hg);
        fprintf(stderr, "Bad golden header\n");
        return 15;
    }
    const uint32_t M = gh[2];
    const size_t hc_n  = (size_t)M * SC_Q4LA_HC * SC_Q4LA_HIDDEN;
    const size_t zp_n  = (size_t)M * SC_Q4LA_EXPERTS;
    const size_t ref_n = (size_t)SC_Q4LA_PACKED * M * SC_Q4LA_EXPERTS;
    float *hc = (float *)malloc(hc_n * sizeof(float));
    float *zp = (float *)malloc(zp_n * sizeof(float));
    float *za = (float *)malloc(zp_n * sizeof(float));
    float *rf = (float *)malloc(ref_n * sizeof(float));
    if (!hc || !zp || !za || !rf ||
        !read_exact(hg, hc, hc_n * 4) || !read_exact(hg, zp, zp_n * 4) ||
        !read_exact(hg, za, zp_n * 4) || !read_exact(hg, rf, ref_n * 4)) {
        CloseHandle(hg);
        fprintf(stderr, "Golden read failed\n");
        return 16;
    }
    CloseHandle(hg);

    sc_vk_ctx_t vk;
    memset(&vk, 0, sizeof(vk));
    sc_vk_config_t vcfg = {
        .enable_validation    = validate,
        .prefer_integrated    = true,
        .global_ceiling_bytes = 0ULL,
        .heap_budget_pct      = 0U
    };
    if (!sc_vk_init(&vk, &vcfg)) {
        fprintf(stderr, "sc_vk_init failed\n");
        return 17;
    }
    char spv_path[512];
    snprintf(spv_path, sizeof(spv_path), "%s/q4la_lookahead.spv", spv_dir);
    sc_vk_pipeline_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    if (!sc_vk_pipeline_create_file(&vk, spv_path, sizeof(pc_q4la_t), 32U, NULL, &pipe)) {
        fprintf(stderr, "Failed to load %s\n", spv_path);
        return 18;
    }

    const uint64_t u_i8_sz    = (uint64_t)SC_Q4LA_PACKED * SC_Q4LA_RANK * SC_Q4LA_FEAT_DIM;
    const uint64_t u_scale_sz = (uint64_t)SC_Q4LA_PACKED * SC_Q4LA_RANK * 4ULL;
    const uint64_t v_f16_sz   = (uint64_t)SC_Q4LA_PACKED * SC_Q4LA_EXPERTS * SC_Q4LA_RANK * 2ULL;
    const uint64_t feat_sz    = (uint64_t)M * SC_Q4LA_FEAT_DIM * 2ULL;
    const uint64_t u_out_sz   = (uint64_t)M * SC_Q4LA_RANK * 4ULL;
    const uint64_t hc_off     = (hdr.payload_bytes + 63ULL) & ~63ULL;
    const uint64_t zp_off     = (hc_off + hc_n * 4ULL + 63ULL) & ~63ULL;
    const uint64_t za_off     = (zp_off + zp_n * 4ULL + 63ULL) & ~63ULL;
    const uint64_t feat_off   = (za_off + zp_n * 4ULL + 63ULL) & ~63ULL;
    const uint64_t uout_off   = (feat_off + feat_sz + 63ULL) & ~63ULL;
    const uint64_t out_off    = (uout_off + u_out_sz + 63ULL) & ~63ULL;
    const uint64_t fence_off  = (out_off + zp_n * 4ULL + 63ULL) & ~63ULL;
    const uint64_t fcnt_off   = fence_off + 64ULL;
    const uint64_t slab_sz    = (fcnt_off + 64ULL + 4095ULL) & ~4095ULL;

    sc_vk_slab_t slab;
    memset(&slab, 0, sizeof(slab));
    if (!sc_vk_slab_alloc(&vk, slab_sz, SC_VK_MEM_HOST_CACHED, 0, &slab)) {
        fprintf(stderr, "slab alloc failed\n");
        return 19;
    }
    uint8_t *base = (uint8_t *)slab.mapped;
    memcpy(base, pay, (size_t)hdr.payload_bytes);
    memcpy(base + hc_off, hc, hc_n * 4);
    memcpy(base + zp_off, zp, zp_n * 4);
    memcpy(base + za_off, za, zp_n * 4);
    memset(base + fence_off, 0, 128);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = vk.compute_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U
    };
    if (vkAllocateCommandBuffers(vk.device, &cai, &cmd) != VK_SUCCESS) return 20;

    double min_cos = 1.0;
    double sum_cos = 0.0;
    uint32_t top8_hits = 0U, top8_tot = 0U, exact_top8 = 0U;
    bool ok = true;

    for (uint32_t il = 1U; il < SC_Q4LA_N_LAYERS; ++il) {
        uint32_t idx = il - 1U;
        uint64_t fseq = (uint64_t)il;
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        };
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &bi);
        pc_q4la_t pc = {
            .hc_bda        = slab.bda + hc_off,
            .z_prev_bda    = slab.bda + zp_off,
            .feat_bda      = slab.bda + feat_off,
            .u_i8_bda      = slab.bda + (uint64_t)idx * SC_Q4LA_RANK * SC_Q4LA_FEAT_DIM,
            .u_scale_bda   = slab.bda + u_i8_sz + (uint64_t)idx * SC_Q4LA_RANK * 4ULL,
            .u_out_bda     = slab.bda + uout_off,
            .v_f16_bda     = slab.bda + u_i8_sz + u_scale_sz + (uint64_t)idx * SC_Q4LA_EXPERTS * SC_Q4LA_RANK * 2ULL,
            .bias_bda      = slab.bda + u_i8_sz + u_scale_sz + v_f16_sz + (uint64_t)idx * SC_Q4LA_EXPERTS * 4ULL,
            .z_anchor_bda  = slab.bda + za_off,
            .out_bda       = slab.bda + out_off,
            .fence_bda     = slab.bda + fence_off,
            .fence_cnt_bda = slab.bda + fcnt_off,
            .fence_seq     = fseq,
            .x_scale       = meta[il].x_scale,
            .M             = M,
            .mode          = 0U,
            .pad           = 0U
        };
        sc_vk_cmd_dispatch(cmd, &pipe, &pc, M, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        pc.mode = 1U;
        sc_vk_cmd_dispatch(cmd, &pipe, &pc, 16U, 1U, 1U);
        sc_vk_cmd_barrier_compute(cmd);
        pc.mode = 2U;
        sc_vk_cmd_dispatch(cmd, &pipe, &pc, M, 1U, 1U);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U,
            .pCommandBuffers = &cmd
        };
        if (vkQueueSubmit(vk.compute_queue, 1U, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
            vkQueueWaitIdle(vk.compute_queue) != VK_SUCCESS) {
            ok = false;
            break;
        }
        uint64_t got_seq = *(volatile uint64_t *)(base + fence_off);
        if (got_seq != fseq) {
            fprintf(stderr, "Fence mismatch at L%u: got %llu expect %llu\n",
                    il, (unsigned long long)got_seq, (unsigned long long)fseq);
            ok = false;
            break;
        }
        const float *out_f = (const float *)(base + out_off);
        const float *ref_f = rf + (size_t)idx * zp_n;
        double c = cosine_sim(out_f, ref_f, zp_n);
        if (c < min_cos) min_cos = c;
        sum_cos += c;
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t gi[9], ri[9];
            float gv[9], rv[9];
            sc_q4la_top9(out_f + (size_t)m * SC_Q4LA_EXPERTS, gi, gv);
            sc_q4la_top9(ref_f + (size_t)m * SC_Q4LA_EXPERTS, ri, rv);
            uint32_t match = 0U;
            for (uint32_t a = 0; a < 8U; ++a)
                for (uint32_t b = 0; b < 8U; ++b)
                    if (gi[a] == ri[b]) { match++; break; }
            top8_hits += match;
            top8_tot  += 8U;
            if (match == 8U) exact_top8++;
        }
    }

    uint32_t verr = vk.validation_errors;
    uint32_t vwarn = vk.validation_warnings;
    sc_vk_slab_free(&vk, &slab);
    sc_vk_pipeline_destroy(&vk, &pipe);
    sc_vk_destroy(&vk);
    free(pay); free(hc); free(zp); free(za); free(rf);

    double avg_cos = sum_cos / (double)SC_Q4LA_PACKED;
    double recall  = top8_tot ? (100.0 * (double)top8_hits / (double)top8_tot) : 0.0;
    printf("[q4la test] M=%u layers=%u avg_cos=%.6f min_cos=%.6f top8_recall=%.2f%% (%u/%u) exact_top8=%u/%u vk_val=%u/%u\n",
           M, SC_Q4LA_PACKED, avg_cos, min_cos, recall, top8_hits, top8_tot,
           exact_top8, SC_Q4LA_PACKED * M, verr, vwarn);
    if (!ok || min_cos < 0.999 || verr != 0U || vwarn != 0U) {
        fprintf(stderr, "Q4LA GPU TEST FAILED\n");
        return 21;
    }
    printf("Q4LA GPU TEST PASSED (0 failures)\n");
    return 0;
}
