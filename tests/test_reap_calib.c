#define WIN32_LEAN_AND_MEAN
#include "scoria_gguf.h"
#include "scoria_io.h"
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

static void test_reap_select_kept(void) {
    sc_reap_calib_file_t *cf = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    CHECK(cf != NULL, "OOM");
    sc_reap_calib_init(cf, 5U, 16U, 4U, 4U);

    /* Layer 0: active experts with distinct scores + tie-breaking on count & tie_scores */
    cf->stats[0][12].count = 2U;  cf->stats[0][12].sum_reap = 10.0; /* score = 5.0 */
    cf->stats[0][3].count  = 10U; cf->stats[0][3].sum_reap  = 30.0; /* score = 3.0, count=10 */
    cf->stats[0][9].count  = 4U;  cf->stats[0][9].sum_reap  = 12.0; /* score = 3.0, count=4  */
    cf->stats[0][1].count  = 5U;  cf->stats[0][1].sum_reap  = 5.0;  /* score = 1.0 */
    /* Dead experts (count=0): rank by tie_scores descending */
    double ties[16] = {0};
    ties[15] = 2.5;
    ties[7]  = 1.2;
    ties[2]  = 0.8;

    uint32_t kept[8] = {0};
    sc_reap_layer_summary_t ls = {0};
    CHECK(sc_reap_select_kept_experts(NULL, 0U, 16U, 6U, ties, kept, &ls) < 0, "NULL cf guard");
    CHECK(sc_reap_select_kept_experts(cf, 0U, 16U, 0U, ties, kept, &ls) < 0, "keep=0 guard");
    CHECK(sc_reap_select_kept_experts(cf, 0U, 16U, 17U, ties, kept, &ls) < 0, "keep>orig guard");
    CHECK(sc_reap_select_kept_experts(cf, 0U, 16U, 6U, ties, kept, &ls) == 0, "select keep=6 failed");

    /* Expected kept: 4 active (1,3,9,12) + top-2 dead by tie_scores (7,15), sorted ascending */
    const uint32_t exp6[6] = { 1U, 3U, 7U, 9U, 12U, 15U };
    for (uint32_t i = 0U; i < 6U; ++i) {
        CHECK(kept[i] == exp6[i], "kept[%u]=%u (expected %u)", i, kept[i], exp6[i]);
    }
    CHECK(ls.active_count == 4U && ls.dead_count == 12U, "active/dead mismatch");

    /* Keep top-2 active only: should pick 12 (5.0) and 3 (3.0, count=10 > 9's count=4) */
    CHECK(sc_reap_select_kept_experts(cf, 0U, 16U, 2U, ties, kept, &ls) == 0, "select keep=2 failed");
    CHECK(kept[0] == 3U && kept[1] == 12U, "keep=2 got (%u,%u)", kept[0], kept[1]);
    CHECK(fabs(ls.min_kept_score - 3.0) < 1e-12 && fabs(ls.max_pruned_score - 3.0) < 1e-12,
          "boundary scores mismatch");

    free(cf);
    printf("PASS: REAP expert ranking, tie-breaking, ascending sort, and guards\n");
}

typedef struct {
    uint8_t *buf;
    size_t   len, cap;
} t_wbuf_t;

static void tw_put(t_wbuf_t *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2U : 4096U;
        while (nc < b->len + n) nc *= 2U;
        b->buf = (uint8_t *)realloc(b->buf, nc);
        b->cap = nc;
    }
    memcpy(b->buf + b->len, p, n);
    b->len += n;
}
static void tw_u32(t_wbuf_t *b, uint32_t v) { tw_put(b, &v, 4U); }
static void tw_u64(t_wbuf_t *b, uint64_t v) { tw_put(b, &v, 8U); }
static void tw_str(t_wbuf_t *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    tw_u64(b, n);
    tw_put(b, s, (size_t)n);
}

static bool resolve_sibling_exe(const char *name, char *out, size_t cap) {
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        char *sl = strrchr(exe, '\\');
        if (sl) {
            *sl = '\0';
            snprintf(out, cap, "%s\\%s", exe, name);
            if (GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES) return true;
        }
    }
    snprintf(out, cap, "build\\%s", name);
    return GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES;
}

static void test_reap_prune_tool_roundtrip(void) {
    char tool_exe[MAX_PATH];
    if (!resolve_sibling_exe("scoria_reap_prune.exe", tool_exe, sizeof(tool_exe))) {
        printf("SKIP: scoria_reap_prune.exe not found alongside test binary\n");
        return;
    }

    char tmp_dir[MAX_PATH], p_s1[MAX_PATH], p_s2[MAX_PATH], p_reap[MAX_PATH];
    char p_out[MAX_PATH], p_ev[MAX_PATH], p_od[MAX_PATH];
    DWORD tn = GetTempPathA(MAX_PATH, tmp_dir);
    CHECK(tn > 0 && tn < MAX_PATH, "GetTempPathA failed");
    snprintf(p_s1,   sizeof(p_s1),   "%sscoria_t_prune_s1.gguf", tmp_dir);
    snprintf(p_s2,   sizeof(p_s2),   "%sscoria_t_prune_s2.gguf", tmp_dir);
    snprintf(p_reap, sizeof(p_reap), "%sscoria_t_prune.reap",    tmp_dir);
    snprintf(p_out,  sizeof(p_out),  "%sscoria_t_pruned.gguf",   tmp_dir);
    snprintf(p_ev,   sizeof(p_ev),   "%sscoria_t_pruned_even.scpack", tmp_dir);
    snprintf(p_od,   sizeof(p_od),   "%sscoria_t_pruned_odd.scpack",  tmp_dir);
    DeleteFileA(p_s1); DeleteFileA(p_s2); DeleteFileA(p_reap);
    DeleteFileA(p_out); DeleteFileA(p_ev); DeleteFileA(p_od);

    /* Minimal valid 2-layer (1 trunk L0 + 1 MTP L1) synthetic GGUF v3 with 8 experts -> prune to 4 (keep MTP at 8) */
    const uint32_t NL = 2U, NE = 8U, NU = 2U, K = 256U, FF = 16U;
    const uint32_t exp_slice_bytes = (uint32_t)sizeof(sc_block_q4_k_t) * FF; /* 144 * 16 = 2304 B */
    const uint32_t rtr_bytes       = NE * K * 4U;

    /* Prepare distinct traceable bytes for each expert slice & router row */
    uint8_t *rtr0 = (uint8_t *)calloc(1U, rtr_bytes);
    uint8_t *rtr1 = (uint8_t *)calloc(1U, rtr_bytes);
    uint8_t *exp0 = (uint8_t *)calloc(NE, exp_slice_bytes);
    uint8_t *exp1 = (uint8_t *)calloc(NE, exp_slice_bytes);
    uint8_t *ple  = (uint8_t *)calloc(16U, 80U);
    CHECK(rtr0 && rtr1 && exp0 && exp1 && ple, "OOM synth");
    for (uint32_t e = 0U; e < NE; ++e) {
        float *rr0 = (float *)(rtr0 + (size_t)e * K * 4U);
        float *rr1 = (float *)(rtr1 + (size_t)e * K * 4U);
        for (uint32_t c = 0U; c < K; ++c) {
            rr0[c] = (float)(e + 1U) + 0.001f * (float)c;
            rr1[c] = 100.0f + (float)(e + 1U);
        }
        memset(exp0 + (size_t)e * exp_slice_bytes, (int)(0x20U + e), exp_slice_bytes);
        memset(exp1 + (size_t)e * exp_slice_bytes, (int)(0x60U + e), exp_slice_bytes);
    }

    /* Build Shard 1 (8 tensors: blk.{0,1}.{ffn_gate_inp,ffn_gate_exps,ffn_up_exps,ffn_down_exps}) */
    {
        t_wbuf_t hdr = {0}, data = {0};
        uint64_t rel = 0ULL;
        const char *t_names[8] = {
            "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
            "blk.1.ffn_gate_inp.weight", "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"
        };
        const uint8_t *t_ptrs[8] = { rtr0, exp0, exp0, exp0, rtr1, exp1, exp1, exp1 };
        tw_u32(&hdr, 0x46554747U); tw_u32(&hdr, 3U); tw_u64(&hdr, 8ULL); tw_u64(&hdr, 9ULL);
        tw_str(&hdr, "general.architecture"); tw_u32(&hdr, 8U); tw_str(&hdr, "qwen4exp");
        tw_str(&hdr, "general.alignment");    tw_u32(&hdr, 4U); tw_u32(&hdr, 32U);
        tw_str(&hdr, "split.no");             tw_u32(&hdr, 4U); tw_u32(&hdr, 0U);
        tw_str(&hdr, "split.count");          tw_u32(&hdr, 4U); tw_u32(&hdr, 2U);
        tw_str(&hdr, "qwen4exp.block_count");        tw_u32(&hdr, 4U); tw_u32(&hdr, NL);
        tw_str(&hdr, "qwen4exp.embedding_length");   tw_u32(&hdr, 4U); tw_u32(&hdr, K);
        tw_str(&hdr, "qwen4exp.expert_count");       tw_u32(&hdr, 4U); tw_u32(&hdr, NE);
        tw_str(&hdr, "qwen4exp.expert_used_count");  tw_u32(&hdr, 4U); tw_u32(&hdr, NU);
        tw_str(&hdr, "qwen4exp.nextn_predict_layers"); tw_u32(&hdr, 4U); tw_u32(&hdr, 1U);

        for (uint32_t i = 0U; i < 8U; ++i) {
            bool is_rtr = ((i & 3U) == 0U);
            uint64_t nb = is_rtr ? (uint64_t)rtr_bytes : (uint64_t)NE * exp_slice_bytes;
            tw_str(&hdr, t_names[i]);
            tw_u32(&hdr, is_rtr ? 2U : 3U);
            if (is_rtr) { tw_u64(&hdr, K); tw_u64(&hdr, NE); tw_u32(&hdr, SC_TYPE_F32); }
            else        { tw_u64(&hdr, K); tw_u64(&hdr, FF); tw_u64(&hdr, NE); tw_u32(&hdr, SC_TYPE_Q4_K); }
            rel = (rel + 31ULL) & ~31ULL;
            tw_u64(&hdr, rel);
            while (data.len < rel) { uint8_t z = 0; tw_put(&data, &z, 1U); }
            tw_put(&data, t_ptrs[i], (size_t)nb);
            rel += nb;
        }
        while ((hdr.len & 31U) != 0U) { uint8_t z = 0; tw_put(&hdr, &z, 1U); }
        FILE *f = fopen(p_s1, "wb");
        CHECK(f != NULL, "write synth s1");
        if (f) {
            fwrite(hdr.buf, 1U, hdr.len, f);
            fwrite(data.buf, 1U, data.len, f);
            fclose(f);
        }
        free(hdr.buf); free(data.buf);
    }
    /* Build Shard 2 (PLE [128, 16] Q4_1) */
    {
        t_wbuf_t hdr = {0};
        tw_u32(&hdr, 0x46554747U); tw_u32(&hdr, 3U); tw_u64(&hdr, 1ULL); tw_u64(&hdr, 3ULL);
        tw_str(&hdr, "general.alignment"); tw_u32(&hdr, 4U); tw_u32(&hdr, 32U);
        tw_str(&hdr, "split.no");          tw_u32(&hdr, 4U); tw_u32(&hdr, 1U);
        tw_str(&hdr, "split.count");       tw_u32(&hdr, 4U); tw_u32(&hdr, 2U);
        tw_str(&hdr, "per_layer_token_embd.weight"); tw_u32(&hdr, 2U);
        tw_u64(&hdr, 128ULL); tw_u64(&hdr, 16ULL); tw_u32(&hdr, SC_TYPE_Q4_1); tw_u64(&hdr, 0ULL);
        while ((hdr.len & 31U) != 0U) { uint8_t z = 0; tw_put(&hdr, &z, 1U); }
        FILE *f = fopen(p_s2, "wb");
        CHECK(f != NULL, "write synth s2");
        if (f) {
            fwrite(hdr.buf, 1U, hdr.len, f);
            fwrite(ple, 1U, 16U * 80U, f);
            fclose(f);
        }
        free(hdr.buf);
    }

    /* Calibration selecting original eids {1, 3, 5, 7} on L0 */
    sc_reap_calib_file_t *cf = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    sc_reap_calib_init(cf, NL, NE, 1U, NU);
    cf->total_tokens = 100ULL;
    cf->stats[0][1].count = 10ULL; cf->stats[0][1].sum_reap = 40.0;
    cf->stats[0][3].count = 10ULL; cf->stats[0][3].sum_reap = 80.0;
    cf->stats[0][5].count = 10ULL; cf->stats[0][5].sum_reap = 20.0;
    cf->stats[0][7].count = 10ULL; cf->stats[0][7].sum_reap = 60.0;
    cf->stats[0][0].count = 10ULL; cf->stats[0][0].sum_reap = 5.0;
    CHECK(sc_reap_calib_save_merge(cf, p_reap) == 0, "save synth reap");
    free(cf);

    char cmdline[2048];
    snprintf(cmdline, sizeof(cmdline),
             "\"%s\" -m \"%s\" \"%s\" --reap \"%s\" --keep 4 --out-gguf \"%s\" --even \"%s\" --odd \"%s\"",
             tool_exe, p_s1, p_s2, p_reap, p_out, p_ev, p_od);
    STARTUPINFOA si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    CHECK(CreateProcessA(NULL, cmdline, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi) != 0,
          "CreateProcess scoria_reap_prune failed (err=%lu)", (unsigned long)GetLastError());
    WaitForSingleObject(pi.hProcess, 30000);
    DWORD exit_code = 999;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    CHECK(exit_code == 0, "scoria_reap_prune exit=%lu", (unsigned long)exit_code);

    char err[256] = {0};
    sc_gguf_index_t *pidx = NULL;
    CHECK(sc_gguf_load(&pidx, p_out, p_s2, false, err, sizeof(err)) == 0, "sc_gguf_load pruned: %s", err);
    if (pidx) {
        CHECK(pidx->hp.n_experts == 4U, "pruned n_experts=%u", pidx->hp.n_experts);
        CHECK(pidx->layer_n_experts[0] == 4U && pidx->layer_n_experts[1] == 8U,
              "layer_n_experts=(%u,%u)", pidx->layer_n_experts[0], pidx->layer_n_experts[1]);
        const sc_tensor_info_t *tr0 = sc_gguf_find_tensor(pidx, "blk.0.ffn_gate_inp.weight");
        CHECK(tr0 && tr0->dims[1] == 4U, "pruned router dims[1]");

        /* Verify exact payload bytes for kept eids {1,3,5,7} in pruned GGUF + .scpack */
        const uint32_t exp_kept[4] = { 1U, 3U, 5U, 7U };
        FILE *fg = fopen(p_out, "rb");
        CHECK(fg != NULL, "reopen pruned gguf");
        if (fg) {
            float row_buf[256];
            for (uint32_t k = 0U; k < 4U; ++k) {
                _fseeki64(fg, (int64_t)(tr0->file_off + (uint64_t)k * K * 4ULL), SEEK_SET);
                fread(row_buf, sizeof(float), K, fg);
                CHECK(fabsf(row_buf[0] - (float)(exp_kept[k] + 1U)) < 1e-6f,
                      "router row %u val=%.2f", k, row_buf[0]);
            }
            fclose(fg);
        }
        sc_scpack_hdr_t *sh = (sc_scpack_hdr_t *)malloc(sizeof(sc_scpack_hdr_t));
        FILE *fe = fopen(p_ev, "rb");
        FILE *fo = fopen(p_od, "rb");
        CHECK(sh && fe && fo, "open pruned scpacks");
        if (sh && fe && fo) {
            fread(sh, sizeof(*sh), 1U, fe);
            CHECK(sh->magic == SC_SCPACK_MAGIC && sh->version == SC_SCPACK_VERSION &&
                  sh->n_experts == 4U && sh->offset_table[0][0] != UINT64_MAX &&
                  sh->offset_table[0][1] == UINT64_MAX && sh->offset_table[1][6] != UINT64_MAX,
                  "even scpack header mismatch");
            uint8_t *buf = (uint8_t *)malloc(exp_slice_bytes);
            _fseeki64(fe, (int64_t)sh->offset_table[0][0], SEEK_SET);
            fread(buf, 1U, exp_slice_bytes, fe);
            CHECK(buf[0] == (uint8_t)(0x20U + exp_kept[0]), "even L0 E0 byte=0x%02x", buf[0]);
            fread(sh, sizeof(*sh), 1U, fo);
            CHECK(sh->offset_table[0][3] != UINT64_MAX && sh->offset_table[0][2] == UINT64_MAX &&
                  sh->offset_table[1][7] != UINT64_MAX, "odd scpack header mismatch");
            _fseeki64(fo, (int64_t)sh->offset_table[0][3], SEEK_SET);
            fread(buf, 1U, exp_slice_bytes, fo);
            CHECK(buf[0] == (uint8_t)(0x20U + exp_kept[3]), "odd L0 E3 byte=0x%02x", buf[0]);
            free(buf);
        }
        if (fe) fclose(fe);
        if (fo) fclose(fo);
        free(sh);
        sc_gguf_free(pidx);
    }

    DeleteFileA(p_s1); DeleteFileA(p_s2); DeleteFileA(p_reap);
    DeleteFileA(p_out); DeleteFileA(p_ev); DeleteFileA(p_od);
    free(rtr0); free(rtr1); free(exp0); free(exp1); free(ple);
    printf("PASS: scoria_reap_prune GGUF + dual-NVMe .scpack end-to-end roundtrip\n");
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

static void test_reap_load_proxies(void) {
    float p_fb[2U * 8U];
    CHECK(sc_reap_load_proxies(NULL, 2U, 4U, 8U, p_fb) == 0, "NULL path fallback failed");
    for (uint32_t i = 0U; i < 16U; ++i) CHECK(p_fb[i] == 1.0f, "fallback proxy must be 1.0");

    sc_reap_calib_file_t *cf = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    CHECK(cf != NULL, "OOM");
    sc_reap_calib_init(cf, 2U, 6U, 1U, 2U);
    /* Active experts 1, 3, 5 (mean_act_norm = 2.0, 4.0, 6.0 -> layer mean = 4.0 -> proxies 0.5, 1.0, 1.5) */
    cf->stats[0][1].count = 2ULL; cf->stats[0][1].sum_reap = 2.0; cf->stats[0][1].sum_act_norm = 4.0;
    cf->stats[0][3].count = 2ULL; cf->stats[0][3].sum_reap = 4.0; cf->stats[0][3].sum_act_norm = 8.0;
    cf->stats[0][5].count = 2ULL; cf->stats[0][5].sum_reap = 6.0; cf->stats[0][5].sum_act_norm = 12.0;

    char tmp_dir[MAX_PATH], tmp_path[MAX_PATH];
    DWORD tn = GetTempPathA(MAX_PATH, tmp_dir);
    CHECK(tn > 0 && tn < MAX_PATH, "GetTempPathA failed");
    snprintf(tmp_path, sizeof(tmp_path), "%sscoria_test_ace_proxy.reap", tmp_dir);
    DeleteFileA(tmp_path);
    CHECK(sc_reap_calib_save_merge(cf, tmp_path) == 0, "save proxy .reap failed");

    /* Direct 6 -> 6 load */
    float p6[8] = {0};
    CHECK(sc_reap_load_proxies(tmp_path, 1U, 6U, 8U, p6) == 0, "direct load failed");
    CHECK(fabsf(p6[0] - 1.0f) < 1e-6f && fabsf(p6[1] - 0.5f) < 1e-6f &&
          fabsf(p6[3] - 1.0f) < 1e-6f && fabsf(p6[5] - 1.5f) < 1e-6f, "direct proxy values mismatch");

    /* Pruned 6 -> 3 remap (keeps 1, 3, 5 -> slots 0, 1, 2) */
    float p3[8] = {0};
    CHECK(sc_reap_load_proxies(tmp_path, 1U, 3U, 8U, p3) == 0, "remapped load failed");
    CHECK(fabsf(p3[0] - 0.5f) < 1e-6f && fabsf(p3[1] - 1.0f) < 1e-6f && fabsf(p3[2] - 1.5f) < 1e-6f,
          "remapped proxy values mismatch");

    DeleteFileA(tmp_path);
    free(cf);
    printf("PASS: ACE L2 proxy extraction, normalization, fallback, and 256->pruned remap\n");
}

int main(void) {
    test_reap_format_and_merge();
    test_reap_select_kept();
    test_reap_load_proxies();
    test_reap_prune_tool_roundtrip();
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
