#include "scoria_gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define CHECK(cond, msg, ...) do {                                              \
    if (!(cond)) {                                                              \
        fprintf(stderr, "[FAIL] " msg "\n", ##__VA_ARGS__);                     \
        return 1;                                                               \
    }                                                                           \
} while (0)

static bool is_expert_tensor_name(const char *name) {
    return strstr(name, "_exps.weight") != NULL;
}

static uint64_t fnv1a_bytes(const uint8_t *p, size_t n, uint64_t *out_nonzero) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t nz = 0;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
        if (p[i] != 0) nz++;
    }
    *out_nonzero = nz;
    return h;
}

#ifdef _WIN32
static int win32_nobuf_spot_read(
    HANDLE                hFile,
    uint64_t              file_size,
    uint8_t              *aligned_buf,
    size_t                buf_cap,
    const sc_slice_loc_t *loc,
    const char           *label
) {
    CHECK(loc->aligned_off % SC_SECTOR_SIZE == 0, "%s aligned_off not 4KB-aligned", label);
    CHECK(loc->aligned_len % SC_SECTOR_SIZE == 0, "%s aligned_len not 4KB-aligned", label);
    CHECK(loc->aligned_len <= buf_cap, "%s aligned_len (%u) exceeds buffer (%zu)",
          label, loc->aligned_len, buf_cap);
    CHECK(loc->file_off + loc->logical_len <= file_size, "%s exceeds file_size", label);

    LARGE_INTEGER pos;
    pos.QuadPart = (LONGLONG)loc->aligned_off;
    CHECK(SetFilePointerEx(hFile, pos, NULL, FILE_BEGIN) != 0,
          "%s SetFilePointerEx failed (err=%lu)", label, (unsigned long)GetLastError());

    DWORD got = 0;
    CHECK(ReadFile(hFile, aligned_buf, (DWORD)loc->aligned_len, &got, NULL) != 0,
          "%s ReadFile(NO_BUFFERING) failed (err=%lu)", label, (unsigned long)GetLastError());

    uint64_t rem = file_size - loc->aligned_off;
    uint64_t expected = rem < (uint64_t)loc->aligned_len ? rem : (uint64_t)loc->aligned_len;
    CHECK((uint64_t)got == expected, "%s short read: got %lu, expected %llu",
          label, (unsigned long)got, (unsigned long long)expected);
    CHECK((uint64_t)got >= (uint64_t)loc->head_pad + (uint64_t)loc->logical_len,
          "%s read did not cover logical payload", label);

    uint64_t nz = 0;
    uint64_t hash = fnv1a_bytes(aligned_buf + loc->head_pad, loc->logical_len, &nz);
    CHECK(nz > 0, "%s payload is all zeros!", label);
    printf("  [OK] NO_BUFFERING %-24s off=%12llu al_off=%12llu pad=%4u len=%7u al_len=%7u nz=%7llu fnv=%016llx\n",
           label,
           (unsigned long long)loc->file_off,
           (unsigned long long)loc->aligned_off,
           (unsigned)loc->head_pad,
           loc->logical_len,
           loc->aligned_len,
           (unsigned long long)nz,
           (unsigned long long)hash);
    return 0;
}
#endif

int main(int argc, char **argv) {
    const char *shard1 = NULL;
    const char *shard2 = NULL;
    bool header_only = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--header-only") == 0) {
            header_only = true;
        } else if (!shard1) {
            shard1 = argv[i];
        } else if (!shard2) {
            shard2 = argv[i];
        } else {
            fprintf(stderr, "Usage: %s <shard1_path> <shard2_path> [--header-only]\n", argv[0]);
            return 2;
        }
    }
    if (!shard1 || !shard2) {
        fprintf(stderr, "Usage: %s <shard1_path> <shard2_path> [--header-only]\n", argv[0]);
        return 2;
    }

    char err[256] = {0};
    sc_gguf_index_t *idx = NULL;
    int rc = sc_gguf_load(&idx, shard1, shard2, header_only, err, sizeof(err));
    CHECK(rc == 0 && idx != NULL, "sc_gguf_load failed (%d): %s", rc, err);

    const sc_hparams_t *hp = &idx->hp;
    printf("=== Scoria GGUF v3 Audit (%s) ===\n", header_only ? "header-only" : "full-shards");
    printf("Shard 1: %u tensors, data_offset=%llu, file_size=%llu\n",
           idx->shards[0].n_tensors,
           (unsigned long long)idx->shards[0].data_offset,
           (unsigned long long)idx->shards[0].file_size);
    printf("Shard 2: %u tensors, data_offset=%llu, file_size=%llu\n",
           idx->shards[1].n_tensors,
           (unsigned long long)idx->shards[1].data_offset,
           (unsigned long long)idx->shards[1].file_size);

    /* 1. Tensor counts & split metadata */
    CHECK(idx->shards[0].n_tensors == 911U, "expected 911 tensors in shard 1, got %u", idx->shards[0].n_tensors);
    CHECK(idx->shards[1].n_tensors == 1U,   "expected 1 tensor in shard 2, got %u", idx->shards[1].n_tensors);
    CHECK(idx->n_tensors == 912U,           "expected 912 total tensors, got %u", idx->n_tensors);
    CHECK(idx->shards[0].split_no == 0U && idx->shards[0].split_count == 2U, "shard 1 split meta mismatch");
    CHECK(idx->shards[1].split_no == 1U && idx->shards[1].split_count == 2U, "shard 2 split meta mismatch");
    CHECK(idx->shards[0].split_tensors_count == 912U && idx->shards[1].split_tensors_count == 912U,
          "split.tensors.count mismatch");

    /* 2. qwen4exp hyperparameters */
    CHECK(strcmp(hp->arch, "qwen4exp") == 0, "unexpected arch '%s'", hp->arch);
    CHECK(hp->n_layers == SC_N_LAYERS, "n_layers=%u", hp->n_layers);
    CHECK(hp->n_experts == SC_N_EXPERTS, "n_experts=%u", hp->n_experts);
    CHECK(hp->n_experts_used == SC_N_EXPERTS_USED, "n_experts_used=%u", hp->n_experts_used);
    CHECK(hp->hidden_size == SC_HIDDEN_SIZE, "hidden_size=%u", hp->hidden_size);
    CHECK(hp->hc_count == SC_HC_COUNT && hp->hc_low_rank == SC_HC_LOW_RANK, "hc mismatch");
    CHECK(hp->moe_ff_dim == SC_MOE_FF_DIM && hp->shared_ff_dim == SC_SHARED_FF_DIM, "ff dim mismatch");
    CHECK(hp->n_heads_q == SC_N_HEADS_Q && hp->n_heads_kv == SC_N_HEADS_KV, "head count mismatch");
    CHECK(hp->key_length == SC_HEAD_DIM && hp->value_length == SC_HEAD_DIM, "head dim mismatch");
    CHECK(hp->rope_dim == SC_ROPE_DIM, "rope_dim=%u", hp->rope_dim);
    CHECK(hp->rope_sections[0] == 11 && hp->rope_sections[1] == 11 &&
          hp->rope_sections[2] == 10 && hp->rope_sections[3] == 0, "rope_sections mismatch");
    CHECK(fabsf(hp->rope_freq_base - 1e7f) < 1.0f, "rope_freq_base=%g", hp->rope_freq_base);
    CHECK(fabsf(hp->rms_eps - 1e-6f) < 1e-9f, "rms_eps=%g", hp->rms_eps);
    CHECK(hp->idx_head_count == SC_QSA_IDX_HEADS && hp->idx_key_length == SC_QSA_IDX_DIM &&
          hp->idx_top_k == SC_QSA_TOP_K, "QSA indexer hparams mismatch");
    CHECK(hp->ssm_group_count == SC_SSM_K_HEADS && hp->ssm_time_step_rank == SC_SSM_V_HEADS &&
          hp->ssm_state_size == SC_SSM_D_STATE && hp->ssm_conv_kernel == SC_SSM_CONV_KERNEL &&
          hp->ssm_inner_size == SC_SSM_INNER_SIZE, "DeltaNet hparams mismatch");
    CHECK(hp->n_ple_layers == 1U && hp->ple_layers[0] == (int32_t)SC_PLE_LAYER, "PLE layers mismatch");
    CHECK(hp->ple_ngram_size == SC_PLE_NGRAM_SIZE && hp->ple_heads_per_ngram == SC_PLE_HEADS_PER_NGRAM &&
          hp->ple_dim == SC_PLE_DIM && hp->ple_conv_kernel == SC_PLE_CONV_KERNEL, "PLE hparams mismatch");
    CHECK(hp->vocab_size == SC_VOCAB_SIZE, "vocab_size=%u", hp->vocab_size);
    CHECK(hp->ple_layer_multipliers[0] != 0 && hp->ple_layer_multipliers[1] != 0 &&
          hp->ple_layer_multipliers[2] != 0, "ple.layer_multipliers missing");
    CHECK(hp->ple_head_offsets[0] == 0ULL, "PLE head_offsets[0] != 0");
    for (uint32_t h = 0; h + 1U < SC_PLE_N_HEADS; ++h) {
        CHECK(hp->ple_head_offsets[h] + hp->ple_head_vocab_sizes[h] == hp->ple_head_offsets[h + 1U],
              "PLE head %u offset continuity mismatch", h);
    }
    uint64_t ple_used_rows = hp->ple_head_offsets[15] + hp->ple_head_vocab_sizes[15];
    CHECK(ple_used_rows > 0ULL && ple_used_rows <= SC_PLE_TOTAL_ROWS,
          "PLE used rows (%llu) out of range (total=%llu)",
          (unsigned long long)ple_used_rows, (unsigned long long)SC_PLE_TOTAL_ROWS);

    uint32_t n_rec = 0, n_qsa = 0;
    for (uint32_t l = 0; l < SC_N_LAYERS; ++l) {
        bool expect_rec = (l < SC_N_LAYERS_MAIN) && ((l % SC_QSA_INTERVAL) != (SC_QSA_INTERVAL - 1U));
        CHECK((hp->recurrent_layers[l] != 0) == expect_rec, "recurrent_layers[%u] mismatch", l);
        CHECK(hp->compress_ratios[l] == (expect_rec ? 0 : (int32_t)SC_QSA_COMPRESS_RATIO),
              "compress_ratios[%u]=%d mismatch", l, hp->compress_ratios[l]);
        if (expect_rec) n_rec++; else n_qsa++;
    }
    CHECK(n_rec == 30U && n_qsa == 11U, "layer mix mismatch: rec=%u qsa=%u", n_rec, n_qsa);

    /* 3. Quant type breakdown & non-expert vs routed-expert MiB */
    uint32_t type_cnt[SC_TYPE_COUNT]   = {0};
    uint64_t type_bytes[SC_TYPE_COUNT] = {0};
    uint64_t s1_non_exp = 0, s2_non_exp = 0, routed_exp = 0;

    for (uint32_t i = 0; i < idx->n_tensors; ++i) {
        const sc_tensor_info_t *t = &idx->tensors[i];
        CHECK(t->ggml_type < SC_TYPE_COUNT, "invalid ggml_type %u", t->ggml_type);
        type_cnt[t->ggml_type]++;
        type_bytes[t->ggml_type] += t->nbytes;
        if (is_expert_tensor_name(t->name)) {
            routed_exp += t->nbytes;
        } else if (t->shard_id == 0) {
            s1_non_exp += t->nbytes;
        } else {
            s2_non_exp += t->nbytes;
        }
    }

    const uint32_t active_types[7] = {
        SC_TYPE_F32, SC_TYPE_Q4_1, SC_TYPE_Q8_0,
        SC_TYPE_Q4_K, SC_TYPE_Q5_K, SC_TYPE_IQ4_XS, SC_TYPE_BF16
    };
    uint32_t active_sum = 0;
    printf("\nQuantization Type Breakdown:\n");
    for (int i = 0; i < 7; ++i) {
        uint32_t ty = active_types[i];
        sc_type_traits_t tr = sc_ggml_type_traits(ty);
        CHECK(type_cnt[ty] > 0, "expected active type %s (%u) count > 0", tr.name, ty);
        active_sum += type_cnt[ty];
        printf("  %-6s (id=%2u): %3u tensors, %13llu B (%8.2f MiB)\n",
               tr.name, ty, type_cnt[ty],
               (unsigned long long)type_bytes[ty],
               (double)type_bytes[ty] / 1048576.0);
    }
    CHECK(active_sum == 912U, "unaccounted quant types: active_sum=%u", active_sum);
    CHECK(type_cnt[SC_TYPE_F32]    == 335U, "F32 count=%u",    type_cnt[SC_TYPE_F32]);
    CHECK(type_cnt[SC_TYPE_Q4_1]   == 1U,   "Q4_1 count=%u",   type_cnt[SC_TYPE_Q4_1]);
    CHECK(type_cnt[SC_TYPE_Q8_0]   == 433U, "Q8_0 count=%u",   type_cnt[SC_TYPE_Q8_0]);
    CHECK(type_cnt[SC_TYPE_Q4_K]   == 30U,  "Q4_K count=%u",   type_cnt[SC_TYPE_Q4_K]);
    CHECK(type_cnt[SC_TYPE_Q5_K]   == 30U,  "Q5_K count=%u",   type_cnt[SC_TYPE_Q5_K]);
    CHECK(type_cnt[SC_TYPE_IQ4_XS] == 60U,  "IQ4_XS count=%u", type_cnt[SC_TYPE_IQ4_XS]);
    CHECK(type_cnt[SC_TYPE_BF16]   == 23U,  "BF16 count=%u",   type_cnt[SC_TYPE_BF16]);

    printf("\nMemory Breakdown:\n");
    printf("  Shard 1 Non-Expert: %13llu B (%8.2f MiB)\n", (unsigned long long)s1_non_exp, (double)s1_non_exp / 1048576.0);
    printf("  Shard 2 PLE Table : %13llu B (%8.2f MiB)\n", (unsigned long long)s2_non_exp, (double)s2_non_exp / 1048576.0);
    printf("  Total Non-Expert  : %13llu B (%8.2f MiB)\n",
           (unsigned long long)(s1_non_exp + s2_non_exp), (double)(s1_non_exp + s2_non_exp) / 1048576.0);
    printf("  Routed Experts    : %13llu B (%8.2f MiB)\n", (unsigned long long)routed_exp, (double)routed_exp / 1048576.0);

    CHECK(s1_non_exp == 3140578816ULL,  "Shard 1 non-expert bytes mismatch");
    CHECK(s2_non_exp == 12800286720ULL, "Shard 2 PLE bytes mismatch");
    CHECK(routed_exp == 19478347776ULL, "Routed experts bytes mismatch");

    if (!header_only) {
        CHECK(idx->shards[0].tensor_data_end == idx->shards[0].file_size,
              "Shard 1 tensor_data_end (%llu) != file_size (%llu)",
              (unsigned long long)idx->shards[0].tensor_data_end,
              (unsigned long long)idx->shards[0].file_size);
        CHECK(idx->shards[1].tensor_data_end == idx->shards[1].file_size,
              "Shard 2 tensor_data_end (%llu) != file_size (%llu)",
              (unsigned long long)idx->shards[1].tensor_data_end,
              (unsigned long long)idx->shards[1].file_size);
    }

    /* 4. Audit 100% of 10,496 experts (31,488 slices) & exact 3 size classes */
    CHECK(idx->expert_tensors_found == SC_N_LAYERS * SC_EXP_N_PROJS,
          "expert_tensors_found=%u (expected %u)", idx->expert_tensors_found, SC_N_LAYERS * SC_EXP_N_PROJS);

    uint32_t cnt_a = 0, cnt_b = 0, cnt_c = 0;
    for (uint32_t l = 0; l < SC_N_LAYERS; ++l) {
        for (uint32_t e = 0; e < SC_N_EXPERTS; ++e) {
            uint32_t exp_bytes = 0;
            for (uint32_t p = 0; p < SC_EXP_N_PROJS; ++p) {
                const sc_slice_loc_t *loc = &idx->expert_loc[l][e][p];
                CHECK(loc->shard_id == 0, "expert L%u E%u P%u shard_id=%u", l, e, p, loc->shard_id);
                CHECK(loc->logical_len > 0 && (loc->logical_len % SC_SECTOR_SIZE) == 0,
                      "expert L%u E%u P%u logical_len=%u not 4KB multiple", l, e, p, loc->logical_len);
                CHECK((loc->aligned_off % SC_SECTOR_SIZE) == 0,
                      "expert L%u E%u P%u aligned_off not 4KB-aligned", l, e, p);
                CHECK((loc->aligned_len % SC_SECTOR_SIZE) == 0,
                      "expert L%u E%u P%u aligned_len not 4KB-aligned", l, e, p);
                CHECK((loc->head_pad % 32U) == 0,
                      "expert L%u E%u P%u head_pad=%u not 32B-aligned", l, e, p, loc->head_pad);
                CHECK(loc->aligned_off + loc->head_pad == loc->file_off, "offset reconstruction error");
                CHECK((uint64_t)loc->head_pad + loc->logical_len <= loc->aligned_len, "aligned_len too small");
                exp_bytes += loc->logical_len;
            }
            if (l >= 3U && l <= 32U) {
                CHECK(exp_bytes == SC_EXP_CLASS_A_BYTES, "L%u E%u expected 1664 KiB, got %u B", l, e, exp_bytes);
                CHECK(idx->expert_loc[l][e][SC_EXP_GATE].ggml_type == SC_TYPE_IQ4_XS &&
                      idx->expert_loc[l][e][SC_EXP_UP].ggml_type   == SC_TYPE_IQ4_XS &&
                      idx->expert_loc[l][e][SC_EXP_DOWN].ggml_type == SC_TYPE_Q4_K,
                      "L%u E%u class A quant type mismatch", l, e);
                cnt_a++;
            } else if (l < 40U) {
                CHECK(exp_bytes == SC_EXP_CLASS_B_BYTES, "L%u E%u expected 2112 KiB, got %u B", l, e, exp_bytes);
                CHECK(idx->expert_loc[l][e][SC_EXP_GATE].ggml_type == SC_TYPE_Q5_K &&
                      idx->expert_loc[l][e][SC_EXP_UP].ggml_type   == SC_TYPE_Q5_K &&
                      idx->expert_loc[l][e][SC_EXP_DOWN].ggml_type == SC_TYPE_Q5_K,
                      "L%u E%u class B quant type mismatch", l, e);
                cnt_b++;
            } else {
                CHECK(exp_bytes == SC_EXP_CLASS_C_BYTES, "L%u E%u expected 3264 KiB, got %u B", l, e, exp_bytes);
                CHECK(idx->expert_loc[l][e][SC_EXP_GATE].ggml_type == SC_TYPE_Q8_0 &&
                      idx->expert_loc[l][e][SC_EXP_UP].ggml_type   == SC_TYPE_Q8_0 &&
                      idx->expert_loc[l][e][SC_EXP_DOWN].ggml_type == SC_TYPE_Q8_0,
                      "L%u E%u class C quant type mismatch", l, e);
                cnt_c++;
            }
        }
    }
    CHECK(cnt_a == 7680U && cnt_b == 2560U && cnt_c == 256U,
          "expert class counts mismatch: A=%u B=%u C=%u", cnt_a, cnt_b, cnt_c);
    printf("\nExpert Alignment & Size-Class Audit: 10,496 / 10,496 PASS\n");
    printf("  Class A (L3..32,       1664 KiB): %u experts\n", cnt_a);
    printf("  Class B (L0..2,33..39, 2112 KiB): %u experts\n", cnt_b);
    printf("  Class C (L40 MTP,      3264 KiB): %u experts\n", cnt_c);

    /* 5. PLE table & row locator audit */
    CHECK(idx->ple_table.present, "PLE table not found");
    CHECK(idx->ple_table.n_rows == SC_PLE_TOTAL_ROWS && idx->ple_table.row_dim == SC_PLE_DIM &&
          idx->ple_table.row_bytes == SC_PLE_ROW_BYTES && idx->ple_table.ggml_type == SC_TYPE_Q4_1 &&
          idx->ple_table.shard_id == 1U, "PLE table metadata mismatch");

    const uint32_t ple_test_rows[4] = { 0U, 48U, 100000000U, (uint32_t)(SC_PLE_TOTAL_ROWS - 1ULL) };
    for (int i = 0; i < 4; ++i) {
        sc_slice_loc_t loc = sc_gguf_ple_row_loc(idx, ple_test_rows[i]);
        CHECK(loc.logical_len == SC_PLE_ROW_BYTES && loc.shard_id == 1U && loc.ggml_type == SC_TYPE_Q4_1,
              "PLE row %u loc invalid", ple_test_rows[i]);
        CHECK((loc.aligned_off % SC_SECTOR_SIZE) == 0 && (loc.aligned_len % SC_SECTOR_SIZE) == 0,
              "PLE row %u not 4KB aligned", ple_test_rows[i]);
        CHECK(loc.aligned_off + loc.head_pad == loc.file_off, "PLE row %u offset mismatch", ple_test_rows[i]);
        CHECK((uint64_t)loc.head_pad + loc.logical_len <= loc.aligned_len, "PLE row %u len mismatch", ple_test_rows[i]);
    }
    /* Row 48: 192 + 48*80 = 4032 -> straddles 4096 boundary -> must require 8192 B read */
    sc_slice_loc_t straddle = sc_gguf_ple_row_loc(idx, 48U);
    CHECK(straddle.head_pad == 4032U && straddle.aligned_len == 8192U,
          "PLE straddle row 48 expected pad=4032 al_len=8192, got pad=%u al_len=%u",
          straddle.head_pad, straddle.aligned_len);
    CHECK(sc_gguf_ple_row_loc(idx, (uint32_t)SC_PLE_TOTAL_ROWS).logical_len == 0U,
          "PLE out-of-bounds row should return logical_len=0");

    /* 6. O(1) lookup sanity check */
    CHECK(sc_gguf_find_tensor(idx, "token_embd.weight") != NULL, "missing token_embd.weight");
    CHECK(sc_gguf_find_tensor(idx, "output.weight") != NULL, "missing output.weight");
    CHECK(sc_gguf_find_tensor(idx, "blk.1.ple_conv1d.weight") != NULL, "missing blk.1.ple_conv1d.weight");
    CHECK(sc_gguf_find_tensor(idx, "blk.3.indexer.q_proj.weight") != NULL, "missing blk.3.indexer.q_proj.weight");
    CHECK(sc_gguf_find_tensor(idx, "blk.40.nextn.eh_proj.weight") != NULL, "missing blk.40.nextn.eh_proj.weight");
    CHECK(sc_gguf_find_tensor(idx, "per_layer_token_embd.weight") != NULL, "missing per_layer_token_embd.weight");
    CHECK(sc_gguf_find_tensor(idx, "nonexistent.tensor") == NULL, "unexpected hit for nonexistent tensor");

    /* 7. Real Win32 FILE_FLAG_NO_BUFFERING + VirtualAlloc spot-reads */
#ifdef _WIN32
    {
        const size_t buf_cap = 2U * 1024U * 1024U; /* 2 MiB, VirtualAlloc is 64KB-aligned */
        uint8_t *io_buf = (uint8_t *)VirtualAlloc(NULL, buf_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        CHECK(io_buf != NULL, "VirtualAlloc failed");

        HANDLE h1 = CreateFileA(shard1, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                FILE_FLAG_NO_BUFFERING, NULL);
        CHECK(h1 != INVALID_HANDLE_VALUE, "CreateFileA(NO_BUFFERING) shard 1 failed (err=%lu)",
              (unsigned long)GetLastError());
        HANDLE h2 = CreateFileA(shard2, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                FILE_FLAG_NO_BUFFERING, NULL);
        CHECK(h2 != INVALID_HANDLE_VALUE, "CreateFileA(NO_BUFFERING) shard 2 failed (err=%lu)",
              (unsigned long)GetLastError());

        int io_rc = 0;
        if (!header_only) {
            printf("\nWin32 FILE_FLAG_NO_BUFFERING Direct I/O Spot-Reads (full shards):\n");
            io_rc |= win32_nobuf_spot_read(h1, idx->shards[0].file_size, io_buf, buf_cap,
                                           &idx->expert_loc[0][0][SC_EXP_GATE],    "L0.E0.gate (Q5_K)");
            io_rc |= win32_nobuf_spot_read(h1, idx->shards[0].file_size, io_buf, buf_cap,
                                           &idx->expert_loc[3][127][SC_EXP_GATE],  "L3.E127.gate (IQ4_XS)");
            io_rc |= win32_nobuf_spot_read(h1, idx->shards[0].file_size, io_buf, buf_cap,
                                           &idx->expert_loc[3][127][SC_EXP_DOWN],  "L3.E127.down (Q4_K)");
            io_rc |= win32_nobuf_spot_read(h1, idx->shards[0].file_size, io_buf, buf_cap,
                                           &idx->expert_loc[39][255][SC_EXP_UP],   "L39.E255.up (Q5_K)");
            io_rc |= win32_nobuf_spot_read(h1, idx->shards[0].file_size, io_buf, buf_cap,
                                           &idx->expert_loc[40][0][SC_EXP_DOWN],   "L40.E0.down (Q8_0)");

            for (int i = 0; i < 4; ++i) {
                char lbl[32];
                snprintf(lbl, sizeof(lbl), "PLE row %u (Q4_1)", ple_test_rows[i]);
                sc_slice_loc_t ploc = sc_gguf_ple_row_loc(idx, ple_test_rows[i]);
                io_rc |= win32_nobuf_spot_read(h2, idx->shards[1].file_size, io_buf, buf_cap, &ploc, lbl);
            }
        } else {
            printf("\nWin32 FILE_FLAG_NO_BUFFERING Direct I/O Spot-Reads (header-snapshot prefix):\n");
            const sc_tensor_info_t *out_w = sc_gguf_find_tensor(idx, "output.weight");
            sc_slice_loc_t out_head = sc_make_slice_loc(out_w->file_off, 4096U, 0U, (uint8_t)out_w->ggml_type);
            if (idx->shards[0].file_size >= out_head.aligned_off + out_head.aligned_len) {
                io_rc |= win32_nobuf_spot_read(h1, idx->shards[0].file_size, io_buf, buf_cap,
                                               &out_head, "output.weight[0..4K]");
            }
            sc_slice_loc_t p0 = sc_gguf_ple_row_loc(idx, 0U);
            if (idx->shards[1].file_size >= p0.aligned_off + p0.aligned_len) {
                io_rc |= win32_nobuf_spot_read(h2, idx->shards[1].file_size, io_buf, buf_cap,
                                               &p0, "PLE row 0 (Q4_1)");
            }
        }

        CloseHandle(h1);
        CloseHandle(h2);
        VirtualFree(io_buf, 0, MEM_RELEASE);
        CHECK(io_rc == 0, "one or more NO_BUFFERING spot-reads failed");
    }
#endif

    sc_gguf_free(idx);
    printf("\nALL GGUF AUDIT CHECKS PASSED.\n");
    return 0;
}
