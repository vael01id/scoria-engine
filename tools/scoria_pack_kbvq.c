#define WIN32_LEAN_AND_MEAN
#include "scoria_gguf.h"
#include "scoria_io.h"
#include "scoria_quant.h"
#include "scoria_requant.h"

#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * scoria_pack_kbvq: Standalone offline KBVQ-MoE (2.50 bpw, 9-bit) dual-NVMe shadow expert packer (P6-4).
 * Trains an antipodal 2-codebook VQ dictionary (2 x 512 x int8x4 = 4 KiB) across routed experts,
 * streams routed experts from Shard 1/2 (zero mmap), quantizes gate/up/down -> SC_TYPE_KBVQ
 * (80 B / 256 weights), and writes 4KB-aligned striped files (version = SC_SCPACK_VERSION_KBVQ = 3):
 *   even_path: eid % 2 == 0
 *   odd_path : eid % 2 == 1
 * NEVER modifies or deletes source GGUF shards or baseline/q2k .scpack files.
 */

static bool read_exact(HANDLE h, uint64_t off, void *dst, size_t nbytes) {
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) return false;
    uint8_t *p = (uint8_t *)dst;
    size_t rem = nbytes;
    while (rem > 0U) {
        DWORD chunk = (rem > (size_t)0x40000000U) ? 0x40000000U : (DWORD)rem;
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, NULL) || got == 0) return false;
        p   += got;
        rem -= got;
    }
    return true;
}

static bool write_exact(HANDLE h, const void *src, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)src;
    size_t rem = nbytes;
    while (rem > 0U) {
        DWORD chunk = (rem > (size_t)0x40000000U) ? 0x40000000U : (DWORD)rem;
        DWORD put = 0;
        if (!WriteFile(h, p, chunk, &put, NULL) || put == 0) return false;
        p   += put;
        rem -= put;
    }
    return true;
}

static bool path_is_baseline_protected(const char *p, const char *s1, const char *s2) {
    if (_stricmp(p, s1) == 0 || _stricmp(p, s2) == 0) return true;
    const char *base = strrchr(p, '\\');
    const char *fsl  = strrchr(p, '/');
    if (fsl && (!base || fsl > base)) base = fsl;
    base = base ? (base + 1) : p;
    if (_stricmp(base, "experts_even.scpack") == 0 ||
        _stricmp(base, "experts_odd.scpack") == 0 ||
        _stricmp(base, "reap160_even.scpack") == 0 ||
        _stricmp(base, "reap160_odd.scpack") == 0 ||
        _stricmp(base, "experts_q2k_even.scpack") == 0 ||
        _stricmp(base, "experts_q2k_odd.scpack") == 0 ||
        _stricmp(base, "reap160_q2k_even.scpack") == 0 ||
        _stricmp(base, "reap160_q2k_odd.scpack") == 0) {
        return true;
    }
    return false;
}

static uint64_t slice_n_elems(const sc_slice_loc_t *loc) {
    if (!loc || loc->logical_len == 0U) return 0ULL;
    size_t sb_bytes = sc_quant_row_bytes(loc->ggml_type, 256U);
    if (sb_bytes == 0U || (loc->logical_len % sb_bytes) != 0U) return 0ULL;
    return ((uint64_t)loc->logical_len / (uint64_t)sb_bytes) * 256ULL;
}

static void usage(void) {
    fprintf(stderr,
        "Usage: scoria_pack_kbvq -m <shard1.gguf> <shard2.gguf> --even <even_kbvq.scpack> --odd <odd_kbvq.scpack> [--threads N] [--max-layers L]\n"
        "  Packs 2.25-bpw KBVQ-MoE codebook VQ shadow expert stripes (version=3).\n"
        "  Never modifies source GGUF shards or baseline/q2k .scpack files.\n");
}

int main(int argc, char **argv) {
    const char *s1 = NULL, *s2 = NULL, *even_path = NULL, *odd_path = NULL;
    uint32_t n_threads = 0U;
    uint32_t max_layers = 0U;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 2 < argc) {
            s1 = argv[++i];
            s2 = argv[++i];
        } else if (strcmp(argv[i], "--even") == 0 && i + 1 < argc) {
            even_path = argv[++i];
        } else if (strcmp(argv[i], "--odd") == 0 && i + 1 < argc) {
            odd_path = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) {
            max_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage();
            return 0;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            usage();
            return 1;
        }
    }
    if (!s1 || !s2 || !even_path || !odd_path) {
        usage();
        return 1;
    }
    if (_stricmp(even_path, odd_path) == 0 ||
        path_is_baseline_protected(even_path, s1, s2) ||
        path_is_baseline_protected(odd_path, s1, s2)) {
        fprintf(stderr, "[scoria_pack_kbvq] REFUSING protected/colliding output path!\n");
        return 1;
    }

    char err[256] = {0};
    sc_gguf_index_t *idx = NULL;
    if (sc_gguf_load(&idx, s1, s2, false, err, sizeof(err)) != 0) {
        fprintf(stderr, "[scoria_pack_kbvq] sc_gguf_load failed: %s\n", err);
        return 2;
    }

    uint32_t n_layers = idx->hp.n_layers;
    if (max_layers > 0U && max_layers < n_layers) n_layers = max_layers;
    const uint32_t n_experts = idx->hp.n_experts;
    fprintf(stderr, "[scoria_pack_kbvq] KBVQ-MoE 2.50-bpw pack: %u layers x %u experts (%u total)\n",
            n_layers, n_experts, n_layers * n_experts);

    HANDLE h_in[2];
    h_in[0] = CreateFileA(s1, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    h_in[1] = CreateFileA(s2, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h_in[0] == INVALID_HANDLE_VALUE || h_in[1] == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[scoria_pack_kbvq] failed to open GGUF shards (err=%lu)\n", (unsigned long)GetLastError());
        sc_gguf_free(idx);
        return 3;
    }

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    /* Phase 1: Sample up to 32,768 32-weight subblocks evenly across routed layers & projections */
    enum { SAMPLE_CAP_SB = 32768 };
    float *samples = (float *)malloc((size_t)SAMPLE_CAP_SB * 32U * sizeof(float));
    if (!samples) { fprintf(stderr, "[scoria_pack_kbvq] OOM samples\n"); return 5; }
    size_t n_samp_sb = 0U;
    uint8_t row_raw[4096];
    float   row_f[2048];
    uint32_t train_layers = (idx->hp.n_layers > 1U) ? (idx->hp.n_layers - 1U) : n_layers;
    if (train_layers > n_layers) train_layers = n_layers;
    for (uint32_t il = 0U; il < train_layers && n_samp_sb < (size_t)SAMPLE_CAP_SB; ++il) {
        const uint32_t l_nexp = (idx->layer_n_experts[il] > 0U) ? idx->layer_n_experts[il] : n_experts;
        for (uint32_t s = 0U; s < 4U && n_samp_sb < (size_t)SAMPLE_CAP_SB; ++s) {
            uint32_t eid = (s * l_nexp) / 4U;
            if (eid >= l_nexp) eid = 0U;
            for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS && n_samp_sb < (size_t)SAMPLE_CAP_SB; ++pr) {
                const sc_slice_loc_t *loc = &idx->expert_loc[il][eid][pr];
                if (loc->logical_len == 0U) continue;
                uint32_t row_elems = (pr == SC_EXP_DOWN) ? idx->hp.moe_ff_dim : idx->hp.hidden_size;
                if (row_elems == 0U || row_elems > 2048U || (row_elems % 256U) != 0U) continue;
                size_t row_b = sc_quant_row_bytes(loc->ggml_type, row_elems);
                if (row_b == 0U || row_b > sizeof(row_raw) || loc->logical_len < row_b) continue;
                uint32_t n_rows = (uint32_t)(loc->logical_len / row_b);
                uint32_t rpick  = (n_rows > 4U) ? (((s * 7U + pr * 13U) % n_rows)) : 0U;
                if (!read_exact(h_in[loc->shard_id], loc->file_off + (uint64_t)rpick * row_b, row_raw, row_b)) continue;
                if (!sc_dequant_row(loc->ggml_type, row_raw, row_f, row_elems)) continue;
                size_t sb_add = row_elems / 32U;
                if (n_samp_sb + sb_add > (size_t)SAMPLE_CAP_SB) sb_add = (size_t)SAMPLE_CAP_SB - n_samp_sb;
                memcpy(samples + n_samp_sb * 32U, row_f, sb_add * 32U * sizeof(float));
                n_samp_sb += sb_add;
            }
        }
    }

    uint32_t cb512[SC_KBVQ_CB_ENTRIES];
    if (sc_kbvq_train_codebook(samples, n_samp_sb, cb512) != 0) {
        fprintf(stderr, "[scoria_pack_kbvq] codebook training failed (n_samp_sb=%zu)\n", n_samp_sb);
        free(samples);
        return 5;
    }
    free(samples);
    QueryPerformanceCounter(&t1);
    fprintf(stderr, "[scoria_pack_kbvq] Trained 2x512 antipodal codebook on %zu subblocks in %.2f s\n",
            n_samp_sb, (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart);

    HANDLE h_out[2];
    const char *out_paths[2] = { even_path, odd_path };
    for (uint32_t p = 0U; p < 2U; ++p) {
        h_out[p] = CreateFileA(out_paths[p], GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h_out[p] == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "[scoria_pack_kbvq] failed to create %s (err=%lu)\n", out_paths[p], (unsigned long)GetLastError());
            return 4;
        }
    }

    sc_scpack_hdr_t *hdr[2];
    uint8_t *hdr_pad = (uint8_t *)calloc(1U, (size_t)SC_SCPACK_DATA_OFF);
    uint64_t out_off[2] = { SC_SCPACK_DATA_OFF, SC_SCPACK_DATA_OFF };
    for (uint32_t p = 0U; p < 2U; ++p) {
        hdr[p] = (sc_scpack_hdr_t *)calloc(1U, sizeof(sc_scpack_hdr_t));
        if (!hdr[p] || !hdr_pad) { fprintf(stderr, "[scoria_pack_kbvq] OOM\n"); return 5; }
        hdr[p]->magic         = SC_SCPACK_MAGIC;
        hdr[p]->version       = SC_SCPACK_VERSION_KBVQ;
        hdr[p]->n_layers      = n_layers;
        hdr[p]->n_experts     = n_experts;
        hdr[p]->stripe_parity = p;
        hdr[p]->reserved[0]   = (uint64_t)SC_TYPE_KBVQ;
        hdr[p]->reserved[1]   = SC_SCPACK_KBVQ_CB_OFF;
        for (uint32_t il = 0U; il < SC_N_LAYERS; ++il) {
            for (uint32_t eid = 0U; eid < SC_N_EXPERTS; ++eid) {
                hdr[p]->offset_table[il][eid] = UINT64_MAX;
            }
        }
        if (!write_exact(h_out[p], hdr_pad, (size_t)SC_SCPACK_DATA_OFF)) {
            fprintf(stderr, "[scoria_pack_kbvq] header reserve failed\n");
            return 6;
        }
    }

    enum { PACK_BATCH = 32 };
    size_t max_src_proj = 0U, max_dst_proj = 0U, max_exp_aligned = 0U;
    for (uint32_t il = 0U; il < n_layers; ++il) {
        for (uint32_t eid = 0U; eid < n_experts; ++eid) {
            size_t tot_kb = 0U;
            for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                const sc_slice_loc_t *loc = &idx->expert_loc[il][eid][pr];
                if (loc->logical_len > max_src_proj) max_src_proj = loc->logical_len;
                uint64_t ne = slice_n_elems(loc);
                size_t kbl = (ne > 0ULL) ? sc_quant_row_bytes(SC_TYPE_KBVQ, (size_t)ne) : 0U;
                if (kbl > max_dst_proj) max_dst_proj = kbl;
                tot_kb += kbl;
            }
            size_t al = (tot_kb + (size_t)(SC_SECTOR_SIZE - 1ULL)) & ~(size_t)(SC_SECTOR_SIZE - 1ULL);
            if (al > max_exp_aligned) max_exp_aligned = al;
        }
    }

    uint8_t *src_buf[3], *kb_buf[3];
    for (uint32_t pr = 0U; pr < 3U; ++pr) {
        src_buf[pr] = (uint8_t *)malloc((size_t)PACK_BATCH * max_src_proj);
        kb_buf[pr]  = (uint8_t *)malloc((size_t)PACK_BATCH * max_dst_proj);
        if (!src_buf[pr] || !kb_buf[pr]) { fprintf(stderr, "[scoria_pack_kbvq] OOM buffers\n"); return 7; }
    }
    uint8_t *exp_buf = (uint8_t *)malloc(max_exp_aligned);
    if (!exp_buf) { fprintf(stderr, "[scoria_pack_kbvq] OOM exp_buf\n"); return 7; }

    for (uint32_t il = 0U; il < n_layers; ++il) {
        const uint32_t l_nexp = (idx->layer_n_experts[il] > 0U) ? idx->layer_n_experts[il] : n_experts;
        for (uint32_t e0 = 0U; e0 < l_nexp; e0 += PACK_BATCH) {
            uint32_t cnt = l_nexp - e0;
            if (cnt > PACK_BATCH) cnt = PACK_BATCH;

            bool pr_contig[3] = { false, false, false };
            for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                const sc_slice_loc_t *l0 = &idx->expert_loc[il][e0][pr];
                if (l0->logical_len == 0U) continue;
                bool contig = true;
                for (uint32_t k = 1U; k < cnt; ++k) {
                    const sc_slice_loc_t *lk = &idx->expert_loc[il][e0 + k][pr];
                    if (lk->shard_id != l0->shard_id || lk->logical_len != l0->logical_len ||
                        lk->ggml_type != l0->ggml_type ||
                        lk->file_off != l0->file_off + (uint64_t)k * l0->logical_len) {
                        contig = false;
                        break;
                    }
                }
                pr_contig[pr] = contig;
                if (contig) {
                    if (!read_exact(h_in[l0->shard_id], l0->file_off, src_buf[pr], (size_t)cnt * l0->logical_len)) {
                        fprintf(stderr, "[scoria_pack_kbvq] read failed layer=%u e0=%u pr=%u\n", il, e0, pr);
                        return 8;
                    }
                    uint64_t ne_one = slice_n_elems(l0);
                    if (ne_one == 0ULL ||
                        sc_requant_to_kbvq_mt(l0->ggml_type, src_buf[pr], cb512, kb_buf[pr],
                                              (uint64_t)cnt * ne_one, n_threads) != 0) {
                        fprintf(stderr, "[scoria_pack_kbvq] requant failed layer=%u e0=%u pr=%u type=%u\n",
                                il, e0, pr, l0->ggml_type);
                        return 9;
                    }
                } else {
                    for (uint32_t k = 0U; k < cnt; ++k) {
                        const sc_slice_loc_t *lk = &idx->expert_loc[il][e0 + k][pr];
                        if (lk->logical_len == 0U) continue;
                        uint8_t *sptr = src_buf[pr] + (size_t)k * max_src_proj;
                        uint8_t *dptr = kb_buf[pr]  + (size_t)k * max_dst_proj;
                        if (!read_exact(h_in[lk->shard_id], lk->file_off, sptr, lk->logical_len)) {
                            fprintf(stderr, "[scoria_pack_kbvq] read failed layer=%u eid=%u pr=%u\n", il, e0 + k, pr);
                            return 8;
                        }
                        uint64_t ne = slice_n_elems(lk);
                        if (ne == 0ULL || sc_requant_to_kbvq_mt(lk->ggml_type, sptr, cb512, dptr, ne, n_threads) != 0) {
                            fprintf(stderr, "[scoria_pack_kbvq] requant failed layer=%u eid=%u pr=%u\n", il, e0 + k, pr);
                            return 9;
                        }
                    }
                }
            }

            for (uint32_t k = 0U; k < cnt; ++k) {
                uint32_t eid = e0 + k;
                const sc_slice_loc_t *lg = &idx->expert_loc[il][eid][SC_EXP_GATE];
                const sc_slice_loc_t *lu = &idx->expert_loc[il][eid][SC_EXP_UP];
                const sc_slice_loc_t *ld = &idx->expert_loc[il][eid][SC_EXP_DOWN];
                if (lg->logical_len == 0U) continue;

                size_t qg_len = sc_quant_row_bytes(SC_TYPE_KBVQ, (size_t)slice_n_elems(lg));
                size_t qu_len = sc_quant_row_bytes(SC_TYPE_KBVQ, (size_t)slice_n_elems(lu));
                size_t qd_len = sc_quant_row_bytes(SC_TYPE_KBVQ, (size_t)slice_n_elems(ld));
                size_t sg_stride = pr_contig[0] ? qg_len : max_dst_proj;
                size_t su_stride = pr_contig[1] ? qu_len : max_dst_proj;
                size_t sd_stride = pr_contig[2] ? qd_len : max_dst_proj;

                size_t total = qg_len + qu_len + qd_len;
                size_t aligned = (total + (size_t)(SC_SECTOR_SIZE - 1ULL)) & ~(size_t)(SC_SECTOR_SIZE - 1ULL);
                memcpy(exp_buf,                   kb_buf[0] + (size_t)k * sg_stride, qg_len);
                memcpy(exp_buf + qg_len,          kb_buf[1] + (size_t)k * su_stride, qu_len);
                memcpy(exp_buf + qg_len + qu_len, kb_buf[2] + (size_t)k * sd_stride, qd_len);
                if (aligned > total) memset(exp_buf + total, 0, aligned - total);

                uint32_t parity = eid & 1U;
                hdr[parity]->offset_table[il][eid] = out_off[parity];
                hdr[parity]->total_len[il][eid]    = (uint32_t)total;
                hdr[parity]->n_stored++;
                if (!write_exact(h_out[parity], exp_buf, aligned)) {
                    fprintf(stderr, "[scoria_pack_kbvq] write failed parity=%u layer=%u eid=%u\n", parity, il, eid);
                    return 10;
                }
                out_off[parity] += (uint64_t)aligned;
            }
        }
        if (((il + 1U) % 5U) == 0U || il + 1U == n_layers) {
            fprintf(stderr, "\r[scoria_pack_kbvq] packed KBVQ layer %u/%u (even=%.2f GB, odd=%.2f GB)...",
                    il + 1U, n_layers, (double)out_off[0] / (1024.0 * 1024.0 * 1024.0),
                    (double)out_off[1] / (1024.0 * 1024.0 * 1024.0));
        }
    }
    fprintf(stderr, "\n");

    for (uint32_t p = 0U; p < 2U; ++p) {
        memset(hdr_pad, 0, (size_t)SC_SCPACK_DATA_OFF);
        memcpy(hdr_pad, hdr[p], sizeof(sc_scpack_hdr_t));
        memcpy(hdr_pad + (size_t)SC_SCPACK_KBVQ_CB_OFF, cb512, sizeof(cb512));
        LARGE_INTEGER z;
        z.QuadPart = 0;
        if (!SetFilePointerEx(h_out[p], z, NULL, FILE_BEGIN) ||
            !write_exact(h_out[p], hdr_pad, (size_t)SC_SCPACK_DATA_OFF)) {
            fprintf(stderr, "[scoria_pack_kbvq] failed finalizing header %u\n", p);
            return 11;
        }
        CloseHandle(h_out[p]);
        free(hdr[p]);
    }
    QueryPerformanceCounter(&t1);
    double sec = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;
    fprintf(stderr, "[scoria_pack_kbvq] DONE in %.2f s: even=%s (%.2f GB), odd=%s (%.2f GB)\n",
            sec, even_path, (double)out_off[0] / (1024.0 * 1024.0 * 1024.0),
            odd_path, (double)out_off[1] / (1024.0 * 1024.0 * 1024.0));

    CloseHandle(h_in[0]);
    CloseHandle(h_in[1]);
    for (uint32_t pr = 0U; pr < 3U; ++pr) {
        free(src_buf[pr]);
        free(kb_buf[pr]);
    }
    free(exp_buf);
    free(hdr_pad);
    sc_gguf_free(idx);
    return 0;
}
