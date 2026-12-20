#define WIN32_LEAN_AND_MEAN
#include "scoria_gguf.h"
#include "scoria_io.h"

#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * scoria_pack: Standalone lossless contiguous dual-NVMe expert packer (LL9).
 * Streams raw [gate | up | down] bytes from Shard 1/2 in <= 48 MiB chunks
 * (zero mmap, zero weight modification) and writes 4KB-aligned striped files:
 *   even_path: eid % 2 == 0 (e.g. C:\models\qwen4-35b-a3b\experts_even.scpack)
 *   odd_path : eid % 2 == 1 (e.g. D:\scoria_cache\experts_odd.scpack)
 * NEVER deletes original GGUF shards.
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

static void iq4xs_repack_soa_cpu(uint8_t *dst, const uint8_t *src, size_t nbytes) {
    size_t n_blks = nbytes / 136U;
    uint8_t *d_qs = dst;
    uint8_t *d_hd = dst + n_blks * 128U;
    for (size_t b = 0U; b < n_blks; ++b) {
        const uint8_t *sb = src + b * 136U;
        memcpy(d_hd + b * 8U,   sb,      8U);
        memcpy(d_qs + b * 128U, sb + 8U, 128U);
    }
}

static void usage(void) {
    fprintf(stderr,
        "Usage: scoria_pack -m <shard1.gguf> <shard2.gguf> --even <even.scpack> --odd <odd.scpack> [--soa]\n"
        "  Streams raw routed experts [gate|up|down] contiguously (4KB-aligned, 100%% lossless).\n"
        "  --soa: pre-repack Class-A IQ4_XS gate/up into 16B-aligned SoA layout (scpack v5).\n"
        "  Never modifies or deletes source GGUF shards.\n");
}

int main(int argc, char **argv) {
    const char *s1 = NULL, *s2 = NULL, *even_path = NULL, *odd_path = NULL;
    bool pack_soa = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 2 < argc) {
            s1 = argv[++i];
            s2 = argv[++i];
        } else if (strcmp(argv[i], "--even") == 0 && i + 1 < argc) {
            even_path = argv[++i];
        } else if (strcmp(argv[i], "--odd") == 0 && i + 1 < argc) {
            odd_path = argv[++i];
        } else if (strcmp(argv[i], "--soa") == 0) {
            pack_soa = true;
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

    char err[256] = {0};
    sc_gguf_index_t *idx = NULL;
    if (sc_gguf_load(&idx, s1, s2, false, err, sizeof(err)) != 0) {
        fprintf(stderr, "[scoria_pack] sc_gguf_load failed: %s\n", err);
        return 2;
    }
    const uint32_t n_layers  = idx->hp.n_layers;
    const uint32_t n_experts = idx->hp.n_experts;
    fprintf(stderr, "[scoria_pack] indexed %u layers x %u experts (%u total)\n",
            n_layers, n_experts, n_layers * n_experts);

    HANDLE h_in[2];
    h_in[0] = CreateFileA(s1, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    h_in[1] = CreateFileA(s2, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h_in[0] == INVALID_HANDLE_VALUE || h_in[1] == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[scoria_pack] failed to open input GGUF shards (err=%lu)\n", (unsigned long)GetLastError());
        sc_gguf_free(idx);
        return 3;
    }

    HANDLE h_out[2];
    const char *out_paths[2] = { even_path, odd_path };
    for (uint32_t p = 0U; p < 2U; ++p) {
        h_out[p] = CreateFileA(out_paths[p], GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h_out[p] == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "[scoria_pack] failed to create %s (err=%lu)\n", out_paths[p], (unsigned long)GetLastError());
            return 4;
        }
    }

    sc_scpack_hdr_t *hdr[2];
    uint8_t *hdr_pad = (uint8_t *)calloc(1U, (size_t)SC_SCPACK_DATA_OFF);
    uint64_t out_off[2] = { SC_SCPACK_DATA_OFF, SC_SCPACK_DATA_OFF };
    for (uint32_t p = 0U; p < 2U; ++p) {
        hdr[p] = (sc_scpack_hdr_t *)calloc(1U, sizeof(sc_scpack_hdr_t));
        if (!hdr[p] || !hdr_pad) { fprintf(stderr, "[scoria_pack] OOM\n"); return 5; }
        hdr[p]->magic         = SC_SCPACK_MAGIC;
        hdr[p]->version       = pack_soa ? SC_SCPACK_VERSION_SOA : SC_SCPACK_VERSION;
        hdr[p]->n_layers      = n_layers;
        hdr[p]->n_experts     = n_experts;
        hdr[p]->stripe_parity = p;
        if (pack_soa) hdr[p]->reserved[0] = (uint64_t)SC_TYPE_IQ4_XS;
        for (uint32_t il = 0U; il < SC_N_LAYERS; ++il) {
            for (uint32_t eid = 0U; eid < SC_N_EXPERTS; ++eid) {
                hdr[p]->offset_table[il][eid] = UINT64_MAX;
            }
        }
        /* Reserve exact 128 KiB header space at file offset 0 */
        if (!write_exact(h_out[p], hdr_pad, (size_t)SC_SCPACK_DATA_OFF)) {
            fprintf(stderr, "[scoria_pack] header reserve write failed\n");
            return 6;
        }
    }

    /* Streaming buffers: batch 16 experts x 3 projections (~18-51 MiB peak RAM) */
    enum { PACK_BATCH = 16 };
    size_t max_proj_bytes = 0U;
    size_t max_exp_aligned = 0U;
    for (uint32_t il = 0U; il < n_layers; ++il) {
        for (uint32_t eid = 0U; eid < n_experts; ++eid) {
            size_t tot = 0U;
            for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                size_t l = idx->expert_loc[il][eid][pr].logical_len;
                if (l > max_proj_bytes) max_proj_bytes = l;
                tot += l;
            }
            size_t al = (tot + (size_t)(SC_SECTOR_SIZE - 1ULL)) & ~(size_t)(SC_SECTOR_SIZE - 1ULL);
            if (al > max_exp_aligned) max_exp_aligned = al;
        }
    }
    uint8_t *proj_buf[3];
    for (uint32_t pr = 0U; pr < 3U; ++pr) {
        proj_buf[pr] = (uint8_t *)malloc((size_t)PACK_BATCH * max_proj_bytes);
        if (!proj_buf[pr]) { fprintf(stderr, "[scoria_pack] OOM proj_buf\n"); return 7; }
    }
    uint8_t *exp_buf = (uint8_t *)malloc(max_exp_aligned);
    if (!exp_buf) { fprintf(stderr, "[scoria_pack] OOM exp_buf\n"); return 7; }

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    for (uint32_t il = 0U; il < n_layers; ++il) {
        const uint32_t l_nexp = (idx->layer_n_experts[il] > 0U) ? idx->layer_n_experts[il] : n_experts;
        for (uint32_t e0 = 0U; e0 < l_nexp; e0 += PACK_BATCH) {
            uint32_t cnt = l_nexp - e0;
            if (cnt > PACK_BATCH) cnt = PACK_BATCH;

            /* Read gate, up, down in 3 sequential chunked reads */
            bool pr_contig[3] = { false, false, false };
            for (uint32_t pr = 0U; pr < SC_EXP_N_PROJS; ++pr) {
                const sc_slice_loc_t *l0 = &idx->expert_loc[il][e0][pr];
                if (l0->logical_len == 0U) continue;
                bool contig = true;
                for (uint32_t k = 1U; k < cnt; ++k) {
                    const sc_slice_loc_t *lk = &idx->expert_loc[il][e0 + k][pr];
                    if (lk->shard_id != l0->shard_id || lk->logical_len != l0->logical_len ||
                        lk->file_off != l0->file_off + (uint64_t)k * l0->logical_len) {
                        contig = false;
                        break;
                    }
                }
                pr_contig[pr] = contig;
                if (contig) {
                    if (!read_exact(h_in[l0->shard_id], l0->file_off, proj_buf[pr], (size_t)cnt * l0->logical_len)) {
                        fprintf(stderr, "[scoria_pack] read failed layer=%u e0=%u pr=%u\n", il, e0, pr);
                        return 8;
                    }
                } else {
                    for (uint32_t k = 0U; k < cnt; ++k) {
                        const sc_slice_loc_t *lk = &idx->expert_loc[il][e0 + k][pr];
                        if (lk->logical_len == 0U) continue;
                        if (!read_exact(h_in[lk->shard_id], lk->file_off,
                                        proj_buf[pr] + (size_t)k * max_proj_bytes, lk->logical_len)) {
                            fprintf(stderr, "[scoria_pack] read failed layer=%u eid=%u pr=%u\n", il, e0 + k, pr);
                            return 8;
                        }
                    }
                }
            }

            /* Assemble [gate | up | down | 4KB zero-pad] and stripe by eid parity */
            for (uint32_t k = 0U; k < cnt; ++k) {
                uint32_t eid = e0 + k;
                const sc_slice_loc_t *lg = &idx->expert_loc[il][eid][SC_EXP_GATE];
                const sc_slice_loc_t *lu = &idx->expert_loc[il][eid][SC_EXP_UP];
                const sc_slice_loc_t *ld = &idx->expert_loc[il][eid][SC_EXP_DOWN];
                if (lg->logical_len == 0U) continue;

                size_t stride_g = pr_contig[0] ? (size_t)lg->logical_len : max_proj_bytes;
                size_t stride_u = pr_contig[1] ? (size_t)lu->logical_len : max_proj_bytes;
                size_t stride_d = pr_contig[2] ? (size_t)ld->logical_len : max_proj_bytes;

                size_t total = (size_t)lg->logical_len + lu->logical_len + ld->logical_len;
                size_t aligned = (total + (size_t)(SC_SECTOR_SIZE - 1ULL)) & ~(size_t)(SC_SECTOR_SIZE - 1ULL);
                bool do_soa = pack_soa &&
                              lg->ggml_type == SC_TYPE_IQ4_XS && lu->ggml_type == SC_TYPE_IQ4_XS &&
                              ld->ggml_type == SC_TYPE_Q4_K &&
                              (lg->logical_len % 136U) == 0U && (lu->logical_len % 136U) == 0U;
                if (do_soa) {
                    iq4xs_repack_soa_cpu(exp_buf,                   proj_buf[0] + (size_t)k * stride_g, lg->logical_len);
                    iq4xs_repack_soa_cpu(exp_buf + lg->logical_len, proj_buf[1] + (size_t)k * stride_u, lu->logical_len);
                } else {
                    memcpy(exp_buf,                                 proj_buf[0] + (size_t)k * stride_g, lg->logical_len);
                    memcpy(exp_buf + lg->logical_len,               proj_buf[1] + (size_t)k * stride_u, lu->logical_len);
                }
                memcpy(exp_buf + lg->logical_len + lu->logical_len, proj_buf[2] + (size_t)k * stride_d, ld->logical_len);
                if (aligned > total) memset(exp_buf + total, 0, aligned - total);

                uint32_t parity = eid & 1U;
                hdr[parity]->offset_table[il][eid] = out_off[parity];
                hdr[parity]->total_len[il][eid]    = (uint32_t)total;
                hdr[parity]->n_stored++;
                if (!write_exact(h_out[parity], exp_buf, aligned)) {
                    fprintf(stderr, "[scoria_pack] write failed parity=%u layer=%u eid=%u\n", parity, il, eid);
                    return 9;
                }
                out_off[parity] += (uint64_t)aligned;
            }
        }
        if (((il + 1U) % 5U) == 0U || il + 1U == n_layers) {
            fprintf(stderr, "\r[scoria_pack] packed layer %u/%u (even=%.2f GB, odd=%.2f GB)...",
                    il + 1U, n_layers, (double)out_off[0] / (1024.0 * 1024.0 * 1024.0),
                    (double)out_off[1] / (1024.0 * 1024.0 * 1024.0));
        }
    }
    fprintf(stderr, "\n");

    /* Finalize 128 KiB headers at file offset 0 */
    for (uint32_t p = 0U; p < 2U; ++p) {
        memset(hdr_pad, 0, (size_t)SC_SCPACK_DATA_OFF);
        memcpy(hdr_pad, hdr[p], sizeof(sc_scpack_hdr_t));
        LARGE_INTEGER z;
        z.QuadPart = 0;
        if (!SetFilePointerEx(h_out[p], z, NULL, FILE_BEGIN) ||
            !write_exact(h_out[p], hdr_pad, (size_t)SC_SCPACK_DATA_OFF)) {
            fprintf(stderr, "[scoria_pack] failed to finalize header parity=%u\n", p);
            return 10;
        }
        CloseHandle(h_out[p]);
        free(hdr[p]);
    }
    QueryPerformanceCounter(&t1);
    double secs = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;
    double tot_gb = (double)(out_off[0] + out_off[1]) / (1024.0 * 1024.0 * 1024.0);
    fprintf(stderr, "[scoria_pack] DONE: %.2f GB written in %.1f s (%.2f GB/s)\n",
            tot_gb, secs, secs > 0.0 ? tot_gb / secs : 0.0);

    free(exp_buf);
    for (uint32_t pr = 0U; pr < 3U; ++pr) free(proj_buf[pr]);
    free(hdr_pad);
    CloseHandle(h_in[0]);
    CloseHandle(h_in[1]);
    sc_gguf_free(idx);
    return 0;
}
