#define WIN32_LEAN_AND_MEAN
#include "scoria_gguf.h"
#include "scoria_io.h"
#include "scoria_reap.h"

#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * scoria_reap_prune: Offline REAP expert pruner & separate GGUF/.scpack writer (P4-6b).
 * Reads calibration stats (.reap) + Shard 1/2 metadata (zero mmap), ranks experts per layer
 * using REAP saliency sum(||g*E||_2)/count (with router L2 norm tie-breaker for dead experts),
 * and streams a SEPARATE pruned Shard 1 GGUF (+ optional pruned 4KB-aligned .scpack stripes).
 * NEVER modifies or deletes original GGUF shards or baseline experts_{even,odd}.scpack.
 */

#define GGUF_MAGIC_U32 0x46554747U
#define GGUF_VERSION_3 3U

enum {
    GW_U8 = 0, GW_I8 = 1, GW_U16 = 2, GW_I16 = 3,
    GW_U32 = 4, GW_I32 = 5, GW_F32 = 6, GW_BOOL = 7,
    GW_STR = 8, GW_ARR = 9, GW_U64 = 10, GW_I64 = 11, GW_F64 = 12
};

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} wbuf_t;

typedef struct {
    FILE    *fp;
    uint8_t *buf;
    size_t   pos;
    size_t   len;
    uint64_t off;
} pr_rd_t;

typedef struct {
    char     name[SC_TENSOR_NAME_MAX];
    uint32_t n_dims;
    uint64_t dims[4];
    uint64_t new_dims[4];
    uint32_t ggml_type;
    uint64_t old_rel_off;
    uint64_t new_rel_off;
    uint64_t old_nbytes;
    uint64_t new_nbytes;
    int32_t  prune_layer; /* -1 = copy verbatim, >= 0 = pruned layer */
    int32_t  kind;        /* 0=verbatim, 1=router(ffn_gate_inp), 2=experts(gate/up/down) */
} pr_tensor_t;

typedef struct {
    bool     prune;
    uint32_t orig_n;
    uint32_t keep_n;
    uint32_t kept_ids[SC_N_EXPERTS];
} pr_layer_plan_t;

static bool read_exact_win32(HANDLE h, uint64_t off, void *dst, size_t nbytes) {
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

static bool write_exact_win32(HANDLE h, const void *src, size_t nbytes) {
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

static bool wb_put(wbuf_t *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2U : 65536U;
        while (nc < b->len + n) nc *= 2U;
        uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
        if (!nb) return false;
        b->buf = nb;
        b->cap = nc;
    }
    memcpy(b->buf + b->len, p, n);
    b->len += n;
    return true;
}

static bool wb_u32(wbuf_t *b, uint32_t v) { return wb_put(b, &v, 4U); }
static bool wb_u64(wbuf_t *b, uint64_t v) { return wb_put(b, &v, 8U); }

static bool rd_open(pr_rd_t *r, const char *path) {
    memset(r, 0, sizeof(*r));
    r->fp = fopen(path, "rb");
    if (!r->fp) return false;
    r->buf = (uint8_t *)malloc(65536U);
    if (!r->buf) { fclose(r->fp); r->fp = NULL; return false; }
    return true;
}

static void rd_close(pr_rd_t *r) {
    if (r->fp) fclose(r->fp);
    free(r->buf);
    memset(r, 0, sizeof(*r));
}

static bool rd_bytes(pr_rd_t *r, void *dst, size_t n) {
    uint8_t *out = (uint8_t *)dst;
    while (n > 0U) {
        size_t avail = r->len - r->pos;
        if (avail == 0U) {
            r->len = fread(r->buf, 1U, 65536U, r->fp);
            r->pos = 0U;
            avail = r->len;
            if (avail == 0U) return false;
        }
        size_t take = (n < avail) ? n : avail;
        if (out) {
            memcpy(out, r->buf + r->pos, take);
            out += take;
        }
        r->pos += take;
        r->off += take;
        n      -= take;
    }
    return true;
}

static bool rd_u32(pr_rd_t *r, uint32_t *v) { return rd_bytes(r, v, 4U); }
static bool rd_u64(pr_rd_t *r, uint64_t *v) { return rd_bytes(r, v, 8U); }

static size_t scalar_size(uint32_t vt) {
    switch (vt) {
        case GW_U8: case GW_I8: case GW_BOOL: return 1U;
        case GW_U16: case GW_I16:             return 2U;
        case GW_U32: case GW_I32: case GW_F32:return 4U;
        case GW_U64: case GW_I64: case GW_F64:return 8U;
        default:                              return 0U;
    }
}

static bool copy_str(pr_rd_t *r, wbuf_t *wb, char *out_trunc, size_t out_cap) {
    uint64_t slen = 0;
    if (!rd_u64(r, &slen) || !wb_u64(wb, slen)) return false;
    if (out_trunc && out_cap > 0U) out_trunc[0] = '\0';
    uint64_t done = 0;
    uint8_t tmp[4096];
    while (done < slen) {
        size_t ch = (slen - done > sizeof(tmp)) ? sizeof(tmp) : (size_t)(slen - done);
        if (!rd_bytes(r, tmp, ch) || !wb_put(wb, tmp, ch)) return false;
        if (out_trunc && out_cap > 1U && done < out_cap - 1U) {
            size_t kc = (done + ch < out_cap - 1U) ? ch : (size_t)(out_cap - 1U - done);
            memcpy(out_trunc + done, tmp, kc);
            out_trunc[done + kc] = '\0';
        }
        done += ch;
    }
    return true;
}

static bool copy_kv_val(pr_rd_t *r, wbuf_t *wb, uint32_t vt, bool patch_u32, uint32_t new_val) {
    size_t ssz = scalar_size(vt);
    if (ssz > 0U) {
        uint8_t buf[8];
        if (!rd_bytes(r, buf, ssz)) return false;
        if (patch_u32) {
            if (vt == GW_U32 || vt == GW_I32) {
                memcpy(buf, &new_val, 4U);
            } else if (vt == GW_U64 || vt == GW_I64) {
                uint64_t v64 = new_val;
                memcpy(buf, &v64, 8U);
            } else if (vt == GW_U16 || vt == GW_I16) {
                uint16_t v16 = (uint16_t)new_val;
                memcpy(buf, &v16, 2U);
            }
        }
        return wb_put(wb, buf, ssz);
    }
    if (vt == GW_STR) return copy_str(r, wb, NULL, 0U);
    if (vt == GW_ARR) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!rd_u32(r, &et) || !rd_u64(r, &cnt)) return false;
        if (!wb_u32(wb, et) || !wb_u64(wb, cnt)) return false;
        size_t esz = scalar_size(et);
        if (esz > 0U) {
            uint64_t rem = cnt * (uint64_t)esz;
            uint8_t tmp[4096];
            while (rem > 0ULL) {
                size_t ch = (rem > sizeof(tmp)) ? sizeof(tmp) : (size_t)rem;
                if (!rd_bytes(r, tmp, ch) || !wb_put(wb, tmp, ch)) return false;
                rem -= ch;
            }
            return true;
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!copy_kv_val(r, wb, et, false, 0U)) return false;
        }
        return true;
    }
    return false;
}

static bool classify_tensor_name(const char *name, uint32_t *out_layer, int32_t *out_kind) {
    if (strncmp(name, "blk.", 4) != 0) return false;
    char *end = NULL;
    unsigned long layer = strtoul(name + 4, &end, 10);
    if (!end || *end != '.' || layer >= SC_N_LAYERS) return false;
    const char *rest = end + 1;
    if (strcmp(rest, "ffn_gate_inp.weight") == 0) {
        *out_layer = (uint32_t)layer;
        *out_kind  = 1;
        return true;
    }
    if (strcmp(rest, "ffn_gate_exps.weight") == 0 ||
        strcmp(rest, "ffn_up_exps.weight") == 0 ||
        strcmp(rest, "ffn_down_exps.weight") == 0) {
        *out_layer = (uint32_t)layer;
        *out_kind  = 2;
        return true;
    }
    return false;
}

static bool path_is_protected(const char *p, const char *s1, const char *s2) {
    if (!p || p[0] == '\0') return true;
    if ((s1 && _stricmp(p, s1) == 0) || (s2 && _stricmp(p, s2) == 0)) return true;
    const char *base = strrchr(p, '\\');
    const char *fsl  = strrchr(p, '/');
    if (fsl && (!base || fsl > base)) base = fsl;
    base = base ? (base + 1) : p;
    if (_stricmp(base, "experts_even.scpack") == 0 ||
        _stricmp(base, "experts_odd.scpack") == 0 ||
        _stricmp(base, "experts_q2k_even.scpack") == 0 ||
        _stricmp(base, "experts_q2k_odd.scpack") == 0 ||
        _stricmp(base, "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf") == 0 ||
        _stricmp(base, "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf") == 0) {
        return true;
    }
    return false;
}

static int cmp_tensor_new_off_asc(const void *pa, const void *pb) {
    const pr_tensor_t *a = (const pr_tensor_t *)pa;
    const pr_tensor_t *b = (const pr_tensor_t *)pb;
    if (a->new_rel_off != b->new_rel_off) return (a->new_rel_off < b->new_rel_off) ? -1 : 1;
    return 0;
}

static bool pack_scpack_from_index(
    const sc_gguf_index_t *idx,
    const char            *s1_path,
    const char            *even_path,
    const char            *odd_path
) {
    const uint32_t n_layers  = idx->hp.n_layers;
    const uint32_t n_experts = idx->hp.n_experts;

    HANDLE h_in = CreateFileA(s1_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h_in == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[scoria_reap_prune] pack failed opening %s\n", s1_path);
        return false;
    }
    HANDLE h_out[2];
    const char *out_paths[2] = { even_path, odd_path };
    for (uint32_t p = 0U; p < 2U; ++p) {
        h_out[p] = CreateFileA(out_paths[p], GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h_out[p] == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "[scoria_reap_prune] failed creating %s (err=%lu)\n", out_paths[p], (unsigned long)GetLastError());
            if (p == 1U) CloseHandle(h_out[0]);
            CloseHandle(h_in);
            return false;
        }
    }

    sc_scpack_hdr_t *hdr[2] = { NULL, NULL };
    uint8_t *hdr_pad = (uint8_t *)calloc(1U, (size_t)SC_SCPACK_DATA_OFF);
    uint64_t out_off[2] = { SC_SCPACK_DATA_OFF, SC_SCPACK_DATA_OFF };
    for (uint32_t p = 0U; p < 2U; ++p) {
        hdr[p] = (sc_scpack_hdr_t *)calloc(1U, sizeof(sc_scpack_hdr_t));
        if (!hdr[p] || !hdr_pad) { fprintf(stderr, "[scoria_reap_prune] OOM scpack hdr\n"); return false; }
        hdr[p]->magic         = SC_SCPACK_MAGIC;
        hdr[p]->version       = SC_SCPACK_VERSION;
        hdr[p]->n_layers      = n_layers;
        hdr[p]->n_experts     = n_experts;
        hdr[p]->stripe_parity = p;
        for (uint32_t il = 0U; il < SC_N_LAYERS; ++il) {
            for (uint32_t eid = 0U; eid < SC_N_EXPERTS; ++eid) {
                hdr[p]->offset_table[il][eid] = UINT64_MAX;
            }
        }
        if (!write_exact_win32(h_out[p], hdr_pad, (size_t)SC_SCPACK_DATA_OFF)) {
            fprintf(stderr, "[scoria_reap_prune] scpack hdr reserve failed\n");
            return false;
        }
    }

    enum { PACK_BATCH = 16 };
    size_t max_proj_bytes = 0U, max_exp_aligned = 0U;
    for (uint32_t il = 0U; il < n_layers; ++il) {
        uint32_t l_nexp = idx->layer_n_experts[il] ? idx->layer_n_experts[il] : n_experts;
        for (uint32_t eid = 0U; eid < l_nexp; ++eid) {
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

    uint8_t *proj_buf[3] = { NULL, NULL, NULL };
    for (uint32_t pr = 0U; pr < 3U; ++pr) {
        proj_buf[pr] = (uint8_t *)malloc((size_t)PACK_BATCH * max_proj_bytes);
        if (!proj_buf[pr]) { fprintf(stderr, "[scoria_reap_prune] OOM proj_buf\n"); return false; }
    }
    uint8_t *exp_buf = (uint8_t *)malloc(max_exp_aligned);
    if (!exp_buf) { fprintf(stderr, "[scoria_reap_prune] OOM exp_buf\n"); return false; }

    for (uint32_t il = 0U; il < n_layers; ++il) {
        const uint32_t l_nexp = idx->layer_n_experts[il] ? idx->layer_n_experts[il] : n_experts;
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
                        lk->file_off != l0->file_off + (uint64_t)k * l0->logical_len) {
                        contig = false;
                        break;
                    }
                }
                pr_contig[pr] = contig;
                if (contig) {
                    if (!read_exact_win32(h_in, l0->file_off, proj_buf[pr], (size_t)cnt * l0->logical_len)) {
                        fprintf(stderr, "[scoria_reap_prune] pack read failed L%u e0=%u pr=%u\n", il, e0, pr);
                        return false;
                    }
                } else {
                    for (uint32_t k = 0U; k < cnt; ++k) {
                        const sc_slice_loc_t *lk = &idx->expert_loc[il][e0 + k][pr];
                        if (!read_exact_win32(h_in, lk->file_off,
                                              proj_buf[pr] + (size_t)k * max_proj_bytes, lk->logical_len)) {
                            fprintf(stderr, "[scoria_reap_prune] pack read failed L%u eid=%u pr=%u\n", il, e0 + k, pr);
                            return false;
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
                size_t sg = pr_contig[0] ? (size_t)lg->logical_len : max_proj_bytes;
                size_t su = pr_contig[1] ? (size_t)lu->logical_len : max_proj_bytes;
                size_t sd = pr_contig[2] ? (size_t)ld->logical_len : max_proj_bytes;
                size_t total = (size_t)lg->logical_len + lu->logical_len + ld->logical_len;
                size_t aligned = (total + (size_t)(SC_SECTOR_SIZE - 1ULL)) & ~(size_t)(SC_SECTOR_SIZE - 1ULL);
                memcpy(exp_buf,                                     proj_buf[0] + (size_t)k * sg, lg->logical_len);
                memcpy(exp_buf + lg->logical_len,                   proj_buf[1] + (size_t)k * su, lu->logical_len);
                memcpy(exp_buf + lg->logical_len + lu->logical_len, proj_buf[2] + (size_t)k * sd, ld->logical_len);
                if (aligned > total) memset(exp_buf + total, 0, aligned - total);

                uint32_t parity = eid & 1U;
                hdr[parity]->offset_table[il][eid] = out_off[parity];
                hdr[parity]->total_len[il][eid]    = (uint32_t)total;
                hdr[parity]->n_stored++;
                if (!write_exact_win32(h_out[parity], exp_buf, aligned)) {
                    fprintf(stderr, "[scoria_reap_prune] pack write failed L%u eid=%u\n", il, eid);
                    return false;
                }
                out_off[parity] += (uint64_t)aligned;
            }
        }
    }

    for (uint32_t p = 0U; p < 2U; ++p) {
        memset(hdr_pad, 0, (size_t)SC_SCPACK_DATA_OFF);
        memcpy(hdr_pad, hdr[p], sizeof(sc_scpack_hdr_t));
        LARGE_INTEGER z;
        z.QuadPart = 0;
        if (!SetFilePointerEx(h_out[p], z, NULL, FILE_BEGIN) ||
            !write_exact_win32(h_out[p], hdr_pad, (size_t)SC_SCPACK_DATA_OFF)) {
            fprintf(stderr, "[scoria_reap_prune] pack hdr finalize failed\n");
            return false;
        }
        CloseHandle(h_out[p]);
        free(hdr[p]);
    }
    fprintf(stderr, "[scoria_reap_prune] packed pruned .scpack stripes: even=%.2f GiB, odd=%.2f GiB\n",
            (double)out_off[0] / (1024.0 * 1024.0 * 1024.0),
            (double)out_off[1] / (1024.0 * 1024.0 * 1024.0));
    free(exp_buf);
    for (uint32_t pr = 0U; pr < 3U; ++pr) free(proj_buf[pr]);
    free(hdr_pad);
    CloseHandle(h_in);
    return true;
}

static void usage(void) {
    fprintf(stderr,
        "Usage: scoria_reap_prune -m <shard1.gguf> <shard2.gguf> --reap <calib.reap>\n"
        "                         (--keep <N> | --prune-ratio <f>)\n"
        "                         --out-gguf <pruned_shard1.gguf>\n"
        "                         [--even <pruned_even.scpack> --odd <pruned_odd.scpack>]\n"
        "                         [--prune-mtp] [--dry-run]\n"
        "  Writes a separate REAP-pruned Shard 1 GGUF (and optional dual-NVMe .scpack).\n"
        "  Original Shard 2 (PLE) is unchanged; never modifies baseline shards or .scpack.\n");
}

int main(int argc, char **argv) {
    const char *s1 = NULL, *s2 = NULL, *reap_path = NULL;
    const char *out_gguf = NULL, *even_path = NULL, *odd_path = NULL;
    uint32_t keep_arg = 0U;
    double   prune_ratio = -1.0;
    bool     prune_mtp = false;
    bool     dry_run   = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 2 < argc) {
            s1 = argv[++i];
            s2 = argv[++i];
        } else if (strcmp(argv[i], "--reap") == 0 && i + 1 < argc) {
            reap_path = argv[++i];
        } else if (strcmp(argv[i], "--keep") == 0 && i + 1 < argc) {
            keep_arg = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--prune-ratio") == 0 && i + 1 < argc) {
            prune_ratio = atof(argv[++i]);
        } else if (strcmp(argv[i], "--out-gguf") == 0 && i + 1 < argc) {
            out_gguf = argv[++i];
        } else if (strcmp(argv[i], "--even") == 0 && i + 1 < argc) {
            even_path = argv[++i];
        } else if (strcmp(argv[i], "--odd") == 0 && i + 1 < argc) {
            odd_path = argv[++i];
        } else if (strcmp(argv[i], "--prune-mtp") == 0) {
            prune_mtp = true;
        } else if (strcmp(argv[i], "--dry-run") == 0) {
            dry_run = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage();
            return 0;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            usage();
            return 1;
        }
    }

    if (!s1 || !s2 || !reap_path || (!out_gguf && !dry_run) ||
        ((even_path != NULL) != (odd_path != NULL)) ||
        (keep_arg == 0U && prune_ratio <= 0.0)) {
        usage();
        return 1;
    }
    if (!dry_run) {
        if (path_is_protected(out_gguf, s1, s2)) {
            fprintf(stderr, "[scoria_reap_prune] REFUSING protected/colliding --out-gguf path!\n");
            return 1;
        }
        if (even_path && odd_path) {
            if (_stricmp(even_path, odd_path) == 0 ||
                _stricmp(even_path, out_gguf) == 0 ||
                _stricmp(odd_path, out_gguf) == 0 ||
                path_is_protected(even_path, s1, s2) ||
                path_is_protected(odd_path, s1, s2)) {
                fprintf(stderr, "[scoria_reap_prune] REFUSING protected/colliding --even/--odd path!\n");
                return 1;
            }
        }
    }

    char err[256] = {0};
    sc_gguf_index_t *idx = NULL;
    if (sc_gguf_load(&idx, s1, s2, false, err, sizeof(err)) != 0) {
        fprintf(stderr, "[scoria_reap_prune] sc_gguf_load failed: %s\n", err);
        return 2;
    }
    sc_reap_calib_file_t *cf = (sc_reap_calib_file_t *)calloc(1U, sizeof(sc_reap_calib_file_t));
    if (!cf || sc_reap_calib_load(reap_path, cf) != 0) {
        fprintf(stderr, "[scoria_reap_prune] failed loading REAP calibration '%s'\n", reap_path);
        free(cf);
        sc_gguf_free(idx);
        return 2;
    }
    if (cf->n_layers != idx->hp.n_layers || cf->n_experts != idx->hp.n_experts) {
        fprintf(stderr, "[scoria_reap_prune] REAP calibration (%ux%u) mismatches model (%ux%u)\n",
                cf->n_layers, cf->n_experts, idx->hp.n_layers, idx->hp.n_experts);
        free(cf);
        sc_gguf_free(idx);
        return 2;
    }

    const uint32_t orig_n = idx->hp.n_experts;
    uint32_t keep_k = keep_arg;
    if (keep_k == 0U) {
        if (prune_ratio <= 0.0 || prune_ratio >= 1.0) {
            fprintf(stderr, "[scoria_reap_prune] invalid --prune-ratio %.4f (need 0 < r < 1)\n", prune_ratio);
            free(cf); sc_gguf_free(idx); return 1;
        }
        keep_k = (uint32_t)((double)orig_n * (1.0 - prune_ratio) + 0.5);
    }
    if (keep_k < idx->hp.n_experts_used || keep_k >= orig_n) {
        fprintf(stderr, "[scoria_reap_prune] invalid keep=%u (must be in [%u, %u))\n",
                keep_k, idx->hp.n_experts_used, orig_n);
        free(cf); sc_gguf_free(idx); return 1;
    }

    HANDLE h_in_s1 = CreateFileA(s1, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, NULL);
    if (h_in_s1 == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[scoria_reap_prune] cannot open %s\n", s1);
        free(cf); sc_gguf_free(idx); return 3;
    }

    const uint32_t n_layers = idx->hp.n_layers;
    const uint32_t n_trunk  = (idx->hp.nextn_predict_layers > 0U && n_layers > idx->hp.nextn_predict_layers)
                            ? (n_layers - idx->hp.nextn_predict_layers) : n_layers;
    pr_layer_plan_t *plans = (pr_layer_plan_t *)calloc(n_layers, sizeof(pr_layer_plan_t));
    if (!plans) { CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 4; }

    sc_reap_calib_summarize(cf, stderr);
    uint64_t total_orig_exps = 0ULL, total_kept_exps = 0ULL;
    double sum_min_kept = 0.0, sum_max_pruned = 0.0;
    uint32_t pruned_layers = 0U;

    for (uint32_t il = 0U; il < n_layers; ++il) {
        uint32_t l_orig = idx->layer_n_experts[il] ? idx->layer_n_experts[il] : orig_n;
        total_orig_exps += l_orig;
        bool do_prune = (il < n_trunk) || prune_mtp;
        if (!do_prune || keep_k >= l_orig) {
            plans[il].prune  = false;
            plans[il].orig_n = l_orig;
            plans[il].keep_n = l_orig;
            for (uint32_t e = 0U; e < l_orig; ++e) plans[il].kept_ids[e] = e;
            total_kept_exps += l_orig;
            continue;
        }

        double tie_scores[SC_N_EXPERTS] = {0};
        char rname[SC_TENSOR_NAME_MAX];
        snprintf(rname, sizeof(rname), "blk.%u.ffn_gate_inp.weight", il);
        const sc_tensor_info_t *rt = sc_gguf_find_tensor(idx, rname);
        if (rt && rt->ggml_type == SC_TYPE_F32 && rt->n_dims >= 2U && rt->dims[1] == l_orig) {
            uint32_t k_cols = (uint32_t)rt->dims[0];
            float *rw = (float *)malloc((size_t)rt->nbytes);
            if (rw && read_exact_win32(h_in_s1, rt->file_off, rw, (size_t)rt->nbytes)) {
                for (uint32_t e = 0U; e < l_orig; ++e) {
                    const float *row = rw + (size_t)e * k_cols;
                    double n2 = 0.0;
                    for (uint32_t j = 0U; j < k_cols; ++j) n2 += (double)row[j] * (double)row[j];
                    tie_scores[e] = sqrt(n2);
                }
            }
            free(rw);
        }

        sc_reap_layer_summary_t ls;
        if (sc_reap_select_kept_experts(cf, il, l_orig, keep_k, tie_scores, plans[il].kept_ids, &ls) != 0) {
            fprintf(stderr, "[scoria_reap_prune] sc_reap_select_kept_experts failed L%u\n", il);
            free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 5;
        }
        plans[il].prune  = true;
        plans[il].orig_n = l_orig;
        plans[il].keep_n = keep_k;
        total_kept_exps += keep_k;
        sum_min_kept   += ls.min_kept_score;
        sum_max_pruned += ls.max_pruned_score;
        pruned_layers++;
    }

    fprintf(stderr, "[scoria_reap_prune] plan: %u -> %u experts on %u/%u layers (MTP %s) | total %llu -> %llu | avg boundary max_pruned=%.4g <= min_kept=%.4g\n",
            orig_n, keep_k, pruned_layers, n_layers,
            prune_mtp ? "pruned" : "kept-256",
            (unsigned long long)total_orig_exps, (unsigned long long)total_kept_exps,
            pruned_layers ? (sum_max_pruned / pruned_layers) : 0.0,
            pruned_layers ? (sum_min_kept / pruned_layers) : 0.0);

    /* Parse Shard 1 GGUF v3 header + rewrite KV + recompute tensor descriptors */
    pr_rd_t rd;
    if (!rd_open(&rd, s1)) {
        fprintf(stderr, "[scoria_reap_prune] fopen failed: %s\n", s1);
        free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 3;
    }

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(&rd, &magic) || !rd_u32(&rd, &version) || !rd_u64(&rd, &n_tensors) || !rd_u64(&rd, &n_kv) ||
        magic != GGUF_MAGIC_U32 || version != GGUF_VERSION_3 || n_tensors == 0ULL || n_tensors > SC_MAX_TENSORS) {
        fprintf(stderr, "[scoria_reap_prune] invalid GGUF v3 header in %s\n", s1);
        rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 6;
    }

    wbuf_t wb = {0};
    if (!wb_u32(&wb, magic) || !wb_u32(&wb, version) || !wb_u64(&wb, n_tensors) || !wb_u64(&wb, n_kv)) {
        rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 4;
    }

    char key[128];
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint32_t vt = 0;
        if (!copy_str(&rd, &wb, key, sizeof(key)) || !rd_u32(&rd, &vt) || !wb_u32(&wb, vt)) {
            fprintf(stderr, "[scoria_reap_prune] KV read/write failed at %llu\n", (unsigned long long)i);
            free(wb.buf); rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 6;
        }
        bool is_exp_cnt = (strcmp(key, "qwen4exp.expert_count") == 0);
        if (!copy_kv_val(&rd, &wb, vt, is_exp_cnt, keep_k)) {
            fprintf(stderr, "[scoria_reap_prune] KV value copy failed for '%s'\n", key);
            free(wb.buf); rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 6;
        }
    }

    pr_tensor_t *tlist = (pr_tensor_t *)calloc((size_t)n_tensors, sizeof(pr_tensor_t));
    if (!tlist) {
        free(wb.buf); rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 4;
    }

    const uint64_t align = idx->hp.alignment ? idx->hp.alignment : SC_GGUF_DEFAULT_ALIGN;
    uint64_t out_data_cursor = 0ULL;
    uint64_t old_total_bytes = 0ULL, new_total_bytes = 0ULL;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        pr_tensor_t *pt = &tlist[i];
        pt->prune_layer = -1;
        pt->kind        = 0;

        if (!copy_str(&rd, &wb, pt->name, sizeof(pt->name)) || !rd_u32(&rd, &pt->n_dims) ||
            pt->n_dims == 0U || pt->n_dims > 4U) {
            fprintf(stderr, "[scoria_reap_prune] tensor header failed at %llu\n", (unsigned long long)i);
            free(tlist); free(wb.buf); rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 6;
        }
        if (!wb_u32(&wb, pt->n_dims)) return 4;
        for (uint32_t d = 0; d < pt->n_dims; ++d) {
            if (!rd_u64(&rd, &pt->dims[d])) return 6;
            pt->new_dims[d] = pt->dims[d];
        }
        if (!rd_u32(&rd, &pt->ggml_type) || !rd_u64(&rd, &pt->old_rel_off)) return 6;
        pt->old_nbytes = sc_tensor_nbytes(pt->ggml_type, pt->dims, pt->n_dims);
        if (pt->old_nbytes == 0ULL) {
            fprintf(stderr, "[scoria_reap_prune] invalid nbytes for '%s'\n", pt->name);
            free(tlist); free(wb.buf); rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 6;
        }

        uint32_t clayer = 0U;
        int32_t  ckind  = 0;
        if (classify_tensor_name(pt->name, &clayer, &ckind) && clayer < n_layers && plans[clayer].prune) {
            pt->prune_layer = (int32_t)clayer;
            pt->kind        = ckind;
            if (ckind == 1 && pt->n_dims >= 2U && pt->dims[1] == plans[clayer].orig_n) {
                pt->new_dims[1] = plans[clayer].keep_n;
            } else if (ckind == 2 && pt->n_dims == 3U && pt->dims[2] == plans[clayer].orig_n) {
                pt->new_dims[2] = plans[clayer].keep_n;
            } else {
                fprintf(stderr, "[scoria_reap_prune] unexpected dims on '%s'\n", pt->name);
                free(tlist); free(wb.buf); rd_close(&rd); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 6;
            }
            pt->new_nbytes = sc_tensor_nbytes(pt->ggml_type, pt->new_dims, pt->n_dims);
        } else {
            pt->new_nbytes = pt->old_nbytes;
        }

        out_data_cursor = (out_data_cursor + (align - 1ULL)) & ~(align - 1ULL);
        pt->new_rel_off = out_data_cursor;
        out_data_cursor += pt->new_nbytes;
        old_total_bytes += pt->old_nbytes;
        new_total_bytes += pt->new_nbytes;

        for (uint32_t d = 0; d < pt->n_dims; ++d) if (!wb_u64(&wb, pt->new_dims[d])) return 4;
        if (!wb_u32(&wb, pt->ggml_type) || !wb_u64(&wb, pt->new_rel_off)) return 4;
    }

    uint64_t old_data_off = (rd.off + (align - 1ULL)) & ~(align - 1ULL);
    rd_close(&rd);

    uint64_t new_data_off = ((uint64_t)wb.len + (align - 1ULL)) & ~(align - 1ULL);
    if (new_data_off > (uint64_t)wb.len) {
        uint8_t zeros[256] = {0};
        size_t pad = (size_t)(new_data_off - (uint64_t)wb.len);
        while (pad > 0U) {
            size_t z = (pad > sizeof(zeros)) ? sizeof(zeros) : pad;
            if (!wb_put(&wb, zeros, z)) return 4;
            pad -= z;
        }
    }

    fprintf(stderr, "[scoria_reap_prune] Shard 1 payload: %.2f GiB -> %.2f GiB (saved %.2f GiB, %.1f%%)\n",
            (double)old_total_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)new_total_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)(old_total_bytes - new_total_bytes) / (1024.0 * 1024.0 * 1024.0),
            old_total_bytes ? (100.0 * (double)(old_total_bytes - new_total_bytes) / (double)old_total_bytes) : 0.0);

    if (dry_run) {
        free(tlist); free(wb.buf); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx);
        return 0;
    }

    HANDLE h_out = CreateFileA(out_gguf, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h_out == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[scoria_reap_prune] failed creating %s (err=%lu)\n", out_gguf, (unsigned long)GetLastError());
        free(tlist); free(wb.buf); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 7;
    }
    if (!write_exact_win32(h_out, wb.buf, wb.len)) {
        fprintf(stderr, "[scoria_reap_prune] failed writing GGUF header\n");
        CloseHandle(h_out); free(tlist); free(wb.buf); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 7;
    }
    free(wb.buf);

    qsort(tlist, (size_t)n_tensors, sizeof(pr_tensor_t), cmp_tensor_new_off_asc);

    const size_t io_cap = 16U * 1024U * 1024U;
    uint8_t *io_buf = (uint8_t *)malloc(io_cap);
    if (!io_buf) {
        CloseHandle(h_out); free(tlist); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 4;
    }

    uint64_t out_cursor = 0ULL;
    uint8_t pad_zeros[256] = {0};
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const pr_tensor_t *pt = &tlist[i];
        if (pt->new_rel_off > out_cursor) {
            uint64_t gap = pt->new_rel_off - out_cursor;
            while (gap > 0ULL) {
                size_t ch = (gap > sizeof(pad_zeros)) ? sizeof(pad_zeros) : (size_t)gap;
                if (!write_exact_win32(h_out, pad_zeros, ch)) {
                    fprintf(stderr, "[scoria_reap_prune] pad write failed\n");
                    free(io_buf); CloseHandle(h_out); free(tlist); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 8;
                }
                gap -= ch;
            }
            out_cursor = pt->new_rel_off;
        }

        uint64_t src_base = old_data_off + pt->old_rel_off;
        if (pt->prune_layer < 0) {
            uint64_t done = 0ULL;
            while (done < pt->old_nbytes) {
                size_t ch = (pt->old_nbytes - done > io_cap) ? io_cap : (size_t)(pt->old_nbytes - done);
                if (!read_exact_win32(h_in_s1, src_base + done, io_buf, ch) ||
                    !write_exact_win32(h_out, io_buf, ch)) {
                    fprintf(stderr, "[scoria_reap_prune] stream copy failed for '%s'\n", pt->name);
                    free(io_buf); CloseHandle(h_out); free(tlist); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 8;
                }
                done += ch;
            }
        } else {
            const pr_layer_plan_t *lp = &plans[pt->prune_layer];
            uint64_t slice_bytes = pt->old_nbytes / lp->orig_n;
            if (slice_bytes > io_cap) {
                fprintf(stderr, "[scoria_reap_prune] slice too large (%llu B) for '%s'\n",
                        (unsigned long long)slice_bytes, pt->name);
                free(io_buf); CloseHandle(h_out); free(tlist); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 8;
            }
            for (uint32_t k = 0U; k < lp->keep_n; ++k) {
                uint32_t old_eid = lp->kept_ids[k];
                if (!read_exact_win32(h_in_s1, src_base + (uint64_t)old_eid * slice_bytes, io_buf, (size_t)slice_bytes) ||
                    !write_exact_win32(h_out, io_buf, (size_t)slice_bytes)) {
                    fprintf(stderr, "[scoria_reap_prune] slice copy failed for '%s' k=%u\n", pt->name, k);
                    free(io_buf); CloseHandle(h_out); free(tlist); free(plans); CloseHandle(h_in_s1); free(cf); sc_gguf_free(idx); return 8;
                }
            }
        }
        out_cursor += pt->new_nbytes;
    }

    free(io_buf);
    CloseHandle(h_out);
    free(tlist);
    free(plans);
    CloseHandle(h_in_s1);
    free(cf);
    sc_gguf_free(idx);

    /* Verify pruned GGUF via sc_gguf_load and optionally write dual-NVMe .scpack stripes */
    sc_gguf_index_t *pidx = NULL;
    if (sc_gguf_load(&pidx, out_gguf, s2, false, err, sizeof(err)) != 0) {
        fprintf(stderr, "[scoria_reap_prune] post-write GGUF verification failed: %s\n", err);
        return 9;
    }
    fprintf(stderr, "[scoria_reap_prune] verified pruned GGUF '%s' (%u tensors, %u experts)\n",
            out_gguf, pidx->shards[0].n_tensors, pidx->hp.n_experts);

    if (even_path && odd_path) {
        if (!pack_scpack_from_index(pidx, out_gguf, even_path, odd_path)) {
            sc_gguf_free(pidx);
            return 10;
        }
    }

    sc_gguf_free(pidx);
    return 0;
}
