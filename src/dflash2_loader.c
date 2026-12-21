#include "scoria_dflash2.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define SC_DF2_IO_CHUNK (4ULL * 1024ULL * 1024ULL) /* 4 MiB chunked ReadFile */

static void df2_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0U) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static uint64_t df2_align_up(uint64_t v, uint64_t a) {
    return (v + (a - 1ULL)) & ~(a - 1ULL);
}

static uint8_t *df2_host_alloc(uint64_t bytes) {
    if (bytes == 0ULL) return NULL;
#ifdef _WIN32
    return (uint8_t *)VirtualAlloc(NULL, (SIZE_T)bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    return (uint8_t *)malloc((size_t)bytes);
#endif
}

static void df2_host_free(uint8_t *ptr) {
    if (!ptr) return;
#ifdef _WIN32
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    free(ptr);
#endif
}

uint64_t sc_df2_fnv64_update(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= SC_DF2_FNV64_PRIME;
    }
    return h;
}

uint64_t sc_df2_tensor_expected_bytes(uint32_t ggml_type, const uint32_t dims[4], uint32_t n_dims) {
    if (!dims || n_dims == 0U || n_dims > 4U) return 0ULL;
    uint32_t bs = 0U;
    uint32_t ts = 0U;
    if (ggml_type == SC_TYPE_F16) {
        bs = 1U;
        ts = 2U;
    } else {
        sc_type_traits_t tr = sc_ggml_type_traits(ggml_type);
        bs = tr.block_size;
        ts = tr.type_size;
    }
    if (bs == 0U || dims[0] == 0U || (dims[0] % bs) != 0U) return 0ULL;
    uint64_t row_bytes = (uint64_t)(dims[0] / bs) * (uint64_t)ts;
    uint64_t n_rows = 1ULL;
    for (uint32_t i = 1U; i < n_dims; ++i) {
        if (dims[i] == 0U) return 0ULL;
        if (n_rows > (UINT64_MAX / (uint64_t)dims[i])) return 0ULL;
        n_rows *= (uint64_t)dims[i];
    }
    if (n_rows > (UINT64_MAX / row_bytes)) return 0ULL;
    return row_bytes * n_rows;
}

#ifdef _WIN32
static bool df2_seek_abs(HANDLE hf, uint64_t off) {
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    return SetFilePointerEx(hf, li, NULL, FILE_BEGIN) != 0;
}

static bool df2_read_exact(HANDLE hf, void *dst, uint64_t nbytes, uint64_t *fnv) {
    uint8_t *p = (uint8_t *)dst;
    uint64_t done = 0ULL;
    while (done < nbytes) {
        uint64_t rem = nbytes - done;
        DWORD want = (DWORD)(rem > SC_DF2_IO_CHUNK ? SC_DF2_IO_CHUNK : rem);
        DWORD got = 0U;
        if (!ReadFile(hf, p + done, want, &got, NULL) || got == 0U) {
            return false;
        }
        if (fnv) *fnv = sc_df2_fnv64_update(*fnv, p + done, (size_t)got);
        done += (uint64_t)got;
    }
    return true;
}

static bool df2_hash_stream(HANDLE hf, uint64_t nbytes, uint8_t *scratch, uint64_t scratch_cap, uint64_t *fnv) {
    uint64_t done = 0ULL;
    while (done < nbytes) {
        uint64_t rem = nbytes - done;
        DWORD want = (DWORD)(rem > scratch_cap ? scratch_cap : rem);
        DWORD got = 0U;
        if (!ReadFile(hf, scratch, want, &got, NULL) || got == 0U) {
            return false;
        }
        if (fnv) *fnv = sc_df2_fnv64_update(*fnv, scratch, (size_t)got);
        done += (uint64_t)got;
    }
    return true;
}
#else
static bool df2_seek_abs(FILE *fp, uint64_t off) {
    return fseeko(fp, (off_t)off, SEEK_SET) == 0;
}

static bool df2_read_exact(FILE *fp, void *dst, uint64_t nbytes, uint64_t *fnv) {
    uint8_t *p = (uint8_t *)dst;
    uint64_t done = 0ULL;
    while (done < nbytes) {
        uint64_t rem = nbytes - done;
        size_t want = (size_t)(rem > SC_DF2_IO_CHUNK ? SC_DF2_IO_CHUNK : rem);
        size_t got = fread(p + done, 1U, want, fp);
        if (got == 0U) return false;
        if (fnv) *fnv = sc_df2_fnv64_update(*fnv, p + done, got);
        done += (uint64_t)got;
    }
    return true;
}

static bool df2_hash_stream(FILE *fp, uint64_t nbytes, uint8_t *scratch, uint64_t scratch_cap, uint64_t *fnv) {
    uint64_t done = 0ULL;
    while (done < nbytes) {
        uint64_t rem = nbytes - done;
        size_t want = (size_t)(rem > scratch_cap ? scratch_cap : rem);
        size_t got = fread(scratch, 1U, want, fp);
        if (got == 0U) return false;
        if (fnv) *fnv = sc_df2_fnv64_update(*fnv, scratch, got);
        done += (uint64_t)got;
    }
    return true;
}
#endif

static int df2_validate_dir(const sc_df2_header_t *hdr, const sc_df2_tensor_desc_t *dir, char *err_buf, size_t err_cap) {
    uint64_t gpu_cursor = 0ULL;
    uint64_t host_cursor = 0ULL;

    for (uint32_t i = 0U; i < hdr->n_tensors; ++i) {
        const sc_df2_tensor_desc_t *t = &dir[i];
        if (t->name[0] == '\0' || t->name[SC_DF2_NAME_MAX - 1U] != '\0') {
            df2_set_err(err_buf, err_cap, "tensor[%u] invalid name termination", i);
            return -2;
        }
        if (t->placement != SC_DF2_PLACE_GPU && t->placement != SC_DF2_PLACE_HOST) {
            df2_set_err(err_buf, err_cap, "tensor %s invalid placement=%u", t->name, t->placement);
            return -3;
        }
        uint64_t exp = sc_df2_tensor_expected_bytes(t->ggml_type, t->dims, t->n_dims);
        if (exp == 0ULL || exp != t->nbytes) {
            df2_set_err(err_buf, err_cap, "tensor %s byte mismatch: got=%llu expected=%llu type=%u",
                        t->name, (unsigned long long)t->nbytes, (unsigned long long)exp, t->ggml_type);
            return -4;
        }
        uint64_t exp_aligned = df2_align_up(exp, SC_DF2_ALIGN);
        if (t->aligned_nbytes != exp_aligned) {
            df2_set_err(err_buf, err_cap, "tensor %s aligned_nbytes mismatch: got=%llu expected=%llu",
                        t->name, (unsigned long long)t->aligned_nbytes, (unsigned long long)exp_aligned);
            return -5;
        }
        if ((t->file_offset & (SC_DF2_ALIGN - 1ULL)) != 0ULL ||
            (t->slab_offset & (SC_DF2_ALIGN - 1ULL)) != 0ULL) {
            df2_set_err(err_buf, err_cap, "tensor %s unaligned offset (file=%llu slab=%llu)",
                        t->name, (unsigned long long)t->file_offset, (unsigned long long)t->slab_offset);
            return -6;
        }
        if (t->placement == SC_DF2_PLACE_GPU) {
            if (t->slab_offset < gpu_cursor ||
                t->slab_offset > hdr->gpu_data_bytes ||
                t->aligned_nbytes > (hdr->gpu_data_bytes - t->slab_offset) ||
                t->file_offset != hdr->gpu_data_offset + t->slab_offset) {
                df2_set_err(err_buf, err_cap, "tensor %s GPU slab bounds/overlap violation", t->name);
                return -7;
            }
            gpu_cursor = t->slab_offset + t->aligned_nbytes;
        } else {
            if (t->slab_offset < host_cursor ||
                t->slab_offset > hdr->host_data_bytes ||
                t->aligned_nbytes > (hdr->host_data_bytes - t->slab_offset) ||
                t->file_offset != hdr->host_data_offset + t->slab_offset) {
                df2_set_err(err_buf, err_cap, "tensor %s Host slab bounds/overlap violation", t->name);
                return -8;
            }
            host_cursor = t->slab_offset + t->aligned_nbytes;
        }
    }

    if (gpu_cursor != hdr->gpu_data_bytes || host_cursor != hdr->host_data_bytes) {
        df2_set_err(err_buf, err_cap,
                    "slab coverage mismatch (gpu %llu/%llu, host %llu/%llu)",
                    (unsigned long long)gpu_cursor, (unsigned long long)hdr->gpu_data_bytes,
                    (unsigned long long)host_cursor, (unsigned long long)hdr->host_data_bytes);
        return -9;
    }
    return 0;
}

int sc_df2_open(
    const char    *path,
    bool           load_gpu_data,
    bool           load_host_data,
    sc_df2_pack_t *out,
    char          *err_buf,
    size_t         err_cap
) {
    if (!path || !out) {
        df2_set_err(err_buf, err_cap, "null argument to sc_df2_open");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (strlen(path) >= sizeof(out->path)) {
        df2_set_err(err_buf, err_cap, "path too long");
        return -1;
    }
    memcpy(out->path, path, strlen(path) + 1U);

    int rc = -1;
    uint8_t *scratch = NULL;

#ifdef _WIN32
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hf == INVALID_HANDLE_VALUE) {
        df2_set_err(err_buf, err_cap, "CreateFileA failed (%lu) for %s",
                    (unsigned long)GetLastError(), path);
        return -10;
    }
    LARGE_INTEGER fsz_li;
    if (!GetFileSizeEx(hf, &fsz_li) || fsz_li.QuadPart < (LONGLONG)sizeof(sc_df2_header_t)) {
        df2_set_err(err_buf, err_cap, "GetFileSizeEx failed or file too small: %s", path);
        CloseHandle(hf);
        return -11;
    }
    const uint64_t actual_size = (uint64_t)fsz_li.QuadPart;
#else
    FILE *hf = fopen(path, "rb");
    if (!hf) {
        df2_set_err(err_buf, err_cap, "fopen failed for %s", path);
        return -10;
    }
    if (fseeko(hf, 0, SEEK_END) != 0) {
        fclose(hf);
        return -11;
    }
    const int64_t fsz = (int64_t)ftello(hf);
    if (fsz < (int64_t)sizeof(sc_df2_header_t) || fseeko(hf, 0, SEEK_SET) != 0) {
        fclose(hf);
        return -11;
    }
    const uint64_t actual_size = (uint64_t)fsz;
#endif

    if (!df2_read_exact(hf, &out->hdr, sizeof(out->hdr), NULL)) {
        df2_set_err(err_buf, err_cap, "failed reading .scdf2 header");
        rc = -12;
        goto fail;
    }

    const sc_df2_header_t *h = &out->hdr;
    if (h->magic != SC_DF2_MAGIC) {
        df2_set_err(err_buf, err_cap, "bad magic 0x%08X (expected 0x%08X)", h->magic, SC_DF2_MAGIC);
        rc = -13;
        goto fail;
    }
    if (h->version != SC_DF2_VERSION || h->header_bytes != sizeof(sc_df2_header_t)) {
        df2_set_err(err_buf, err_cap, "unsupported version=%u or header_bytes=%u",
                    h->version, h->header_bytes);
        rc = -14;
        goto fail;
    }
    if (h->n_tensors == 0U || h->n_tensors > SC_DF2_MAX_TENSORS) {
        df2_set_err(err_buf, err_cap, "invalid n_tensors=%u", h->n_tensors);
        rc = -15;
        goto fail;
    }
    if (h->n_taps == 0U || h->n_taps > SC_DF2_MAX_TAPS || h->block_size < 2U ||
        h->hidden_size == 0U || h->n_layers == 0U) {
        df2_set_err(err_buf, err_cap, "invalid model hyperparameters in header");
        rc = -16;
        goto fail;
    }
    if (h->total_file_bytes != actual_size) {
        df2_set_err(err_buf, err_cap, "file size mismatch: header=%llu actual=%llu",
                    (unsigned long long)h->total_file_bytes, (unsigned long long)actual_size);
        rc = -17;
        goto fail;
    }

    const uint64_t dir_bytes = (uint64_t)h->n_tensors * sizeof(sc_df2_tensor_desc_t);
    const uint64_t exp_gpu_off = df2_align_up(h->dir_offset + dir_bytes, SC_DF2_ALIGN);
    const uint64_t exp_host_off = df2_align_up(exp_gpu_off + h->gpu_data_bytes, SC_DF2_ALIGN);
    const uint64_t exp_total = exp_host_off + h->host_data_bytes;
    if (h->dir_offset != sizeof(sc_df2_header_t) ||
        h->gpu_data_offset != exp_gpu_off ||
        h->host_data_offset != exp_host_off ||
        h->total_file_bytes != exp_total ||
        (h->gpu_data_bytes & (SC_DF2_ALIGN - 1ULL)) != 0ULL ||
        (h->host_data_bytes & (SC_DF2_ALIGN - 1ULL)) != 0ULL) {
        df2_set_err(err_buf, err_cap, "corrupt section layout offsets in header");
        rc = -18;
        goto fail;
    }

    out->tensors = (sc_df2_tensor_desc_t *)malloc((size_t)dir_bytes);
    if (!out->tensors) {
        df2_set_err(err_buf, err_cap, "OOM allocating tensor directory");
        rc = -19;
        goto fail;
    }
    if (!df2_seek_abs(hf, h->dir_offset) || !df2_read_exact(hf, out->tensors, dir_bytes, NULL)) {
        df2_set_err(err_buf, err_cap, "failed reading tensor directory");
        rc = -20;
        goto fail;
    }

    rc = df2_validate_dir(h, out->tensors, err_buf, err_cap);
    if (rc != 0) goto fail;

    /* Sequential pass over [gpu_data_offset, total_file_bytes): load requested slabs & verify FNV-64 */
    if (!df2_seek_abs(hf, h->gpu_data_offset)) {
        df2_set_err(err_buf, err_cap, "seek to gpu_data_offset failed");
        rc = -21;
        goto fail;
    }

    if (!load_gpu_data || !load_host_data) {
        scratch = (uint8_t *)malloc((size_t)SC_DF2_IO_CHUNK);
        if (!scratch) {
            df2_set_err(err_buf, err_cap, "OOM allocating checksum scratch");
            rc = -22;
            goto fail;
        }
    }

    uint64_t fnv = SC_DF2_FNV64_INIT;
    if (h->gpu_data_bytes > 0ULL) {
        if (load_gpu_data) {
            out->gpu_buf = df2_host_alloc(h->gpu_data_bytes);
            if (!out->gpu_buf) {
                df2_set_err(err_buf, err_cap, "OOM allocating gpu_buf (%llu bytes)",
                            (unsigned long long)h->gpu_data_bytes);
                rc = -23;
                goto fail;
            }
            if (!df2_read_exact(hf, out->gpu_buf, h->gpu_data_bytes, &fnv)) {
                df2_set_err(err_buf, err_cap, "failed reading GPU slab");
                rc = -24;
                goto fail;
            }
        } else {
            if (!df2_hash_stream(hf, h->gpu_data_bytes, scratch, SC_DF2_IO_CHUNK, &fnv)) {
                df2_set_err(err_buf, err_cap, "failed checksumming GPU slab");
                rc = -24;
                goto fail;
            }
        }
    }

    const uint64_t gap = h->host_data_offset - (h->gpu_data_offset + h->gpu_data_bytes);
    if (gap > 0ULL && !df2_hash_stream(hf, gap, scratch, SC_DF2_IO_CHUNK, &fnv)) {
        df2_set_err(err_buf, err_cap, "failed checksumming inter-slab padding");
        rc = -25;
        goto fail;
    }

    if (h->host_data_bytes > 0ULL) {
        if (load_host_data) {
            out->host_buf = df2_host_alloc(h->host_data_bytes);
            if (!out->host_buf) {
                df2_set_err(err_buf, err_cap, "OOM allocating host_buf (%llu bytes)",
                            (unsigned long long)h->host_data_bytes);
                rc = -26;
                goto fail;
            }
            if (!df2_read_exact(hf, out->host_buf, h->host_data_bytes, &fnv)) {
                df2_set_err(err_buf, err_cap, "failed reading Host slab");
                rc = -27;
                goto fail;
            }
        } else {
            if (!df2_hash_stream(hf, h->host_data_bytes, scratch, SC_DF2_IO_CHUNK, &fnv)) {
                df2_set_err(err_buf, err_cap, "failed checksumming Host slab");
                rc = -27;
                goto fail;
            }
        }
    }

    if (fnv != h->payload_fnv64) {
        df2_set_err(err_buf, err_cap, "FNV-64 mismatch: computed=0x%016llX header=0x%016llX",
                    (unsigned long long)fnv, (unsigned long long)h->payload_fnv64);
        rc = -28;
        goto fail;
    }

    free(scratch);
#ifdef _WIN32
    CloseHandle(hf);
#else
    fclose(hf);
#endif
    return 0;

fail:
    free(scratch);
#ifdef _WIN32
    CloseHandle(hf);
#else
    fclose(hf);
#endif
    sc_df2_close(out);
    return rc;
}

void sc_df2_close(sc_df2_pack_t *pack) {
    if (!pack) return;
    free(pack->tensors);
    df2_host_free(pack->gpu_buf);
    df2_host_free(pack->host_buf);
    memset(pack, 0, sizeof(*pack));
}

const sc_df2_tensor_desc_t *sc_df2_find_tensor(const sc_df2_pack_t *pack, const char *name) {
    if (!pack || !pack->tensors || !name) return NULL;
    for (uint32_t i = 0U; i < pack->hdr.n_tensors; ++i) {
        if (strcmp(pack->tensors[i].name, name) == 0) {
            return &pack->tensors[i];
        }
    }
    return NULL;
}

const void *sc_df2_tensor_ptr(const sc_df2_pack_t *pack, const sc_df2_tensor_desc_t *t) {
    if (!pack || !t) return NULL;
    if (t->placement == SC_DF2_PLACE_GPU) {
        return pack->gpu_buf ? (const void *)(pack->gpu_buf + t->slab_offset) : NULL;
    }
    if (t->placement == SC_DF2_PLACE_HOST) {
        return pack->host_buf ? (const void *)(pack->host_buf + t->slab_offset) : NULL;
    }
    return NULL;
}

int sc_df2_read_region(
    const char *path,
    uint64_t    file_offset,
    uint64_t    nbytes,
    void       *dst,
    char       *err_buf,
    size_t      err_cap
) {
    if (!path || (!dst && nbytes > 0ULL)) {
        df2_set_err(err_buf, err_cap, "null argument to sc_df2_read_region");
        return -1;
    }
    if (nbytes == 0ULL) return 0;

#ifdef _WIN32
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) {
        df2_set_err(err_buf, err_cap, "CreateFileA failed (%lu) for %s",
                    (unsigned long)GetLastError(), path);
        return -2;
    }
    bool ok = df2_seek_abs(hf, file_offset) && df2_read_exact(hf, dst, nbytes, NULL);
    CloseHandle(hf);
#else
    FILE *hf = fopen(path, "rb");
    if (!hf) {
        df2_set_err(err_buf, err_cap, "fopen failed for %s", path);
        return -2;
    }
    bool ok = df2_seek_abs(hf, file_offset) && df2_read_exact(hf, dst, nbytes, NULL);
    fclose(hf);
#endif
    if (!ok) {
        df2_set_err(err_buf, err_cap, "failed reading %llu bytes at offset %llu from %s",
                    (unsigned long long)nbytes, (unsigned long long)file_offset, path);
        return -3;
    }
    return 0;
}

int sc_df2_read_tensor(
    const char                 *path,
    const sc_df2_tensor_desc_t *t,
    void                       *dst,
    size_t                      dst_cap,
    char                       *err_buf,
    size_t                      err_cap
) {
    if (!t || (uint64_t)dst_cap < t->nbytes) {
        df2_set_err(err_buf, err_cap, "invalid tensor descriptor or destination buffer too small");
        return -1;
    }
    return sc_df2_read_region(path, t->file_offset, t->nbytes, dst, err_buf, err_cap);
}
